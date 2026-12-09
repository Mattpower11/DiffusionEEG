#!/usr/bin/env python3
"""Extend BioDiffusion class-conditional baseline_1_step EEG into a deduplicated pool.

From DiffusionEEG/src:
  python -m test.generate_eeg_expanded_pool --dry-run
  python -u -m test.generate_eeg_expanded_pool --device cuda:0

The historical 5-seed experiment has exact duplicated waveforms because its
RNG rule ``seed + 100000*class_id + batch_start`` was not injective across seeds.
This program retains only EXACTLY unique historical signals; all new batches
use disjoint, globally unique RNG seeds. It never trains or modifies BioDiffusion.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

CHANNEL_NAMES = ('left_hand', 'right_hand')
SRC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_SEED = 2_026_120_900
SEED_CLASS_STRIDE = 1_000_000


def resolve(value: Path) -> Path:
    value = value.expanduser()
    return (value if value.is_absolute() else SRC_ROOT / value).resolve()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def trial_hash(a: np.ndarray) -> str:
    """Fingerprint both exact values and dtype/shape; never approximate-deduplicate."""
    a = np.ascontiguousarray(a)
    return sha256_bytes(str(a.shape).encode() + str(a.dtype).encode() + a.tobytes())


def atomic_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


def atomic_npy(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + '.partial.npy')
    with temp.open('wb') as f:
        np.save(f, x, allow_pickle=False)
    os.replace(temp, path)


class Reference:
    def __init__(self, path: Path):
        self.path = resolve(path)
        self.zip = None
        self.prefix = ''
        self.root = None
        if self.path.is_file() and self.path.suffix.lower() == '.zip':
            self.zip = zipfile.ZipFile(self.path)
            matches = [n for n in self.zip.namelist()
                       if n == 'experiment.json' or n.endswith('/experiment.json')]
            if len(matches) != 1:
                raise ValueError(f'Expected one experiment.json in {self.path}')
            self.prefix = matches[0][:-len('experiment.json')]
        elif self.path.is_dir():
            if (self.path / 'experiment.json').is_file():
                self.root = self.path
            else:
                matches = [p for p in self.path.iterdir()
                           if p.is_dir() and (p / 'experiment.json').is_file()]
                if len(matches) != 1:
                    raise ValueError(f'Expected one experiment directory in {self.path}')
                self.root = matches[0]
        else:
            raise FileNotFoundError(f'Historical generation results not found: {self.path}')

    def read(self, rel: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(self.prefix + rel)
        return (self.root / rel).read_bytes()

    def close(self):
        if self.zip is not None:
            self.zip.close()


def load_historical(ref: Reference):
    info = json.loads(ref.read('experiment.json'))
    expected = dict(sampler='DDPM', num_timesteps=1000, output_scale='EEG Z-score',
                    baseline_rule='pred_x0=0 only at t=999; U-Net at t<=998')
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f'Historical experiment {key} mismatch: {info.get(key)!r}')
    if float(info.get('cond_scale', -1)) != 1.0 or not info.get('common_noise_per_step'):
        raise ValueError('Historical reference is not the expected CFG=1 paired DDPM')
    seeds = info['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Historical seeds invalid')
    count = int(info['samples_per_class_per_seed_per_variant'])
    records, unique, all_hashes = {}, {}, {}
    for c, name in enumerate(CHANNEL_NAMES):
        kept, recs, seen = [], [], set()
        for seed in seeds:
            rel = f'seed_{seed}/{name}/baseline_1_step.npy'
            arr = np.load(io.BytesIO(ref.read(rel)), allow_pickle=False)
            if arr.shape != (count, 3, 500) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f'Historical EEG invalid: {rel}: {arr.shape}')
            for i, trial in enumerate(arr):
                h = trial_hash(trial)
                if h in seen:
                    continue
                seen.add(h)
                kept.append(np.asarray(trial, dtype=np.float32).copy())
                recs.append(dict(origin='historical', source_file=rel, sample_index=i,
                                 historical_seed=seed, sha256=h))
        unique[name] = np.stack(kept, axis=0)
        records[name] = recs
        all_hashes[name] = seen
        print(f'[AUDIT] {name}: {len(seeds) * count} historical -> '
              f'{len(kept)} distinct (removed {len(seeds)*count-len(kept)} exact duplicates)', flush=True)
    return info, unique, records, all_hashes


def planned_rng_seed(base: int, class_id: int, batch_index: int) -> int:
    if batch_index >= SEED_CLASS_STRIDE:
        raise ValueError('Too many batches for collision-free class seed stride')
    return base + SEED_CLASS_STRIDE * class_id + batch_index


def validate_batch(arr: np.ndarray, expected_n: int, filename: Path) -> np.ndarray:
    if arr.shape != (expected_n, 3, 500) or arr.dtype != np.float32 or not np.isfinite(arr).all():
        raise ValueError(f'Invalid batch {filename}: {arr.shape}, {arr.dtype}')
    return arr


def regression_check(diffusion, old_info, original: Reference, device, batch_size: int):
    """Replay one historical batch to identify incompatible checkpoint/sampler before long run."""
    import torch
    from test.test_eeg_dataset import sample_ddpm_baseline_1_step
    seed = int(old_info['seeds'][0])
    for c, name in enumerate(CHANNEL_NAMES):
        xold = np.load(io.BytesIO(original.read(
            f'seed_{seed}/{name}/baseline_1_step.npy')), allow_pickle=False)
        b = min(batch_size, len(xold))
        rng = torch.Generator(device=device)
        rng.manual_seed(seed + 100000 * c)  # historical batch_start=0
        labels = torch.full((b,), c, dtype=torch.long, device=device)
        with torch.inference_mode():
            actual = sample_ddpm_baseline_1_step(diffusion, labels, cond_scale=1., generator=rng)
        actual = actual.detach().cpu().numpy()
        delta = float(np.max(np.abs(actual - xold[:b])))
        if not np.allclose(actual, xold[:b], rtol=2e-5, atol=2e-5):
            raise RuntimeError(f'Historical replay mismatch for {name}: max abs diff {delta:g}. '
                               'Check exact model, checkpoint, sampler and batch size.')
        print(f'[OK] Historical DDPM replay matches for {name} (max abs diff={delta:g})', flush=True)


def generate(args):
    old = Reference(args.reference)
    try:
        info, unique, records, hashes = load_historical(old)
        needed = {name: args.target_per_class - len(unique[name]) for name in CHANNEL_NAMES}
        if any(v < 0 for v in needed.values()):
            raise ValueError(f'Target too small for preserved historical unique EEG: {needed}')
        print(f'[PLAN] Target {args.target_per_class}/class, new required: '
              + ', '.join(f'{name}={needed[name]}' for name in CHANNEL_NAMES))
        if args.dry_run:
            print('[DRY RUN] No model loaded and no output files written.', flush=True)
            return
        import torch
        from test.test_eeg_dataset import build_cls_free, sample_ddpm_baseline_1_step
        ckpt = resolve(args.checkpoint)
        if not ckpt.is_file():
            raise FileNotFoundError(f'Model checkpoint not found: {ckpt}')
        expected_name = str(info.get('checkpoint', '')).replace('\\', '/').split('/')[-1]
        if ckpt.name.lower() != expected_name.lower():
            raise ValueError(f'Checkpoint filename differs from reference ({expected_name} vs {ckpt.name})')
        original_batch_size = int(info['batch_size'])
        if args.batch_size != original_batch_size:
            raise ValueError('Use the historical batch size, for checkpoint replay reproducibility: '
                             f'{original_batch_size}')
        if args.seed_base < 1_000_000 or args.seed_base >= (2**63 - 2*SEED_CLASS_STRIDE):
            raise ValueError('--seed-base must be >= 1000000 and leave room for class strides')
        # Avoid any overlap with historical RNG seeds, class 0 and class 1.
        original_rng = {s + 100000*c + start
                        for c in (0, 1) for s in info['seeds']
                        for start in range(0, int(info['samples_per_class_per_seed_per_variant']), original_batch_size)}
        all_new_rng = {planned_rng_seed(args.seed_base, c, i)
                       for c, name in enumerate(CHANNEL_NAMES)
                       for i in range((needed[name] + args.batch_size-1)//args.batch_size)}
        if len(all_new_rng) != sum((v+args.batch_size-1)//args.batch_size for v in needed.values()):
            raise ValueError('Planned new RNG seeds have collisions')
        if all_new_rng.intersection(original_rng):
            raise ValueError('Planned new RNG seeds overlap historical streams')
        out = resolve(args.output_dir)
        if out == old.path or out == ckpt or old.path in out.parents:
            raise ValueError('Output directory must not overwrite/contain historical inputs')
        out.mkdir(parents=True, exist_ok=True)
        config = {
            'protocol': 'Label conditional DDPM 1000 baseline_1_step; distinct trial pool v1',
            'reference_experiment_sha256': sha256_bytes(old.read('experiment.json')),
            'historical_unique_trial_hashes': {k: [r['sha256'] for r in records[k]] for k in CHANNEL_NAMES},
            'checkpoint_sha256': sha256_file(ckpt),
            'target_per_class': args.target_per_class,
            'seed_base': args.seed_base,
            'batch_size': args.batch_size,
            'conditional_scale': 1.0,
            'first_step_rule': info['baseline_rule'],
        }
        cfgfile = out / 'run_config.json'
        if cfgfile.is_file():
            if json.loads(cfgfile.read_text('utf-8')) != config:
                raise ValueError('Output directory belongs to another configuration; choose a fresh --output-dir')
        elif list(out.iterdir()):
            raise ValueError('Nonempty output directory without run_config.json')
        else:
            atomic_json(cfgfile, config)
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA selected but not available')
        print('[MODEL] Loading frozen pre-trained model (no BioDiffusion training)', flush=True)
        diffusion = build_cls_free(device, ckpt, 1000)
        if diffusion.is_ddim_sampling or diffusion.num_timesteps != 1000 or diffusion.objective != 'pred_noise':
            raise RuntimeError('Expected full DDPM 1000, pred_noise')
        regression_check(diffusion, info, old, device, args.batch_size)
        total_new_completed = 0
        for c, name in enumerate(CHANNEL_NAMES):
            n_new = needed[name]
            n_batches = (n_new + args.batch_size - 1) // args.batch_size
            for bi in range(n_batches):
                size = min(args.batch_size, n_new-bi*args.batch_size)
                filename = out / 'batches' / name / f'batch_{bi:06d}.npy'
                if filename.is_file():
                    validate_batch(np.load(filename, allow_pickle=False), size, filename)
                    continue
                if args.max_new_batches is not None and total_new_completed >= args.max_new_batches:
                    print(f'[PARTIAL] Reached max_new_batches={args.max_new_batches}; '
                          'rerun the same command without that option to resume.', flush=True)
                    return
                rng_seed = planned_rng_seed(args.seed_base, c, bi)
                rng = torch.Generator(device=device).manual_seed(rng_seed)
                labels = torch.full((size,), c, dtype=torch.long, device=device)
                with torch.inference_mode():
                    x = sample_ddpm_baseline_1_step(
                        diffusion, labels, cond_scale=1.0, generator=rng)
                x = validate_batch(x.detach().cpu().numpy().astype(np.float32, copy=False), size, filename)
                atomic_npy(filename, x)
                total_new_completed += 1
                if bi == 0 or (bi+1) % args.progress_every == 0 or bi == n_batches-1:
                    print(f'[GEN] {name}: batch {bi+1}/{n_batches}; '
                          f'samples {min((bi+1)*args.batch_size, n_new)}/{n_new}', flush=True)
        # Integrity audit and final frozen pool assembly (no overwrite of source arrays).
        for c, name in enumerate(CHANNEL_NAMES):
            arrs = [unique[name]]
            recs = list(records[name])
            seen = set(hashes[name])
            n_new = needed[name]
            for bi in range((n_new+args.batch_size-1)//args.batch_size):
                filename = out / 'batches' / name / f'batch_{bi:06d}.npy'
                batch = validate_batch(np.load(filename, allow_pickle=False),
                                       min(args.batch_size,n_new-bi*args.batch_size), filename)
                arrs.append(batch)
                for slot, sample in enumerate(batch):
                    h = trial_hash(sample)
                    if h in seen:
                        raise RuntimeError('EXACT duplicate in expanded pool: '
                                           f'{name}/batch_{bi} sample {slot}. No pool released.')
                    seen.add(h)
                    recs.append(dict(origin='new', batch_index=bi, slot=slot,
                                     rng_seed=planned_rng_seed(args.seed_base,c,bi), sha256=h))
            pool = np.concatenate(arrs, axis=0)
            if pool.shape != (args.target_per_class,3,500) or len(seen)!=len(pool):
                raise RuntimeError(f'Assembled pool invalid for {name}')
            atomic_npy(out / f'{name}.npy', pool)
            records[name] = recs
            print(f'[FINAL] {name}: {len(pool)} EEG, {len(seen)} exact unique', flush=True)
        # The two classes must be globally distinct as well, not only individually.
        cross_class = {r['sha256'] for r in records[CHANNEL_NAMES[0]]}.intersection(
            {r['sha256'] for r in records[CHANNEL_NAMES[1]]})
        if cross_class:
            raise RuntimeError(f'{len(cross_class)} identical EEG appear in both classes: '
                               'the pool is not valid for class augmentation.')
        manifest = {
            'experiment': 'Expanded EEG pool for controlled real+synthetic MI augmentation',
            'method': 'DDPM 1000; CFG=1; baseline_1_step at t=999; no model retraining',
            'reference_results': str(old.path),
            'reference_seeds': info['seeds'],
            'reference_count_per_class': len(info['seeds']) * int(info['samples_per_class_per_seed_per_variant']),
            'reference_unique_per_class': {k:len(unique[k]) for k in CHANNEL_NAMES},
            'reference_duplicate_per_class': {k:len(info['seeds'])*int(info['samples_per_class_per_seed_per_variant'])-len(unique[k]) for k in CHANNEL_NAMES},
            'new_samples_per_class': needed,
            'total_samples_per_class': {k:args.target_per_class for k in CHANNEL_NAMES},
            'batch_size':args.batch_size, 'base_seed':args.seed_base,
            'new_seed_rule': 'base_seed + 1000000*class_id + new_batch_index (injective for <1000000 batches/class)',
            'checkpoint_sha256': config['checkpoint_sha256'],
            'reference_regression_check':'First historical batch replay against stored baseline_1_step',
            'quality_guarantee':'Exact bitwise uniqueness, finite values and correct tensor shape only; not physiological validity',
            'records':records,
        }
        atomic_json(out / 'experiment.json', manifest)
        print(f'[DONE] Expanded pool available in {out}', flush=True)
    finally:
        old.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference',type=Path,default=Path('results/eeg_ddpm_quality_validation'),
                   help='Historical DDPM experiment directory or ZIP')
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt'))
    p.add_argument('--output-dir',type=Path,default=Path('results/mi_synthetic_pool_1600'))
    p.add_argument('--target-per-class',type=int,default=800)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--seed-base',type=int,default=DEFAULT_BASE_SEED)
    p.add_argument('--device',type=str,default='cuda:0')
    p.add_argument('--progress-every',type=int,default=20)
    p.add_argument('--max-new-batches',type=int,default=None,
                   help='Optional pause after at most this many newly generated batches; resume by rerunning')
    p.add_argument('--dry-run',action='store_true',help='Audit historical arrays and plan only; no checkpoint required')
    args=p.parse_args(argv)
    if args.target_per_class<1 or args.batch_size<1 or args.progress_every<1:
        p.error('target-per-class, batch-size, progress-every must be positive')
    if args.max_new_batches is not None and args.max_new_batches<1:
        p.error('max-new-batches must be >=1')
    return args


if __name__ == '__main__':
    try:
        generate(parse_args())
    except (OSError,ValueError,RuntimeError,ImportError,KeyError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr)
        raise SystemExit(1)
