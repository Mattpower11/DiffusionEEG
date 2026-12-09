#!/usr/bin/env python3
"""Paired classifier-free EEG sampling: CFG=1 vs CFG=0, baseline_1_step.

Run from DiffusionEEG/src:
  python -m test.compare_label_conditioning --device cuda:0

The existing CFG=1 (conditional) arrays are read from ddpm_quality_validation;
only CFG=0 (unconditional) EEG are generated. Both paths use the same checkpoint,
initial Gaussian noise, subsequent z_t innovations, seeds and first-step rule.
The 'left_hand'/'right_hand' folder names identify *random streams* for CFG=0,
NOT class labels of the unconditional output.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

from test.test_eeg_dataset import build_cls_free, sample_ddpm_baseline_1_step

CLASSES = {0: 'left_hand', 1: 'right_hand'}


class Reference:
    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()
        self.archive = None
        self.prefix = ''
        if self.path.is_file() and self.path.suffix.lower() == '.zip':
            self.archive = zipfile.ZipFile(self.path)
            matches = [s for s in self.archive.namelist()
                       if s == 'experiment.json' or s.endswith('/experiment.json')]
            if len(matches) != 1:
                raise ValueError(f'{path}: expected one experiment.json, found {len(matches)}')
            self.prefix = matches[0][:-len('experiment.json')]
        elif self.path.is_dir():
            if (self.path/'experiment.json').is_file():
                self.root = self.path
            else:
                matches = [p for p in self.path.iterdir()
                           if p.is_dir() and (p/'experiment.json').is_file()]
                if len(matches) != 1:
                    raise ValueError(f'{path}: could not unambiguously locate experiment.json')
                self.root = matches[0]
        else:
            raise FileNotFoundError(f'Reference results not found: {path}')

    def read(self, rel: str):
        if self.archive:
            return self.archive.read(self.prefix+rel)
        return (self.root/rel).read_bytes()

    def npy(self, rel: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read(rel)), allow_pickle=False)

    def json(self, rel: str):
        return json.loads(self.read(rel).decode('utf-8-sig'))

    def close(self):
        if self.archive:
            self.archive.close()


def load_reference_info(ref: Reference, args):
    info = ref.json('experiment.json')
    if (info.get('sampler') != 'DDPM' or info.get('num_timesteps') != 1000
            or info.get('output_scale') != 'EEG Z-score'
            or info.get('baseline_rule') != 'pred_x0=0 only at t=999; U-Net at t<=998'):
        raise ValueError('Reference is not DDPM 1000 with baseline_1_step in EEG Z-score')
    if not info.get('common_initial_noise') or not info.get('common_noise_per_step'):
        raise ValueError('Reference did not use controlled shared noise')
    if abs(float(info.get('cond_scale', -1.0))-1.0)>1e-10:
        raise ValueError('Reference conditional guidance scale is not 1.0')
    available_seeds = info.get('seeds', [])
    if not isinstance(available_seeds, list) or not all(isinstance(s, int) for s in available_seeds):
        raise ValueError('Invalid reference seeds')
    if not set(args.seeds).issubset(set(available_seeds)):
        raise ValueError(f'Requested seeds {args.seeds} not all present in reference {available_seeds}')
    ref_count = int(info['samples_per_class_per_seed_per_variant'])
    ref_batch = int(info['batch_size'])
    if args.batch_size != ref_batch:
        raise ValueError(f'Batch size MUST be {ref_batch} to match reference RNG; got {args.batch_size}')
    if not args.batch_size <= args.samples_per_seed <= ref_count:
        raise ValueError(f'--samples-per-seed must be {args.batch_size}..{ref_count}')
    if args.samples_per_seed % args.batch_size:
        raise ValueError('--samples-per-seed must be divisible by the reference batch size '
                         'to keep the identical torch RNG shapes')
    if Path(str(info.get('checkpoint',''))).name.lower() != args.checkpoint.name.lower():
        # Path('C:\\foo\\checkpoint.pt') on Linux doesn't isolate the basename.
        expected = str(info.get('checkpoint','')).replace('\\','/').split('/')[-1]
        if expected.lower() != args.checkpoint.name.lower():
            raise ValueError('Checkpoint file name does not match reference: '
                             f'{expected} vs {args.checkpoint.name}')
    return info


def validate_unconditional_is_label_free(diffusion, device: torch.device) -> float:
    """One-timestep null-class test; all EEG shapes exactly match the model."""
    x = torch.zeros((1, diffusion.channels, diffusion.seq_length), device=device)
    t = torch.tensor([500], device=device, dtype=torch.long)
    labels0 = torch.tensor([0], device=device, dtype=torch.long)
    labels1 = torch.tensor([1], device=device, dtype=torch.long)
    with torch.inference_mode():
        a = diffusion.model.forward_with_cond_scale(x, t, labels0, cond_scale=0.0)
        b = diffusion.model.forward_with_cond_scale(x, t, labels1, cond_scale=0.0)
    maxdiff = float((a-b).abs().max().item())
    if not np.isfinite(maxdiff) or maxdiff > 1e-6:
        raise RuntimeError(f'CFG=0 appears to depend on class label! max diff={maxdiff}')
    return maxdiff


def draw_samples(diffusion, *, class_id: int, seed: int, amount: int,
                 batch_size: int, device: torch.device, cond_scale: float) -> np.ndarray:
    """Reproduce the exact RNG trajectory from ddpm_quality_validation.generate_pair.

    Each batch uses seed+100000*class_id+start and a dedicated Generator for xT
    and every reverse diffusion noise. The first step sets x0_hat=0.
    """
    out=[]
    for start in range(0,amount,batch_size):
        b=min(batch_size, amount-start)
        labels=torch.full((b,),class_id,dtype=torch.long,device=device)
        rng=torch.Generator(device=device)
        rng.manual_seed(seed+100000*class_id+start)
        print(f'[Sampler] stream={CLASSES[class_id]}, seed={seed}, '
              f'EEG={start+1}-{start+b}/{amount}, CFG={cond_scale:g}',flush=True)
        with torch.inference_mode():
            generated=sample_ddpm_baseline_1_step(
                diffusion,labels,cond_scale=cond_scale,generator=rng,
                progress_label=(f'CFG={cond_scale:g} stream={CLASSES[class_id]} '
                                f'seed={seed} batch_start={start}'))
        out.append(generated.detach().cpu().numpy())
    result=np.concatenate(out,axis=0).astype(np.float32,copy=False)
    if result.shape != (amount,3,500) or not np.isfinite(result).all():
        raise ValueError(f'Invalid synthetic EEG: shape={result.shape}, finite={np.isfinite(result).all()}')
    return result


def write_csv(path: Path, rows: list[dict]):
    with path.open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(args):
    args.checkpoint=args.checkpoint.expanduser().resolve()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    ref=Reference(args.label_results)
    try:
        reference_meta=load_reference_info(ref,args)
        print('[INFO] Loading pre-trained CFG model; no training or weight modification',flush=True)
        diffusion=build_cls_free(device,args.checkpoint,1000)
        if (diffusion.is_ddim_sampling or diffusion.num_timesteps!=1000
                or diffusion.objective!='pred_noise'):
            raise RuntimeError('Expected full DDPM 1000, pred_noise')
        if not hasattr(diffusion.model,'forward_with_cond_scale'):
            raise RuntimeError('Classifier-free model missing forward_with_cond_scale')
        null_diff=validate_unconditional_is_label_free(diffusion,device)
        print(f'[OK] CFG=0 is label-independent at t=500 (maxdiff={null_diff:.3g}).',flush=True)
        args.output_dir.mkdir(parents=True,exist_ok=True)
        run_cfg={
            'checkpoint':str(args.checkpoint),
            'checkpoint_file_size':args.checkpoint.stat().st_size,
            'checkpoint_mtime_ns':args.checkpoint.stat().st_mtime_ns,
            'reference':str(ref.path),
            'reference_file_mtime_ns':ref.path.stat().st_mtime_ns,
            'seeds':args.seeds,'class_ids':args.class_ids,
            'samples_per_seed':args.samples_per_seed,'batch_size':args.batch_size,
        }
        cfg_path=args.output_dir/'run_config.json'
        if cfg_path.is_file():
            if json.loads(cfg_path.read_text(encoding='utf-8'))!=run_cfg:
                raise ValueError('Existing output directory has a DIFFERENT configuration. '
                                 'Choose another --output-dir to avoid mixing experiments.')
        elif any(args.output_dir.iterdir()):
            raise ValueError(f'Output directory is not empty and has no run_config.json: {args.output_dir}')
        else:
            cfg_path.write_text(json.dumps(run_cfg,indent=2,ensure_ascii=False),encoding='utf-8')
        rows=[]; checks=[]
        for cid in args.class_ids:
            cls=CLASSES[cid]
            for i,seed in enumerate(args.seeds):
                rel=f'seed_{seed}/{cls}/baseline_1_step.npy'
                baseline=ref.npy(rel)
                if baseline.ndim!=3 or baseline.shape[1:]!=(3,500) or len(baseline)<args.samples_per_seed:
                    raise ValueError(f'Invalid reference {rel}: {baseline.shape}')
                if not np.isfinite(baseline).all():
                    raise ValueError(f'NaN/Inf in {rel}')
                # Validate actual checkpoint/method parity before proceeding.
                if i==0 and not args.skip_reference_check:
                    generated_cond=draw_samples(diffusion,class_id=cid,seed=seed,
                       amount=min(args.batch_size,args.samples_per_seed),batch_size=args.batch_size,
                       device=device,cond_scale=1.0)
                    corresponding=baseline[:len(generated_cond)]
                    maxdiff=float(np.max(np.abs(generated_cond-corresponding)))
                    same=np.allclose(generated_cond,corresponding,atol=2e-5,rtol=2e-5)
                    checks.append({'stream':cls,'seed':seed,'max_abs_diff':maxdiff,'pass':bool(same)})
                    if not same:
                        raise RuntimeError(f'Conditional regression FAIL: {cls}/{seed} '
                            f'maxdiff={maxdiff}. Verify checkpoint, batch size, sampler, GPU or code; '
                            'do not compare an unmatched CFG=0 result to existing arrays.')
                    print(f'[OK] Conditional regression {cls}/seed{seed}: maxdiff={maxdiff:.3g}',flush=True)
                folder=args.output_dir/f'seed_{seed}'/cls
                folder.mkdir(parents=True,exist_ok=True)
                output_file=folder/'unconditional.npy'
                if output_file.is_file():
                    uncond=np.load(output_file,allow_pickle=False)
                    if uncond.shape!=(args.samples_per_seed,3,500) or not np.isfinite(uncond).all():
                        raise ValueError(f'Incomplete/invalid existing result: {output_file}')
                    print(f'[RESUME] Valid EEG exist; skipping {output_file}',flush=True)
                else:
                    uncond=draw_samples(diffusion,class_id=cid,seed=seed,
                        amount=args.samples_per_seed,batch_size=args.batch_size,
                        device=device,cond_scale=0.0)
                    temp_file=folder/'unconditional.partial.npy'
                    np.save(temp_file,uncond)
                    os.replace(temp_file,output_file)
                # Reference arrays are not copied/modified; preserve same ordering.
                rows.append({'seed':seed,'stream_id':cid,'stream_name':cls,
                    'samples':len(uncond),'mean_zscore':float(uncond.mean()),
                    'std_zscore':float(uncond.std()),
                    'max_abs_zscore':float(np.max(np.abs(uncond))),
                    'samples_any_abs_gt_10':int(np.sum(np.any(np.abs(uncond)>10,axis=(1,2)))),
                    'reference_conditional':rel,
                    'reference_conditional_samples':len(baseline)})
        write_csv(args.output_dir/'sample_summary.csv',rows)
        manifest={
            'experiment':'CFG conditional vs unconditional for Label-conditional BioDiffusion EEG',
            'checkpoint':str(args.checkpoint),'reference_results':str(ref.path),
            'reference_experiment':'ddpm_quality_validation','reference_seeds':reference_meta['seeds'],
            'seeds':args.seeds,'class_ids':args.class_ids,
            'samples_per_class_per_seed_per_variant':args.samples_per_seed,
            'batch_size':args.batch_size,'num_timesteps':1000,'sampler':'DDPM',
            'output_scale':'EEG Z-score','first_step_rule':'pred_x0=0 only at t=999; U-Net at t<=998',
            'conditional_scale':1.0,'unconditional_scale':0.0,
            'paired_rng':'seed + 100000 * stream_id + batch_start; dedicated torch.Generator for xT and each z_t',
            'reuse_conditional_from_reference':True,
            'reference_check':checks if checks else 'Skipped explicitly',
            'unconditional_label_invariance_max_abs_diff':null_diff,
            'method':'classifier-free null embedding of SAME pre-trained model, not an independently trained unconditional model',
            'unconditional_grouping':'left_hand/right_hand folder names identify matched RANDOM STREAMS only; CFG=0 ignores class. Never treat as unconditional class labels.',
            'analysis_note':'Compare conditional/real class statistics with matched-random unconditional controls. Unconditional stream contrasts are random-stream variability, not class decoding.',
        }
        (args.output_dir/'experiment.json').write_text(
           json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        print(f'[DONE] Unconditional EEG and metadata: {args.output_dir}',flush=True)
    finally:
        ref.close()


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint',type=Path,
                   default=Path('checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt'))
    p.add_argument('--label-results',type=Path,
                   default=Path('results/eeg_ddpm_quality_validation'),
                   help='Existing conditional DDPM 1000 baseline 1 step results; directory or ZIP')
    p.add_argument('--output-dir',type=Path,
                   default=Path('results/label_conditional_vs_unconditional'))
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--class-id',type=int,choices=(0,1),default=None,
                   help='Restrict to a single matched RNG stream (0/1); CFG=0 is never class-labelled')
    p.add_argument('--samples-per-seed',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=2,
                   help='MUST equal original reference batch size to reproduce noise')
    p.add_argument('--device',type=str,default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--skip-reference-check',action='store_true',
                   help='Not recommended: skips conditional replay check of first batch')
    args=p.parse_args(argv)
    args.class_ids=[args.class_id] if args.class_id is not None else [0,1]
    if any(s<0 for s in args.seeds) or len(set(args.seeds))!=len(args.seeds):
        p.error('Seeds must be unique nonnegative integers')
    if args.samples_per_seed<1 or args.batch_size<1:
        p.error('samples-per-seed and batch-size must be positive')
    return args


if __name__=='__main__':
    try:
        run(parse_args())
    except (OSError,ValueError,RuntimeError,KeyError,ImportError) as err:
        print(f'[ERROR] {err}',file=sys.stderr)
        raise SystemExit(1)
