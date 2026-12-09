#!/usr/bin/env python3
"""Pre-registered MI augmentation dose-response on an exact-deduplicated EEG pool.

From DiffusionEEG/src:
  python -m test.eeg_augmentation_expanded --pool-dir results/mi_synthetic_pool_1600

The classifier is unchanged: filterbank CSP, StandardScaler, logistic regression.
Synthetic counts are fixed in advance (80,160,400,800 per class). Evaluation
uses the same held-out real 04E/05E sessions, without using it for tuning.
Historical test-set reuse means findings are exploratory, not a new independent test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .mi_class_fidelity import load_split, make_pipeline, validate_eeg
from .eeg_augmentation_study import metrics, load_test_subjects, write_csv, resolve

CLASSES = ('left_hand', 'right_hand')
ROOT = Path(__file__).resolve().parents[1]


def load_pool(path: Path):
    info_path = path / 'experiment.json'
    if not info_path.is_file():
        raise FileNotFoundError(f'Expanded pool not finalized (missing experiment.json): {path}')
    meta = json.loads(info_path.read_text(encoding='utf-8'))
    if 'DDPM 1000' not in meta.get('method','') or 'baseline_1_step' not in meta.get('method',''):
        raise ValueError('This is not the expected CFG=1 baseline_1_step experiment')
    pools = []
    for name in CLASSES:
        file = path / f'{name}.npy'
        if not file.is_file():
            raise FileNotFoundError(f'Missing pool: {file}')
        pools.append(validate_eeg(np.load(file, allow_pickle=False), str(file)))
        if len(pools[-1]) != int(meta['total_samples_per_class'][name]):
            raise ValueError(f'Pool count/manifest mismatch: {file}')
        provenance = meta['records'][name]
        if len(provenance) != len(pools[-1]) or len(set(r['sha256'] for r in provenance)) != len(pools[-1]):
            raise ValueError(f'Pool provenance inconsistent or duplicated in {name}')
        # Verify the recorded hashes rather than merely trusting a manifest.
        from .generate_eeg_expanded_pool import trial_hash
        hashes = [trial_hash(x) for x in pools[-1]]
        if hashes != [r['sha256'] for r in provenance]:
            raise ValueError(f'Pool signals differ from provenance manifest: {name}')
    if len(pools[0]) != len(pools[1]):
        raise ValueError('Pool classes unbalanced')
    return pools, meta


def compute_selections(n_pool: int, n: int, repeats: int, seed: int):
    """Fixed disjoint subsets when possible, else documented overlapping subsets."""
    if n > n_pool:
        raise ValueError(f'Requested {n} per class, available {n_pool}')
    num_runs = 1 if n == n_pool else repeats
    # Permutations are fixed across sizes to make increasing count an interpretable
    # dose-response of a single pool, independent of any held-out test performance.
    perms = [np.random.default_rng(seed+100003*c).permutation(n_pool) for c in (0,1)]
    relation = 'single_full_pool' if n == n_pool else (
        'disjoint_between_repeats' if n*repeats <= n_pool else 'overlapping_between_repeats')
    all_indexes=[]
    for rep in range(num_runs):
        if relation == 'disjoint_between_repeats':
            starts = [rep*n, rep*n]
        elif relation == 'single_full_pool':
            starts = [0,0]
        else:
            starts = [rep*(n_pool//repeats)]*2
        for_cl = [perms[c][(starts[c]+np.arange(n))%n_pool] for c in (0,1)]
        all_indexes.append(for_cl)
    if relation=='disjoint_between_repeats':
        for c in (0,1):
            all_ch=np.concatenate([x[c] for x in all_indexes])
            if len(all_ch)!=len(set(all_ch.tolist())):
                raise AssertionError('Disjoint subset construction failed')
    return all_indexes, relation


def save_charts(summary: list[dict], output: Path):
    entries=[r for r in summary if r['condition']=='real_plus_synthetic']
    xs=[0]+[r['n_added'] for r in entries]
    baseline=next(r for r in summary if r['condition']=='real_only')
    ys=[baseline['bacc_mean']*100]+[r['bacc_mean']*100 for r in entries]
    err=[0]+[r['bacc_std']*100 for r in entries]
    errs=np.array(err,dtype=float)
    fig,ax=plt.subplots(figsize=(8.8,5.1))
    ax.plot(xs,ys,'o-',linewidth=1.6,label='Real-only / Real + synthetic')
    valid=np.isfinite(errs) & (errs>0)
    if np.any(valid):
        ax.errorbar(np.array(xs)[valid],np.array(ys)[valid],yerr=errs[valid],
                    fmt='none',capsize=3,color='.45',label='Subset SD (descriptive)')
    ax.axhline(ys[0],color='.5',lw=1,ls='--',label='Real-only baseline')
    lo=min(ys)-1.0; hi=max(ys)+1.0
    ax.set_ylim(max(0,lo),min(100,hi))
    ax.set_xticks(xs)
    ax.set_xlabel('Additional distinct synthetic EEG (total, both classes)')
    ax.set_ylabel('Balanced accuracy on real test (%)')
    ax.set_title('MI data augmentation — pre-specified synthetic sample quantities')
    ax.grid(alpha=.22); ax.legend(fontsize=9)
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(output/f'augmentation_balanced_accuracy.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.8,5.1))
    deltas=[0]+[r['delta_bacc_mean']*100 for r in entries]
    ax.plot(xs,deltas,'o-',linewidth=1.7)
    if np.any(valid):
        ax.errorbar(np.array(xs)[valid],np.array(deltas)[valid],yerr=errs[valid],
                    fmt='none',capsize=3,color='.45')
    ax.axhline(0,color='.45',lw=1,ls='--')
    ax.set_xticks(xs)
    ax.set_xlabel('Additional distinct synthetic EEG (total, both classes)')
    ax.set_ylabel('Paired change in balanced accuracy (percentage points)')
    ax.set_title('Observed change relative to fixed real-only baseline')
    ax.grid(alpha=.22)
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(output/f'augmentation_delta_pp.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def run(args):
    data_dir, pool_dir, out = resolve(args.data_dir), resolve(args.pool_dir), resolve(args.output_dir)
    if out in (data_dir,pool_dir) or any(root in out.parents for root in (data_dir,pool_dir)):
        raise ValueError('Output directory must not overwrite/contain inputs')
    pool, meta=load_pool(pool_dir)
    total=len(pool[0]); counts=list(args.per_class)
    if len(counts)!=len(set(counts)) or any(n<=0 or n>total for n in counts):
        raise ValueError(f'--per-class must list unique values in 1..{total}')
    if args.repeats<1:
        raise ValueError('--repeats must be >=1')
    if args.feature_method!='csp':
        raise ValueError('Primary study pre-registers CSP; use csp (not tuning on the test set)')
    x_real,y_real=load_split(data_dir,'train')
    x_test,y_test=load_split(data_dir,'test')
    print(f'[DATA] Real training {len(x_real)}; held-out real test {len(x_test)}; '
          f'expanded unique synthetic {total}/class',flush=True)
    print('[MODEL] Fixed CSP+StandardScaler+LogisticRegression from training-only selection',flush=True)
    selection={}
    for n in counts:
        picks, relation=compute_selections(total,n,args.repeats,args.seed)
        selection[str(n)]={
            'relation':relation,
            'repetitions':[{'left_hand':x[0].tolist(),'right_hand':x[1].tolist()} for x in picks],
        }
        print(f'[PLAN] {n} synthetic/class ({2*n} total): {len(picks)} variants, {relation}',flush=True)
    if args.preview_only:
        print('[PREVIEW] Pool checked; no classifier training performed.',flush=True)
        return
    out.mkdir(parents=True,exist_ok=True)
    # Avoid silently replacing an unrelated experiment, and preserve reproducibility.
    info={'experiment':'Expanded EEG data augmentation dose-response',
          'pool_experiment_sha256':__import__('hashlib').sha256(
              (pool_dir/'experiment.json').read_bytes()).hexdigest(),
          'real_data':str(data_dir), 'pool':str(pool_dir),
          'feature_method':args.feature_method, 'random_seed':args.seed,
          'repeats':args.repeats,'per_class':counts,
          'same_real_training_set':True, 'same_test_set':True,
          'n_real_train':int(len(x_real)),'n_real_test':int(len(x_test))}
    runfile=out/'run_config.json'
    if runfile.exists():
        if json.loads(runfile.read_text('utf-8'))!=info:
            raise ValueError('Output dir already belongs to a different configuration')
    elif any(out.iterdir()):
        raise ValueError('Output dir is nonempty without run_config.json')
    else:
        runfile.write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('[TRAIN] Fitting real-only baseline',flush=True)
    model=make_pipeline('csp',args.seed)
    model.fit(x_real,y_real)
    prob0=model.predict_proba(x_test)[:,1]
    baseline=metrics(y_test,prob0)
    subjects,subject_source=load_test_subjects(data_dir,len(y_test))
    subject_ids=[] if subjects is None else sorted(set(subjects.tolist()))
    if len(subject_ids)<2:
        print('[INFO] Per-subject metadata unavailable; subgroup analysis omitted',flush=True)
    common={'feature_method':'csp','n_real_train':len(x_real),'n_test':len(y_test)}
    rows=[{**common,'condition':'real_only','repeat':0,'synthetic_per_class':0,
           'n_added':0,'subset_relation':'single_baseline',
           'delta_balanced_accuracy':0.0,**baseline}]
    per_subject=[]
    for subj in subject_ids:
        mask=subjects==subj
        if len(np.unique(y_test[mask]))==2:
            st=metrics(y_test[mask],prob0[mask])
            per_subject.append({'subject':int(subj),'condition':'real_only','repeat':0,
                'synthetic_per_class':0,'balanced_accuracy':st['balanced_accuracy'],
                'accuracy':st['accuracy'], 'delta_balanced_accuracy':0.})
    prediction_arrays={'labels':y_test,'baseline_proba':prob0}
    for n in counts:
        relation=selection[str(n)]['relation']
        for rep,ids in enumerate(selection[str(n)]['repetitions']):
            ix0=np.array(ids['left_hand'],dtype=np.int64)
            ix1=np.array(ids['right_hand'],dtype=np.int64)
            x=np.concatenate([x_real,pool[0][ix0],pool[1][ix1]],axis=0)
            y=np.concatenate([y_real,np.zeros(n,dtype=np.int64),np.ones(n,dtype=np.int64)],axis=0)
            print(f'[TRAIN] +{2*n} EEG (n/class={n}), repetition {rep+1}/{len(selection[str(n)]["repetitions"])}',flush=True)
            clf=make_pipeline('csp',args.seed)
            clf.fit(x,y)
            proba=clf.predict_proba(x_test)[:,1]
            stat=metrics(y_test,proba)
            delta=stat['balanced_accuracy']-baseline['balanced_accuracy']
            rows.append({**common,'condition':'real_plus_synthetic','repeat':rep,
                         'synthetic_per_class':n,'n_added':2*n,
                         'subset_relation':relation,'delta_balanced_accuracy':float(delta),**stat})
            prediction_arrays[f'p_{n}_rep_{rep}']=proba
            print(f'[TEST] BAcc {stat["balanced_accuracy"]:.5f}; delta {100*delta:+.3f} pp',flush=True)
            for subj in subject_ids:
                mask=subjects==subj
                if len(np.unique(y_test[mask]))==2:
                    st=metrics(y_test[mask],proba[mask])
                    sb=metrics(y_test[mask],prob0[mask])
                    per_subject.append({'subject':int(subj),'condition':'real_plus_synthetic',
                        'repeat':rep,'synthetic_per_class':n,
                        'balanced_accuracy':st['balanced_accuracy'],
                        'accuracy':st['accuracy'],
                        'delta_balanced_accuracy':float(st['balanced_accuracy']-sb['balanced_accuracy'])})
    summary=[]
    for n in [0]+counts:
        subset=[r for r in rows if r['synthetic_per_class']==n]
        bac=np.array([r['balanced_accuracy'] for r in subset],dtype=float)
        acc=np.array([r['accuracy'] for r in subset],dtype=float)
        d=np.array([r['delta_balanced_accuracy'] for r in subset],dtype=float)
        summary.append({'condition':'real_only' if n==0 else 'real_plus_synthetic',
            'synthetic_per_class':n,'n_added':2*n,'n_runs':len(subset),
            'subset_relation':subset[0]['subset_relation'],
            'bacc_mean':float(bac.mean()),
            'bacc_std':float(bac.std(ddof=1)) if len(bac)>1 else float('nan'),
            'accuracy_mean':float(acc.mean()),
            'accuracy_std':float(acc.std(ddof=1)) if len(acc)>1 else float('nan'),
            'delta_bacc_mean':float(d.mean()),
            'delta_bacc_std':float(d.std(ddof=1)) if len(d)>1 else float('nan'),
            'interpretation':'Descriptive variation of fixed-pool subsets, not independent generative model trainings'})
    write_csv(out/'results_by_run.csv',rows)
    write_csv(out/'summary_by_condition.csv',summary)
    write_csv(out/'per_subject.csv',per_subject)
    (out/'selection_manifest.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    np.savez_compressed(out/'test_predictions.npz',**prediction_arrays)
    method_notes = {
        **info, 'pool_counts':meta.get('total_samples_per_class'),
        'reference_historical_unique':meta.get('reference_unique_per_class'),
        'subset_design':('If repeats*count<=pool: disjoint subsets across repeats. '
                         'Otherwise repeat-specific windows overlap. Full pool evaluated once. '
                         'Variability is conditional on ONE generated pool and shares a held-out test set.'),
        'subject_metadata':subject_source,
        'caveats':[
            'The same nine participants appear in train and test (different recording sessions).',
            'The held-out test set was already consulted in earlier project analyses; this is exploratory.',
            'The original 160-signal augmentation study contained exact duplicate synthetic signals.',
            'The cleaned expansion is NOT a directly identical repetition of the old 160-signal condition.',
            'BAcc differences are not evidence of statistical significance or external validity.',
            'Subset standard deviation is descriptive and not an independent generative model confidence interval.',
            'Generator checkpoint and classifier hyperparameters frozen; no tuning on held-out test.',
            'No new BioDiffusion training; only the discriminative MI classifier is refit.',
        ],
    }
    (out/'experiment.json').write_text(json.dumps(method_notes,indent=2,ensure_ascii=False),encoding='utf-8')
    save_charts(summary,out)
    print(f'[DONE] Classifier augmentation study complete: {out}',flush=True)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir',type=Path,default=Path('../datasets/processed_BCICIV_2b_gdf'))
    p.add_argument('--pool-dir',type=Path,default=Path('results/mi_synthetic_pool_1600'))
    p.add_argument('--output-dir',type=Path,default=Path('results/mi_augmentation_expanded'))
    p.add_argument('--per-class',type=int,nargs='+',default=[80,160,400,800],
                   help='Predeclared synthetic EEG per class (160,320,800,1600 total)')
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--feature-method',choices=('csp',),default='csp')
    p.add_argument('--preview-only',action='store_true',help='Check the expanded pool and print sampling plan only')
    return p.parse_args(argv)


if __name__=='__main__':
    try:
        run(parse_args())
    except (OSError,ValueError,RuntimeError,ImportError,KeyError) as e:
        import sys
        print(f'[ERROR] {e}',file=sys.stderr)
        raise SystemExit(1)
