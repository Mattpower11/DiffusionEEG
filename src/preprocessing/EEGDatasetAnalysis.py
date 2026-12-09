#!/usr/bin/env python3
"""Descriptive analysis of the preprocessed BCI Competition IV 2b EEG dataset.

Usage:
  python EEGDatasetAnalysis.py --data-dir datasets/processed_BCICIV_2b_gdf
  python EEGDatasetAnalysis.py --data-dir processed_BCICIV_2b_gdf.zip --output-dir eeg_dataset_analysis
Dependencies: numpy, scipy, matplotlib. No PyTorch, MNE, GDF or checkpoints needed.
The original dataset is read-only. All outputs are written to --output-dir.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Polygon, Ellipse
import numpy as np
from scipy.signal import spectrogram, welch

CHANNELS = ('C3', 'Cz', 'C4')
CLASSES = ('Left hand', 'Right hand')
GROUPS = (('train', 0), ('train', 1), ('test', 0), ('test', 1))
BANDS = (('Mu', 8, 13), ('Beta', 13, 30))
FS = 250.0
LENGTH = 500


@contextmanager
def dataset_reader(path):
    """Read an extracted directory or the ZIP directly, without extraction."""
    if path.is_dir():
        root = path
        if not (root / 'train/X.npy').is_file():
            root = path / 'processed_BCICIV_2b_gdf'
        yield lambda name: (root / name).read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            matches = [n for n in archive.namelist() if n == 'train/X.npy' or n.endswith('/train/X.npy')]
            if len(matches) != 1:
                raise ValueError('ZIP must contain exactly one dataset root with train/X.npy')
            prefix = matches[0][:-len('train/X.npy')]
            yield lambda name: archive.read(prefix + name)


def load_json(read, name):
    return json.loads(read(name).decode('utf-8-sig'))


def load_data(read, split):
    x = np.load(io.BytesIO(read(f'{split}/X.npy')), allow_pickle=False)
    y = np.load(io.BytesIO(read(f'{split}/y.npy')), allow_pickle=False)
    if x.ndim != 3 or x.shape[1:] != (3, LENGTH) or not np.isfinite(x).all():
        raise ValueError(f'{split}: expected finite EEG with shape (N, 3, {LENGTH}), got {x.shape}')
    if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f'{split}: expected one integer label (0/1) per epoch, both classes present')
    return x, y


def verify_metadata(read, split, y):
    """Check concatenation order against the original per-recording trial reports."""
    rows, counts = [], Counter()
    position = 0
    metadata = load_json(read, f'{split}/metadata.json')
    seen = set()
    for meta in metadata:
        name = meta['file']
        match = re.fullmatch(r'B(0[1-9])(0[1-5][TE])\.gdf', name, re.I)
        if not match or name in seen:
            raise ValueError(f'Invalid or repeated recording: {name}')
        seen.add(name)
        subject, session = int(match[1]), match[2].upper()
        allowed = ('01T', '02T', '03T') if split == 'train' else ('04E', '05E')
        if session not in allowed or meta['split'] != split or meta['session_id'] != session:
            raise ValueError(f'Inconsistent split/session for {name}')
        if tuple(c.split(':')[-1] for c in meta['eeg_channels']) != CHANNELS or not np.isclose(meta['sfreq'], FS):
            raise ValueError(f'Unexpected sampling rate or channel order: {name}')
        n = int(meta['n_epochs'])
        if n < 0 or position + n > len(y) or list(meta['shape']) != [n, 3, LENGTH]:
            raise ValueError(f'Invalid epoch block: {name}')
        block = y[position:position+n]
        left, right = int((block == 0).sum()), int((block == 1).sum())
        if (left, right) != (meta['class_counts']['left_hand'], meta['class_counts']['right_hand']):
            raise ValueError(f'Metadata/labels mismatch: {name}')
        report = load_json(read, f'reports/{split}/{Path(name).stem}_report.json')
        info, summary = report['session'], report['trial_summary']
        if (info['subject_id'], info['session_id'], info['split']) != (subject, session, split):
            raise ValueError(f'Report identity mismatch: {name}')
        kept = [int(t['label']) for t in report['trials'] if t['kept']]
        if not np.array_equal(block, kept) or summary['kept_trials'] != n:
            raise ValueError(f'Trial report/label sequence mismatch: {name}')
        rejected = int(summary['rejected_trials'])
        initial = int(summary['initial_original_trials'])
        if initial != n + rejected:
            raise ValueError(f'Initial/kept/rejected mismatch: {name}')
        for reason, count in summary['rejection_counts_nonexclusive'].items():
            counts[(split, reason)] += int(count)
        rows.append(dict(split=split, subject=subject, session=session, protocol=info['protocol'],
                         recording=name, left_hand=left, right_hand=right, total=n,
                         initial_trials=initial, rejected_trials=rejected,
                         expert_rejected_1023=int(summary['rejection_counts_nonexclusive'].get('expert_marker_1023', 0)),
                         tmin_seconds=info['epoch_tmin_seconds'], tmax_seconds=info['epoch_tmax_seconds'],
                         label_source=meta['label_source']))
        position += n
    if position != len(y):
        raise ValueError(f'{split}: metadata covers {position} of {len(y)} epochs')
    return rows, counts


def aggregate(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    result = []
    for key, items in groups.items():
        entry = dict(zip(keys, key))
        entry['subjects'] = len({r['subject'] for r in items if r['total'] > 0})
        entry['recordings'] = len(items)
        for col in ('left_hand', 'right_hand', 'total', 'initial_trials', 'rejected_trials', 'expert_rejected_1023'):
            entry[col] = sum(r[col] for r in items)
        entry['retained_percent'] = round(100 * entry['total'] / entry['initial_trials'], 4)
        result.append(entry)
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_statistics(out, rows, reasons):
    sessions = sorted(aggregate(rows, ('split', 'session')), key=lambda r: r['session'])
    splits = aggregate(rows, ('split',))
    write_csv(out / 'recording_distribution.csv', rows)
    write_csv(out / 'session_distribution.csv', sessions)
    write_csv(out / 'subject_distribution.csv', aggregate(rows, ('split', 'subject')))
    write_csv(out / 'dataset_summary.csv', splits)
    write_csv(out / 'class_distribution.csv', [dict(split=r['split'], class_id=i, class_name=CLASSES[i],
                  epochs=r[k]) for r in splits for i,k in enumerate(('left_hand','right_hand'))])
    write_csv(out / 'rejection_reasons.csv', [dict(split=s, reason=r, count=n) for (s,r),n in sorted(reasons.items())])
    total = aggregate(rows, ())[0]
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Distribution of retained EEG epochs by recording session and motor imagery class.}',
             r'\label{tab:eeg_dataset_distribution}', r'\begin{tabular}{llrrrr}', r'\hline',
             r'Session & Split & Subjects & Left & Right & Total \\', r'\hline']
    def add(session, split, r):
        lines.append(f"{session} & {split} & {r['subjects']} & {r['left_hand']} & {r['right_hand']} & {r['total']}" + r' \\')
    for split in ('train','test'):
        for row in sessions:
            if row['split'] == split:
                add(row['session'], split.capitalize(), row)
        lines.append(r'\hline')
        add(r'\textbf{'+split.capitalize()+' total}', '', next(r for r in splits if r['split'] == split))
        lines.append(r'\hline')
    add(r'\textbf{Overall}', '', total)
    lines += [r'\hline', r'\end{tabular}', r'\end{table}']
    (out / 'dataset_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return splits, total


def title(key, n):
    return f'{key[0].capitalize()} / {CLASSES[key[1]]}\n(n = {n:,})'


def save_figure(fig, folder, name):
    for ext in ('pdf','png'):
        fig.savefig(folder / f'{name}.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_distribution(rows, folder):
    sessions = sorted(aggregate(rows, ('split', 'session')), key=lambda r:r['session'])
    positions = np.arange(len(sessions))
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for i, (name, col) in enumerate(zip(CLASSES, ('left_hand', 'right_hand'))):
        bars = ax.bar(positions + (i-.5)*.34, [r[col] for r in sessions], .34, label=name)
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xticks(positions, [r['session'] for r in sessions]); ax.set_ylabel('Retained epochs')
    ax.set_ylim(0, max(max(r['left_hand'],r['right_hand']) for r in sessions)*1.25)
    ax.axvline(2.5, color='.5', ls='--', lw=1)
    ax.legend(loc='upper left', ncol=2); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    ax.set_title('Class distribution by recording session')
    save_figure(fig, folder, 'class_distribution_by_session')


def plot_temporal(groups, folder, unit):
    t = np.arange(LENGTH) / FS
    fig, ax = plt.subplots(3, 4, figsize=(12.4, 6.4), sharex=True, sharey=True, layout='constrained')
    for col, key in enumerate(GROUPS):
        x = groups[key]
        mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
        for ch, name in enumerate(CHANNELS):
            a = ax[ch, col]
            a.fill_between(t, mean[ch]-sd[ch], mean[ch]+sd[ch], alpha=.18, linewidth=0, color='#2978a0')
            a.plot(t, mean[ch], color='#18536c', lw=1.15)
            a.axhline(0, color='.6', lw=.5)
            a.set_xlim(0, t[-1]); a.grid(alpha=.15)
            if col == 0: a.set_ylabel(f'{name} ({unit})')
            if ch == 0: a.set_title(title(key,len(x)), fontsize=10)
    fig.supxlabel('Time from epoch onset (s)')
    fig.suptitle('Mean EEG waveform and between-epoch standard deviation', fontsize=13)
    save_figure(fig, folder, 'average_temporal_signals')
    # Separate means-only view: variability bands need not mask small evoked averages.
    fig, ax = plt.subplots(3, 4, figsize=(12.4, 6.4), sharex=True, sharey=True, layout='constrained')
    for col,key in enumerate(GROUPS):
        x=groups[key]
        for ch,name in enumerate(CHANNELS):
            a=ax[ch,col]; a.plot(t,x.mean(axis=0)[ch],color='#18536c',lw=1.1)
            a.axhline(0,color='.6',lw=.5); a.set_xlim(0,t[-1]); a.grid(alpha=.2)
            if col==0: a.set_ylabel(f'{name} ({unit})')
            if ch==0: a.set_title(title(key,len(x)),fontsize=10)
    fig.supxlabel('Time from epoch onset (s)'); fig.suptitle('Mean EEG waveform (enlarged amplitude scale)',fontsize=13)
    save_figure(fig,folder,'average_temporal_signals_mean_only')


def plot_spectrograms(groups, folder, unit):
    # Average *linear power* over individual epochs; log only after aggregation.
    # 0.5-s Hann window, 0.1-s hop, 256-point FFT; true resolution ~2 Hz.
    powers = {}
    for key, x in groups.items():
        f,t,p = spectrogram(x, fs=FS, window='hann', nperseg=125, noverlap=100,
                            nfft=256, detrend='constant', scaling='density', mode='psd', axis=-1)
        mask = (f >= .5) & (f <= 40)
        powers[key] = p.mean(axis=0)[:,mask,:]
    f = f[mask]
    db = {key: 10*np.log10(np.maximum(p, np.finfo(float).tiny)) for key,p in powers.items()}
    low = min(v.min() for v in db.values()); high = max(v.max() for v in db.values())
    fig, ax = plt.subplots(3,4,figsize=(12.4,7),sharex=True,sharey=True,layout='constrained')
    for col,key in enumerate(GROUPS):
        for ch,name in enumerate(CHANNELS):
            a=ax[ch,col]
            im=a.pcolormesh(t,f,db[key][ch],shading='auto',cmap='viridis',vmin=low,vmax=high,rasterized=True)
            a.set_ylim(.5,40); a.set_xlim(0,LENGTH/FS)
            for boundary in (8,13,30): a.axhline(boundary,color='white',alpha=.6,ls=':',lw=.65)
            if col==0: a.set_ylabel(f'{name}\nFrequency (Hz)')
            if ch==0: a.set_title(title(key,len(groups[key])),fontsize=10)
    fig.colorbar(im,ax=ax,label=f'Mean PSD (dB re 1 {unit}²/Hz)',shrink=.86,pad=.02)
    fig.supxlabel('Time from epoch onset (s)')
    fig.suptitle('Mean EEG spectrograms (absolute power, no baseline correction)',fontsize=13)
    save_figure(fig,folder,'average_spectrograms')
    # Preserve linear values for later quantitative comparison.
    np.savez_compressed(folder.parent/'spectrogram_data.npz', frequencies_hz=f, times_s=t,
                       **{f'{s}_class{c}':powers[(s,c)] for s,c in GROUPS})


def draw_head(a):
    a.add_patch(Circle((0,0),1,fill=False,ec='.35',lw=1.15))
    a.add_patch(Polygon([(-.15,.99),(0,1.15),(.15,.99)],closed=False,fill=False,ec='.35',lw=1.05))
    for x in (-1.02,1.02): a.add_patch(Ellipse((x,0),.14,.36,fill=False,ec='.35',lw=.9))
    a.set(xlim=(-1.22,1.22),ylim=(-1.15,1.23),aspect='equal'); a.axis('off')


def plot_band_maps(groups, folder, unit):
    # Welch PSD for each epoch and channel, 1-s Hann segments, 50% overlap.
    # Integrate 1-Hz bins: mu [8,13), beta [13,30], no shared 13-Hz bin.
    data = {}; rows=[]
    for key,x in groups.items():
        f,p = welch(x,fs=FS,window='hann',nperseg=250,noverlap=125,nfft=250,
                    detrend='constant',scaling='density',axis=-1)
        for band,lo,hi in BANDS:
            mask=(f>=lo)&((f<hi) if band=='Mu' else (f<=hi))
            individual=p[...,mask].sum(axis=-1)*(f[1]-f[0])
            avg=individual.mean(axis=0); data[(key,band)]=avg
            for ch,name in enumerate(CHANNELS):
                rows.append(dict(split=key[0],class_id=key[1],class_name=CLASSES[key[1]],channel=name,
                                 band=band,n_epochs=len(x),mean_power=float(avg[ch]),
                                 std_power=float(individual[:,ch].std(ddof=1)),power_unit=unit+'^2'))
    write_csv(folder.parent/'band_power.csv',rows)
    fig,ax=plt.subplots(2,4,figsize=(11.8,5.9),layout='constrained')
    for row,(band,lo,hi) in enumerate(BANDS):
        norm=Normalize(0,max(data[(key,band)].max() for key in GROUPS))
        for col,key in enumerate(GROUPS):
            a=ax[row,col]; draw_head(a)
            vals=data[(key,band)]
            points=(-.62,0,.62)
            im=a.scatter(points,[0]*3,c=vals,s=230,cmap='viridis',norm=norm,edgecolors='.3',linewidths=.6,zorder=3)
            for xpos,name,val in zip(points,CHANNELS,vals):
                a.text(xpos,.27,name,ha='center',va='center',fontsize=9)
                a.text(xpos,-.30,f'{val:.2g}',ha='center',va='center',fontsize=8)
            if row==0: a.set_title(title(key,len(groups[key])),fontsize=10)
            if col==0: a.text(-1.16,-1.10,f'{band} ({lo}–{hi} Hz)',fontsize=9,ha='left',va='bottom')
        fig.colorbar(im,ax=ax[row,:],label=f'{band} power ({unit}²)',shrink=.76,pad=.015)
    fig.suptitle('Bipolar channel band power at nominal scalp locations\nSchematic markers only — no spatial interpolation',fontsize=12)
    save_figure(fig,folder,'average_spatial_maps')
    # A heatmap is also provided as an unambiguously channel-level alternative.
    fig,ax=plt.subplots(1,2,figsize=(8.8,3.8),layout='constrained')
    for i,(band,lo,hi) in enumerate(BANDS):
        matrix=np.stack([data[(k,band)] for k in GROUPS])
        im=ax[i].imshow(matrix,aspect='auto',cmap='viridis',vmin=0)
        ax[i].set_xticks(range(3),CHANNELS); ax[i].set_yticks(range(4),[f'{s.capitalize()} / {CLASSES[c]}' for s,c in GROUPS])
        ax[i].set_title(f'{band} ({lo}–{hi} Hz)')
        for r in range(4):
            for c in range(3): ax[i].text(c,r,f'{matrix[r,c]:.2g}',ha='center',va='center',color='white' if matrix[r,c] < .6*matrix.max() else 'black',fontsize=9)
        fig.colorbar(im,ax=ax[i],label=f'Power ({unit}²)',shrink=.83)
    save_figure(fig,folder,'band_power_heatmap')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir',type=Path,required=True,help='Extracted dataset directory or ZIP')
    p.add_argument('--output-dir',type=Path,default=Path('eeg_dataset_analysis'))
    p.add_argument('--scale',choices=('uv','zscore'),default='uv',help='Physical microvolts (default) or normalized model inputs')
    args=p.parse_args()
    raw={}; rows=[]; reasons=Counter()
    with dataset_reader(args.data_dir) as read:
        for split in ('train','test'):
            x,y=load_data(read,split); raw[split]=(x,y)
            r,c=verify_metadata(read,split,y); rows.extend(r); reasons.update(c)
        norm=load_json(read,'normalization.json')
    if norm['mode']!='train': raise ValueError('Expected training-set channel-wise normalization')
    mu=np.asarray(norm['mean'],dtype=float); sd=np.asarray(norm['std'],dtype=float)
    if mu.shape!=(3,) or sd.shape!=(3,) or not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd<=0):
        raise ValueError('Invalid normalization parameters')
    unit='µV' if args.scale=='uv' else 'Z-score'
    groups={}
    for split,c in GROUPS:
        x,y=raw[split]
        values=x[y==c].astype(np.float64)
        if args.scale=='uv': values=(values*sd[None,:,None]+mu[None,:,None])*1e6
        groups[(split,c)]=values
    # Do not place outputs inside an input dataset directory (keeps original read-only).
    out=args.output_dir.resolve()
    if args.data_dir.is_dir() and (out==args.data_dir.resolve() or args.data_dir.resolve() in out.parents):
        raise ValueError('Choose an output directory outside the input dataset')
    stats=out/'statistics'; figs=out/'figures'; stats.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    splits,total=export_statistics(stats,rows,reasons)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    plot_distribution(rows,figs)
    plot_temporal(groups,figs,unit)
    plot_spectrograms(groups,figs,unit)
    plot_band_maps(groups,figs,unit)
    manifest=dict(dataset=str(args.data_dir),sampling_frequency_hz=FS,channels=list(CHANNELS),epoch_samples=LENGTH,
                  time_axis='seconds from epoch onset; screening and feedback use distinct cue offsets',
                  epoch_offsets=sorted({(r['protocol'],r['tmin_seconds'],r['tmax_seconds']) for r in rows}),
                  averaging='equal weight per retained epoch, not equal weight per subject',
                  scale=args.scale,unit=unit,normalization=norm,validation_set='not present in supplied dataset layout',
                  spectrogram=dict(window='Hann',nperseg=125,noverlap=100,nfft=256,frequency_range_hz=[.5,40],
                                   detrend='constant',scaling='density',aggregation='mean linear PSD then 10 log10',baseline=None),
                  band_power=dict(method='Welch',window='Hann',nperseg=250,noverlap=125,nfft=250,
                                  bands_hz={'Mu':'[8,13)','Beta':'[13,30]'},aggregation='mean of integrated epoch PSD',
                                  spatial_interpolation=False),splits=splits,total=total)
    (out/'analysis_metadata.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    for r in splits: print(f"{r['split']}: {r['total']} epochs (left={r['left_hand']}, right={r['right_hand']}), {r['subjects']} subjects")
    print(f'Analysis completed: {out}')


if __name__=='__main__':
    main()
