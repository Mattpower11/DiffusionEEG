"""Visual comparisons for BCI Competition IV 2b EEG (class-/signal-conditional).

Reads pre-generated .npy arrays only: never imports PyTorch, loads a checkpoint,
changes the model, or generates new signals. Inputs can be directories or ZIPs.

From DiffusionEEG/src, for example:
    python -m test.plot_eeg_comparisons --model all --scale uv

The spatial panels are schematic *bipolar channel power markers* at the nominal
C3/Cz/C4 positions, NOT spatially interpolated topographic EEG images.

The main Label-conditional comparison uses matched sample counts (reproducible
subsampling of the held-out real data). A separate analysis uses the full real
test set. All generated EEG remain independent of real EEG; they are not paired.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Ellipse, Polygon
from matplotlib.ticker import ScalarFormatter
import numpy as np
from scipy.signal import welch

FS = 250.0
LENGTH = 500
CHANNELS = ('C3', 'Cz', 'C4')
CLASSES = {0: 'left_hand', 1: 'right_hand'}
CLASS_TITLES = {0: 'Left-hand motor imagery', 1: 'Right-hand motor imagery'}
COLORS = {'Real': '#173f5f', 'Generated (baseline 1 step)': '#ed553b',
          'Condition (20 dB)': '#b88e25', 'Reconstructed (DDPM 2000)': '#206b58',
          'Reconstructed (DDIM 50)': '#8a4c99', 'Generated (original)': '#b03a2e',
          'Conditional (CFG=1)': '#ed553b', 'Unconditional (CFG=0)': '#7a5195'}
BANDS = {'Mu [8, 13) Hz': (8.0, 13.0), 'Beta [13, 30) Hz': (13.0, 30.0)}
OUTPUT_FORMAT = 'both'  # chosen in main; PNG-only is convenient for rapid previews


class Source:
    """Read from a results folder or ZIP without modifying/extracting inputs."""

    def __init__(self, path: Path, marker: str):
        self.path = path.expanduser().resolve()
        self.archive = None
        self.prefix = ''
        if self.path.is_file() and self.path.suffix.lower() == '.zip':
            self.archive = zipfile.ZipFile(self.path)
            matches = [n for n in self.archive.namelist()
                       if n == marker or n.endswith('/' + marker)]
            if len(matches) != 1:
                raise ValueError(f'{self.path}: expected exactly one {marker}, found {len(matches)}')
            self.prefix = matches[0][:-len(marker)]
        elif self.path.is_dir():
            if (self.path / marker).is_file():
                self.root = self.path
            else:
                matches = [p for p in self.path.iterdir()
                           if p.is_dir() and (p / marker).is_file()]
                if len(matches) != 1:
                    raise ValueError(f'{self.path}: cannot find {marker} (including single nested directory)')
                self.root = matches[0]
        else:
            raise FileNotFoundError(f'Input source not found: {self.path}')

    def read(self, rel: str) -> bytes:
        if self.archive is not None:
            try:
                return self.archive.read(self.prefix + rel)
            except KeyError as exc:
                raise FileNotFoundError(f'{self.path}: missing {rel}') from exc
        path = self.root / rel
        if not path.is_file():
            raise FileNotFoundError(f'{self.root}: missing {rel}')
        return path.read_bytes()

    def npy(self, rel: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read(rel)), allow_pickle=False)

    def json(self, rel: str) -> dict:
        return json.loads(self.read(rel).decode('utf-8-sig'))

    def close(self):
        if self.archive is not None:
            self.archive.close()


def as_eeg(arr, origin):
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[1:] != (3, LENGTH) or len(arr) < 2:
        raise ValueError(f'{origin}: expected (N>=2,3,{LENGTH}); got {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError(f'{origin}: NaN/Inf in EEG')
    return arr.astype(np.float64, copy=False)


def load_normalization(args):
    if args.scale == 'zscore':
        return None
    if args.normalization_json is not None:
        path = args.normalization_json
        if not path.is_file():
            raise FileNotFoundError(path)
        stats = json.loads(path.read_text(encoding='utf-8-sig'))
    else:
        source = Source(args.data_dir, 'normalization.json')
        try:
            stats = source.json('normalization.json')
        finally:
            source.close()
    mu, sd = np.asarray(stats.get('mean'), dtype=float), np.asarray(stats.get('std'), dtype=float)
    if stats.get('mode') != 'train' or mu.shape != (3,) or sd.shape != (3,) or not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError('Expected valid train-derived per-channel normalization mean/std')
    return mu, sd


def scale_eeg(x: np.ndarray, norm, scale: str):
    if scale == 'zscore':
        return x
    mu, sd = norm
    # The original preprocessing stores EEG voltages before z-score scaling.
    return (x * sd[None, :, None] + mu[None, :, None]) * 1e6


def real_reference(args, signal_source: Source | None, norm):
    """Return scaled per-class real EEG, test indices, and explicit provenance.

    Use the complete held-out dataset when present. The signal-DDPM real subset
    is a documented fallback for offline preview only, not a full-test proxy.
    """
    try:
        source = Source(args.data_dir, 'test/X.npy')
    except (OSError, ValueError, FileNotFoundError):
        source = None
    if source is not None:
        try:
            x, y = source.npy('test/X.npy'), source.npy('test/y.npy')
            if len(y) != len(x) or y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or not np.isin(y, [0, 1]).all():
                raise ValueError('Invalid test labels')
            x = as_eeg(x, 'test/X.npy')
            groups, indices = {}, {}
            for cid in CLASSES:
                pos = np.flatnonzero(y == cid)
                groups[cid] = scale_eeg(as_eeg(x[pos], f'test class {cid}'), norm, args.scale)
                indices[cid] = pos
            return groups, indices, 'Full held-out test set (04E/05E)', 'full_test'
        finally:
            source.close()
    if signal_source is None:
        raise FileNotFoundError('Real reference unavailable: supply --data-dir with test/X.npy, test/y.npy')
    print('[WARNING] Full test dataset unavailable: using real subset saved by signal-DDPM; '
          'plots are previews and cannot represent full-test analysis.', flush=True)
    groups, indices = {}, {}
    for cid, name in CLASSES.items():
        rel = f'sign_cond/{name}/'
        groups[cid] = scale_eeg(as_eeg(signal_source.npy(rel + 'real.npy'), f'signal real {name}'), norm, args.scale)
        idx = signal_source.npy(rel + 'test_indices.npy')
        if idx.ndim != 1 or len(idx) != len(groups[cid]):
            raise ValueError(f'Signal real index mismatch: {rel}')
        indices[cid] = idx.astype(int)
    return groups, indices, 'Saved held-out signal-DDPM real subset', 'saved_subset'

def compute_group(x):
    """Mean, sample SD/variance by time and Welch PSD across *epochs* (equal epoch weights)."""
    waveform_mean = np.mean(x, axis=0)
    waveform_sd = np.std(x, axis=0, ddof=1)
    f, p = welch(x, fs=FS, window='hann', nperseg=250, noverlap=125,
                 nfft=500, detrend='constant', scaling='density', axis=-1)
    df = float(f[1] - f[0])
    band_stats = {}
    for name, (lo, hi) in BANDS.items():
        # Non-overlapping half-open bands, with last upper endpoint inclusive.
        mask = (f >= lo) & ((f < hi) if 'Mu' in name else (f <= hi))
        power_each = p[..., mask].sum(axis=-1) * df
        band_stats[name] = {'mean': power_each.mean(axis=0),
                            'sd': power_each.std(axis=0, ddof=1),
                            'var': power_each.var(axis=0, ddof=1)}
    return {'n': len(x), 'time_mean': waveform_mean, 'time_sd': waveform_sd,
            'time_var': waveform_sd ** 2, 'freq': f, 'psd_mean': np.mean(p, axis=0),
            'psd_sd': np.std(p, axis=0, ddof=1),
            'psd_var': np.var(p, axis=0, ddof=1), 'bands': band_stats}


def save_csv(file: Path, rows: list[dict]):
    if not rows:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with file.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_statistics(groups, out: Path, unit: str, context: str):
    time_rows, psd_rows, band_rows = [], [], []
    for cid, cases in groups.items():
        for label, stats in cases.items():
            for ch, chname in enumerate(CHANNELS):
                for i in range(LENGTH):
                    time_rows.append(dict(model=context, class_id=cid, class_name=CLASSES[cid],
                        source=label, n=stats['n'], channel=chname,
                        time_s=i / FS, mean=float(stats['time_mean'][ch, i]),
                        std=float(stats['time_sd'][ch, i]), variance=float(stats['time_var'][ch, i]), unit=unit))
                for i, freq in enumerate(stats['freq']):
                    psd_rows.append(dict(model=context, class_id=cid, class_name=CLASSES[cid],
                        source=label, n=stats['n'], channel=chname, frequency_hz=float(freq),
                        mean_psd=float(stats['psd_mean'][ch, i]), std_psd=float(stats['psd_sd'][ch, i]),
                        variance_psd=float(stats['psd_var'][ch, i]), psd_unit=f'{unit}^2/Hz'))
                for band, vals in stats['bands'].items():
                    band_rows.append(dict(model=context, class_id=cid, class_name=CLASSES[cid],
                        source=label, n=stats['n'], channel=chname, band=band,
                        mean_power=float(vals['mean'][ch]), std_power=float(vals['sd'][ch]),
                        variance_power=float(vals['var'][ch]), power_unit=f'{unit}^2'))
    save_csv(out / 'temporal_statistics.csv', time_rows)
    save_csv(out / 'psd_statistics.csv', psd_rows)
    save_csv(out / 'band_power_statistics.csv', band_rows)


def save_figure(fig, target: Path):
    """Always regenerate plots: never silently reuse stale previous versions."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_FORMAT in ('both', 'png'):
        fig.savefig(target.with_suffix('.png'), dpi=180, bbox_inches='tight', facecolor='white')
    if OUTPUT_FORMAT in ('both', 'pdf'):
        fig.savefig(target.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)

def common_temporal_limits(groups, kind: str):
    """One y-range per channel shared by both classes, all compared sources.

    Bounds cover the COMPLETE underlying plotted data (no percentile clipping).
    Keep SD bands and variance curves fully visible, even for large variation.
    """
    limits = {}
    for ch in range(len(CHANNELS)):
        values = []
        for cases in groups.values():
            for stat in cases.values():
                if kind == 'mean_sd':
                    values.extend((stat['time_mean'][ch] - stat['time_sd'][ch],
                                   stat['time_mean'][ch] + stat['time_sd'][ch]))
                elif kind == 'mean':
                    values.append(stat['time_mean'][ch])
                elif kind == 'variance':
                    values.append(stat['time_var'][ch])
        low = min(float(np.min(x)) for x in values)
        high = max(float(np.max(x)) for x in values)
        if kind == 'variance':
            limits[ch] = (0.0, high * 1.09 if high > 0 else 1.0)
        else:
            span = max(high - low, abs(high) * .04, 1e-10)
            pad = 0.07 * span
            limits[ch] = (low - pad, high + pad)
    return limits


def apply_neat_legend(fig, axs, cases):
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .947),
               ncol=min(3, len(cases)), fontsize=8, frameon=False)


def draw_temporal(cases, cid, out: Path, unit, limits):
    t = np.arange(LENGTH) / FS
    variants = [('time_series_mean_std', 'Mean EEG waveform and between-epoch SD', 'mean_sd'),
                ('time_series_mean_only', 'Mean EEG waveform (magnified mean scale)', 'mean'),
                ('time_series_variance', 'Between-epoch EEG waveform variance', 'variance')]
    for file, title, mode in variants:
        fig, axs = plt.subplots(3, 1, figsize=(10.1, 7.8), sharex=True)
        for ch, ax in enumerate(axs):
            for name, stat in cases.items():
                color = COLORS.get(name, None)
                label = f'{name} (n={stat["n"]})'
                if mode == 'variance':
                    ax.plot(t, stat['time_var'][ch], lw=1.35, label=label, color=color)
                else:
                    mean, sd = stat['time_mean'][ch], stat['time_sd'][ch]
                    ax.plot(t, mean, lw=1.55, label=label, color=color)
                    if mode == 'mean_sd':
                        ax.fill_between(t, mean-sd, mean+sd, color=color, alpha=.12, linewidth=0)
                ax.set_ylim(*limits[mode][ch])
            ax.set_ylabel(f'{CHANNELS[ch]} ({unit}{"²" if mode == "variance" else ""})')
            if mode != 'variance':
                ax.axhline(0, color='#999999', lw=.6)
            ax.grid(alpha=.22)
            ax.set_xlim(0, LENGTH / FS)
            ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        axs[-1].set_xlabel('Time from epoch onset (s)')
        axs[-1].set_xticks(np.arange(0, 2.01, .25))
        fig.suptitle(f'{CLASS_TITLES[cid]} — {title}', fontsize=12, y=.992)
        apply_neat_legend(fig, axs, cases)
        fig.tight_layout(rect=(0, .01, 1, .887))
        save_figure(fig, out / file)

def common_psd_limits(groups, lo: float, hi: float, kind: str):
    """Shared y axes across classes for a given PSD view/channel.

    Welch PSD is aggregated in linear power before plotting. The floor is
    only a log-axis rendering device, never applied to the data or CSVs.
    """
    limits = {}
    for ch in range(len(CHANNELS)):
        min_positive = []
        upper_values = []
        for cases in groups.values():
            for stat in cases.values():
                mask = (stat['freq'] >= lo) & (stat['freq'] <= hi)
                if kind == 'variance':
                    positive = stat['psd_var'][ch, mask]
                    high = positive
                else:
                    m, sd = stat['psd_mean'][ch, mask], stat['psd_sd'][ch, mask]
                    positive = m
                    high = m+sd
                q = positive[positive > 0]
                if len(q): min_positive.append(float(q.min()))
                if len(high): upper_values.append(float(high.max()))
        if not min_positive:
            raise ValueError('No positive PSD samples')
        floor = max(min(min_positive) * 0.15, np.finfo(float).tiny * 10)
        top = max(max(upper_values) * 1.45, floor * 100)
        limits[ch] = (floor, top)
    return limits


def draw_psd(cases, cid, out: Path, unit, limits):
    """Both 0.5-40 Hz (complete preprocessed band) and 4-40 Hz (MI zoom)."""
    views = [('full_0p5_40hz', .5, 40.0), ('zoom_4_40hz', 4.0, 40.0)]
    for suffix, lo, hi in views:
        for mode in ('mean_sd', 'mean_only', 'variance'):
            fig, axs = plt.subplots(3, 1, figsize=(10.1, 7.8), sharex=True)
            for ch, ax in enumerate(axs):
                floor, top = limits[(lo, mode)][ch]
                for name, stat in cases.items():
                    f = stat['freq']
                    sel = (f >= lo) & (f <= hi)
                    col = COLORS.get(name, None)
                    label = f'{name} (n={stat["n"]})'
                    if mode == 'variance':
                        yy = stat['psd_var'][ch, sel]
                        ax.plot(f[sel], np.maximum(yy, floor), lw=1.5, color=col, label=label)
                    else:
                        m = stat['psd_mean'][ch, sel]
                        sd = stat['psd_sd'][ch, sel]
                        ax.plot(f[sel], np.maximum(m, floor), lw=1.6, color=col, label=label)
                        if mode == 'mean_sd':
                            # Mean +/- SD is computed in LINEAR power, clipped
                            # at a positive display-only floor for the log axis.
                            ax.fill_between(f[sel], np.maximum(m-sd, floor),
                                            np.maximum(m+sd, floor), color=col, alpha=.105,
                                            linewidth=0)
                ax.set_yscale('log')
                ax.set_ylim(floor, top)
                ax.set_xlim(lo, hi)
                if mode == 'variance':
                    ax.set_ylabel(f'{CHANNELS[ch]} ({unit}⁴/Hz²)')
                else:
                    ax.set_ylabel(f'{CHANNELS[ch]} ({unit}²/Hz)')
                ax.grid(alpha=.20, which='both')
                for boundary in (8, 13, 30):
                    ax.axvline(boundary, color='#555555', ls=':', lw=.7, alpha=.6)
            axs[-1].set_xlabel('Frequency (Hz)')
            axs[-1].set_xticks([.5, 4, 8, 13, 20, 30, 40] if lo < 1 else [4, 8, 13, 20, 30, 40])
            txt = {'mean_sd': 'Mean Welch PSD ± between-epoch SD',
                   'mean_only': 'Mean Welch PSD',
                   'variance': 'Variance of Welch PSD across epochs'}[mode]
            fig.suptitle(f'{CLASS_TITLES[cid]} — {txt} ({lo:g}–{hi:g} Hz)', fontsize=12, y=.99)
            apply_neat_legend(fig, axs, cases)
            if mode == 'mean_sd':
                fig.text(.5, .009, 'Mean ± SD computed in linear power; nonpositive lower bound truncated ONLY on log plot.',
                         ha='center', fontsize=7.6, color='#555555')
            fig.tight_layout(rect=(0, .025, 1, .887))
            save_figure(fig, out / f'power_spectral_density_{mode}_{suffix}')

def draw_head(ax):
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=1.1, ec='#555555'))
    ax.add_patch(Polygon([(-.15,.99),(0,1.15),(.15,.99)], closed=False,
                         fill=False, lw=1, ec='#555555'))
    for xx in (-1.02,1.02):
        ax.add_patch(Ellipse((xx,0), .13,.35, fill=False, ec='#555555',lw=.8))
    ax.set(xlim=(-1.19,1.19),ylim=(-1.12,1.2),aspect='equal')
    ax.axis('off')


def draw_spatial(groups, cid, out: Path, unit):
    cases = groups[cid]
    for metric, file, title in [('mean','spatial_bandpower_mean','Mean'),
                                 ('sd','spatial_bandpower_std','Between-epoch SD')]:
        fig, axes = plt.subplots(2,len(cases),figsize=(3.25*len(cases),6.2),squeeze=False,layout='constrained')
        for row, band in enumerate(BANDS):
            # Color scale shared across classes AND sources, for each band.
            maxval = max(float(s['bands'][band][metric].max())
                         for all_cases in groups.values() for s in all_cases.values())
            norm = Normalize(vmin=0.0, vmax=max(maxval, 1e-12))
            for col,(label,stats) in enumerate(cases.items()):
                ax = axes[row,col]
                draw_head(ax)
                values = stats['bands'][band][metric]
                im = ax.scatter([-.62,0,.62],[0,0,0],c=values,s=400,cmap='viridis',
                                norm=norm,edgecolors='#333333',linewidth=.65,zorder=3)
                for x,ch,v in zip((-.62,0,.62),CHANNELS,values):
                    ax.text(x,.34,ch,ha='center',va='center',fontsize=9)
                    ax.text(x,-.37,f'{v:.2g}',ha='center',va='center',fontsize=8)
                if row == 0:
                    ax.set_title(f'{label}\n(n={stats["n"]})',fontsize=9)
                if col == 0:
                    ax.text(-1.16,-1.03,band,fontsize=8,ha='left')
            fig.colorbar(im,ax=axes[row,:],shrink=.75,pad=.02,label=f'{"Mean" if metric == "mean" else "SD"} band power ({unit}²)')
        fig.suptitle(f'{CLASS_TITLES[cid]} — {title} band power\n'
                     'Schematic power at nominal bipolar C3/Cz/C4 positions; no interpolation',fontsize=11)
        save_figure(fig, out / file)


def draw_class_contrast(groups, out: Path, unit):
    if not (0 in groups and 1 in groups):
        return
    all_names = list(groups[0])
    if list(groups[1]) != all_names:
        raise ValueError('Sources differ between classes')
    # The null/CFG=0 branch has NO target class. Its two matched RNG streams
    # must never be treated as left/right class-conditioned distributions.
    names = [n for n in all_names if n != 'Unconditional (CFG=0)']
    fig, axs = plt.subplots(2,1,figsize=(9.5,7.2),layout='constrained')
    pos = np.arange(3)
    width = min(.23, .78 / len(names))
    data = []
    for i, band in enumerate(BANDS):
        ax=axs[i]
        for j,name in enumerate(names):
            left = groups[0][name]['bands'][band]['mean']
            right = groups[1][name]['bands'][band]['mean']
            delta = right - left
            ax.bar(pos+(j-(len(names)-1)/2)*width,delta,width=.9*width,
                   color=COLORS.get(name),label=name)
            for k,ch in enumerate(CHANNELS):
                data.append(dict(source=name,channel=ch,band=band,
                                 left_mean_power=float(left[k]),right_mean_power=float(right[k]),
                                 right_minus_left_power=float(delta[k]),unit=f'{unit}^2'))
        ax.set_xticks(pos,CHANNELS)
        ax.set_ylabel(f'Right - left ({unit}²)')
        ax.set_title(band)
        ax.axhline(0,color='#666666',lw=.8)
        ax.grid(axis='y',alpha=.15)
        if i==0:ax.legend(fontsize=8,ncol=min(3,len(names)))
    fig.suptitle('Class contrast: right-hand minus left-hand mean band power',fontsize=12)
    save_figure(fig,out/'class_contrast_band_power')
    save_csv(out/'class_contrast_band_power.csv', data)


def build_label_groups(args, label_source, signal_source, norm):
    """Balanced primary and full-real secondary Label-conditional comparisons."""
    if label_source is None:
        raise ValueError('Label results source required for --model cls_free/all')
    manifest = label_source.json('experiment.json')
    seeds = manifest.get('seeds')
    if not seeds or not isinstance(seeds, list):
        raise ValueError('Label experiment.json must record list of seeds')
    if manifest.get('output_scale') != 'EEG Z-score':
        raise ValueError('Label generation scale is not confirmed as EEG Z-score')
    refs, ref_indices, ref_desc, ref_kind = real_reference(args, signal_source, norm)
    main, full = {}, {}
    selection = []
    for cid, name in CLASSES.items():
        generated_parts, original_parts = [], []
        for seed in seeds:
            base = f'seed_{seed}/{name}/'
            generated_parts.append(as_eeg(label_source.npy(base + 'baseline_1_step.npy'), base + 'baseline_1_step.npy'))
            if args.include_label_original:
                original_parts.append(as_eeg(label_source.npy(base + 'original.npy'), base + 'original.npy'))
        gen_all = scale_eeg(as_eeg(np.concatenate(generated_parts,axis=0), 'label concatenated'), norm, args.scale)
        n_avail = min(len(refs[cid]), len(gen_all))
        if args.label_samples_per_class is not None:
            n_avail = min(n_avail, args.label_samples_per_class)
        if n_avail < 2:
            raise ValueError(f'Class {cid}: insufficient real/synthetic samples for a balanced comparison')
        if len(refs[cid]) < len(gen_all):
            print(f'[WARNING] {name}: only {len(refs[cid])} real EEG; balanced preview uses '
                  f'{n_avail} real and {n_avail} generated, NOT full-test reference.')
        ref_local = np.sort(np.random.default_rng(args.real_seed + cid).choice(
            len(refs[cid]), size=n_avail, replace=False))
        gen_local = np.sort(np.random.default_rng(args.real_seed + 10000 + cid).choice(
            len(gen_all), size=n_avail, replace=False))
        cases = {'Real': compute_group(refs[cid][ref_local]),
                 'Generated (baseline 1 step)': compute_group(gen_all[gen_local])}
        whole = {'Real': compute_group(refs[cid]),
                 'Generated (baseline 1 step)': compute_group(gen_all)}
        if args.include_label_original:
            original_all = scale_eeg(as_eeg(np.concatenate(original_parts,axis=0), 'label original'), norm, args.scale)
            if len(original_all) != len(gen_all):
                raise ValueError('Original and baseline generated arrays differ in sample count')
            cases['Generated (original)'] = compute_group(original_all[gen_local])
            whole['Generated (original)'] = compute_group(original_all)
        main[cid], full[cid] = cases, whole
        selection.append({'class_id': cid, 'class': name,
                          'reference_origin': ref_kind, 'real_pool': len(refs[cid]),
                          'generated_pool': len(gen_all), 'balanced_n_each': n_avail,
                          'real_selection_seed': args.real_seed+cid,
                          'generated_selection_seed': args.real_seed+10000+cid,
                          'real_pool_local_positions': ref_local.tolist(),
                          'real_test_global_indices': ref_indices[cid][ref_local].astype(int).tolist(),
                          'generated_pool_positions': gen_local.tolist()})
    desc = {'label_seeds':seeds,'real_reference':ref_desc,'reference_origin':ref_kind,
            'real_selection_seed':args.real_seed,
            'balanced_samples_per_class':{r['class']:r['balanced_n_each'] for r in selection},
            'full_reference_real_counts':{CLASSES[c]:len(refs[c]) for c in CLASSES},
            'full_reference_generated_counts':{CLASSES[c]:full[c]['Generated (baseline 1 step)']['n'] for c in CLASSES},
            'baseline_note':'DDPM baseline: pred_x0=0 at t=999 only; nonstandard sampling correction',
            'reference_pairing':'Label generation independent of real EEG; samples are NOT paired'}
    return main, full, selection, desc

def build_label_conditioning_groups(args, label_source, unconditional_source, primary,
                                    selections, norm):
    """Real vs CFG=1 vs CFG=0, using *identical random stream positions*.

    CFG=0 samples are placed beside class-conditional samples whose initial
    noise they share, not assigned a biological class. The class contrast plot
    explicitly EXCLUDES unconditional samples.
    """
    info=unconditional_source.json('experiment.json')
    label_info=label_source.json('experiment.json')
    seeds=label_info.get('seeds')
    if (info.get('seeds')!=seeds or info.get('class_ids')!=[0,1] or
        info.get('sampler')!='DDPM' or info.get('num_timesteps')!=1000 or
        info.get('output_scale')!='EEG Z-score' or
        info.get('first_step_rule')!='pred_x0=0 only at t=999; U-Net at t<=998' or
        info.get('conditional_scale')!=1.0 or info.get('unconditional_scale')!=0.0 or
        not info.get('reuse_conditional_from_reference')):
        raise ValueError('Unconditional result metadata are not compatible with Label reference')
    original_count=int(label_info['samples_per_class_per_seed_per_variant'])
    if info.get('samples_per_class_per_seed_per_variant')!=original_count:
        raise ValueError('Unconditional result is incomplete: expected full '+str(original_count)+
                         ' samples per class/seed. Do not use the quick smoke test for visual statistics.')
    checks=info.get('reference_check')
    if not isinstance(checks,list) or {r['stream'] for r in checks if r.get('pass')} != set(CLASSES.values()):
        raise ValueError('Both conditional first-batch regressions must pass before generating final graphs')
    results={}
    selection_by_class={int(r['class_id']):r for r in selections}
    for cid, name in CLASSES.items():
        uncond_parts=[]
        for seed in seeds:
            prefix=f'seed_{seed}/{name}/'
            uc=as_eeg(unconditional_source.npy(prefix+'unconditional.npy'),prefix+'unconditional.npy')
            c=as_eeg(label_source.npy(prefix+'baseline_1_step.npy'),prefix+'baseline_1_step.npy')
            if uc.shape!=c.shape:
                raise ValueError(f'Unconditional and conditional shapes differ in {prefix}')
            uncond_parts.append(uc)
        merged=scale_eeg(as_eeg(np.concatenate(uncond_parts,axis=0),'unconditional merged'),norm,args.scale)
        local=np.asarray(selection_by_class[cid]['generated_pool_positions'],dtype=int)
        if len(local)!=primary[cid]['Real']['n'] or len(merged)<=int(local.max()):
            raise ValueError(f'Bad matched subset for unconditional stream {cid}')
        results[cid]={
            'Real':primary[cid]['Real'],
            'Conditional (CFG=1)':primary[cid]['Generated (baseline 1 step)'],
            'Unconditional (CFG=0)':compute_group(merged[local]),
        }
    details={
        'reference_seeds':seeds,
        'checkpoint':info['checkpoint'],
        'guidance_scales':{'conditional':1,'unconditional':0},
        'paired_rng':info['paired_rng'],
        'conditional_reference_regression':checks,
        'sample_counts':{CLASSES[c]:results[c]['Real']['n'] for c in CLASSES},
        'unconditional_explanation':(
            'CFG=0 ignores class. left_hand/right_hand panels denote only matching '
            'random streams for conditional class 0 and 1, respectively. Their '
            'difference is NOT class fidelity or class preference. Unconditional '
            'excluded from right-minus-left class contrast.'),
        'sampling_rule':'Modified baseline_1_step at t=999 for BOTH CFG modes, not original BioDiffusion DDPM',
    }
    return results,details


def export_conditioning_effect(groups, out: Path, unit: str):
    """Class-reference band-power deviations; unconditional has no true label.

    Compare both generation methods against the *same* class-specific real
    reference. This is a descriptive effect size, not a significance test.
    """
    rows=[]
    for cid, cases in groups.items():
        for band in BANDS:
            real=cases['Real']['bands'][band]['mean']
            c=cases['Conditional (CFG=1)']['bands'][band]['mean']
            u=cases['Unconditional (CFG=0)']['bands'][band]['mean']
            for i,ch in enumerate(CHANNELS):
                rows.append({
                    'target_class_for_conditional':CLASSES[cid],
                    'unconditional_group_is_only_rng_stream':True,
                    'channel':ch,'band':band,'n_per_source':cases['Real']['n'],
                    'real_mean_power':float(real[i]),
                    'conditional_mean_power':float(c[i]),
                    'unconditional_mean_power':float(u[i]),
                    'conditional_abs_diff_from_real':float(abs(c[i]-real[i])),
                    'unconditional_abs_diff_from_real':float(abs(u[i]-real[i])),
                    'unit':f'{unit}^2',
                })
    save_csv(out/'conditioning_effect_bandpower.csv',rows)


def build_signal_groups(args, ddpm_source, ddim_source, norm):
    if ddpm_source is None:
        raise ValueError('Signal DDPM source required')
    meta = ddpm_source.json('evaluation.json')
    sample = meta.get('sampling',{}).get('sign_cond',{})
    if sample.get('method') != 'DDPM' or sample.get('steps') != 2000:
        raise ValueError('Signal main reference must be the full 2000-step DDPM')
    main, optional = {}, {}
    for cid,name in CLASSES.items():
        prefix = f'sign_cond/{name}/'
        real = as_eeg(ddpm_source.npy(prefix+'real.npy'), prefix+'real.npy')
        cond = as_eeg(ddpm_source.npy(prefix+'condition.npy'), prefix+'condition.npy')
        gen = as_eeg(ddpm_source.npy(prefix+'generated.npy'), prefix+'generated.npy')
        if not(real.shape==cond.shape==gen.shape):
            raise ValueError(f'Signal DDPM pairing mismatch for class {cid}')
        main[cid] = {
            'Real': compute_group(scale_eeg(real,norm,args.scale)),
            'Condition (20 dB)': compute_group(scale_eeg(cond,norm,args.scale)),
            'Reconstructed (DDPM 2000)': compute_group(scale_eeg(gen,norm,args.scale)),
        }
        if ddim_source is not None:
            ddim_meta = ddim_source.json('evaluation.json')
            sample2 = ddim_meta.get('sampling',{}).get('sign_cond',{})
            if sample2.get('method') != 'DDIM' or sample2.get('steps') != 50:
                raise ValueError('Signal DDIM source is not the 50-step DDIM evaluation')
            ddim_real = as_eeg(ddim_source.npy(prefix+'real.npy'), prefix+'DDIM real')
            ddim_cond = as_eeg(ddim_source.npy(prefix+'condition.npy'),prefix+'DDIM condition')
            idx0 = ddpm_source.npy(prefix+'test_indices.npy')
            idx1 = ddim_source.npy(prefix+'test_indices.npy')
            if not (np.array_equal(real,ddim_real) and np.array_equal(cond,ddim_cond)
                    and np.array_equal(idx0,idx1)):
                raise ValueError(f'DDIM vs DDPM sample pairing mismatch in {name}')
            ddim_gen = as_eeg(ddim_source.npy(prefix+'generated.npy'),prefix+'DDIM generated')
            optional[cid] = {
                'Real': main[cid]['Real'],
                'Reconstructed (DDPM 2000)': main[cid]['Reconstructed (DDPM 2000)'],
                'Reconstructed (DDIM 50)': compute_group(scale_eeg(ddim_gen,norm,args.scale)),
            }
    return main, optional, {'signal_sampler':'DDPM 2000',
          'ddim_sampler':'DDIM 50' if ddim_source else None,
          'pairing':'Real, condition, reconstructed arrays preserve per-epoch pairing',
          'snr_db':meta.get('snr_db')}


def render_group(group, out, unit, context):
    out.mkdir(parents=True, exist_ok=True)
    export_statistics(group, out, unit, context)
    temporal_limits = {k: common_temporal_limits(group, k) for k in ('mean_sd','mean','variance')}
    psd_limits = {(lo, mode): common_psd_limits(group, lo, 40.0, mode)
                  for lo in (.5, 4.0) for mode in ('mean_sd', 'mean_only', 'variance')}
    for cid, cases in group.items():
        figdir = out / CLASSES[cid]
        draw_temporal(cases, cid, figdir, unit, temporal_limits)
        draw_psd(cases, cid, figdir, unit, psd_limits)
        draw_spatial(group, cid, figdir, unit)
    draw_class_contrast(group, out, unit)

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',choices=('all','cls_free','sign_cond'),default='all')
    p.add_argument('--label-results',type=Path,default=Path('results/eeg_ddpm_quality_validation'))
    p.add_argument('--label-unconditional-results',type=Path,default=None,
                   help='Optional output from test.compare_label_conditioning (directory or ZIP). Adds a separate CFG comparison.')
    p.add_argument('--signal-ddpm-results',type=Path,default=Path('results/signal_cond_final_1M'))
    p.add_argument('--signal-ddim-results',type=Path,default=None,
                   help='Optional DDIM 50 source; omit to skip sampler comparison')
    p.add_argument('--data-dir',type=Path,default=Path('../datasets/processed_BCICIV_2b_gdf'))
    p.add_argument('--normalization-json',type=Path,default=None,
                   help='Train-set normalization.json if --scale uv and --data-dir is absent')
    p.add_argument('--scale',choices=('uv','zscore'),default='zscore',
                   help='Default plots in the model native Z-score scale')
    p.add_argument('--real-seed', type=int, default=42,
                   help='Deterministic seed to sample matched real/synthetic counts')
    p.add_argument('--label-samples-per-class', type=int, default=None,
                   help='Optional cap for balanced Label-conditional groups; default matches available generated count')
    p.add_argument('--no-full-real-comparison', action='store_true',
                   help='Do not export a separate comparison against all available real test EEG')
    p.add_argument('--include-label-original',action='store_true',
                   help='Include unstable original DDPM as an additional diagnostic; not recommended in main figures')
    p.add_argument('--image-format', choices=('both', 'png', 'pdf'), default='both',
                   help='Output figures: PNG and vector PDF (default), or just one format')
    p.add_argument('--output-dir',type=Path,default=Path('results/eeg_visual_comparisons_v2'))
    args=p.parse_args(argv)
    if args.label_samples_per_class is not None and args.label_samples_per_class < 2:
        p.error('--label-samples-per-class must be >= 2')
    if args.real_seed < 0:
        p.error('--real-seed must be nonnegative')
    if args.label_unconditional_results is not None and args.model == 'sign_cond':
        p.error('--label-unconditional-results requires --model cls_free or all')
    return args


def main(argv=None):
    global OUTPUT_FORMAT
    args = parse_args(argv)
    OUTPUT_FORMAT = args.image_format
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,
                         'savefig.facecolor':'white'})
    sources=[]
    try:
        label = Source(args.label_results,'experiment.json') if args.model in ('all','cls_free') else None
        if label: sources.append(label)
        unconditional=(Source(args.label_unconditional_results,'experiment.json')
                       if args.label_unconditional_results is not None else None)
        if unconditional: sources.append(unconditional)
        # Signal is also a fallback source for real EEG when the full test dataset is absent.
        signal_path = args.signal_ddpm_results
        signal = Source(signal_path,'sign_cond/left_hand/real.npy') if signal_path.exists() else None
        if signal: sources.append(signal)
        if args.model in ('all','sign_cond') and signal is None:
            raise FileNotFoundError(f'Signal DDPM results not found: {signal_path}')
        ddim=None
        if args.signal_ddim_results is not None:
            ddim=Source(args.signal_ddim_results,'sign_cond/left_hand/real.npy')
            sources.append(ddim)
        norm = load_normalization(args)
        unit = 'uV' if args.scale == 'uv' else 'Z-score'
        args.output_dir.mkdir(parents=True,exist_ok=True)
        metadata={'program_version':'2.1-CFG-paired-null-control',
                  'configuration':{'model':args.model,'scale':args.scale,'sampling_frequency_hz':FS,
              'epoch_length_s':LENGTH/FS,'channels':CHANNELS,
              'image_format':args.image_format, 'source_directories':{'label':str(args.label_results) if label else None,
                  'signal_ddpm':str(args.signal_ddpm_results) if signal else None,
                  'signal_ddim':str(args.signal_ddim_results) if ddim else None},
              'normalization': 'train-derived inverse per-channel z-score applied to all groups' if norm else 'native Z-score',
              'welch':{'window':'Hann','nperseg':250,'noverlap':125,'nfft':500,'fs':FS,'detrend':'constant','scaling':'density'},
              'band_power':'Sum of linear PSD bins * df; mu [8,13), beta [13,30] Hz (disjoint)',
              'averages':'Equal weight per epoch, sample std with ddof=1, not equal per subject',
              'time_reference':'Seconds from epoch onset; cue offsets may differ among protocols',
              'spatial_maps':'Three bipolar derivation markers at nominal positions; NO spatial interpolation',
              'psd_views_hz':[[0.5,40.0],[4.0,40.0]],
              'psd_band':'Linear Welch PSD mean, SD and variance across epochs; log-axis floor affects plots only.',
              'temporal_axis':'Per-channel same y limits across left/right classes; SD envelope and variance extrema never clipped.',
              'outputs_regenerated':True},
              'comparisons':{}}
        if args.model in ('all','cls_free'):
            g, full_g, selections, desc = build_label_groups(args, label, signal, norm)
            render_group(g, args.output_dir/'label_conditional', unit, 'label_conditional_balanced')
            (args.output_dir/'label_conditional'/'selection_indices.json').write_text(
                json.dumps(selections, indent=2, ensure_ascii=False), encoding='utf-8')
            full_export = (not args.no_full_real_comparison and desc['reference_origin'] == 'full_test')
            if full_export:
                render_group(full_g, args.output_dir/'label_conditional_full_real', unit, 'label_conditional_full_real')
            elif desc['reference_origin'] != 'full_test':
                print('[INFO] Skipping full-test Label comparison: only a saved real subset is available.')
            desc['full_real_comparison_exported'] = full_export
            metadata['comparisons']['label_conditional']=desc
            if unconditional:
                conditioning, conditioning_desc = build_label_conditioning_groups(
                    args,label,unconditional,g,selections,norm)
                cfg_figdir=args.output_dir/'label_conditioning_comparison'
                render_group(conditioning,cfg_figdir,unit,'label_conditioning_comparison')
                export_conditioning_effect(conditioning,cfg_figdir,unit)
                metadata['comparisons']['label_conditioning']=conditioning_desc
                print('[OK] Paired real / CFG=1 / CFG=0 visualization saved')
            print('[OK] Label-conditional comparisons saved')
        if args.model in ('all','sign_cond'):
            main_g, ddim_g, desc=build_signal_groups(args,signal,ddim,norm)
            render_group(main_g,args.output_dir/'signal_conditional_ddpm',unit,'signal_conditional_ddpm')
            if ddim_g:
                render_group(ddim_g,args.output_dir/'signal_conditional_samplers',unit,'signal_conditional_samplers')
            metadata['comparisons']['signal_conditional']=desc
            print('[OK] Signal-conditional comparisons saved')
        (args.output_dir/'analysis_metadata.json').write_text(
             json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
        print(f'[DONE] Figures and statistics at {args.output_dir.resolve()}')
    finally:
        for source in sources:
            source.close()


if __name__ == '__main__':
    main()
