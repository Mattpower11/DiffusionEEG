"""Validazione appaiata DDPM originale vs baseline al solo t=999.

Eseguire dalla directory DiffusionEEG/src:
python -m test.ddpm_quality_validation --checkpoint checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt

Non cambia BioDiffusion, i pesi, la normalizzazione o i dataset.
Utilizza lo stesso rumore iniziale e le stesse innovazioni stocastiche nei due rami.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import welch
from scipy.integrate import trapezoid

from test.noise_prediction_diagnostics import CLASS_NAMES, load_diffusion, load_test_set, src_path
from test.early_steps_ablation import transition, summarize_array, channel_rows
from test.early_steps_ddpm_experiment import check_original_transition

CHANNELS = ("C3", "Cz", "C4")
BANDS = {"theta_4_8": (4., 8.), "alpha_mu_8_13": (8., 13.),
         "beta_13_30": (13., 30.), "gamma_30_40": (30., 40.)}
FS = 250.0


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("Nessuna riga da esportare")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def psd_and_bands(x: np.ndarray):
    """Welch 250 Hz, finestre da 250 punti, sovrapposizione 50%.

    Restituisce PSD (N, 3, F), potenza integrata assoluta e relativa 4-40 Hz
    per ogni EEG, canale e banda. Calcoli eseguiti sui valori Z-score originali.
    """
    if x.ndim != 3 or x.shape[1:] != (3, 500):
        raise ValueError(f"Forma EEG inattesa: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Segnali con NaN o Inf")
    f, psd = welch(x.astype(np.float64), fs=FS, nperseg=250,
                   noverlap=125, nfft=500, detrend="constant", axis=-1)
    total_mask = (f >= 4) & (f <= 40)
    total = trapezoid(psd[..., total_mask], f[total_mask], axis=-1)
    rows = {}
    for name, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f <= hi)
        band = trapezoid(psd[..., mask], f[mask], axis=-1)
        rows[name] = (band, np.divide(band, total, out=np.full_like(band, np.nan),
                                     where=total > 1e-20))
    return f, psd, rows


def spectral_rows(x: np.ndarray, cl: int, mode: str, seed: int | str) -> list[dict]:
    _, _, bands = psd_and_bands(x)
    result = []
    for ch, name in enumerate(CHANNELS):
        for band_name, (absolute, relative) in bands.items():
            r = relative[:, ch]
            abs_power = absolute[:, ch]
            result.append({"seed": seed, "class_id": cl, "class": CLASS_NAMES[cl],
                           "mode": mode, "channel": name, "band": band_name,
                           "samples": len(x),
                           "relative_power_mean": float(np.nanmean(r)),
                           "relative_power_std": float(np.nanstd(r)),
                           "absolute_power_mean": float(np.mean(abs_power))})
    return result


def diversity_stats(x: np.ndarray) -> dict:
    """Somiglianza tra EEG indipendenti; elevata correlazione può indicare collasso.

    Non e' una metrica di fedelta': segnali EEG reali indipendenti possono
    essere fisiologicamente correlati e una correlazione bassa non garantisce qualita'.
    """
    n = len(x)
    if n < 2:
        return {"pairwise_abs_corr_mean": float("nan"),
                "pairwise_abs_corr_p95": float("nan"),
                "nearest_abs_corr_mean": float("nan")}
    a = x.astype(np.float64)
    a -= a.mean(axis=-1, keepdims=True)
    flat = a.reshape(n, -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    norm = flat / np.maximum(norms, 1e-15)
    correlation = np.abs(norm @ norm.T)
    upper = correlation[np.triu_indices(n, 1)]
    np.fill_diagonal(correlation, -np.inf)
    return {"pairwise_abs_corr_mean": float(upper.mean()),
            "pairwise_abs_corr_p95": float(np.percentile(upper, 95)),
            "nearest_abs_corr_mean": float(np.max(correlation, axis=1).mean())}


def row_summary(x: np.ndarray, cl: int, mode: str, seed: int) -> dict:
    r = summarize_array(x, cl, mode)
    r.update(diversity_stats(x))
    r["seed"] = seed
    return r


@torch.inference_mode()
def generate_pair(diffusion, class_id: int, seed: int, amount: int,
                  batch_size: int, cond_scale: float, device: torch.device,
                  progress_every: int = 250):
    """Originale (n=0) e baseline t=T-1 (n=1), sempre con rumori identici."""
    windows = (0, 1)
    saved = {n: [] for n in windows}
    total_batches = (amount + batch_size - 1) // batch_size
    for batch_num, start in enumerate(range(0, amount, batch_size), start=1):
        b = min(batch_size, amount - start)
        print(f"[DDPM] classe={CLASS_NAMES[class_id]} seed={seed} "
              f"batch={batch_num}/{total_batches} ({b} EEG): inizio", flush=True)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 100000 * class_id + start)
        xT = torch.randn((b, 3, 500), device=device, generator=gen)
        states = {n: xT.clone() for n in windows}
        labels = torch.full((b,), class_id, device=device, dtype=torch.long)
        for t in range(diffusion.num_timesteps - 1, -1, -1):
            states = transition(diffusion, states, t, labels, windows, cond_scale, gen)
            completed = diffusion.num_timesteps - t
            if progress_every > 0 and (completed == 1 or
                    completed % progress_every == 0 or t == 0):
                print(f"    classe={CLASS_NAMES[class_id]} seed={seed} "
                      f"batch={batch_num}/{total_batches} "
                      f"DDPM={completed}/{diffusion.num_timesteps} (t={t})", flush=True)
        for n in windows:
            saved[n].append(states[n].float().detach().cpu().numpy())
        print(f"[DDPM] classe={CLASS_NAMES[class_id]} seed={seed} "
              f"batch={batch_num}/{total_batches}: completato", flush=True)
    return {n: np.concatenate(saved[n], axis=0) for n in windows}


def plot_seed_summary(rows: list[dict], cl: int, field: str, ylabel: str,
                      destination: Path):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for mode in ("original", "baseline_1_step"):
        subset = sorted((r for r in rows if r["class_id"] == cl and r["mode"] == mode),
                        key=lambda r: r["seed"])
        ax.plot([r["seed"] for r in subset], [r[field] for r in subset], "o-", label=mode)
    ax.set_xlabel("Seed")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Robustezza DDPM — {CLASS_NAMES[cl]}")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_spectra(real: np.ndarray, generated: dict[str, np.ndarray],
                 class_id: int, outdir: Path):
    f, real_psd, _ = psd_and_bands(real)
    mask = (f >= 1) & (f <= 40)
    for i, ch in enumerate(CHANNELS):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(f[mask], 10 * np.log10(np.maximum(real_psd[:, i].mean(axis=0)[mask], 1e-16)),
                label="EEG reali test")
        for mode, x in generated.items():
            _, psd, _ = psd_and_bands(x)
            avg = psd[:, i].mean(axis=0)
            ax.plot(f[mask], 10 * np.log10(np.maximum(avg[mask], 1e-16)), label=mode)
        ax.set_xlabel("Frequenza (Hz)")
        ax.set_ylabel("PSD media (dB; scala Z-score²/Hz)")
        ax.set_title(f"Spettro Welch {ch} — {CLASS_NAMES[class_id]}")
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"psd_{CLASS_NAMES[class_id]}_{ch}.png", dpi=150)
        plt.close(fig)


def plot_waveform(real: np.ndarray, arrays: dict[str, np.ndarray], cls: int, path: Path):
    # Curve NON appaiate: e' un esempio qualitativo e NON una ricostruzione.
    for channel, ch in enumerate(CHANNELS):
        fig, ax = plt.subplots(figsize=(10, 3.4))
        ax.plot(real[0, channel], linestyle="--", label="Reale (non appaiato)", alpha=.85)
        for mode, x in arrays.items():
            ax.plot(x[0, channel], label=mode, alpha=.7)
        ax.set_title(f"EEG di esempio: {CLASS_NAMES[cls]}, {ch}")
        ax.set_xlabel("Campione temporale (250 Hz)")
        ax.set_ylabel("Ampiezza Z-score")
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / f"waveform_{CLASS_NAMES[cls]}_{ch}.png", dpi=150)
        plt.close(fig)


def aggregate_seeds(metrics: list[dict], keys: tuple[str, ...], fields: tuple[str, ...]):
    groups: dict[tuple, list[dict]] = {}
    for r in metrics:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for values, group in sorted(groups.items(), key=lambda entry: str(entry[0])):
        record = dict(zip(keys, values))
        record["seeds"] = len(group)
        for field in fields:
            a = np.array([float(row[field]) for row in group], dtype=np.float64)
            record[field + "_mean"] = float(a.mean())
            record[field + "_std_across_seeds"] = float(a.std(ddof=1)) if len(a) > 1 else 0.0
        out.append(record)
    return out


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile")
    print("[INFO] Caricamento del test set e del checkpoint...", flush=True)
    real_x, real_y = load_test_set(args.data_dir)
    diffusion, epoch = load_diffusion(args.checkpoint, device)
    print(f"[INFO] Checkpoint caricato (epoca={epoch}); "
          f"device={device}, classi={list(args.class_ids)}, seed={list(args.seeds)}", flush=True)
    if diffusion.num_timesteps != 1000 or diffusion.is_ddim_sampling or diffusion.objective != "pred_noise":
        raise RuntimeError("Richiesto DDPM 1000 passi, pred_noise, non DDIM")
    check_original_transition(diffusion, device)
    print("[INFO] Verifica del campionatore originale superata.", flush=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    seed_metrics = []
    spectral_metrics = []
    sample_metrics = []
    channel_metrics = []
    generated_for_psd: dict[int, dict[str, list[np.ndarray]]] = {}
    references: dict[int, np.ndarray] = {}
    selected_indices: dict[str, dict[str, list[int]]] = {}
    for cl in args.class_ids:
        references[cl] = real_x[real_y == cl]
        if len(references[cl]) < 2:
            raise ValueError(f"Classe {cl}: servono almeno 2 EEG reali")
        spectral_metrics += spectral_rows(references[cl], cl, "real_full_test", "all")
        generated_for_psd[cl] = {"original": [], "baseline_1_step": []}
        selected_indices[CLASS_NAMES[cl]] = {}
        for seed in args.seeds:
            print(f"[START] Classe={CLASS_NAMES[cl]} seed={seed}", flush=True)
            folder = args.outdir / f"seed_{seed}" / CLASS_NAMES[cl]
            folder.mkdir(parents=True, exist_ok=True)
            selected_global = np.flatnonzero(real_y == cl)
            select_size = min(len(selected_global), args.samples_per_class)
            rng = np.random.default_rng(seed + 100000 * cl)
            picked = rng.choice(selected_global, size=select_size, replace=False)
            real_subset = real_x[picked]
            selected_indices[CLASS_NAMES[cl]][str(seed)] = [int(i) for i in picked]
            # Riferimento diversita' reale della stessa numerosita' e classe.
            ref_row = row_summary(real_subset, cl, "real_subsample", seed)
            seed_metrics.append(ref_row)
            spectral_metrics += spectral_rows(real_subset, cl, "real_subsample", seed)
            arrays = generate_pair(diffusion, cl, seed, args.samples_per_class,
                                   args.batch_size, args.cond_scale, device, args.progress_every)
            mapped = {"original": arrays[0], "baseline_1_step": arrays[1]}
            for name, x in mapped.items():
                np.save(folder / f"{name}.npy", x)
                seed_metrics.append(row_summary(x, cl, name, seed))
                channel_metrics.extend({"seed": seed, **r} for r in channel_rows(x, cl, name))
                spectral_metrics += spectral_rows(x, cl, name, seed)
                generated_for_psd[cl][name].append(x)
                for i, sig in enumerate(x):
                    v = sig.astype(np.float64)
                    sample_metrics.append({"seed": seed, "class_id": cl, "class": CLASS_NAMES[cl],
                                           "mode": name, "generated_id": i,
                                           "mean": float(v.mean()), "std": float(v.std()),
                                           "max_abs": float(np.max(np.abs(v))),
                                           "any_abs_gt_10": int(np.any(np.abs(v) > 10))})
            print(f"[OK] classe={CLASS_NAMES[cl]}, seed={seed}: {args.samples_per_class} per variante", flush=True)
        # grafici spettrali calcolati su tutti i seed, con numerosita' uguale fra varianti.
        merged = {mode: np.concatenate(parts, axis=0)
                  for mode, parts in generated_for_psd[cl].items()}
        plot_spectra(references[cl], merged, cl, args.outdir)
        plot_waveform(references[cl], merged, cl, args.outdir)
        for field, label in (("mean", "Media Z-score"), ("std", "Deviazione standard Z-score"),
                             ("n_samples_any_abs_gt_10", "Segnali con |x| > 10")):
            plot_seed_summary(seed_metrics, cl, field, label,
                              args.outdir / f"robustness_{CLASS_NAMES[cl]}_{field}.png")
    save_csv(args.outdir / "seed_metrics.csv", seed_metrics)
    save_csv(args.outdir / "sample_metrics.csv", sample_metrics)
    save_csv(args.outdir / "channel_metrics.csv", channel_metrics)
    save_csv(args.outdir / "spectral_metrics.csv", spectral_metrics)
    numeric_fields = ("mean", "std", "n_samples_any_abs_gt_10", "fraction_abs_gt_10",
                      "mean_sample_std", "pairwise_abs_corr_mean", "pairwise_abs_corr_p95",
                      "nearest_abs_corr_mean")
    final_summary = aggregate_seeds(seed_metrics, ("class_id", "class", "mode"), numeric_fields)
    save_csv(args.outdir / "summary_across_seeds.csv", final_summary)
    spectral_summary = aggregate_seeds(
        [r for r in spectral_metrics if r["seed"] != "all"],
        ("class_id", "class", "mode", "channel", "band"),
        ("relative_power_mean", "absolute_power_mean"))
    save_csv(args.outdir / "spectral_summary_across_seeds.csv", spectral_summary)
    metadata = {"experiment": "DDPM original vs baseline x0=0 only at t=999",
                "checkpoint": str(args.checkpoint), "checkpoint_epoch": epoch,
                "data_dir": str(args.data_dir), "split": "test",
                "test_set_size_by_class": {CLASS_NAMES[c]: int((real_y == c).sum()) for c in args.class_ids},
                "class_ids": list(args.class_ids), "seeds": list(args.seeds),
                "samples_per_class_per_seed_per_variant": args.samples_per_class,
                "batch_size": args.batch_size, "cond_scale": args.cond_scale,
                "num_timesteps": diffusion.num_timesteps, "sampler": "DDPM",
                "output_scale": "EEG Z-score", "clip_denoised": False,
                "models": ["original", "baseline_1_step"],
                "common_initial_noise": True, "common_noise_per_step": True,
                "baseline_rule": "pred_x0=0 only at t=999; U-Net at t<=998",
                "welch": {"fs_hz": FS, "nperseg": 250, "noverlap": 125, "nfft": 500,
                          "relative_power_reference_hz": [4, 40],
                          "bands_hz": {k: list(v) for k, v in BANDS.items()}},
                "selected_real_reference_indices": selected_indices,
                "limitations": ["No natural real-synthetic pairing (class-conditional generation)",
                                "Amplitude/spectral/diversity stats do not prove class validity",
                                "Baseline changes original reverse process; diagnostics only",
                                "Sample diversity uses absolute waveform correlations as heuristic",
                                "BioDiffusion WCS/DS not computed by this experiment"]}
    (args.outdir / "experiment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nValidazione completata: {args.outdir}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt"))
    p.add_argument("--data-dir", type=Path, default=Path("../datasets/processed_BCICIV_2b_gdf"))
    p.add_argument("--output-dir", type=Path, default=Path("results/eeg_ddpm_quality_validation"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--samples-per-class", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--progress-every", type=int, default=250,
                   help="Stampa avanzamento ogni N timestep per batch; 0 per disattivare")
    p.add_argument("--cond-scale", type=float, default=1.)
    p.add_argument("--class-id", type=int, choices=(0, 1))
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.samples_per_class < 2 or args.batch_size < 1:
        p.error("Servono almeno due segnali per classe e batch-size positivo")
    if args.progress_every < 0:
        p.error("progress-every non puo' essere negativo")
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 for s in args.seeds):
        p.error("I seed devono essere interi distinti e non negativi")
    if not math.isfinite(args.cond_scale) or args.cond_scale <= 0:
        p.error("cond-scale deve essere positivo e finito")
    args.checkpoint = src_path(args.checkpoint)
    args.data_dir = src_path(args.data_dir)
    args.outdir = src_path(args.output_dir)
    args.class_ids = (args.class_id,) if args.class_id is not None else (0, 1)
    return args


if __name__ == "__main__":
    run(parse_args())
