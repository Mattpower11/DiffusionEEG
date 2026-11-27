"""Ablazione appaiata dei primissimi timestep DDPM per Label-conditional EEG.

Uso da DiffusionEEG/src:
    python -m test.early_steps_ablation --checkpoint checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt \
      --samples-per-class 16 --batch-size 2 --device cuda:0

NON modifica BioDiffusion, checkpoint o dataset. Richiede i programmi
noise_prediction_diagnostics.py e early_steps_ddpm_experiment.py gia' installati.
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

from test.noise_prediction_diagnostics import CLASS_NAMES, load_diffusion, load_test_set, src_path
from test.early_steps_ddpm_experiment import check_original_transition, stats

DEFAULT_WINDOWS = (0, 1, 3, 5, 10, 20)
DEFAULT_STEPS = (999, 998, 997, 995, 990, 989, 980, 979, 950, 900, 750, 500, 250, 50, 0)
STAT_FIELDS = ("mean", "std", "min", "max", "p99_abs", "fraction_abs_gt_5", "fraction_abs_gt_10")
CHANNEL_NAMES = ("C3", "Cz", "C4")


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Nessuna riga per {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def mode_name(n: int) -> str:
    return "original" if n == 0 else f"baseline_{n}_steps"


def summarize_array(x: np.ndarray, class_id: int, mode: str) -> dict:
    """Statistiche sui valori aggregati; std distinta dalla media delle std per segnale."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 3 or a.shape[1:] != (3, 500):
        raise ValueError(f"Shape inattesa per {mode}: {a.shape}")
    st = stats(a)
    sample_means = a.mean(axis=(1, 2))
    sample_stds = a.std(axis=(1, 2))
    return {
        "class_id": class_id, "class": CLASS_NAMES[class_id], "mode": mode,
        "n": int(len(a)), **st,
        "mean_sample_std": float(sample_stds.mean()),
        "std_of_sample_means": float(sample_means.std()),
        "n_samples_any_abs_gt_10": int(np.any(np.abs(a) > 10, axis=(1, 2)).sum()),
        "n_samples_abs_mean_gt_1": int((np.abs(sample_means) > 1).sum()),
        "n_samples_abs_mean_gt_5": int((np.abs(sample_means) > 5).sum()),
    }


def sample_rows(x: np.ndarray, class_id: int, mode: str) -> list[dict]:
    return [
        {"class_id": class_id, "class": CLASS_NAMES[class_id], "mode": mode,
         "generated_id": i, **stats(x[i])}
        for i in range(len(x))
    ]


def channel_rows(x: np.ndarray, class_id: int, mode: str) -> list[dict]:
    return [
        {"class_id": class_id, "class": CLASS_NAMES[class_id], "mode": mode,
         "channel": ch_name, **stats(x[:, j, :])}
        for j, ch_name in enumerate(CHANNEL_NAMES)
    ]


def transition(diffusion, states: dict[int, torch.Tensor], t: int,
               classes: torch.Tensor, windows: tuple[int, ...], cond_scale: float,
               generator: torch.Generator) -> dict[int, torch.Tensor]:
    """Un passo DDPM per ogni variante, con IDENTICA innovazione gaussiana z_t.

    Per n=0 la rete resta attiva a tutti i passi.
    Per n>0 si impone x0_hat=0 soltanto da t=T-1 fino a t=T-n;
    poi si riprende la stessa p_mean_variance della versione originale.
    """
    device = next(iter(states.values())).device
    b = classes.shape[0]
    tt = torch.full((b,), t, device=device, dtype=torch.long)
    # Generare z UNA volta e riutilizzarlo, senza toccare il RNG delle varianti.
    z = (torch.randn(states[0].shape, device=device, dtype=states[0].dtype,
                     generator=generator) if t > 0 else None)
    updated = {}
    for n in windows:
        x = states[n]
        if n > 0 and t >= diffusion.num_timesteps - n:
            model_mean, _, logvar = diffusion.q_posterior(
                x_start=torch.zeros_like(x), x_t=x, t=tt)
        else:
            model_mean, _, logvar, _ = diffusion.p_mean_variance(
                x, tt, classes, cond_scale, clip_denoised=False)
        updated[n] = (model_mean if z is None else model_mean + (0.5 * logvar).exp() * z)
        if not bool(torch.isfinite(updated[n]).all()):
            raise RuntimeError(f"NaN/Inf: classe={int(classes[0])}, variante={n}, t={t}")
    return updated


def plot_results(summary_rows: list[dict], class_id: int, outdir: Path) -> None:
    rows = sorted((r for r in summary_rows if r["class_id"] == class_id and r["mode"] != "real_test_set"),
                  key=lambda r: r["window_steps"])
    real = next(r for r in summary_rows if r["class_id"] == class_id and r["mode"] == "real_test_set")
    x = [r["window_steps"] for r in rows]
    for field, title, filename, ref in (
        ("mean", "Media complessiva", "mean", 0.0),
        ("std", "Deviazione standard complessiva", "std", real["std"]),
        ("fraction_abs_gt_10", "Frazione di valori |x| > 10", "extreme", real["fraction_abs_gt_10"]),
        ("n_samples_any_abs_gt_10", "Numero di segnali con almeno un |x| > 10", "outliers", 0),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.plot(x, [r[field] for r in rows], "o-", label="Generati")
        ax.axhline(ref, linestyle="--", color="gray", label="Riferimento EEG reali" if field != "n_samples_any_abs_gt_10" else "Nessun outlier")
        ax.set_xticks(x)
        ax.set_xlabel("Numero di passi iniziali con baseline x0=0")
        ax.set_ylabel(title)
        ax.set_title(f"Ablazione DDPM - {CLASS_NAMES[class_id]}")
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"class{class_id}_{filename}.png", dpi=150)
        plt.close(fig)


def plot_waveforms(arrays: dict[int, np.ndarray], class_id: int, outdir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.8), sharex=True)
    for ch, name in enumerate(CHANNEL_NAMES):
        for n, arr in sorted(arrays.items()):
            axes[ch].plot(arr[0, ch], label=mode_name(n), alpha=.72, linewidth=1)
        axes[ch].set_ylabel(f"{name} (Z-score)")
        axes[ch].grid(alpha=.2)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Campione temporale")
    fig.suptitle(f"Confronto appaiato del primo EEG - {CLASS_NAMES[class_id]}")
    fig.tight_layout()
    fig.savefig(outdir / f"class{class_id}_waveforms.png", dpi=150)
    plt.close(fig)


def plot_traj(trajectory_rows: list[dict], cls: int, outdir: Path) -> None:
    for field in ("mean", "std"):
        fig, ax = plt.subplots(figsize=(9, 5))
        for n in sorted(set(r["window_steps"] for r in trajectory_rows)):
            rows = sorted((r for r in trajectory_rows if r["class_id"] == cls and r["window_steps"] == n),
                          key=lambda r: -r["timestep"])
            if rows:
                ax.plot([r["timestep"] for r in rows], [r[field] for r in rows],
                        "o-", markersize=3, label=mode_name(n))
        ax.invert_xaxis()
        ax.set_xlabel("Timestep DDPM (da 999 a 0)")
        ax.set_ylabel(field)
        ax.set_title(f"Traiettoria xt_after - {CLASS_NAMES[cls]}")
        ax.grid(alpha=.2)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f"class{cls}_trajectory_{field}.png", dpi=150)
        plt.close(fig)


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    real_x, real_y = load_test_set(args.data_dir)
    diffusion, epoch = load_diffusion(args.checkpoint, device)
    if diffusion.num_timesteps != 1000 or diffusion.is_ddim_sampling:
        raise RuntimeError("Richiesto DDPM completo a 1000 passi")
    if diffusion.objective != "pred_noise":
        raise RuntimeError("Il checkpoint non usa objective=pred_noise")
    if any(n > diffusion.num_timesteps for n in args.windows):
        raise ValueError("Una finestra supera la durata del DDPM")
    # Verifica indipendente di fedelta' del ramo standard a p_sample().
    check_original_transition(diffusion, device)
    args.outdir.mkdir(parents=True, exist_ok=True)
    final_summary: list[dict] = []
    final_samples: list[dict] = []
    channels: list[dict] = []
    trajectories: list[dict] = []
    for cls in args.class_ids:
        cdir = args.outdir / CLASS_NAMES[cls]
        cdir.mkdir(exist_ok=True, parents=True)
        reference = real_x[real_y == cls]
        if not len(reference):
            raise RuntimeError(f"Nessun EEG reale della classe {cls}")
        # La distribuzione reale utilizza l'intero test set, NON coppie arbitrarie.
        ref_row = summarize_array(reference, cls, "real_test_set")
        ref_row["window_steps"] = -1
        final_summary.append(ref_row)
        channels.extend(channel_rows(reference, cls, "real_test_set"))
        all_arrays: dict[int, list[np.ndarray]] = {n: [] for n in args.windows}
        trajectory_parts: dict[tuple[int, int], list[np.ndarray]] = {
            (n, t): [] for n in args.windows for t in args.record_steps
        }
        for start in range(0, args.samples_per_class, args.batch_size):
            batch = min(args.batch_size, args.samples_per_class - start)
            gen = torch.Generator(device=device)
            gen.manual_seed(args.seed + 100000 * cls + start)
            xT = torch.randn((batch, 3, 500), device=device, generator=gen)
            states = {n: xT.clone() for n in args.windows}
            labels = torch.full((batch,), cls, device=device, dtype=torch.long)
            for t in range(diffusion.num_timesteps - 1, -1, -1):
                states = transition(diffusion, states, t, labels, args.windows, args.cond_scale, gen)
                if t in args.record_steps:
                    for n in args.windows:
                        trajectory_parts[(n, t)].append(states[n].float().cpu().numpy())
                if t in (999, 990, 980, 950, 750, 500, 250, 50, 0):
                    print(f"[{CLASS_NAMES[cls]}] {start + 1}-{start + batch}/{args.samples_per_class}, t={t}", flush=True)
            for n in args.windows:
                all_arrays[n].append(states[n].float().cpu().numpy())
        aggregated_arrays = {n: np.concatenate(all_arrays[n], axis=0) for n in args.windows}
        for n, arr in aggregated_arrays.items():
            np.save(cdir / (mode_name(n) + ".npy"), arr)
            row = summarize_array(arr, cls, mode_name(n))
            row["window_steps"] = n
            final_summary.append(row)
            for sr in sample_rows(arr, cls, mode_name(n)):
                sr["window_steps"] = n
                final_samples.append(sr)
            for cr in channel_rows(arr, cls, mode_name(n)):
                cr["window_steps"] = n
                channels.append(cr)
        for (n, t), parts in trajectory_parts.items():
            data = np.concatenate(parts, axis=0)
            record = summarize_array(data, cls, mode_name(n))
            trajectories.append({"class_id": cls, "class": CLASS_NAMES[cls],
                                 "mode": mode_name(n), "window_steps": n,
                                 "timestep": t, "n": len(data),
                                 **{field: record[field] for field in STAT_FIELDS}})
        plot_waveforms(aggregated_arrays, cls, args.outdir)
        print(f"[FINITO] {CLASS_NAMES[cls]} - varianti: {list(args.windows)}", flush=True)
    save_csv(args.outdir / "final_summary.csv", final_summary)
    save_csv(args.outdir / "final_samples.csv", final_samples)
    save_csv(args.outdir / "channel_summary.csv", channels)
    save_csv(args.outdir / "trajectory_summary.csv", trajectories)
    for cls in args.class_ids:
        plot_results(final_summary, cls, args.outdir)
        plot_traj(trajectories, cls, args.outdir)
    metadata = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": epoch,
        "dataset": str(args.data_dir), "split": "test", "n_test_by_class": {
            CLASS_NAMES[c]: int(np.sum(real_y == c)) for c in args.class_ids},
        "mode": "paired DDPM 1000-step first-timestep ablation",
        "windows": list(args.windows), "baseline": "pred_x0=0, first n reverse steps",
        "condition_scale": args.cond_scale, "seed": args.seed,
        "same_initial_noise_across_variants": True,
        "same_posterior_gaussian_noise_per_step": True,
        "samples_per_class": args.samples_per_class, "batch_size": args.batch_size,
        "record_steps": list(args.record_steps), "checkpoint_unchanged": True,
        "objective": "pred_noise", "clipping": False, "scale": "EEG Z-score",
        "warning": "Solo studio diagnostico. Una varianza simile agli EEG reali non prova fedelta' spettrale, correttezza della classe o diversita'.",
    }
    (args.outdir / "experiment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAblazione completata: {args.outdir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt"))
    p.add_argument("--data-dir", type=Path, default=Path("../datasets/processed_BCICIV_2b_gdf"))
    p.add_argument("--output-dir", type=Path, default=Path("results/eeg_ddpm_ablation"))
    p.add_argument("--samples-per-class", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--class-id", type=int, choices=(0, 1))
    p.add_argument("--windows", type=int, nargs="+", default=list(DEFAULT_WINDOWS))
    p.add_argument("--record-steps", type=int, nargs="+", default=list(DEFAULT_STEPS))
    p.add_argument("--cond-scale", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.checkpoint = src_path(a.checkpoint)
    a.data_dir = src_path(a.data_dir)
    a.outdir = src_path(a.output_dir)
    a.class_ids = (a.class_id,) if a.class_id is not None else (0, 1)
    a.windows = tuple(sorted(set(a.windows)))
    a.record_steps = tuple(sorted(set(a.record_steps), reverse=True))
    if 0 not in a.windows:
        p.error("Includere la finestra 0 (DDPM originale) per il confronto")
    if len(a.windows) < 2 or any(n < 0 or n > 1000 for n in a.windows):
        p.error("Finestre non valide: includere 0 e almeno una finestra tra 1 e 1000")
    if any(t < 0 or t > 999 for t in a.record_steps):
        p.error("Timestep di registrazione validi: 0-999")
    if a.samples_per_class <= 0 or a.batch_size <= 0:
        p.error("samples-per-class e batch-size devono essere positivi")
    if not (math.isfinite(a.cond_scale) and a.cond_scale > 0):
        p.error("cond-scale deve essere finito e positivo")
    return a


if __name__ == "__main__":
    run(parse_args())
