"""Confronto appaiato del DDPM originale e della baseline ai primi timestep.

Eseguire da DiffusionEEG/src:
  python -m test.early_steps_ddpm_experiment --samples-per-class 16 \
      --batch-size 4 --device cuda:0 \
      --checkpoint checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt \
      --output-dir results/eeg_early_steps_study

Nessuna modifica al modello, alla U-Net, ai pesi o al training.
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

from test.noise_prediction_diagnostics import (
    CLASS_NAMES, SRC_ROOT, load_diffusion, load_test_set, src_path
)

# Si riferisce ai timestep DDPM originali da 999 fino a 0.
DEFAULT_RECORD_STEPS = (
    999, 998, 997, 996, 995, 994, 993, 992, 991, 990,
    989, 985, 980, 950, 900, 750, 500, 250, 50, 0,
)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Nessun dato da salvare in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stats(x: np.ndarray) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.isfinite(a).all():
        raise ValueError("NaN o Inf rilevati: esame della traiettoria interrotto")
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        "p99_abs": float(np.quantile(np.abs(a), .99)),
        "fraction_abs_gt_5": float((np.abs(a) > 5).mean()),
        "fraction_abs_gt_10": float((np.abs(a) > 10).mean()),
    }


def details_per_sample(x: torch.Tensor, class_id: int, mode: str, timestep: int,
                       stage: str, ids: list[int]) -> list[dict]:
    arr = x.detach().float().cpu().numpy()
    return [
        {"class_id": class_id, "class": CLASS_NAMES[class_id], "mode": mode,
         "generated_id": int(ids[j]), "timestep": timestep, "stage": stage,
         **stats(arr[j])}
        for j in range(arr.shape[0])
    ]


def sample_both_step(diffusion, state_original: torch.Tensor,
                     state_control: torch.Tensor, t: int, classes: torch.Tensor,
                     cond_scale: float, use_baseline: bool,
                     gen: torch.Generator):
    """Una transizione DDPM con la STESSA innovazione gaussiana per le due catene.

    Il ramo originale riproduce esattamente il calcolo di diffusion.p_sample
    (p_mean_variance + sqrt(var_post)*noise), senza clipping.
    Il ramo controllo cambia solo la stima x0 per i timestep selezionati:
    x0_hat=0, equivalente alla baseline eps_hat=x_t/sqrt(1-alpha_bar_t).
    """
    tt = torch.full((state_original.shape[0],), t, device=state_original.device, dtype=torch.long)
    original_mean, _, original_logvar, original_x0 = diffusion.p_mean_variance(
        state_original, tt, classes, cond_scale, clip_denoised=False)
    if use_baseline:
        control_x0 = torch.zeros_like(state_control)
        control_mean, _, control_logvar = diffusion.q_posterior(
            control_x0, state_control, tt)
    else:
        control_mean, _, control_logvar, control_x0 = diffusion.p_mean_variance(
            state_control, tt, classes, cond_scale, clip_denoised=False)

    # Gli stessi z_t vengono applicati ai due sampler: common random numbers.
    if t > 0:
        z = torch.randn(state_original.shape, device=state_original.device,
                        dtype=state_original.dtype, generator=gen)
    else:
        z = 0.
    original_next = original_mean + (0.5 * original_logvar).exp() * z
    control_next = control_mean + (0.5 * control_logvar).exp() * z
    for k, value in (("original", original_next), ("baseline", control_next),
                     ("original_x0", original_x0), ("baseline_x0", control_x0)):
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Valori non finiti: {k}, t={t}")
    return original_next, control_next, original_x0, control_x0


@torch.inference_mode()
def check_original_transition(diffusion, device: torch.device) -> None:
    """Confronta il ramo originale e p_sample() a parita' di x_t e di RNG."""
    x = torch.randn((1, 3, 500), device=device)
    cls = torch.tensor([0], device=device, dtype=torch.long)
    cuda_indices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_indices):
        torch.manual_seed(65123)
        expected, expected_x0 = diffusion.p_sample(x, 500, cls, cond_scale=1., clip_denoised=False)
        torch.manual_seed(65123)
        tt = torch.tensor([500], device=device, dtype=torch.long)
        mean, _, logvar, x0 = diffusion.p_mean_variance(x, tt, cls, 1., clip_denoised=False)
        calculated = mean + (0.5 * logvar).exp() * torch.randn_like(x)
        if not torch.allclose(calculated, expected, rtol=2e-5, atol=2e-6):
            raise RuntimeError("Il ramo originale non coincide con diffusion.p_sample()")
        if not torch.allclose(x0, expected_x0, rtol=2e-5, atol=2e-6):
            raise RuntimeError("Le stime x0 del ramo originale non coincidono")


def plot_trajectory(rows: list[dict], class_id: int, control_mode: str, output: Path) -> None:
    subset = [r for r in rows if r["class_id"] == class_id and r["stage"] == "xt_after"]
    if not subset:
        return
    for field, label in (("mean", "Media"), ("std", "Deviazione standard"),
                         ("fraction_abs_gt_10", "Frazione |x| > 10")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for mode, text in (("original", "DDPM originale"), (control_mode, "Baseline iniziale")):
            s = sorted([r for r in subset if r["mode"] == mode],
                       key=lambda r: -r["timestep"])
            if s:
                ax.plot([r["timestep"] for r in s], [r[field] for r in s], "o-", label=text)
        ax.invert_xaxis()
        ax.set_xlabel("Timestep (da 999 verso 0)")
        ax.set_ylabel(label)
        ax.set_title(f"Traiettoria DDPM: {CLASS_NAMES[class_id]}")
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"class{class_id}_trajectory_{field}.png", dpi=145)
        plt.close(fig)


def plot_waveforms(original: np.ndarray, controlled: np.ndarray,
                   real: np.ndarray, class_id: int, output: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ch, name in enumerate(("C3", "Cz", "C4")):
        ax = axes[ch]
        ax.plot(original[0, ch], label="DDPM originale", alpha=.85)
        ax.plot(controlled[0, ch], label="Baseline iniziale", alpha=.85)
        ax.plot(real[0, ch], label="EEG reale (non appaiato)", alpha=.6, linestyle="--")
        ax.set_ylabel(name + " (Z-score)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Campione temporale")
    fig.suptitle(f"Stesso rumore iniziale e stessi z_t — {CLASS_NAMES[class_id]}")
    fig.tight_layout()
    fig.savefig(output / f"class{class_id}_waveforms.png", dpi=145)
    plt.close(fig)


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    x_real, y_real = load_test_set(args.data_dir)
    diffusion, epoch = load_diffusion(args.checkpoint, device)
    if diffusion.is_ddim_sampling or diffusion.num_timesteps != 1000:
        raise RuntimeError("E' richiesto DDPM completo a 1000 passi")
    if diffusion.objective != "pred_noise":
        raise RuntimeError("E' richiesto objective='pred_noise'")
    if args.early_start >= diffusion.num_timesteps or args.early_end > args.early_start:
        raise ValueError("Finestra dei timestep non valida")
    args.outdir.mkdir(parents=True, exist_ok=True)
    check_original_transition(diffusion, device)

    control_mode = f"baseline_{args.early_start}_{args.early_end}"
    trajectory_sample_rows: list[dict] = []
    final_sample_rows: list[dict] = []
    reference_rows: list[dict] = []
    for cls in args.class_ids:
        class_dir = args.outdir / CLASS_NAMES[cls]
        class_dir.mkdir(parents=True, exist_ok=True)
        reference = x_real[y_real == cls]
        reference_rows.append({"class_id": cls, "class": CLASS_NAMES[cls],
                               "mode": "real_test_set", "n": int(len(reference)),
                               **stats(reference)})
        original_parts = []
        control_parts = []
        for start in range(0, args.samples_per_class, args.batch_size):
            batch = min(args.batch_size, args.samples_per_class - start)
            labels = torch.full((batch,), cls, device=device, dtype=torch.long)
            # Rumore separato per batch/classe, ma condiviso fra i due rami.
            generator = torch.Generator(device=device)
            generator.manual_seed(args.seed + 100000 * cls + start)
            xT = torch.randn((batch, 3, 500), device=device, generator=generator)
            original, control = xT.clone(), xT.clone()
            ids = list(range(start, start + batch))
            for t in range(diffusion.num_timesteps - 1, -1, -1):
                do_baseline = args.early_end <= t <= args.early_start
                before_orig, before_control = original, control
                original, control, x0_orig, x0_control = sample_both_step(
                    diffusion, original, control, t, labels, args.cond_scale,
                    do_baseline, generator)
                if t in args.record_steps:
                    for mode, before, x0, after in (
                        ("original", before_orig, x0_orig, original),
                        (control_mode, before_control, x0_control, control),
                    ):
                        for stage, tensor in (("xt_before", before), ("pred_x0", x0),
                                              ("xt_after", after)):
                            trajectory_sample_rows.extend(details_per_sample(
                                tensor, cls, mode, t, stage, ids))
                if t in (999, 990, 989, 950, 750, 500, 250, 50, 0):
                    print(f"[{CLASS_NAMES[cls]}] batch {start+1}-{start+batch}/{args.samples_per_class}, t={t}")
            orig_np, control_np = original.float().cpu().numpy(), control.float().cpu().numpy()
            original_parts.append(orig_np)
            control_parts.append(control_np)
            for j in range(batch):
                final_sample_rows.append({"class_id": cls, "class": CLASS_NAMES[cls],
                                          "generated_id": ids[j], "mode": "original", **stats(orig_np[j])})
                final_sample_rows.append({"class_id": cls, "class": CLASS_NAMES[cls],
                                          "generated_id": ids[j], "mode": control_mode, **stats(control_np[j])})
        original_arr = np.concatenate(original_parts, axis=0)
        controlled_arr = np.concatenate(control_parts, axis=0)
        np.save(class_dir / "original.npy", original_arr)
        np.save(class_dir / f"{control_mode}.npy", controlled_arr)
        plot_waveforms(original_arr, controlled_arr, reference, cls, args.outdir)
        print(f"Classe {cls}: DDPM originale mean={original_arr.mean():.4f}, std={original_arr.std():.4f}; "
              f"baseline iniziale mean={controlled_arr.mean():.4f}, std={controlled_arr.std():.4f}")

    # Riassunti ai timestep scelti, calcolati su tutti i segnali della classe.
    traj_summary = []
    for cls in args.class_ids:
        for mode in ("original", control_mode):
            for t in args.record_steps:
                for stage in ("xt_before", "pred_x0", "xt_after"):
                    rr = [r for r in trajectory_sample_rows if r["class_id"] == cls
                          and r["mode"] == mode and r["timestep"] == t and r["stage"] == stage]
                    if not rr:
                        continue
                    # Media di statistiche per SEGNALE; niente confronto appaiato con EEG reali.
                    traj_summary.append({"class_id": cls, "class": CLASS_NAMES[cls],
                                         "mode": mode, "timestep": t, "stage": stage,
                                         "n": len(rr),
                                         **{field: float(np.mean([r[field] for r in rr]))
                                            for field in ("mean", "std", "min", "max", "p99_abs",
                                                          "fraction_abs_gt_5", "fraction_abs_gt_10")}})
    final_summary = list(reference_rows)
    for cls in args.class_ids:
        for mode in ("original", control_mode):
            rr = [r for r in final_sample_rows if r["class_id"] == cls and r["mode"] == mode]
            final_summary.append({"class_id": cls, "class": CLASS_NAMES[cls], "mode": mode,
                                  "n": len(rr),
                                  **{field: float(np.mean([r[field] for r in rr]))
                                     for field in ("mean", "std", "min", "max", "p99_abs",
                                                   "fraction_abs_gt_5", "fraction_abs_gt_10")}})
    save_csv(args.outdir / "trajectory_samples.csv", trajectory_sample_rows)
    save_csv(args.outdir / "trajectory_summary.csv", traj_summary)
    save_csv(args.outdir / "final_samples.csv", final_sample_rows)
    save_csv(args.outdir / "final_summary.csv", final_summary)
    for cls in args.class_ids:
        plot_trajectory(traj_summary, cls, control_mode, args.outdir)
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": epoch,
        "data_dir": str(args.data_dir), "split": "test",
        "sampling": "DDPM 1000 steps", "objective": "pred_noise", "beta_schedule": "cosine",
        "scale": "EEG Z-score", "clipping": False, "cond_scale": args.cond_scale,
        "seed": args.seed, "samples_per_class": args.samples_per_class,
        "batch_size": args.batch_size, "early_start": args.early_start,
        "early_end": args.early_end, "record_steps": list(args.record_steps),
        "initial_xT_shared": True, "per_step_noise_shared": True,
        "original_equivalent_to_p_sample_checked": True,
        "modified_window_prediction": "x0_hat=0; eps_hat=x_t/sqrt(1-alpha_bar_t)",
        "after_window": "U-Net originale con pred_noise e cond_scale invariati",
        "warning": (
            "Studio DIAGNOSTICO e non una correzione validata. La baseline iniziale "
            "puo' modificare la distribuzione degli stati intermedi x_t, "
            "allontanandola da quella appresa nella diffusione inversa. "
            "Un valore minore della deviazione standard finale non implica EEG piu' realistici. "
            "Le sequenze generate NON sono appaiate agli EEG reali di riferimento."
        ),
    }
    (args.outdir / "experiment.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStudio completato: {args.outdir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt"))
    p.add_argument("--data-dir", type=Path, default=Path("../datasets/processed_BCICIV_2b_gdf"))
    p.add_argument("--output-dir", type=Path, default=Path("results/eeg_early_steps_study"))
    p.add_argument("--samples-per-class", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--class-id", type=int, choices=(0, 1))
    p.add_argument("--cond-scale", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-start", type=int, default=999)
    p.add_argument("--early-end", type=int, default=990)
    p.add_argument("--record-steps", type=int, nargs="+", default=list(DEFAULT_RECORD_STEPS))
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.checkpoint, a.data_dir, a.outdir = (src_path(a.checkpoint), src_path(a.data_dir), src_path(a.output_dir))
    a.class_ids = [a.class_id] if a.class_id is not None else [0, 1]
    a.record_steps = tuple(sorted(set(a.record_steps), reverse=True))
    if a.samples_per_class < 1 or a.batch_size < 1:
        p.error("--samples-per-class e --batch-size devono essere >= 1")
    if not (0 <= a.early_end <= a.early_start <= 999):
        p.error("Richiesto 0 <= --early-end <= --early-start <= 999")
    if not (math.isfinite(a.cond_scale) and a.cond_scale > 0):
        p.error("--cond-scale deve essere positivo e finito")
    if any(not 0 <= t <= 999 for t in a.record_steps):
        p.error("--record-steps fuori intervallo [0,999]")
    return a


if __name__ == "__main__":
    run(parse_args())
