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
import torch.nn.functional as F

from models.modules.modules1D_cls_free import (
    GaussianDiffusion1D_cls_free,
    Unet1D_cls_free,
)

SRC_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "left_hand", 1: "right_hand"}
DEFAULT_TIMESTEPS = (50, 250, 500, 750, 950, 999)


def src_path(value: Path) -> Path:
    return (value if value.is_absolute() else SRC_ROOT / value).expanduser().resolve()


def load_test_set(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    xp, yp = data_dir / "test" / "X.npy", data_dir / "test" / "y.npy"
    if not xp.is_file() or not yp.is_file():
        raise FileNotFoundError(f"Dataset non trovato: {xp} e/o {yp}")
    x, y = np.load(xp, allow_pickle=False), np.load(yp, allow_pickle=False)
    if x.ndim != 3 or x.shape[1:] != (3, 500):
        raise ValueError(f"Forma EEG inattesa: {x.shape}, attesa (N, 3, 500)")
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or not np.isin(y, (0, 1)).all():
        raise ValueError(f"Etichette test non valide: {y.shape}, {y.dtype}")
    if not np.isfinite(x).all():
        raise ValueError("Il test set contiene NaN o Inf")
    return x.astype(np.float32, copy=False), y.astype(np.int64, copy=False)


def load_diffusion(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint mancante: {checkpoint_path}")

    # Stessa architettura e stessi iperparametri dello script di training Label-conditional.
    unet = Unet1D_cls_free(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_classes=2,
        cond_drop_prob=0.5,
        channels=3,
    )

    # Il checkpoint del training include anche un oggetto 'model' serializzato.
    # weights_only=False e' necessario per leggere QUEL formato in molte versioni di PyTorch.
    # Caricare soltanto checkpoint propri e fidati.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint non riconosciuto: manca 'model_state_dict'")
    unet.load_state_dict(checkpoint["model_state_dict"], strict=True)
    epoch = checkpoint.get("epoch")
    del checkpoint

    diffusion = GaussianDiffusion1D_cls_free(
        unet, seq_length=500, timesteps=1000,
        objective="pred_noise", loss_type="l1", beta_schedule="cosine",
    ).to(device)
    diffusion.eval()
    if diffusion.objective != "pred_noise" or diffusion.num_timesteps != 1000:
        raise RuntimeError("Configurazione del processo di diffusione inattesa")
    return diffusion, epoch


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("Nessun risultato da salvare")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], timesteps: tuple[int, ...]) -> list[dict]:
    summaries = []
    fields = ("noise_mae", "noise_mse", "noise_cosine", "zero_baseline_mae",
              "zero_baseline_mse", "x0_mae", "x0_mse", "x0_bias",
              "pred_noise_std", "true_noise_std")
    for group_id in (0, 1, "all"):
        group = rows if group_id == "all" else [r for r in rows if r["class_id"] == group_id]
        if not group:
            continue
        for t in timesteps:
            block = [r for r in group if r["timestep"] == t]
            if not block:
                continue
            alpha = float(block[0]["alpha_bar"])
            item = {
                "class": CLASS_NAMES.get(group_id, "all"),
                "timestep": t,
                "alpha_bar": alpha,
                "x0_error_amplification": math.sqrt((1 - alpha) / alpha),
                "samples": len(block),
            }
            for field in fields:
                vals = np.asarray([r[field] for r in block], dtype=np.float64)
                item[field + "_mean"] = float(vals.mean())
                item[field + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            summaries.append(item)
    return summaries


def plot_summary(summary: list[dict], outdir: Path):
    for field, title, filename, logscale in (
        ("noise_mae_mean", "MAE di predizione del rumore", "noise_mae.png", False),
        ("noise_mse_mean", "MSE di predizione del rumore", "noise_mse.png", False),
        ("x0_mae_mean", "MAE di ricostruzione di x0", "x0_mae.png", True),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for label in ("left_hand", "right_hand"):
            rows = [r for r in summary if r["class"] == label]
            if not rows:
                continue
            ax.plot([r["timestep"] for r in rows], [r[field] for r in rows],
                    "o-", label=label)
        if field.startswith("noise"):
            baseline_field = "zero_baseline_mae_mean" if "mae" in field else "zero_baseline_mse_mean"
            base = [r for r in summary if r["class"] == "all"]
            ax.plot([r["timestep"] for r in base],
                    [r[baseline_field] for r in base],
                    "k--", alpha=0.65, label="baseline: rumore predetto = 0")
        ax.set_title(title)
        ax.set_xlabel("Timestep t")
        ax.set_ylabel(field.replace("_mean", ""))
        if logscale:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / filename, dpi=150)
        plt.close(fig)


@torch.inference_mode()
def run_b(args: argparse.Namespace):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    x_all, y_all = load_test_set(args.data_dir)
    diffusion, epoch = load_diffusion(args.checkpoint, device)
    args.outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    selection: dict[str, list[int]] = {}
    for class_id in args.class_ids:
        candidate_indices = np.flatnonzero(y_all == class_id)
        if len(candidate_indices) == 0:
            raise ValueError(f"Nessun EEG di classe {class_id} nel test set")
        how_many = len(candidate_indices) if args.samples_per_class == 0 else min(
            args.samples_per_class, len(candidate_indices))
        rng = np.random.default_rng(args.seed + class_id)
        selected_indices = rng.choice(candidate_indices, size=how_many, replace=False).tolist()
        selection[CLASS_NAMES[class_id]] = selected_indices
        # Rumore gaussiano riproducibile, generato una sola volta per EEG e
        # riutilizzato a tutti i timestep; isoliamo cosi' l'effetto di t.
        noise_rng = torch.Generator(device="cpu").manual_seed(args.seed + 1000 + class_id)

        for start in range(0, len(selected_indices), args.batch_size):
            batch_indices = selected_indices[start:start + args.batch_size]
            x0 = torch.from_numpy(x_all[batch_indices]).to(device)
            classes = torch.full((len(batch_indices),), class_id, dtype=torch.long, device=device)
            true_noise = torch.randn(x0.shape, generator=noise_rng, dtype=torch.float32).to(device)
            baseline_mae = true_noise.abs().flatten(1).mean(dim=1)
            baseline_mse = true_noise.square().flatten(1).mean(dim=1)
            true_noise_std = true_noise.flatten(1).std(dim=1, unbiased=False)

            for t in args.timesteps:
                times = torch.full((len(batch_indices),), t, dtype=torch.long, device=device)
                xt = diffusion.q_sample(x_start=x0, t=times, noise=true_noise)
                pred_noise = diffusion.model.forward_with_cond_scale(
                    xt, times, classes, cond_scale=args.cond_scale)
                if pred_noise.shape != true_noise.shape:
                    raise RuntimeError(f"Forma predizione incoerente: {pred_noise.shape}")
                if not torch.isfinite(pred_noise).all():
                    raise ValueError(f"Rumore predetto non finito alla classe {class_id}, t={t}")
                pred_x0 = diffusion.predict_start_from_noise(xt, times, pred_noise)
                if not torch.isfinite(pred_x0).all():
                    raise ValueError(f"Ricostruzione non finita alla classe {class_id}, t={t}")
                eps_error = pred_noise - true_noise
                x0_error = pred_x0 - x0

                epsilon_mae = eps_error.abs().flatten(1).mean(dim=1).cpu().numpy()
                epsilon_mse = eps_error.square().flatten(1).mean(dim=1).cpu().numpy()
                x0_mae = x0_error.abs().flatten(1).mean(dim=1).cpu().numpy()
                x0_mse = x0_error.square().flatten(1).mean(dim=1).cpu().numpy()
                x0_bias = x0_error.flatten(1).mean(dim=1).cpu().numpy()
                cosine = F.cosine_similarity(pred_noise.flatten(1), true_noise.flatten(1), dim=1).cpu().numpy()
                pred_noise_std = pred_noise.flatten(1).std(dim=1, unbiased=False).cpu().numpy()
                alpha = float(diffusion.alphas_cumprod[t].item())

                for i, index in enumerate(batch_indices):
                    rows.append({
                        "class_id": class_id,
                        "class": CLASS_NAMES[class_id],
                        "test_index": int(index),
                        "timestep": int(t),
                        "alpha_bar": alpha,
                        "noise_mae": float(epsilon_mae[i]),
                        "noise_mse": float(epsilon_mse[i]),
                        "noise_cosine": float(cosine[i]),
                        "zero_baseline_mae": float(baseline_mae[i].item()),
                        "zero_baseline_mse": float(baseline_mse[i].item()),
                        "x0_mae": float(x0_mae[i]),
                        "x0_mse": float(x0_mse[i]),
                        "x0_bias": float(x0_bias[i]),
                        "pred_noise_std": float(pred_noise_std[i]),
                        "true_noise_std": float(true_noise_std[i].item()),
                    })
            print(f"Classe {class_id}: completati {min(start + len(batch_indices),how_many)}/{how_many} EEG")

    summary = summarize(rows, args.timesteps)
    save_csv(args.outdir / "noise_prediction_samples.csv", rows)
    save_csv(args.outdir / "noise_prediction_summary.csv", summary)
    plot_summary(summary, args.outdir)
    metadata = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": epoch,
        "data_dir": str(args.data_dir),
        "dataset_split": "test",
        "sample_shape": [3, 500],
        "dataset_scale": "EEG Z-score (no postprocessing)",
        "diffusion_timesteps": 1000,
        "beta_schedule": "cosine",
        "objective": "pred_noise",
        "cond_scale": args.cond_scale,
        "seed": args.seed,
        "timesteps_tested": list(args.timesteps),
        "selected_indices": selection,
        "notes": [
            "A parita' di campione e classe, il rumore aggiunto e' identico per ogni t.",
            "La U-Net e' chiamata con cond_scale (default 1), senza dropout in inferenza.",
            "La ricostruzione x0 a t=999 e' intrinsecamente mal condizionata: ",
            "l'errore va letto insieme ad alpha_bar e all'errore sulla predizione del rumore."
        ]
    }
    (args.outdir / "diagnostic_info.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nRiepilogo (valori medi):")
    print(f"{'Classe':<13} {'t':>4} {'noise MAE':>13} {'baseline MAE':>13} {'x0 MAE':>14}")
    for r in summary:
        if r["class"] == "all":
            continue
        print(f"{r['class']:<13} {r['timestep']:>4} {r['noise_mae_mean']:>13.5f} "
              f"{r['zero_baseline_mae_mean']:>13.5f} {r['x0_mae_mean']:>14.5f}")
    print(f"\nRisultati salvati in: {args.outdir}")



# ---------------------------------------------------------------------------
# Controlli C e D. Si affiancano alla Verifica B senza alterarne la logica.
# ---------------------------------------------------------------------------


def _tensor_stats(values: torch.Tensor, reference_mean: float, reference_std: float) -> dict:
    """Statistiche descrittive, NON una misura di errore rispetto a EEG appaiati."""
    a = values.detach().float().reshape(-1)
    if not bool(torch.isfinite(a).all()):
        raise ValueError("La traiettoria DDPM contiene NaN/Inf")
    return {
        "mean": float(a.mean().item()),
        "std": float(a.std(unbiased=False).item()),
        "min": float(a.min().item()),
        "max": float(a.max().item()),
        "p99_abs": float(torch.quantile(a.abs(), 0.99).item()),
        "fraction_abs_gt_10": float((a.abs() > 10).float().mean().item()),
        "bias_vs_real_mean": float(a.mean().item() - reference_mean),
        "std_ratio_vs_real": float(a.std(unbiased=False).item() / max(reference_std, 1e-12)),
    }


def _select_class_indices(y_all: np.ndarray, class_id: int, n: int, seed: int) -> list[int]:
    candidate = np.flatnonzero(y_all == class_id)
    if not len(candidate):
        raise ValueError(f"Il test set non contiene EEG di classe {class_id}")
    size = len(candidate) if n == 0 else min(n, len(candidate))
    return np.random.default_rng(seed + class_id).choice(candidate, size=size, replace=False).tolist()


def _summarize_c(rows: list[dict], timesteps: tuple[int, ...]) -> list[dict]:
    fields = [
        "model_noise_mae", "model_noise_mse", "xt_baseline_noise_mae",
        "xt_baseline_noise_mse", "zero_baseline_noise_mae",
        "model_x0_mae", "xt_baseline_x0_mae", "model_x0_bias",
        "model_minus_xt_baseline_noise_mae", "model_minus_xt_baseline_x0_mae",
    ]
    result = []
    for group in (0, 1, "all"):
        source = rows if group == "all" else [r for r in rows if r["class_id"] == group]
        for t in timesteps:
            batch = [r for r in source if r["timestep"] == t]
            if not batch:
                continue
            item = {
                "class": CLASS_NAMES.get(group, "all"),
                "timestep": t,
                "alpha_bar": batch[0]["alpha_bar"],
                "samples": len(batch),
            }
            for field in fields:
                v = np.asarray([r[field] for r in batch], dtype=np.float64)
                item[field + "_mean"] = float(v.mean())
                item[field + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            result.append(item)
    return result


def _plot_c(summary: list[dict], outdir: Path) -> None:
    for suffix, title, ylabel, filename in (
        ("noise_mae", "Controllo C: predizione del rumore", "Noise MAE (piu' basso = meglio)", "control_c_noise_mae.png"),
        ("x0_mae", "Controllo C: ricostruzione del segnale", "x0 MAE (piu' basso = meglio)", "control_c_x0_mae.png"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, class_name in zip(axes, ("left_hand", "right_hand")):
            block = [row for row in summary if row["class"] == class_name]
            ts = [r["timestep"] for r in block]
            ax.plot(ts, [r[f"model_{suffix}_mean"] for r in block], "o-", label="U-Net")
            ax.plot(ts, [r[f"xt_baseline_{suffix}_mean"] for r in block], "s--", label="Baseline xt (x0=0)")
            if suffix == "noise_mae":
                ax.plot(ts, [r["zero_baseline_noise_mae_mean"] for r in block], ":", label="Baseline epsilon=0")
            ax.set_yscale("log")
            ax.set_title(class_name)
            ax.set_xlabel("Timestep")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        axes[0].set_ylabel(ylabel)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(outdir / filename, dpi=150)
        plt.close(fig)


@torch.inference_mode()
def run_control_c(diffusion, x_all: np.ndarray, y_all: np.ndarray, args, outdir: Path):
    """Confronta predizione reale con baseline epsilon = xt / sqrt(1-alpha_bar)."""
    device = diffusion.betas.device
    rows: list[dict] = []
    selection: dict[str, list[int]] = {}
    for class_id in args.class_ids:
        selected = _select_class_indices(y_all, class_id, args.samples_per_class, args.seed)
        selection[CLASS_NAMES[class_id]] = selected
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 1000 + class_id)
        for start in range(0, len(selected), args.batch_size):
            indices = selected[start:start + args.batch_size]
            x0 = torch.from_numpy(x_all[indices]).to(device)
            classes = torch.full((len(indices),), class_id, dtype=torch.long, device=device)
            eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype).to(device)
            for t in args.timesteps:
                times = torch.full((len(indices),), t, dtype=torch.long, device=device)
                xt = diffusion.q_sample(x_start=x0, t=times, noise=eps)
                pred_eps = diffusion.model.forward_with_cond_scale(
                    xt, times, classes, cond_scale=args.cond_scale)
                if not bool(torch.isfinite(pred_eps).all()):
                    raise ValueError(f"Rumore predetto non finito: classe={class_id}, t={t}")
                pred_x0 = diffusion.predict_start_from_noise(xt, times, pred_eps)
                if not bool(torch.isfinite(pred_x0).all()):
                    raise ValueError(f"Stima x0 non finita: classe={class_id}, t={t}")
                # Baseline: assume x0 = 0, quindi eps_hat = xt / sqrt(1-alpha_bar).
                root_one_minus_alpha = diffusion.sqrt_one_minus_alphas_cumprod[t]
                baseline_eps = xt / root_one_minus_alpha
                alpha = float(diffusion.alphas_cumprod[t].item())
                if not bool(torch.isfinite(baseline_eps).all()):
                    raise ValueError(f"Baseline non finita: t={t}")
                model_noise_err = (pred_eps - eps).flatten(1)
                baseline_noise_err = (baseline_eps - eps).flatten(1)
                x0_err = (pred_x0 - x0).flatten(1)
                model_noise_mae = model_noise_err.abs().mean(dim=1).cpu().tolist()
                model_noise_mse = model_noise_err.square().mean(dim=1).cpu().tolist()
                baseline_mae = baseline_noise_err.abs().mean(dim=1).cpu().tolist()
                baseline_mse = baseline_noise_err.square().mean(dim=1).cpu().tolist()
                zero_mae = eps.abs().flatten(1).mean(dim=1).cpu().tolist()
                model_x0_mae = x0_err.abs().mean(dim=1).cpu().tolist()
                model_x0_bias = x0_err.mean(dim=1).cpu().tolist()
                base_x0_mae = x0.abs().flatten(1).mean(dim=1).cpu().tolist()
                for j, index in enumerate(indices):
                    rows.append({
                        "class_id": class_id, "class": CLASS_NAMES[class_id],
                        "test_index": int(index), "timestep": int(t), "alpha_bar": alpha,
                        "model_noise_mae": float(model_noise_mae[j]),
                        "model_noise_mse": float(model_noise_mse[j]),
                        "xt_baseline_noise_mae": float(baseline_mae[j]),
                        "xt_baseline_noise_mse": float(baseline_mse[j]),
                        "zero_baseline_noise_mae": float(zero_mae[j]),
                        "model_x0_mae": float(model_x0_mae[j]),
                        "xt_baseline_x0_mae": float(base_x0_mae[j]),
                        "model_x0_bias": float(model_x0_bias[j]),
                        "model_minus_xt_baseline_noise_mae": float(model_noise_mae[j] - baseline_mae[j]),
                        "model_minus_xt_baseline_x0_mae": float(model_x0_mae[j] - base_x0_mae[j]),
                    })
        print(f"[C] classe {class_id}: {len(selected)} EEG test completati")
    summary = _summarize_c(rows, args.timesteps)
    save_csv(outdir / "control_c_samples.csv", rows)
    save_csv(outdir / "control_c_summary.csv", summary)
    _plot_c(summary, outdir)
    (outdir / "control_c_metadata.json").write_text(json.dumps({
        "description": "Baseline epsilon_hat = xt / sqrt(1-alpha_bar), corrisponde a x0_hat = 0",
        "checkpoint": str(args.checkpoint), "class_ids": args.class_ids,
        "timesteps": list(args.timesteps), "cond_scale": args.cond_scale,
        "seed": args.seed, "selected_test_indices": selection,
        "interpretation": "Differenza (model - baseline) negativa: U-Net migliore. "
                         "Alle epoche molto rumorose la baseline xt puo' essere forte; "
                         "la comparazione non dimostra da sola la qualita' del campionamento inverso.",
    }, indent=2), encoding="utf-8")
    print("\nControllo C (MAE del rumore; minore e' meglio):")
    for r in summary:
        if r["class"] == "all":
            print(f"t={r['timestep']:>3}: U-Net {r['model_noise_mae_mean']:.6f}, "
                  f"baseline xt {r['xt_baseline_noise_mae_mean']:.6f}")


def _plot_d(rows: list[dict], outdir: Path):
    if not rows:
        return
    for value, name, log_scale in (
        ("std", "control_d_std.png", True),
        ("mean", "control_d_mean.png", False),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, class_name in zip(axes, ("left_hand", "right_hand")):
            for stage in ("xt_before", "pred_x0", "xt_after"):
                r = sorted([x for x in rows if x["class"] == class_name and x["stage"] == stage],
                           key=lambda a: a["timestep"], reverse=True)
                if r:
                    ax.plot([x["timestep"] for x in r], [x[value] for x in r],
                            "o-", label=stage)
            ax.set_title(class_name)
            ax.set_xlabel("Timestep DDPM (da 999 a 0)")
            ax.invert_xaxis()
            if log_scale:
                ax.set_yscale("log")
            ax.grid(alpha=0.25)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        axes[0].set_ylabel(value)
        fig.suptitle("Controllo D: traiettoria DDPM, " + value)
        fig.tight_layout()
        fig.savefig(outdir / name, dpi=150)
        plt.close(fig)


def _plot_d_waveforms(generated: np.ndarray, reference: np.ndarray, label: str, outdir: Path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for c, (ax, name) in enumerate(zip(axes, ("C3", "Cz", "C4"))):
        ax.plot(reference[c], alpha=0.85, label="Reale (esempio non appaiato)")
        ax.plot(generated[0, c], alpha=0.8, label="Generato")
        ax.set_ylabel(name + " (Z-score)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Campione temporale")
    fig.suptitle("Controllo D: EEG reali e generati, " + label)
    fig.tight_layout()
    fig.savefig(outdir / f"control_d_waveforms_{label}.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def run_control_d(diffusion, x_all: np.ndarray, y_all: np.ndarray, args, outdir: Path):
    """Esegue il vero DDPM a 1000 passi via diffusion.p_sample(), senza clipping."""
    if diffusion.is_ddim_sampling:
        raise RuntimeError("Controllo D richiede il sampler DDPM: sampling_timesteps == timesteps")
    device = diffusion.betas.device
    sample_rows: list[dict] = []
    summary_rows: list[dict] = []
    refs = {}
    steps_to_record = set(args.trajectory_timesteps)
    for class_id in args.class_ids:
        name = CLASS_NAMES[class_id]
        reference = x_all[y_all == class_id]
        ref_mean, ref_std = float(reference.mean()), float(reference.std())
        refs[name] = {"mean": ref_mean, "std": ref_std,
                      "min": float(reference.min()), "max": float(reference.max()),
                      "n": len(reference)}
        # Il generatore casuale segue lo stesso percorso di p_sample_loop() originale.
        torch.manual_seed(args.seed + 4000 + class_id)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + 4000 + class_id)
        n = args.trajectory_samples_per_class
        classes = torch.full((n,), class_id, device=device, dtype=torch.long)
        img = torch.randn((n, 3, 500), device=device)
        for t in range(diffusion.num_timesteps - 1, -1, -1):
            before = img
            # Originale: usa p_mean_variance, gaussiana posteriore e rumore a t>0.
            # Nessun ricalcolo della U-Net o perturbazione della sequenza random.
            img, pred_x0 = diffusion.p_sample(
                before, t, classes, cond_scale=args.cond_scale, clip_denoised=False)
            if not bool(torch.isfinite(img).all()) or not bool(torch.isfinite(pred_x0).all()):
                # Salva la traccia fin qui ottenuta prima di interrompere l'esecuzione.
                if summary_rows:
                    save_csv(outdir / "control_d_trajectory_partial.csv", summary_rows)
                raise RuntimeError(f"DDPM non finito: classe={class_id}, t={t}")
            if t in steps_to_record:
                for stage, tensor in (("xt_before", before), ("pred_x0", pred_x0), ("xt_after", img)):
                    stats = _tensor_stats(tensor, ref_mean, ref_std)
                    summary_rows.append({"class_id": class_id, "class": name,
                                         "timestep": t, "stage": stage,
                                         "samples": n, "alpha_bar": float(diffusion.alphas_cumprod[t]),
                                         **stats})
                    for j in range(n):
                        sample_rows.append({"class_id": class_id, "class": name,
                                            "timestep": t, "stage": stage,
                                            "generated_index": j, "alpha_bar": float(diffusion.alphas_cumprod[t]),
                                            **_tensor_stats(tensor[j], ref_mean, ref_std)})
            if t % 200 == 0 or t == diffusion.num_timesteps - 1:
                print(f"[D] classe {class_id}, timestep {t}")
        gen = img.cpu().numpy().astype(np.float32, copy=False)
        np.save(outdir / f"control_d_generated_{name}.npy", gen)
        _plot_d_waveforms(gen, reference[0], name, outdir)
        print(f"[D] classe {class_id} completata: media={float(gen.mean()):.5f}, "
              f"std={float(gen.std()):.5f} (riferimento {ref_mean:.5f}, {ref_std:.5f})")
    save_csv(outdir / "control_d_trajectory.csv", summary_rows)
    save_csv(outdir / "control_d_trajectory_samples.csv", sample_rows)
    _plot_d(summary_rows, outdir)
    (outdir / "control_d_metadata.json").write_text(json.dumps({
        "description": "DDPM originale completo: 1000 passi, nessun clipping",
        "checkpoint": str(args.checkpoint), "classes": args.class_ids,
        "sample_count_per_class": args.trajectory_samples_per_class,
        "seed_per_class": {CLASS_NAMES[c]: args.seed + 4000 + c for c in args.class_ids},
        "cond_scale": args.cond_scale,
        "record_timesteps": list(args.trajectory_timesteps),
        "reference_test_statistics": refs,
        "stage_definitions": {
            "xt_before": "x_t all'ingresso dello step DDPM t",
            "pred_x0": "stima x0 prodotta da diffusion.p_sample, senza clipping",
            "xt_after": "stato x_(t-1) restituito da diffusion.p_sample (t=0: x0 finale)",
        },
        "warning": "bias_vs_real_mean confronta medie di distribuzioni non appaiate. "
                   "Il valore di pred_x0 a t=999 e' mal condizionato e non dimostra "
                   "da solo che la traiettoria diverga.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


@torch.inference_mode()
def run(args: argparse.Namespace):
    if args.controls == "B":
        return run_b(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    x_all, y_all = load_test_set(args.data_dir)
    diffusion, epoch = load_diffusion(args.checkpoint, device)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if "C" in args.controls:
        run_control_c(diffusion, x_all, y_all, args, args.outdir)
    if "D" in args.controls:
        run_control_d(diffusion, x_all, y_all, args, args.outdir)
    (args.outdir / "controls_cd_info.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": epoch,
        "controls": args.controls, "dataset": str(args.data_dir),
        "split": "test", "scale": "Z-score EEG", "shape": [3, 500],
        "diffusion_timesteps": diffusion.num_timesteps,
        "schedule": "cosine", "objective": "pred_noise",
        "no_clipping": True, "no_training": True,
    }, indent=2), encoding="utf-8")
    print(f"\nControlli {args.controls} completati. File salvati in: {args.outdir}")



def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls", type=str.upper, choices=("B", "C", "D", "CD"),
                   default="B", help="B: test precedente; C: baseline alternativa; D: traiettoria DDPM; CD: entrambi")
    p.add_argument("--trajectory-samples-per-class", type=int, default=2,
                   help="Numero di campioni sintetici per classe nel controllo D")
    p.add_argument("--trajectory-timesteps", type=int, nargs="+",
                   default=[999, 998, 995, 990, 950, 900, 750, 500, 250, 50, 0],
                   help="Timestep da registrare in D (il DDPM esegue comunque tutti i 1000 passi)")
    p.add_argument("--checkpoint", type=Path,
                   default=Path("checkpoint/DDPM1D_CLS_FREE_ZSCORE/checkpoint.pt"))
    p.add_argument("--data-dir", type=Path,
                   default=Path("../datasets/processed_BCICIV_2b_gdf"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/eeg_noise_prediction_zscore"))
    p.add_argument("--samples-per-class", type=int, default=32,
                   help="0 per tutti gli EEG del test set")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--class-id", type=int, choices=(0, 1), default=None)
    p.add_argument("--timesteps", type=int, nargs="+", default=list(DEFAULT_TIMESTEPS))
    p.add_argument("--cond-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str,
                   default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.checkpoint = src_path(args.checkpoint)
    args.data_dir = src_path(args.data_dir)
    args.outdir = src_path(args.output_dir)
    args.class_ids = [args.class_id] if args.class_id is not None else [0, 1]
    args.timesteps = tuple(sorted(set(args.timesteps)))
    if any(t < 0 or t >= 1000 for t in args.timesteps):
        p.error("--timesteps deve contenere valori da 0 a 999")
    if args.samples_per_class < 0 or args.batch_size <= 0 or args.trajectory_samples_per_class < 1:
        p.error("--samples-per-class >= 0, --batch-size >= 1 e --trajectory-samples-per-class >= 1")
    args.trajectory_timesteps = tuple(sorted(set(args.trajectory_timesteps), reverse=True))
    if any(t < 0 or t >= 1000 for t in args.trajectory_timesteps):
        p.error("--trajectory-timesteps deve contenere valori da 0 a 999")
    if not math.isfinite(args.cond_scale) or args.cond_scale <= 0:
        p.error("--cond-scale deve essere positivo e finito")
    return args


if __name__ == "__main__":
    run(get_args())
