from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from conf.cls_free_conf import cls_free_conf
from conf.sign_cond_conf import sign_cond_conf
from .utility_test import Utility

# src/test/test_eeg_dataset.py -> src/ e poi DiffusionEEG/
SRC_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "left_hand", 1: "right_hand"}
CLS_CFG = cls_free_conf()
SIGN_CFG = sign_cond_conf()

# Questi parametri riproducono esattamente le inizializzazioni presenti nei
# rispettivi script di train ricevuti dall'utente (NON sono nuovi iperparametri).
CLS_DIFFUSION_STEPS = 1000
SIGN_DIFFUSION_STEPS = 2000


def _resolve_source_path(path: str | Path) -> Path:
    """Percorso configurato rispetto a src, indipendentemente dalla cwd."""
    value = Path(path).expanduser()
    return (value if value.is_absolute() else SRC_ROOT / value).resolve()


def load_eeg_test_set(data_dir: Path, channels: int, length: int, num_classes: int):
    x_path = data_dir / "test" / "X.npy"
    y_path = data_dir / "test" / "y.npy"
    for path in (x_path, y_path):
        if not path.is_file():
            raise FileNotFoundError(f"File del test set mancante: {path}")
    x = np.load(x_path, allow_pickle=False)
    y = np.load(y_path, allow_pickle=False)
    if x.ndim != 3 or x.shape[1:] != (channels, length):
        raise ValueError(f"Attesi EEG di forma (N,{channels},{length}); ottenuto {x.shape}")
    if y.ndim != 1 or len(x) != len(y):
        raise ValueError(f"Etichette test non valide: X {x.shape}, y {y.shape}")
    if not np.issubdtype(x.dtype, np.number) or not np.all(np.isfinite(x)):
        raise ValueError("Gli EEG del test set devono contenere valori numerici finiti")
    if not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= num_classes)):
        raise ValueError("Le etichette devono essere interi compresi nell'intervallo delle classi")
    return torch.from_numpy(x.astype(np.float32, copy=False)), torch.from_numpy(y.astype(np.int64, copy=False))


def select_class_samples(signals: torch.Tensor, labels: torch.Tensor,
                         class_id: int, count: int, seed: int):
    positions = torch.where(labels == class_id)[0].numpy()
    if len(positions) == 0:
        raise ValueError(f"Nessun campione nel test set per la classe {class_id}")
    n = len(positions) if count == 0 else min(count, len(positions))
    selected = np.random.default_rng(seed + class_id).choice(positions, size=n, replace=False)
    index = torch.as_tensor(selected, dtype=torch.long)
    return signals[index], labels[index], selected


def make_condition(real: torch.Tensor, snr_db: float, seed: int) -> torch.Tensor:
    """Stessa formula del TrainingDataset Signal-conditional: rumore gaussiano/RMS per canale."""
    rms = torch.sqrt(torch.mean(real ** 2, dim=-1, keepdim=True))
    noise_std = rms / (10 ** (snr_db / 20))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(real.shape, generator=rng, dtype=real.dtype) * noise_std
    return real + noise


def find_class_free_checkpoint(explicit: Optional[Path]) -> Path:
    path = explicit if explicit is not None else (
        SRC_ROOT / "checkpoint" / "DDPM1D_CLS_FREE" / "checkpoint.pt"
    )
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint Label-conditional non trovato: {path}. "
                                "Usa --class-free-checkpoint per indicarne un altro.")
    return path


def find_signal_checkpoint(class_id: int, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint Signal-conditional non trovato: {path}")
        return path

    folder = SRC_ROOT / "models"
    pattern = re.compile(rf"DDPM1D_sign_cond_EEG_class{class_id}_step_(\d+)\.pt$")
    candidates = []
    if folder.is_dir():
        for path in folder.glob(f"DDPM1D_sign_cond_EEG_class{class_id}_step_*.pt"):
            match = pattern.fullmatch(path.name)
            if match:
                candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(
            f"Nessun checkpoint Signal-conditional classe {class_id} in {folder}. "
            f"Puoi specificarlo con --signal-checkpoint-{class_id}."
        )
    return max(candidates, key=lambda item: item[0])[1]


def build_cls_free(device: torch.device, checkpoint: Path, sampling_steps: int):
    from models.modules.modules1D_cls_free import Unet1D_cls_free, GaussianDiffusion1D_cls_free
    unet = Unet1D_cls_free(
        dim=64, dim_mults=(1, 2, 4, 8), num_classes=CLS_CFG.num_classes,
        cond_drop_prob=0.5, channels=CLS_CFG.channels
    )
    Utility.load_checkpoint(unet, checkpoint, device, allow_model_key=False,
                            allow_module_payload=True)
    diffusion = GaussianDiffusion1D_cls_free(
        unet, seq_length=CLS_CFG.sequence_length,
        timesteps=CLS_DIFFUSION_STEPS, sampling_timesteps=sampling_steps,
    ).to(device)
    diffusion.eval()
    return diffusion


def build_sign_cond(device: torch.device, checkpoint: Path, class_id: int, sampling_steps: int):
    from models.modules.modules1D_cond import Unet1D, GaussianDiffusion1D
    unet = Unet1D(
        dim=64, init_dim=None, out_dim=None,
        dim_mults=(1, 2, 4, 8, 8), channels=SIGN_CFG.channels,
        self_condition=True, resnet_block_groups=2,
    )
    Utility.load_checkpoint(unet, checkpoint, device, expected_class_id=class_id,
                            allow_model_key=True, allow_module_payload=False)
    diffusion = GaussianDiffusion1D(
        unet, seq_length=SIGN_CFG.sequence_length,
        timesteps=SIGN_DIFFUSION_STEPS, sampling_timesteps=sampling_steps,
        objective="pred_noise", beta_schedule="linear",
        loss_type="l1", auto_normalize=False,
    ).to(device)
    diffusion.eval()
    return diffusion


@torch.inference_mode()
def sample_ddpm_baseline_1_step(diffusion, classes: torch.Tensor,
                                *, cond_scale: float,
                                generator: torch.Generator,
                                progress_label: str = "") -> torch.Tensor:
    """DDPM Z-score: solo al primo timestep (T-1) forza x0_hat=0.

    Stesso schema RNG dell'ablazione: x_T e tutti gli z_t usano il medesimo
    Generator dedicato. I passi successivi usano p_mean_variance() originale,
    senza clipping. Non modifica lo stato o i pesi di BioDiffusion.
    """
    if diffusion.is_ddim_sampling or diffusion.sampling_timesteps != diffusion.num_timesteps:
        raise ValueError("baseline_1_step richiede DDPM completo (1000 passi), non DDIM")
    if diffusion.objective != "pred_noise":
        raise ValueError("baseline_1_step richiede objective='pred_noise'")

    shape = (classes.shape[0], diffusion.channels, diffusion.seq_length)
    x = torch.randn(shape, device=classes.device, generator=generator)
    for t in range(diffusion.num_timesteps - 1, -1, -1):
        times = torch.full((len(classes),), t, dtype=torch.long, device=classes.device)
        if t == diffusion.num_timesteps - 1:
            mean, _, logvar = diffusion.q_posterior(
                x_start=torch.zeros_like(x), x_t=x, t=times
            )
        else:
            mean, _, logvar, _ = diffusion.p_mean_variance(
                x, times, classes, cond_scale, clip_denoised=False
            )
        if t > 0:
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                                generator=generator)
            x = mean + (0.5 * logvar).exp() * noise
        else:
            x = mean
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"NaN/Inf nel DDPM baseline_1_step al timestep {t}")
        if progress_label and (t == diffusion.num_timesteps - 1 or t == 0 or (t + 1) % 250 == 0):
            print(f"[DDPM baseline_1_step] {progress_label} t={t}", flush=True)
    return x


@torch.inference_mode()
def generate_cls_free(diffusion, labels: torch.Tensor, device: torch.device,
                      batch_size: int, cond_scale: float,
                      *, sampling_mode: str = "original", seed: int = 42,
                      class_id: int = 0) -> torch.Tensor:
    """Genera EEG direttamente in Z-score (modello riaddestrato).

    Il ramo originale mantiene diffusion.sample() invariato; il ramo corretto
    riproduce il criterio di seed dell'ablazione: seed + 100000 * classe + start.
    """
    if sampling_mode not in ("original", "baseline_1_step"):
        raise ValueError(f"Modalita' Label-conditional sconosciuta: {sampling_mode}")
    generated = []
    for i in range(0, len(labels), batch_size):
        batch_labels = labels[i:i + batch_size].to(device)
        if sampling_mode == "original":
            part = diffusion.sample(classes=batch_labels, cond_scale=cond_scale)
        else:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + 100000 * class_id + i)
            part = sample_ddpm_baseline_1_step(
                diffusion, batch_labels, cond_scale=cond_scale, generator=generator,
                progress_label=(f"classe={class_id} batch={i // batch_size + 1}/"
                                f"{(len(labels) + batch_size - 1) // batch_size}")
            )
        # Il modello Z-score restituisce direttamente la scala del dataset.
        # NON applicare (part * 2 - 1) o altre trasformazioni.
        generated.append(part.cpu())
    return torch.cat(generated, dim=0)


@torch.inference_mode()
def generate_sign_cond(diffusion, condition: torch.Tensor,
                       device: torch.device, batch_size: int) -> torch.Tensor:
    generated = []
    for i in range(0, len(condition), batch_size):
        batch = condition[i:i + batch_size].to(device)
        generated.append(diffusion.sample(input_cond=batch, batch_size=len(batch)).cpu())
    return torch.cat(generated, dim=0)


def save_example_plot(real: torch.Tensor, generated: torch.Tensor,
                      path: Path, condition: Optional[torch.Tensor] = None,
                      snr_db: Optional[float] = None) -> None:
    """Una figura comparativa sui 3 canali; grafici solo illustrativi."""
    columns = [("Real", real[0]), ("Generated", generated[0])]
    if condition is not None:
        columns.insert(1, (f"Condition (SNR {snr_db:g} dB)", condition[0]))
    fig, axs = plt.subplots(3, len(columns), figsize=(5 * len(columns), 8),
                            squeeze=False, sharex=True)
    for c, (title, sample) in enumerate(columns):
        for channel, name in enumerate(("C3", "Cz", "C4")):
            axs[channel, c].plot(sample[channel].detach().cpu().numpy(), linewidth=0.9)
            axs[channel, c].set_ylabel(f"{name} (normalized)")
            if channel == 0:
                axs[channel, c].set_title(title)
            if channel == 2:
                axs[channel, c].set_xlabel("Sample index")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate_pair(model_name: str, class_id: int,
                  real: torch.Tensor, fake: torch.Tensor,
                  device: torch.device, seed: int, ds_epochs: int,
                  skip_discriminative: bool,
                  diagnostics_dir: Optional[Path] = None) -> dict:
    real_np = real.numpy().astype(np.float64, copy=False)
    fake_np = fake.numpy().astype(np.float64, copy=False)
    if fake.shape != real.shape:
        raise ValueError(f"Campioni reali/sintetici con forme differenti: {real.shape} vs {fake.shape}")
    if not torch.isfinite(fake).all():
        raise ValueError(f"Il modello {model_name} ha generato valori NaN o infiniti")
    wc = Utility.wavelet_coherence_score(real_np, fake_np)
    channel_scores = [Utility.wavelet_coherence_score(real_np, fake_np, i) for i in range(3)]
    ds = float("nan") if skip_discriminative else Utility.discriminative_score(
        real, fake, device, seed=seed + class_id,
        epochs=ds_epochs, minimum_real_samples=10,
        bounded_split=True, model_seed=seed + class_id,
        diagnostics_dir=diagnostics_dir,
    )
    return {
        "Model": model_name, "Class ID": class_id,
        "Class": CLASS_NAMES[class_id], "Samples": len(real),
        "Wavelet Coherence": wc, "Discriminative Score": ds,
        "WC C3": channel_scores[0], "WC Cz": channel_scores[1], "WC C4": channel_scores[2],
    }



def signal_reconstruction_diagnostics(
    real: torch.Tensor, condition: torch.Tensor, generated: torch.Tensor,
    *, class_id: int, test_indices: np.ndarray, snr_db: float,
    generated_wcs: float, generated_wcs_channels: Sequence[float],
) -> tuple[dict, list[dict]]:
    """Diagnostiche *appaiate* Signal-conditional; non altera WCS o DS originali.

    Il rumore SNR e' quello effettivamente ottenuto, non soltanto il target nominale.
    Gli RMSE globali sono calcolati su tutti i campioni/canali/tempi; la frazione
    migliorata e' calcolata sui singoli EEG, quindi ha un denominatore esplicito.
    """
    if real.shape != condition.shape or real.shape != generated.shape:
        raise ValueError("Real, condition e generated devono avere la stessa forma")
    if real.ndim != 3 or real.shape[1] != 3:
        raise ValueError(f"Attesa forma (N, 3, T), ricevuta {tuple(real.shape)}")
    if len(test_indices) != len(real):
        raise ValueError("Numero di indici di test non coerente con i segnali")
    if not (torch.isfinite(real).all() and torch.isfinite(condition).all()
            and torch.isfinite(generated).all()):
        raise ValueError("Valori NaN/Inf nel confronto della ricostruzione")

    source = real.detach().cpu().double()
    degraded = condition.detach().cpu().double()
    reconstructed = generated.detach().cpu().double()
    delta_before = degraded - source
    delta_after = reconstructed - source

    before_each = delta_before.square().mean(dim=(1, 2)).sqrt().numpy()
    after_each = delta_after.square().mean(dim=(1, 2)).sqrt().numpy()
    before_per_ch = delta_before.square().mean(dim=-1).sqrt().numpy()
    after_per_ch = delta_after.square().mean(dim=-1).sqrt().numpy()

    signal_powers = source.square().mean(dim=(1, 2)).numpy()
    noise_powers = delta_before.square().mean(dim=(1, 2)).numpy()
    snr_actual = 10.0 * np.log10(
        np.maximum(signal_powers, np.finfo(float).tiny) /
        np.maximum(noise_powers, np.finfo(float).tiny)
    )

    before_rmse = float(delta_before.square().mean().sqrt())
    after_rmse = float(delta_after.square().mean().sqrt())
    wcs_before = Utility.wavelet_coherence_score(source.numpy(), degraded.numpy())
    wc_before_channels = [
        Utility.wavelet_coherence_score(source.numpy(), degraded.numpy(), ch)
        for ch in range(3)
    ]
    improved = after_each < before_each
    summary = {
        "Model": "sign_cond", "Class ID": class_id,
        "Class": CLASS_NAMES[class_id], "Samples": len(source),
        "Nominal SNR dB": float(snr_db),
        "Observed SNR dB Mean": float(np.mean(snr_actual)),
        "RMSE Before": before_rmse,
        "RMSE After": after_rmse,
        "RMSE Reduction Percent": (100.0 * (before_rmse - after_rmse) / before_rmse
                                   if before_rmse > 0 else float("nan")),
        "RMSE Improved Samples": int(improved.sum()),
        "RMSE Improved Fraction": float(improved.mean()),
        "WCS Before": float(wcs_before),
        "WCS After": float(generated_wcs),
        "WCS Delta": float(generated_wcs - wcs_before),
    }
    for ch, name in enumerate(("C3", "Cz", "C4")):
        summary[f"RMSE Before {name}"] = float(delta_before[:, ch].square().mean().sqrt())
        summary[f"RMSE After {name}"] = float(delta_after[:, ch].square().mean().sqrt())
        summary[f"WCS Before {name}"] = float(wc_before_channels[ch])
        summary[f"WCS After {name}"] = float(generated_wcs_channels[ch])

    rows = []
    for i, index in enumerate(test_indices):
        row = {
            "Class ID": int(class_id), "Class": CLASS_NAMES[class_id],
            "Selected Position": i, "Test Index": int(index),
            "Observed SNR dB": float(snr_actual[i]),
            "RMSE Before": float(before_each[i]),
            "RMSE After": float(after_each[i]),
            "RMSE Improved": bool(improved[i]),
        }
        for ch, name in enumerate(("C3", "Cz", "C4")):
            row[f"RMSE Before {name}"] = float(before_per_ch[i, ch])
            row[f"RMSE After {name}"] = float(after_per_ch[i, ch])
        rows.append(row)
    return summary, rows


def add_aggregates(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_columns = ("Wavelet Coherence", "Discriminative Score", "WC C3", "WC Cz", "WC C4")
    for _, group in frame.groupby("Model", sort=False):
        result = {"Model": group["Model"].iloc[0], "Class ID": "-",
                  "Class": "Aggregated (Mean)", "Samples": int(group["Samples"].sum())}
        for key in metric_columns:
            result[key] = float(group[key].mean(skipna=True))
        rows.append(result)
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("cls_free", "sign_cond", "all"), default="all")
    p.add_argument("--class-id", "--class_id", dest="class_id", type=int,
                   choices=(0, 1), default=None,
                   help="Se omesso, valuta entrambe le classi")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Directory contenente test/X.npy e test/y.npy; default: configurazione training")
    p.add_argument("--class-free-checkpoint", type=Path, default=None)
    p.add_argument("--signal-checkpoint-0", type=Path, default=None)
    p.add_argument("--signal-checkpoint-1", type=Path, default=None)
    p.add_argument("--samples-per-class", type=int, default=None,
                   help="0 = tutti i campioni disponibili")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--sampling-timesteps", type=int, default=None,
                   help="Se inferiore al training passa da DDPM a DDIM: usare solo per prove esplicite")
    p.add_argument("--sampling-mode", choices=("original", "baseline_1_step"),
                   default="original",
                   help="Solo Label-conditional Z-score. baseline_1_step impone x0_hat=0 soltanto a t=999 (richiede DDPM 1000)")
    p.add_argument("--cond-scale", type=float, default=None)
    p.add_argument("--snr-db", type=float, default=None)
    p.add_argument("--ds-epochs", type=int, default=None)
    p.add_argument("--ds-diagnostics", action="store_true",
                   help="Salva history.csv e summary.json delle prestazioni LSTM")
    p.add_argument("--cls-free-clip-study", action="store_true",
                   help="Confronta output corrente, conversione corretta e sampling senza clipping, usando lo stesso checkpoint")
    p.add_argument("--ds-only", action="store_true",
                   help="Ricalcola solo il DS dai real.npy e generated.npy gia' esportati")
    p.add_argument("--ds-positive-control", action="store_true",
                   help="Controllo positivo: confronta real.npy con real.npy + offset (senza BioDiffusion)")
    p.add_argument("--ds-positive-offset", type=float, default=5.0,
                   help="Traslazione additiva deliberatamente evidente per il controllo positivo (default: 5.0)")
    p.add_argument("--ds-sensitivity-control", action="store_true",
                   help="Serie di controlli artificiali a offset crescenti e seed multipli; richiede --ds-only")
    p.add_argument("--ds-sensitivity-offsets", type=str, default="0,0.25,0.5,1,2,5",
                   help="Lista separata da virgole degli offset; lo zero e' controllo negativo")
    p.add_argument("--ds-sensitivity-seeds", type=int, default=5,
                   help="Numero di seed consecutivi per ogni intensita' (default: 5)")
    p.add_argument("--skip-discriminative", action="store_true",
                   help="Non addestrare la LSTM: Discriminative Score indicato come NaN")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args(argv)
    config = SIGN_CFG if args.model == "sign_cond" else CLS_CFG
    args.samples_per_class = config.test_samples_per_class if args.samples_per_class is None else args.samples_per_class
    args.batch_size = config.test_batch_size if args.batch_size is None else args.batch_size
    args.seed = config.test_seed if args.seed is None else args.seed
    args.ds_epochs = config.test_ds_epochs if args.ds_epochs is None else args.ds_epochs
    args.device = config.device if args.device is None else args.device
    args.snr_db = SIGN_CFG.test_snr_db if args.snr_db is None else args.snr_db
    args.cond_scale = CLS_CFG.test_cond_scale if args.cond_scale is None else args.cond_scale
    if args.output_dir is None:
        args.output_dir = _resolve_source_path(config.test_results_dir)
    else:
        args.output_dir = args.output_dir.expanduser().resolve()
    args.data_dir = _resolve_source_path(config.data_dir) if args.data_dir is None else args.data_dir.expanduser().resolve()
    if args.sampling_mode == "baseline_1_step":
        if args.model not in ("cls_free", "all"):
            p.error("--sampling-mode baseline_1_step richiede --model cls_free oppure all")
        if args.cls_free_clip_study:
            p.error("baseline_1_step non si combina con --cls-free-clip-study")
        if not args.ds_only and args.class_free_checkpoint is None:
            p.error("baseline_1_step richiede --class-free-checkpoint con il checkpoint Z-score")
        if not args.ds_only:
            cls_steps = args.sampling_timesteps or CLS_CFG.test_sampling_timesteps
            if cls_steps != CLS_DIFFUSION_STEPS:
                p.error("baseline_1_step richiede --sampling-timesteps 1000 (DDPM completo)")
    if args.cls_free_clip_study and args.model != "cls_free":
        p.error("--cls-free-clip-study richiede --model cls_free")
    if args.cls_free_clip_study and args.ds_only:
        p.error("--cls-free-clip-study non si combina con --ds-only")
    if args.ds_only and args.skip_discriminative:
        p.error("--ds-only non e compatibile con --skip-discriminative")
    if args.ds_positive_control and not args.ds_only:
        p.error("--ds-positive-control richiede --ds-only")
    if args.ds_sensitivity_control and not args.ds_only:
        p.error("--ds-sensitivity-control richiede --ds-only")
    if args.ds_sensitivity_control and args.ds_positive_control:
        p.error("--ds-sensitivity-control e --ds-positive-control non si possono combinare")
    if args.ds_sensitivity_seeds < 1:
        p.error("--ds-sensitivity-seeds deve essere >= 1")
    try:
        args.ds_sensitivity_offsets = tuple(float(v.strip()) for v in args.ds_sensitivity_offsets.split(","))
    except ValueError:
        p.error("--ds-sensitivity-offsets deve contenere numeri separati da virgola")
    if not args.ds_sensitivity_offsets or any(not np.isfinite(v) or v < 0 for v in args.ds_sensitivity_offsets):
        p.error("--ds-sensitivity-offsets: lista non vuota di valori finiti >= 0")
    if len(set(args.ds_sensitivity_offsets)) != len(args.ds_sensitivity_offsets):
        p.error("--ds-sensitivity-offsets: non ripetere lo stesso offset")
    if args.ds_positive_control and (not np.isfinite(args.ds_positive_offset) or args.ds_positive_offset == 0):
        p.error("--ds-positive-offset deve essere finito e diverso da zero")
    if args.samples_per_class < 0 or args.batch_size < 1 or args.ds_epochs < 1:
        p.error("--samples-per-class >= 0, --batch-size >= 1, --ds-epochs >= 1")
    if not np.isfinite(args.snr_db) or not np.isfinite(args.cond_scale):
        p.error("SNR e cond-scale devono essere numeri finiti")
    if args.sampling_timesteps is not None:
        max_steps = CLS_DIFFUSION_STEPS if args.model in ("cls_free", "all") else SIGN_DIFFUSION_STEPS
        if not 1 <= args.sampling_timesteps <= max_steps:
            p.error(f"--sampling-timesteps deve essere tra 1 e {max_steps} per la modalità selezionata")
    return args


def evaluate(args: argparse.Namespace) -> pd.DataFrame:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if CLS_CFG.channels != SIGN_CFG.channels or CLS_CFG.sequence_length != SIGN_CFG.sequence_length or CLS_CFG.num_classes != SIGN_CFG.num_classes:
        raise ValueError("Configurazioni Label e Signal non concordano su shape/classi EEG")
    real_all, labels_all = load_eeg_test_set(args.data_dir, CLS_CFG.channels, CLS_CFG.sequence_length, CLS_CFG.num_classes)
    class_ids = [args.class_id] if args.class_id is not None else list(range(CLS_CFG.num_classes))
    subsets = {cid: select_class_samples(real_all, labels_all, cid, args.samples_per_class, args.seed)
               for cid in class_ids}
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    reconstruction_summary_rows = []
    reconstruction_sample_rows = []
    used_checkpoints = {}
    samplers = {}

    if args.model in ("cls_free", "all"):
        cp = find_class_free_checkpoint(args.class_free_checkpoint)
        steps = args.sampling_timesteps or CLS_CFG.test_sampling_timesteps
        if not 1 <= steps <= CLS_DIFFUSION_STEPS:
            raise ValueError("Numero di sampling timesteps Label-conditional non valido")
        print(f"Label-conditional checkpoint: {cp}")
        print(f"Label-conditional sampling: {'DDPM' if steps == CLS_DIFFUSION_STEPS else 'DDIM'}, {steps} passi")
        diffusion = build_cls_free(device, cp, steps)
        used_checkpoints['cls_free'] = str(cp)
        samplers['cls_free'] = {"method": "DDPM" if steps == CLS_DIFFUSION_STEPS else "DDIM", "steps": steps,
                                "sampling_mode": args.sampling_mode,
                                "baseline_timestep": 999 if args.sampling_mode == "baseline_1_step" else None}
        print(f"Label-conditional mode: {args.sampling_mode}", flush=True)
        for cid in class_ids:
            real, labels, indexes = subsets[cid]
            torch.manual_seed(args.seed + 100 + cid)
            if device.type == "cuda": torch.cuda.manual_seed_all(args.seed + 100 + cid)
            fake = generate_cls_free(diffusion, labels, device, args.batch_size,
                                     args.cond_scale, sampling_mode=args.sampling_mode,
                                     seed=args.seed, class_id=cid)
            path = output_dir / "cls_free"
            if args.sampling_mode != "original":
                path = path / args.sampling_mode
            path = path / CLASS_NAMES[cid]
            path.mkdir(parents=True, exist_ok=True)
            for name, arr in (("real.npy", real.numpy()), ("generated.npy", fake.numpy()),
                              ("labels.npy", labels.numpy()), ("test_indices.npy", indexes)):
                np.save(path / name, arr)
            save_example_plot(real, fake, path / "example.png")
            rows.append(evaluate_pair("cls_free", cid, real, fake, device,
                                      args.seed, args.ds_epochs, args.skip_discriminative,
                                      (output_dir / "ds_diagnostics" / "cls_free" / args.sampling_mode / CLASS_NAMES[cid])
                                      if args.ds_diagnostics else None))
        del diffusion

    if args.model in ("sign_cond", "all"):
        steps = args.sampling_timesteps or SIGN_CFG.test_sampling_timesteps
        if not 1 <= steps <= SIGN_DIFFUSION_STEPS:
            raise ValueError("Numero di sampling timesteps Signal-conditional non valido")
        samplers['sign_cond'] = {"method": "DDPM" if steps == SIGN_DIFFUSION_STEPS else "DDIM", "steps": steps}
        for cid in class_ids:
            cp = find_signal_checkpoint(cid,
                                        args.signal_checkpoint_0 if cid == 0 else args.signal_checkpoint_1)
            print(f"Signal-conditional classe {cid} checkpoint: {cp}")
            print(f"Signal-conditional sampling: {'DDPM' if steps == SIGN_DIFFUSION_STEPS else 'DDIM'}, {steps} passi")
            diffusion = build_sign_cond(device, cp, cid, steps)
            used_checkpoints[f'sign_cond_class{cid}'] = str(cp)
            real, labels, indexes = subsets[cid]
            condition = make_condition(real, snr_db=args.snr_db, seed=args.seed + 200 + cid)
            torch.manual_seed(args.seed + 300 + cid)
            if device.type == "cuda": torch.cuda.manual_seed_all(args.seed + 300 + cid)
            fake = generate_sign_cond(diffusion, condition, device, args.batch_size)
            path = output_dir / "sign_cond" / CLASS_NAMES[cid]
            path.mkdir(parents=True, exist_ok=True)
            for name, arr in (("real.npy", real.numpy()), ("condition.npy", condition.numpy()),
                              ("generated.npy", fake.numpy()), ("labels.npy", labels.numpy()),
                              ("test_indices.npy", indexes)):
                np.save(path / name, arr)
            save_example_plot(real, fake, path / "example.png", condition, args.snr_db)
            metric_row = evaluate_pair("sign_cond", cid, real, fake, device,
                                       args.seed, args.ds_epochs, args.skip_discriminative,
                                       (output_dir / "ds_diagnostics" / "sign_cond" / CLASS_NAMES[cid])
                                       if args.ds_diagnostics else None)
            rows.append(metric_row)
            reconstruction_row, sample_rows = signal_reconstruction_diagnostics(
                real, condition, fake, class_id=cid, test_indices=indexes,
                snr_db=args.snr_db,
                generated_wcs=metric_row["Wavelet Coherence"],
                generated_wcs_channels=[metric_row["WC C3"], metric_row["WC Cz"], metric_row["WC C4"]],
            )
            reconstruction_summary_rows.append(reconstruction_row)
            reconstruction_sample_rows.extend(sample_rows)
            print(f"[Signal-conditional {CLASS_NAMES[cid]}] "
                  f"RMSE {reconstruction_row['RMSE Before']:.4f} -> "
                  f"{reconstruction_row['RMSE After']:.4f}; "
                  f"migliorati {reconstruction_row['RMSE Improved Samples']}/{len(real)}; "
                  f"WCS {reconstruction_row['WCS Before']:.4f} -> "
                  f"{reconstruction_row['WCS After']:.4f}", flush=True)
            del diffusion

    if reconstruction_summary_rows:
        pd.DataFrame(reconstruction_summary_rows).to_csv(
            output_dir / "signal_reconstruction_summary.csv", index=False)
        pd.DataFrame(reconstruction_sample_rows).to_csv(
            output_dir / "signal_reconstruction_samples.csv", index=False)

    results = add_aggregates(pd.DataFrame(rows))
    summary_name = ("metrics_baseline_1_step.csv" if args.sampling_mode == "baseline_1_step"
                    else "metrics.csv")
    results.to_csv(output_dir / summary_name, index=False)
    metadata = {
        "dataset": str(args.data_dir / "test"),
        "models": args.model, "classes": class_ids,
        "samples_per_class_requested": args.samples_per_class,
        "seed": args.seed, "batch_size": args.batch_size,
        "snr_db": args.snr_db if args.model != 'cls_free' else None,
        "cond_scale": args.cond_scale if args.model != 'sign_cond' else None,
        "ds_epochs": None if args.skip_discriminative else args.ds_epochs,
        "checkpoints": used_checkpoints, "sampling": samplers,
        "label_sampling_mode": args.sampling_mode if args.model != "sign_cond" else None,
        "label_sampling_scale": "EEG Z-score (no additional conversion)",
        "baseline_rng": ("seed + 100000 * class_id + batch_start, same generator for xT and each z_t"
                         if args.sampling_mode == "baseline_1_step" else None),
        "metrics": {"wavelet_coherence": "Original repository Morlet CWT implementation; higher is better",
                    "discriminative_score": "Original repository LSTM |accuracy-0.5|; closer to 0 is better",
                    "signal_reconstruction": (
                        "Signal-conditional only: paired RMSE on Z-score EEG, WCS before/after; "
                        "RMSE improvement fraction uses per-EEG RMSE across C3/Cz/C4. "
                        "Diagnostic metrics, not replacements for BioDiffusion WCS/DS."
                    )},
        "note": "Label-conditioned samples are independent of test samples: paired WCS is descriptive, not reconstruction accuracy."
    }
    meta_name = ("evaluation_baseline_1_step.json" if args.sampling_mode == "baseline_1_step"
                 else "evaluation.json")
    (output_dir / meta_name).write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return results




@torch.inference_mode()
def _generate_cls_free_no_clip(diffusion, labels: torch.Tensor,
                               device: torch.device, batch_size: int,
                               cond_scale: float) -> torch.Tensor:
    """Stesso checkpoint; disattiva SOLO il clipping di x_start durante il sampling.

    La classe GaussianDiffusion1D_cls_free espone clip_denoised nei metodi
    ddim_sample e p_sample, ma non nel metodo sample pubblico. Questa funzione
    usa quei metodi direttamente, senza alterare modules1D_cls_free.py.
    Restituisce output nella scala del dataset, come sample() del repository.
    """
    out = []
    channels, length = diffusion.channels, diffusion.seq_length
    for offset in range(0, len(labels), batch_size):
        lab = labels[offset:offset + batch_size].to(device)
        shape = (len(lab), channels, length)
        if diffusion.is_ddim_sampling:
            part = diffusion.ddim_sample(lab, shape, cond_scale=cond_scale,
                                         clip_denoised=False)
        else:
            img = torch.randn(shape, device=device)
            # Riproduce p_sample_loop, ma inoltra clip_denoised=False
            for t in reversed(range(diffusion.num_timesteps)):
                img, _ = diffusion.p_sample(img, t, lab, cond_scale=cond_scale,
                                           clip_denoised=False)
            part = (img + 1.0) * 0.5
        out.append(part.cpu())
    return torch.cat(out, dim=0)


def _clip_study_stats(data: np.ndarray, variant: str, cls: str,
                      channel_name: str = "all") -> dict:
    values = data.astype(np.float64, copy=False).ravel()
    finite = np.isfinite(values)
    result = {"variant": variant, "class": cls, "channel": channel_name,
              "values": len(values), "finite_fraction": float(finite.mean())}
    if not finite.all():
        result.update({"min": np.nan, "max": np.nan, "mean": np.nan,
                       "std": np.nan, "p01": np.nan, "p50": np.nan, "p99": np.nan,
                       "outside_minus1_plus1": np.nan,
                       "outside_0_1": np.nan,
                       "at_bound_minus1": np.nan, "at_bound_plus1": np.nan})
        return result
    result.update({
        "min": float(values.min()), "max": float(values.max()),
        "mean": float(values.mean()), "std": float(values.std()),
        "p01": float(np.percentile(values, 1)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
        "outside_minus1_plus1": float(np.mean((values < -1) | (values > 1))),
        "outside_0_1": float(np.mean((values < 0) | (values > 1))),
        "at_bound_minus1": float(np.mean(values == -1)),
        "at_bound_plus1": float(np.mean(values == 1)),
    })
    return result


def evaluate_cls_free_clip_study(args: argparse.Namespace) -> pd.DataFrame:
    """Diagnostica della scala: NON modifica i risultati della valutazione standard."""
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    real_all, labels_all = load_eeg_test_set(
        args.data_dir, CLS_CFG.channels, CLS_CFG.sequence_length, CLS_CFG.num_classes)
    checkpoint = find_class_free_checkpoint(args.class_free_checkpoint)
    steps = args.sampling_timesteps or CLS_CFG.test_sampling_timesteps
    if not 1 <= steps <= CLS_DIFFUSION_STEPS:
        raise ValueError("Numero di passi non valido")
    model = build_cls_free(device, checkpoint, steps)
    out_root = args.output_dir / "cls_free_clip_study"
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid in ([args.class_id] if args.class_id is not None else [0, 1]):
        cls_name = CLASS_NAMES[cid]
        real, labels, indices = select_class_samples(
            real_all, labels_all, cid, args.samples_per_class, args.seed)
        dest = out_root / cls_name
        dest.mkdir(exist_ok=True)

        # La stessa sequenza RNG genera il rumore iniziale nei due sampler.
        shared_seed = args.seed + 100 + cid
        torch.manual_seed(shared_seed)
        if device.type == "cuda": torch.cuda.manual_seed_all(shared_seed)
        sample_parts = []
        for i in range(0, len(labels), args.batch_size):
            lab = labels[i:i + args.batch_size].to(device)
            sample_parts.append(model.sample(classes=lab, cond_scale=args.cond_scale).cpu())
        corrected = torch.cat(sample_parts, dim=0)
        # La condizione corrente del programma precedente: confronta in modo
        # improprio la scala interna della diffusione con gli EEG standardizzati.
        current = corrected * 2.0 - 1.0

        torch.manual_seed(shared_seed)
        if device.type == "cuda": torch.cuda.manual_seed_all(shared_seed)
        without_clip = _generate_cls_free_no_clip(
            model, labels, device, args.batch_size, args.cond_scale)

        variants = {
            "real": real.numpy(),
            "current_legacy": current.numpy(),
            "corrected_conversion_clip_on": corrected.numpy(),
            "corrected_conversion_clip_off": without_clip.numpy(),
        }
        np.save(dest / "test_indices.npy", indices)
        np.save(dest / "labels.npy", labels.numpy())
        for name, array in variants.items():
            np.save(dest / f"{name}.npy", array)
            rows.append(_clip_study_stats(array, name, cls_name))
            for ch, label in enumerate(("C3", "Cz", "C4")):
                rows.append(_clip_study_stats(array[:, ch], name, cls_name, label))

        # Stesse scale per tutti i tracciati; niente riscalatura di ampiezza.
        fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        for ch, label in enumerate(("C3", "Cz", "C4")):
            for name, arr in variants.items():
                axs[ch].plot(arr[0, ch], label=name, linewidth=0.8, alpha=0.8)
            axs[ch].set_ylabel(f"{label} (Z-score)")
            axs[ch].grid(alpha=0.2)
        axs[0].legend(ncol=2, fontsize=8)
        axs[-1].set_xlabel("Campione temporale")
        fig.tight_layout()
        fig.savefig(dest / "waveforms.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        for name, arr in variants.items():
            finite_vals = arr[np.isfinite(arr)]
            if len(finite_vals):
                ax.hist(finite_vals, bins=100, range=(-4, 4), density=True,
                        histtype="step", linewidth=1.6, label=name)
        ax.set_xlabel("Ampiezza normalizzata EEG (Z-score)")
        ax.set_ylabel("Densità (visualizzazione limitata a [-4,4])")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(dest / "amplitude_histogram.png", dpi=150)
        plt.close(fig)

        if not torch.isfinite(without_clip).all():
            print(f"AVVISO: il sampling senza clipping produce NaN/Inf per {cls_name}.")
        else:
            print(f"{cls_name}: senza clipping intervallo "
                  f"[{without_clip.min().item():.4g}, {without_clip.max().item():.4g}]")

    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "amplitude_stats.csv", index=False)
    (out_root / "experiment.json").write_text(json.dumps({
        "purpose": "confronto controllato clipping e conversione in Label-conditional",
        "checkpoint": str(checkpoint),
        "sampling": "DDIM" if steps < CLS_DIFFUSION_STEPS else "DDPM",
        "sampling_timesteps": steps, "cond_scale": args.cond_scale,
        "samples_per_class_requested": args.samples_per_class,
        "batch_size": args.batch_size, "seed": args.seed,
        "initial_noise_seed_per_class": {CLASS_NAMES[c]: args.seed + 100 + c
                                         for c in ([args.class_id] if args.class_id is not None else [0, 1])},
        "warning": "La variante clip-off e diagnostica, NON una correzione convalidata. "
                   "Il confronto non riaddestra il modello e non prova la qualita' dei segnali.",
        "variants": {
            "real": "EEG di test standardizzato (Z-score)",
            "current_legacy": "sample() * 2 - 1: scala interna della diffusione",
            "corrected_conversion_clip_on": "sample(): scala del dataset; clipping attivo",
            "corrected_conversion_clip_off": "sample senza clipping: scala del dataset",
        }
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary[summary["channel"] == "all"].copy()


def evaluate_ds_only(args: argparse.Namespace) -> pd.DataFrame:
    """Ricalcola esclusivamente DS su campioni salvati, senza generazione/checkpoint."""
    output_dir = args.output_dir
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")
    class_ids = [args.class_id] if args.class_id is not None else [0, 1]
    model_names = [args.model] if args.model != "all" else ["cls_free", "sign_cond"]
    rows = []
    for model_name in model_names:
        for class_id in class_ids:
            folder = output_dir / model_name
            if model_name == "cls_free" and args.sampling_mode != "original":
                folder = folder / args.sampling_mode
            folder = folder / CLASS_NAMES[class_id]
            real_path, fake_path = folder / "real.npy", folder / "generated.npy"
            if not real_path.is_file():
                raise FileNotFoundError(f"EEG reali assenti: {real_path}")
            real = torch.from_numpy(np.load(real_path, allow_pickle=False).astype(np.float32))
            if args.ds_positive_control:
                # Controllo diagnostico: dati volutamente separabili, non EEG sintetici
                # BioDiffusion. L'offset e' applicato in memoria, senza sovrascrivere .npy.
                fake = real + args.ds_positive_offset
            else:
                if not fake_path.is_file():
                    raise FileNotFoundError(f"EEG sintetici assenti: {fake_path}")
                fake = torch.from_numpy(np.load(fake_path, allow_pickle=False).astype(np.float32))
            if real.shape != fake.shape or real.ndim != 3 or real.shape[1:] != (3, 500):
                raise ValueError(f"Forme EEG non compatibili in {folder}: {real.shape}, {fake.shape}")
            kind = "ds_positive_control" if args.ds_positive_control else "ds_diagnostics"
            diagnostic_folder = output_dir / kind / model_name / CLASS_NAMES[class_id]
            ds = Utility.discriminative_score(
                real, fake, device, seed=args.seed + class_id,
                epochs=args.ds_epochs, minimum_real_samples=10,
                bounded_split=True, model_seed=args.seed + class_id,
                diagnostics_dir=diagnostic_folder,
            )
            rows.append({"Model": model_name, "Class ID": class_id,
                         "Class": CLASS_NAMES[class_id], "Samples": len(real),
                         "Discriminative Score": ds})
    results = add_aggregates_ds_only(pd.DataFrame(rows))
    # Non sovrascrive metrics.csv e i segnali generati in precedenza.
    result_name = "metrics_ds_positive_control.csv" if args.ds_positive_control else "metrics_ds_diagnostics.csv"
    results.to_csv(output_dir / result_name, index=False)
    return results



def evaluate_ds_sensitivity(args: argparse.Namespace) -> pd.DataFrame:
    """Controllo di sensibilita' sulla sola LSTM: fake = real + offset.

    Riutilizza i file real.npy gia' salvati. Non usa i pesi BioDiffusion,
    non crea file fake.npy e non modifica la definizione del Discriminative Score.
    """
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile")

    class_ids = [args.class_id] if args.class_id is not None else [0, 1]
    model_names = [args.model] if args.model != "all" else ["cls_free", "sign_cond"]
    rows = []
    sensitivity_root = args.output_dir / "ds_sensitivity_control"
    sensitivity_root.mkdir(parents=True, exist_ok=True)

    for model_name in model_names:
        for class_id in class_ids:
            folder = args.output_dir / model_name / CLASS_NAMES[class_id]
            real_path = folder / "real.npy"
            if not real_path.is_file():
                raise FileNotFoundError(f"EEG reali non trovati: {real_path}")
            real = torch.from_numpy(np.load(real_path, allow_pickle=False).astype(np.float32))
            if real.ndim != 3 or real.shape[1:] != (3, 500) or not torch.isfinite(real).all():
                raise ValueError(f"Dati EEG non validi in {real_path}: {tuple(real.shape)}")
            if len(real) < 10:
                raise ValueError(f"Servono almeno 10 EEG reali per classe; in {real_path}: {len(real)}")

            for offset in args.ds_sensitivity_offsets:
                # Offset applicato in memoria, senza sovrascrivere generated.npy.
                fake = real + offset
                label = f"offset_{offset:g}".replace(".", "p")
                for idx in range(args.ds_sensitivity_seeds):
                    seed = args.seed + idx
                    diagnostics_dir = sensitivity_root / model_name / CLASS_NAMES[class_id] / label / f"seed_{seed}"
                    ds = Utility.discriminative_score(
                        real, fake, device,
                        seed=seed + class_id,
                        epochs=args.ds_epochs,
                        minimum_real_samples=10,
                        bounded_split=True,
                        model_seed=seed + class_id,
                        diagnostics_dir=diagnostics_dir,
                    )
                    details_path = diagnostics_dir / "summary.json"
                    details = json.loads(details_path.read_text(encoding="utf-8"))
                    if details.get("status") != "ok":
                        raise RuntimeError(f"DS non calcolabile per {diagnostics_dir}")
                    rows.append({
                        "Model": model_name,
                        "Class ID": class_id,
                        "Class": CLASS_NAMES[class_id],
                        "Offset": offset,
                        "Seed": seed,
                        "Samples per origin": len(real),
                        "Discriminative Score": ds,
                        "Train Accuracy": details["train"]["accuracy"],
                        "Test Accuracy": details["test"]["accuracy"],
                        "Train Loss": details["train"]["loss"],
                        "Test Loss": details["test"]["loss"],
                        "Predicted Real Fraction": details["test"]["predicted_real_fraction"],
                        "Probability Std": details["test"]["probability_std"],
                        "Warnings": ";".join(details.get("warning_flags", [])),
                    })

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(args.output_dir / "metrics_ds_sensitivity_control.csv", index=False)

    summary = detail_df.groupby(["Model", "Class ID", "Class", "Offset"], sort=False).agg(
        seeds=("Seed", "count"),
        ds_mean=("Discriminative Score", "mean"),
        ds_std=("Discriminative Score", "std"),
        train_acc_mean=("Train Accuracy", "mean"),
        test_acc_mean=("Test Accuracy", "mean"),
        test_acc_std=("Test Accuracy", "std"),
        test_loss_mean=("Test Loss", "mean"),
    ).reset_index()
    summary["ds_std"] = summary["ds_std"].fillna(0.0)
    summary["test_acc_std"] = summary["test_acc_std"].fillna(0.0)
    summary.to_csv(args.output_dir / "metrics_ds_sensitivity_summary.csv", index=False)

    # Un grafico per modello per non sovrapporre popolazioni diverse.
    for model_name in model_names:
        fig, ax = plt.subplots(figsize=(8, 5))
        model_summary = summary[summary["Model"] == model_name]
        for class_id in class_ids:
            cls = model_summary[model_summary["Class ID"] == class_id].sort_values("Offset")
            ax.errorbar(cls["Offset"], cls["ds_mean"], yerr=cls["ds_std"],
                        marker="o", capsize=3, label=CLASS_NAMES[class_id])
        ax.set_xlabel("Offset artificiale applicato all'EEG")
        ax.set_ylabel("Discriminative Score |test accuracy - 0.5|")
        ax.set_ylim(-0.02, 0.52)
        ax.set_title(f"Controllo di sensibilita' LSTM - {model_name}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(sensitivity_root / f"sensitivity_{model_name}.png", dpi=140)
        plt.close(fig)

    metadata = {
        "description": "Controllo artificiale di sensibilita' del Discriminative Score (fake=real+offset)",
        "offsets": list(args.ds_sensitivity_offsets),
        "seeds": [args.seed + i for i in range(args.ds_sensitivity_seeds)],
        "epochs": args.ds_epochs,
        "metric": "abs(test_accuracy - 0.5)",
        "note": "Il controllo dimostra sensibilita' a offset costanti, non stabilisce la qualita' degli EEG generati.",
    }
    (sensitivity_root / "evaluation.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def add_aggregates_ds_only(frame: pd.DataFrame) -> pd.DataFrame:
    aggregate = []
    for name, group in frame.groupby("Model", sort=False):
        aggregate.append({"Model": name, "Class ID": "-", "Class": "Aggregated (Mean)",
                          "Samples": int(group["Samples"].sum()),
                          "Discriminative Score": float(group["Discriminative Score"].mean(skipna=True))})
    return pd.concat([frame, pd.DataFrame(aggregate)], ignore_index=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.cls_free_clip_study:
            results = evaluate_cls_free_clip_study(args)
        elif args.ds_sensitivity_control:
            results = evaluate_ds_sensitivity(args)
        else:
            results = evaluate_ds_only(args) if args.ds_only else evaluate(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError, OSError) as exc:
        print(f"Errore durante il test: {exc}", file=sys.stderr)
        return 1
    if args.cls_free_clip_study:
        print("\nSTUDIO LABEL-CONDITIONAL: statistiche di ampiezza (frazione, non percentuale):")
    elif args.ds_sensitivity_control:
        print("\nCONTROLLO DI SENSIBILITA': DS medio e deviazione standard per offset:")
    elif args.ds_positive_control:
        print("\nCONTROLLO POSITIVO: segnali deliberatamente separabili; DS atteso vicino a 0.5:")
    elif args.ds_only:
        print("\nRisultati ricalcolati (Discriminative Score; più vicino a zero):")
    else:
        print("\nRisultati (Wavelet Coherence più alta; Discriminative Score più vicino a zero):")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nRisultati salvati in: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
