from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .evaluate_saved_ddpm import (
    SRC_ROOT, PROJECT_ROOT, CLASS_NAMES, MODES,
    load_real, load_generated, save_csv, stats,
)
from .utility_test import Utility


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Discriminative Score EEG: confronto a diverse epoche, senza generazione DDPM")
    p.add_argument("--results-dir", type=Path, default=SRC_ROOT / "results" / "eeg_ddpm_quality_validation")
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed_BCICIV_2b_gdf")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--generation-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--ds-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, nargs="+", default=[30, 60])
    p.add_argument("--class-id", type=int, choices=[0, 1], default=None)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reference-seed", type=int, default=2026)
    p.add_argument("--reference-evaluation", type=Path, default=None,
                   help="evaluation.json della valutazione offline precedente; se presente ne riusa gli indici reali")
    args = p.parse_args()
    for name, seq in (("--generation-seeds", args.generation_seeds),
                      ("--ds-seeds", args.ds_seeds), ("--epochs", args.epochs),
                      ("--modes", args.modes)):
        if len(seq) != len(set(seq)):
            p.error(f"Valori ripetuti in {name}")
    if len(args.epochs) < 2 or any(e < 1 for e in args.epochs):
        p.error("Specifica almeno due durate di training positive con --epochs")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA non disponibile; utilizza --device cpu")
    return args


def choose_real_indices(
    all_labels: np.ndarray, cls: int, n: int, source: Path | None,
    reference_seed: int,
) -> tuple[np.ndarray, str]:
    if source is not None and source.is_file():
        previous = json.loads(source.read_text(encoding="utf-8"))
        selected = previous.get("ds_reference_test_indices", {}).get(CLASS_NAMES[cls])
        if selected is None:
            raise ValueError(f"Il file {source} non contiene gli indici per {CLASS_NAMES[cls]}")
        idx = np.asarray(selected, dtype=np.int64)
        provenance = f"saved: {source}"
    else:
        available = np.flatnonzero(all_labels == cls)
        if n > len(available):
            raise ValueError(f"Classe {cls}: servono {n} EEG reali; trovati {len(available)}")
        idx = np.random.default_rng(reference_seed + 101 * cls).choice(
            available, size=n, replace=False,
        )
        provenance = f"reconstructed with reference_seed={reference_seed}"
    if len(idx) != n or len(set(idx.tolist())) != n:
        raise ValueError(f"Indici di riferimento della classe {cls}: attesi {n} indici unici, ottenuti {len(idx)}")
    if (idx < 0).any() or (idx >= len(all_labels)).any() or not np.all(all_labels[idx] == cls):
        raise ValueError(f"Indici non validi per la classe {cls} nel riferimento precedente")
    return idx, provenance


def _safe_float(value):
    return float(value) if value is not None else None


def main(args: argparse.Namespace) -> None:
    source_dir = args.results_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    out = (args.output_dir or source_dir / "ds_epochs_comparison").expanduser().resolve()
    if out == source_dir:
        raise ValueError("La directory di output deve essere differente da quella degli EEG generati")
    out.mkdir(parents=True, exist_ok=True)
    classes = [args.class_id] if args.class_id is not None else [0, 1]
    reference_path = (args.reference_evaluation.expanduser().resolve()
                      if args.reference_evaluation is not None
                      else source_dir / "offline_biodiffusion_metrics" / "evaluation.json")
    real_x, real_y = load_real(data_dir)
    generated = load_generated(source_dir, args.generation_seeds, classes, args.modes)
    device = torch.device(args.device)
    records = []
    selected_by_class: dict[str, list[int]] = {}
    provenance_by_class = {}

    print(f"[INFO] Sorgente EEG: {source_dir}", flush=True)
    print(f"[INFO] Confronto epoche: {args.epochs}; seed LSTM: {args.ds_seeds}", flush=True)
    print("[INFO] Nessun checkpoint BioDiffusion; non vengono generati nuovi EEG.", flush=True)
    for cls in classes:
        n = sum(len(generated[(cls, seed, args.modes[0])]) for seed in args.generation_seeds)
        if n < 10:
            raise ValueError(f"La classe {cls} ha soltanto {n} segnali per origine: troppo pochi")
        idx, provenance = choose_real_indices(real_y, cls, n, reference_path, args.reference_seed)
        selected_by_class[CLASS_NAMES[cls]] = idx.tolist()
        provenance_by_class[CLASS_NAMES[cls]] = provenance
        real_tensor = torch.from_numpy(np.ascontiguousarray(real_x[idx]))
        for mode in args.modes:
            fake_np = np.concatenate([
                generated[(cls, seed, mode)] for seed in args.generation_seeds
            ], axis=0)
            if len(fake_np) != n:
                raise ValueError(f"Numerosita' non appaiata per {CLASS_NAMES[cls]}/{mode}")
            fake_tensor = torch.from_numpy(np.ascontiguousarray(fake_np))
            for ds_seed in args.ds_seeds:
                for epoch_count in args.epochs:
                    diagnostics = out / "ds_diagnostics" / CLASS_NAMES[cls] / mode / f"ds_seed_{ds_seed}" / f"epochs_{epoch_count}"
                    print(f"[DS] classe={CLASS_NAMES[cls]} variante={mode} "
                          f"seed={ds_seed} epoche={epoch_count} n={n}", flush=True)
                    score = Utility.discriminative_score(
                        real_tensor, fake_tensor, device, seed=ds_seed,
                        model_seed=ds_seed, epochs=epoch_count, diagnostics_dir=diagnostics,
                    )
                    report = json.loads((diagnostics / "summary.json").read_text(encoding="utf-8"))
                    train, test = report["train"], report["test"]
                    flags = report.get("warning_flags", [])
                    row = {
                        "class_id": cls, "class": CLASS_NAMES[cls], "mode": mode,
                        "ds_seed": ds_seed, "epochs": epoch_count,
                        "n_real": n, "n_fake": n,
                        "ds": float(score),
                        "train_accuracy": _safe_float(train["accuracy"]),
                        "test_accuracy": _safe_float(test["accuracy"]),
                        "train_loss": _safe_float(train["loss"]),
                        "test_loss": _safe_float(test["loss"]),
                        "train_predicted_real_fraction": _safe_float(train["predicted_real_fraction"]),
                        "test_predicted_real_fraction": _safe_float(test["predicted_real_fraction"]),
                        "train_probability_std": _safe_float(train["probability_std"]),
                        "test_probability_std": _safe_float(test["probability_std"]),
                        "warnings": ";".join(flags),
                    }
                    records.append(row)
                    print(f"     test_acc={row['test_accuracy']:.3f} DS={row['ds']:.3f} "
                          f"train_acc={row['train_accuracy']:.3f} flags={flags or 'none'}", flush=True)
    save_csv(out / "ds_epochs_repeats.csv", records)

    aggregate = []
    for cls in classes:
        for mode in args.modes:
            for epoch_count in args.epochs:
                subset = [r for r in records if r["class_id"] == cls and r["mode"] == mode and r["epochs"] == epoch_count]
                item = {"class_id": cls, "class": CLASS_NAMES[cls], "mode": mode,
                        "epochs": epoch_count, "n_runs": len(subset), "n_real": subset[0]["n_real"]}
                for field in ("ds", "train_accuracy", "test_accuracy", "train_loss", "test_loss"):
                    s = stats([r[field] for r in subset])
                    item[f"{field}_mean"] = s["mean"]
                    item[f"{field}_std"] = s["std"]
                item["warning_runs"] = sum(bool(r["warnings"]) for r in subset)
                aggregate.append(item)
    save_csv(out / "ds_epochs_summary.csv", aggregate)

    paired = []
    for cls in classes:
        for mode in args.modes:
            for seed in args.ds_seeds:
                by_ep = {r["epochs"]: r for r in records if r["class_id"] == cls and r["mode"] == mode and r["ds_seed"] == seed}
                for ep_low, ep_high in zip(args.epochs[:-1], args.epochs[1:]):
                    lo, hi = by_ep[ep_low], by_ep[ep_high]
                    paired.append({
                        "class_id": cls, "class": CLASS_NAMES[cls], "mode": mode,
                        "ds_seed": seed, "epochs_from": ep_low, "epochs_to": ep_high,
                        "ds_from": lo["ds"], "ds_to": hi["ds"], "delta_ds": hi["ds"] - lo["ds"],
                        "train_accuracy_from": lo["train_accuracy"], "train_accuracy_to": hi["train_accuracy"],
                        "delta_train_accuracy": hi["train_accuracy"] - lo["train_accuracy"],
                        "test_accuracy_from": lo["test_accuracy"], "test_accuracy_to": hi["test_accuracy"],
                        "warnings_from": lo["warnings"], "warnings_to": hi["warnings"],
                    })
    save_csv(out / "ds_epochs_paired.csv", paired)

    fig, axes = plt.subplots(1, len(classes), figsize=(6 * len(classes), 4.4), squeeze=False)
    for i, cls in enumerate(classes):
        ax = axes[0, i]
        for mode in args.modes:
            rows = sorted((r for r in aggregate if r["class_id"] == cls and r["mode"] == mode), key=lambda r:r["epochs"])
            ax.errorbar([r["epochs"] for r in rows], [r["ds_mean"] for r in rows],
                        yerr=[r["ds_std"] for r in rows], capsize=4, marker="o", label=mode)
        ax.set_title(CLASS_NAMES[cls])
        ax.set_xlabel("Epoche LSTM")
        ax.set_ylabel("Discriminative Score (media ± std)")
        ax.set_xticks(args.epochs)
        ax.set_ylim(0, 0.5)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "ds_epochs_comparison.png", dpi=150)
    plt.close(fig)

    metadata = {
        "purpose": "Diagnostic comparison of LSTM discriminative score under training duration variation",
        "data_source": str(source_dir), "test_dir": str(data_dir / "test"),
        "real_reference_indices_source": provenance_by_class,
        "real_reference_indices": selected_by_class,
        "generation_seeds": args.generation_seeds, "discriminator_seeds": args.ds_seeds,
        "discriminator_epochs": args.epochs, "modes": args.modes, "classes": classes,
        "score_definition": "abs(test_accuracy - 0.5)",
        "method": "same Utility.discriminative_score; paired balanced split and initialization by ds_seed; independent fresh LSTM per run",
        "notes": [
            "Diagnostic experiment: do not select a score that is artificially lowest.",
            "The same held-out test set is reused across runs; repeated training seeds do not create independent EEG datasets.",
            "A small score can reflect insufficient discriminator learning: inspect train accuracy, loss, warning flags and control experiments.",
            "Both variants must use the same final discriminator protocol for a fair thesis comparison.",
            "Source signal generation is unchanged; no new DDPM sampling or generator training is performed.",
        ],
    }
    (out / "evaluation.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FINITO] Dati salvati in: {out}", flush=True)


if __name__ == "__main__":
    main(parse_args())
