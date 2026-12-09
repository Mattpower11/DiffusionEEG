"""Ripetizioni offline del Discriminative Score Signal-conditional (DDPM vs DDIM).

Eseguire da src (o da qualsiasi directory):
    python -u -m test.repeat_signal_ds --device cuda:0

Usa gli EEG .npy salvati, senza ricampionare BioDiffusion e senza modificarne
le metriche: Utility.discriminative_score mantiene |accuracy_test - 0.5|.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .utility_test import Utility

SRC_ROOT = Path(__file__).resolve().parents[1]
CLASSES = {0: "left_hand", 1: "right_hand"}


def resolve_from_src(path: Path) -> Path:
    path = path.expanduser()
    return (path if path.is_absolute() else SRC_ROOT / path).resolve()


def load_class(root: Path, class_id: int) -> dict[str, np.ndarray]:
    directory = root / "sign_cond" / CLASSES[class_id]
    result = {}
    for name in ("real", "generated", "condition", "labels", "test_indices"):
        path = directory / f"{name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"File richiesto assente: {path}")
        result[name] = np.load(path, allow_pickle=False)

    n = len(result["real"])
    if n < 10:
        raise ValueError(f"Occorrono almeno 10 EEG per classe, trovati {n} in {directory}")
    for name in ("real", "generated", "condition"):
        array = result[name]
        if array.shape != (n, 3, 500):
            raise ValueError(f"{directory / (name + '.npy')}: forma inattesa {array.shape}")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{directory}: {name}.npy contiene valori non validi")
    if result["labels"].shape != (n,) or not np.all(result["labels"] == class_id):
        raise ValueError(f"Etichette incoerenti per classe {class_id}: {directory}")
    if result["test_indices"].shape != (n,):
        raise ValueError(f"Indici di test non validi: {directory}")
    return result


def verify_paired(ddpm: dict, ddim: dict, class_id: int) -> None:
    """Le due condizioni di sampling devono differire solo per il sampler."""
    for name in ("real", "condition", "labels", "test_indices"):
        if not np.array_equal(ddpm[name], ddim[name]):
            raise ValueError(
                f"DDPM e DDIM non hanno gli stessi dati '{name}' per "
                f"{CLASSES[class_id]}; confronto non appaiato."
            )
    if ddpm["generated"].shape != ddim["generated"].shape:
        raise ValueError(f"Numero di EEG generati diverso nella classe {class_id}")


def read_diagnostics(path: Path) -> dict:
    info = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if info.get("status") != "ok":
        raise RuntimeError(f"Discriminative Score non disponibile: {path} (status={info.get('status')})")
    return info


def summarize(repeats: pd.DataFrame) -> pd.DataFrame:
    keys = ["Sampler", "Class ID", "Class"]
    rows = []
    for (sampler, cid, name), group in repeats.groupby(keys, sort=False):
        rows.append({
            "Sampler": sampler, "Class ID": int(cid), "Class": name,
            "Repeats": int(len(group)), "Samples per origin": int(group["Samples per origin"].iloc[0]),
            "DS mean": float(group["Discriminative Score"].mean()),
            "DS std": float(group["Discriminative Score"].std(ddof=1)) if len(group) > 1 else 0.0,
            "DS min": float(group["Discriminative Score"].min()),
            "DS max": float(group["Discriminative Score"].max()),
            "Train Accuracy mean": float(group["Train Accuracy"].mean()),
            "Test Accuracy mean": float(group["Test Accuracy"].mean()),
            "Train Loss mean": float(group["Train Loss"].mean()),
            "Test Loss mean": float(group["Test Loss"].mean()),
            "Warning runs": int(group["Has Warnings"].sum()),
            "Train near chance runs": int(group["Train Near Chance"].sum()),
            "Nearly constant predictions runs": int(group["Nearly Constant Predictions"].sum()),
        })
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Hai richiesto CUDA ma PyTorch non la rileva")

    datasets = {
        "DDPM2000": resolve_from_src(args.ddpm_dir),
        "DDIM50": resolve_from_src(args.ddim_dir),
    }
    output = resolve_from_src(args.output_dir)
    if output in datasets.values():
        raise ValueError("La cartella di output deve essere diversa da quelle dei risultati di partenza")
    output.mkdir(parents=True, exist_ok=True)

    # La generazione non viene ripetuta; controllo che i file d'origine corrispondano.
    data = {}
    for cid in args.class_ids:
        ddpm = load_class(datasets["DDPM2000"], cid)
        ddim = load_class(datasets["DDIM50"], cid)
        verify_paired(ddpm, ddim, cid)
        data[cid] = {"DDPM2000": ddpm, "DDIM50": ddim}
        print(f"[OK] {CLASSES[cid]}: DDPM/DDIM condividono {len(ddpm['real'])} EEG reali, "
              "condizioni, etichette e indici", flush=True)

    rows = []
    total = len(args.class_ids) * len(datasets) * len(args.seeds)
    iteration = 0
    for cid in args.class_ids:
        for seed in args.seeds:
            # Stesso split delle coppie, stessa inizializzazione LSTM per entrambi i sampler.
            effective_seed = seed + cid
            n = len(data[cid]["DDPM2000"]["real"])
            indices = torch.randperm(n, generator=torch.Generator().manual_seed(effective_seed))
            split = max(1, min(n - 1, int(0.7 * n)))
            paired_indices = {
                "train_pairs": indices[:split].tolist(),
                "test_pairs": indices[split:].tolist(),
            }
            split_path = output / "splits" / CLASSES[cid] / f"seed_{seed}.json"
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text(json.dumps({
                "seed": seed, "effective_seed": effective_seed,
                "samples_per_origin": n, **paired_indices
            }, indent=2), encoding="utf-8")

            for sampler in datasets:
                iteration += 1
                record = data[cid][sampler]
                real = torch.from_numpy(record["real"].astype(np.float32, copy=False))
                generated = torch.from_numpy(record["generated"].astype(np.float32, copy=False))
                diagnosis_path = (output / "ds_diagnostics" / sampler / CLASSES[cid] /
                                  f"seed_{seed}")
                print(f"[{iteration}/{total}] {sampler} {CLASSES[cid]} "
                      f"seed={seed}, epochs={args.ds_epochs}", flush=True)
                ds = Utility.discriminative_score(
                    real, generated, device,
                    seed=effective_seed,
                    epochs=args.ds_epochs,
                    minimum_real_samples=10,
                    bounded_split=True,
                    model_seed=effective_seed,
                    diagnostics_dir=diagnosis_path,
                )
                diag = read_diagnostics(diagnosis_path)
                warnings = list(diag.get("warning_flags", []))
                row = {
                    "Sampler": sampler, "Class ID": cid, "Class": CLASSES[cid],
                    "Seed": seed, "Effective Seed": effective_seed,
                    "Epochs": args.ds_epochs, "Samples per origin": len(real),
                    "Discriminative Score": float(ds),
                    "Train Accuracy": float(diag["train"]["accuracy"]),
                    "Test Accuracy": float(diag["test"]["accuracy"]),
                    "Train Loss": float(diag["train"]["loss"]),
                    "Test Loss": float(diag["test"]["loss"]),
                    "Train Predicted Real Fraction": float(diag["train"]["predicted_real_fraction"]),
                    "Test Predicted Real Fraction": float(diag["test"]["predicted_real_fraction"]),
                    "Test Probability Std": float(diag["test"]["probability_std"]),
                    "Has Warnings": bool(warnings),
                    "Train Near Chance": "train_accuracy_near_chance_or_worse" in warnings,
                    "Nearly Constant Predictions": "nearly_constant_predicted_probabilities" in warnings,
                    "Warnings": ";".join(warnings),
                }
                rows.append(row)
                # Salvataggio incrementale: non si perdono i risultati dei seed completi.
                pd.DataFrame(rows).to_csv(output / "ds_repeats.csv", index=False)

    df = pd.DataFrame(rows)
    summary = summarize(df)
    summary.to_csv(output / "ds_summary.csv", index=False)

    paired = df.pivot(index=["Class ID", "Class", "Seed"], columns="Sampler",
                      values="Discriminative Score").reset_index()
    paired["DDIM50 minus DDPM2000"] = paired["DDIM50"] - paired["DDPM2000"]
    paired.to_csv(output / "ds_paired_comparison.csv", index=False)

    metadata = {
        "description": "Discriminative Score ripetuto offline, Signal-conditional 1M",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dirs": {key: str(path) for key, path in datasets.items()},
        "seeds": list(args.seeds), "class_ids": list(args.class_ids),
        "epochs": args.ds_epochs, "device": str(device),
        "split": "70/30 per coppie original/ricostruito; bilanciato per origine",
        "seed_rule": "Utility.discriminative_score(seed=model_seed=seed+class_id)",
        "score_definition": "abs(test_accuracy - 0.5)",
        "no_generation": True,
        "warning": ("DS vicino a zero con training accuracy vicino a 50%, loss circa 0.693 "
                    "e predizioni costanti NON prova indistinguibilita'. "
                    "Non filtrare run con avvisi dopo aver visto i risultati."),
    }
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRISULTATI (DS medio ± std; gli avvisi LSTM devono essere interpretati):")
    print(summary[["Sampler", "Class", "DS mean", "DS std", "Warning runs"]].to_string(index=False,
          float_format=lambda x: f"{x:.4f}"))
    print(f"\nSalvati in: {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddpm-dir", type=Path, default=Path("results/signal_cond_final_1M"))
    parser.add_argument("--ddim-dir", type=Path, default=Path("results/signal_cond_final_1M_DDIM50"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/signal_cond_ds_5seeds"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--ds-epochs", type=int, default=30)
    parser.add_argument("--class-id", type=int, choices=[0, 1], default=None,
                        help="Opzionale, per una prova ridotta; omettendo si analizzano entrambe")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds deve contenere almeno un seed, senza duplicati")
    if args.ds_epochs < 1:
        parser.error("--ds-epochs deve essere >= 1")
    args.class_ids = [args.class_id] if args.class_id is not None else [0, 1]
    return args


if __name__ == "__main__":
    run(parse_args())
