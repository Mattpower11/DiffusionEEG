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

from .utility_test import Utility

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
CLASS_NAMES = {0: "left_hand", 1: "right_hand"}
CHANNEL_NAMES = ("C3", "Cz", "C4")
MODES = ("original", "baseline_1_step")


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Non ci sono righe da salvare in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_real(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    folder = data_dir / "test"
    x_path, y_path = folder / "X.npy", folder / "y.npy"
    if not x_path.is_file() or not y_path.is_file():
        raise FileNotFoundError(
            "Dataset di test mancante. Servono test/X.npy e test/y.npy in "
            f"{data_dir}. Usa --data-dir per indicare la cartella processed_BCICIV_2b_gdf."
        )
    x = np.load(x_path, allow_pickle=False)
    y = np.load(y_path, allow_pickle=False)
    if x.ndim != 3 or x.shape[1:] != (3, 500):
        raise ValueError(f"Forma X test inattesa: {x.shape}; attesa (N, 3, 500)")
    if y.ndim != 1 or len(x) != len(y):
        raise ValueError(f"Etichette test non compatibili: X={x.shape}, y={y.shape}")
    if not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("Dati test con valori non finiti o etichette non valide")
    return x.astype(np.float32, copy=False), y.astype(np.int64, copy=False)


def load_generated(results_dir: Path, seeds: list[int], class_ids: list[int],
                   modes: list[str]) -> dict[tuple[int, int, str], np.ndarray]:
    arrays = {}
    for class_id in class_ids:
        for seed in seeds:
            for mode in modes:
                path = results_dir / f"seed_{seed}" / CLASS_NAMES[class_id] / f"{mode}.npy"
                if not path.is_file():
                    raise FileNotFoundError(f"Array generato mancante: {path}")
                a = np.load(path, allow_pickle=False)
                if a.ndim != 3 or a.shape[1:] != (3, 500) or len(a) == 0:
                    raise ValueError(f"Forma errata in {path}: {a.shape}; attesa (B, 3, 500)")
                if not np.isfinite(a).all():
                    raise ValueError(f"NaN o infiniti in {path}")
                arrays[(class_id, seed, mode)] = a.astype(np.float32, copy=False)
        counts = {len(arrays[(class_id, seed, mode)]) for seed in seeds for mode in modes}
        if len(counts) != 1:
            raise ValueError(f"Numerosita' generata non omogenea nella classe {class_id}: {counts}")
    return arrays


def stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return {
        "mean": float(a.mean()) if len(a) else None,
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0 if len(a) else None,
        "n": len(a),
    }


def do_wcs(real_x: np.ndarray, real_y: np.ndarray, generated: dict,
           seeds: list[int], classes: list[int], modes: list[str],
           pairings: int, seed_base: int, out: Path) -> tuple[list[dict], list[dict]]:
    """WCS originale Morlet. L'accoppiamento e' casuale e SOLO descrittivo.

    Stessi reali e stesse permutazioni per le due varianti nello stesso seed,
    per rendere il confronto appaiato; i sintetici restano NON appaiati naturalmente.
    """
    rows = []
    for class_id in classes:
        idx_class = np.flatnonzero(real_y == class_id)
        for generation_seed in seeds:
            n = len(generated[(class_id, generation_seed, modes[0])])
            if n > len(idx_class):
                raise ValueError(f"Non ci sono {n} EEG reali per classe {class_id}")
            rng = np.random.default_rng(seed_base + 100003 * class_id + generation_seed)
            real_indices = rng.choice(idx_class, size=n, replace=False)
            for pairing in range(pairings):
                # Le due varianti ricevono lo stesso identico ordinamento reale.
                order = rng.permutation(n)
                paired_real = real_x[real_indices[order]].astype(np.float64, copy=False)
                for mode in modes:
                    fake = generated[(class_id, generation_seed, mode)].astype(np.float64, copy=False)
                    by_channel = [float(Utility.wavelet_coherence_score(paired_real, fake, i))
                                  for i in range(3)]
                    record = {"class_id": class_id, "class": CLASS_NAMES[class_id],
                              "mode": mode, "generation_seed": generation_seed,
                              "pairing": pairing, "n_signals": n,
                              "wcs": float(np.nanmean(by_channel))}
                    record.update({f"wcs_{ch}": v for ch, v in zip(CHANNEL_NAMES, by_channel)})
                    rows.append(record)
            print(f"[WCS] classe={CLASS_NAMES[class_id]} seed={generation_seed} "
                  f"{len(modes)} varianti x {pairings} accoppiamenti", flush=True)
    save_csv(out / "wcs_by_seed_pairing.csv", rows)

    # Deviazione standard fra i cinque seed di generazione: ogni seed pesa uguale.
    groups = {}
    for r in rows:
        groups.setdefault((r["class_id"], r["mode"], r["generation_seed"]), []).append(r)
    seed_rows = []
    for (cl, mode, seed), group in groups.items():
        item = {"class_id": cl, "class": CLASS_NAMES[cl], "mode": mode,
                "generation_seed": seed, "n_pairings": len(group)}
        for field in ("wcs", "wcs_C3", "wcs_Cz", "wcs_C4"):
            item[field] = float(np.mean([r[field] for r in group]))
        seed_rows.append(item)
    save_csv(out / "wcs_by_generation_seed.csv", seed_rows)

    summary = []
    for cl in classes:
        for mode in modes:
            subset = [r for r in seed_rows if r["class_id"] == cl and r["mode"] == mode]
            item = {"class_id": cl, "class": CLASS_NAMES[cl], "mode": mode,
                    "n_generation_seeds": len(subset), "pairings_per_seed": pairings,
                    "samples_per_generation_seed": len(generated[(cl, seeds[0], mode)])}
            for field in ("wcs", "wcs_C3", "wcs_Cz", "wcs_C4"):
                v = stats([r[field] for r in subset])
                item[f"{field}_mean"] = v["mean"]
                item[f"{field}_std_across_generation_seeds"] = v["std"]
            summary.append(item)
    save_csv(out / "wcs_summary.csv", summary)
    return rows, summary


def do_ds(real_x: np.ndarray, real_y: np.ndarray, generated: dict,
          generation_seeds: list[int], classes: list[int], modes: list[str],
          ds_seeds: list[int], epochs: int, seed_base: int,
          device: torch.device, out: Path) -> tuple[list[dict], list[dict], dict]:
    """LSTM e score invariati: |accuracy_test - 0.5|, split bilanciato.

    I sintetici di tutti i seed di generazione sono aggregati per classe. I reali
    sono selezionati UNA VOLTA senza ripetizione e condivisi tra le varianti.
    """
    rows = []
    indices_logged = {}
    for cl in classes:
        indices_class = np.flatnonzero(real_y == cl)
        n = sum(len(generated[(cl, seed, modes[0])]) for seed in generation_seeds)
        if len(indices_class) < n:
            raise ValueError(f"Servono {n} EEG reali distinti per classe {cl}; disponibili {len(indices_class)}")
        if n < 10:
            raise ValueError(f"Troppo pochi campioni per DS: {n}. Unisci piu' seed.")
        selected = np.random.default_rng(seed_base + 101 * cl).choice(indices_class, size=n, replace=False)
        indices_logged[CLASS_NAMES[cl]] = [int(i) for i in selected]
        real_tensor = torch.from_numpy(np.ascontiguousarray(real_x[selected]))
        for mode in modes:
            fake_np = np.concatenate([generated[(cl, seed, mode)] for seed in generation_seeds], axis=0)
            fake_tensor = torch.from_numpy(np.ascontiguousarray(fake_np))
            for ds_seed in ds_seeds:
                diagnostics = out / "ds_diagnostics" / CLASS_NAMES[cl] / mode / f"ds_seed_{ds_seed}"
                print(f"[DS] classe={CLASS_NAMES[cl]} variante={mode} "
                      f"LSTM seed={ds_seed}, n_real=n_fake={n}, epochs={epochs}", flush=True)
                score = Utility.discriminative_score(
                    real_tensor, fake_tensor, device, seed=ds_seed, epochs=epochs,
                    model_seed=ds_seed, diagnostics_dir=diagnostics,
                )
                details = json.loads((diagnostics / "summary.json").read_text(encoding="utf-8"))
                record = {"class_id": cl, "class": CLASS_NAMES[cl], "mode": mode,
                          "ds_seed": ds_seed, "n_real": n, "n_fake": n,
                          "ds": float(score),
                          "test_accuracy": details["test"]["accuracy"],
                          "train_accuracy": details["train"]["accuracy"],
                          "test_loss": details["test"]["loss"],
                          "train_loss": details["train"]["loss"],
                          "test_predicted_real_fraction": details["test"]["predicted_real_fraction"],
                          "test_prob_real_mean": details["test"]["prob_real_mean"],
                          "test_prob_fake_mean": details["test"]["prob_fake_mean"],
                          "warning_flags": ";".join(details.get("warning_flags", []))}
                rows.append(record)
                print(f"    test_acc={record['test_accuracy']:.3f}, DS={score:.3f}, "
                      f"flags={record['warning_flags'] or 'none'}", flush=True)
    save_csv(out / "ds_repeats.csv", rows)
    summary = []
    for cl in classes:
        for mode in modes:
            subset = [r for r in rows if r["class_id"] == cl and r["mode"] == mode]
            d = stats([r["ds"] for r in subset])
            a = stats([r["test_accuracy"] for r in subset])
            warning_count = sum(bool(r["warning_flags"]) for r in subset)
            summary.append({"class_id": cl, "class": CLASS_NAMES[cl], "mode": mode,
                            "n_generated": subset[0]["n_fake"],
                            "n_real": subset[0]["n_real"],
                            "ds_runs": len(subset),
                            "ds_mean": d["mean"], "ds_std": d["std"],
                            "test_accuracy_mean": a["mean"],
                            "warning_runs": warning_count})
    save_csv(out / "ds_summary.csv", summary)
    return rows, summary, indices_logged


def plot_comparison(wcs_summary: list[dict], ds_summary: list[dict], out: Path) -> None:
    if not wcs_summary and not ds_summary:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    class_ids = sorted({r["class_id"] for r in wcs_summary + ds_summary})
    xs = np.arange(len(class_ids), dtype=float)
    mode_list = list(dict.fromkeys(r["mode"] for r in wcs_summary + ds_summary))
    width = 0.8 / max(1, len(mode_list))
    for ax, summary, field, ylabel in (
        (axs[0], wcs_summary, "wcs_mean", "Wavelet Coherence ↑"),
        (axs[1], ds_summary, "ds_mean", "Discriminative Score ↓"),
    ):
        for j, mode in enumerate(mode_list):
            heights = []
            for cl in class_ids:
                found = next((r[field] for r in summary if r["class_id"] == cl and r["mode"] == mode), None)
                heights.append(np.nan if found is None else found)
            ax.bar(xs + j * width - (len(mode_list) - 1) * width / 2,
                   heights, width, label=mode)
        ax.set_xticks(xs, [CLASS_NAMES[i] for i in class_ids])
        ax.set_title(ylabel)
        ax.set_ylim(0, 1 if field == "wcs_mean" else 0.5)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=140)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WCS e DS offline dagli EEG .npy di ddpm_quality_validation")
    p.add_argument("--results-dir", type=Path, default=SRC_ROOT / "results" / "eeg_ddpm_quality_validation")
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed_BCICIV_2b_gdf")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="Seed della generazione DDPM")
    p.add_argument("--class-id", type=int, choices=[0, 1], default=None)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--wcs-pairings", type=int, default=3, help="Accoppiamenti casuali per seed e classe")
    p.add_argument("--ds-seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46], help="Seed di split/inizializzazione LSTM")
    p.add_argument("--ds-epochs", type=int, default=30)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reference-seed", type=int, default=2026, help="Seed per scegliere EEG reali del test set")
    p.add_argument("--skip-wcs", action="store_true")
    p.add_argument("--skip-ds", action="store_true")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.ds_seeds)) != len(args.ds_seeds):
        p.error("I seed non devono ripetersi")
    if args.wcs_pairings < 1 or args.ds_epochs < 1:
        p.error("--wcs-pairings e --ds-epochs devono essere >= 1")
    if args.skip_ds and args.skip_wcs:
        p.error("Non puoi saltare entrambe le metriche")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA non disponibile: usa --device cpu")
    return args


def run(args: argparse.Namespace) -> None:
    results_dir = args.results_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    out = (args.output_dir or results_dir / "offline_biodiffusion_metrics").expanduser().resolve()
    if out == results_dir or results_dir in out.parents and out.name.startswith("seed_"):
        raise ValueError("Scegli un output separato dai file .npy della generazione")
    out.mkdir(parents=True, exist_ok=True)
    classes = [args.class_id] if args.class_id is not None else [0, 1]
    print(f"[INFO] Risultati generati: {results_dir}", flush=True)
    print(f"[INFO] Dataset di riferimento: {data_dir / 'test'}", flush=True)
    print("[INFO] SOLO metriche offline: nessun checkpoint e nessuna generazione DDPM", flush=True)
    real_x, real_y = load_real(data_dir)
    fake = load_generated(results_dir, args.seeds, classes, args.modes)
    mode_counts = {f"{CLASS_NAMES[cl]}:{mode}": sum(len(fake[(cl, seed, mode)]) for seed in args.seeds)
                   for cl in classes for mode in args.modes}
    wcs_rows, wcs_summary = [], []
    ds_rows, ds_summary, ds_indices = [], [], {}
    if not args.skip_wcs:
        wcs_rows, wcs_summary = do_wcs(real_x, real_y, fake, args.seeds, classes,
                                       args.modes, args.wcs_pairings, args.reference_seed, out)
    if not args.skip_ds:
        ds_rows, ds_summary, ds_indices = do_ds(real_x, real_y, fake, args.seeds,
                                                classes, args.modes, args.ds_seeds,
                                                args.ds_epochs, args.reference_seed,
                                                torch.device(args.device), out)
    plot_comparison(wcs_summary, ds_summary, out)
    report = {
        "source": "Stored .npy from ddpm_quality_validation, no regeneration",
        "source_results_dir": str(results_dir), "real_test_dir": str(data_dir / "test"),
        "classes": classes, "variants": args.modes, "generation_seeds": args.seeds,
        "samples_per_class_and_variant": mode_counts,
        "wcs_pairings_per_generator_seed": None if args.skip_wcs else args.wcs_pairings,
        "wcs_method": "Utility.wavelet_coherence_score - Morlet wavelet, mean coherence, higher better",
        "wcs_interpretation": "Label conditional produces independent samples; WCS uses random same-class pairings and does NOT quantify matched reconstruction",
        "ds_definition": "abs(test_accuracy - 0.5), original LSTM from BioDiffusion, balanced train-test pairs split",
        "ds_notes": "Pooled synthetic samples across generation seeds per class/variant; same unique real reference pool for both variants; variations across ds seeds estimate discriminator instability, not generator variability",
        "ds_epochs": None if args.skip_ds else args.ds_epochs,
        "ds_seeds": None if args.skip_ds else args.ds_seeds,
        "ds_reference_test_indices": ds_indices,
        "reference_seed": args.reference_seed,
        "device": args.device,
        "limitations": [
            "WCS pairing arbitrary for independent label-conditional signals",
            "Only 80 generated signals per class per mode with default 5 seeds x 16 samples",
            "Discriminative score near zero may reflect discriminator training failure; inspect diagnostics and controls",
            "The two variants are not independent; same initial and per-step noise in source generation",
            "Baseline at t=999 is a methodological intervention and not original BioDiffusion sampling",
        ],
    }
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[FINITO] Metriche salvate in", out, flush=True)


if __name__ == "__main__":
    run(parse_args())
