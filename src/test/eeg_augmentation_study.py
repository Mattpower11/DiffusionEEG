#!/usr/bin/env python3
"""Controlled EEG data augmentation study: real-only vs real+synthetic.

Usage from DiffusionEEG/src:
  python -m test.eeg_augmentation_study \\
    --data-dir ../datasets/processed_BCICIV_2b_gdf \\
    --synthetic-dir results/eeg_ddpm_quality_validation \\
    --output-dir results/mi_augmentation_study

Uses existing saved Label-conditional baseline_1_step .npy only. Never trains/generates BioDiffusion.
Reuses the pre-registered CSP/logistic pipeline of test.mi_class_fidelity (chosen via
cross-validation on real training EEG); never selects a classifier using held-out test.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score

from .mi_class_fidelity import load_split, make_pipeline, validate_eeg

ROOT = Path(__file__).resolve().parents[1]
CH_NAMES = ("left_hand", "right_hand")


def resolve(value: Path) -> Path:
    value = value.expanduser()
    return (value if value.is_absolute() else ROOT / value).resolve()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, tuple, dict)) else v
                             for k, v in row.items()})


def metrics(y: np.ndarray, p: np.ndarray):
    pred = (p >= 0.5).astype(np.int64)
    recalls = recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)
    return {
        "n_test": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "recall_left": float(recalls[0]),
        "recall_right": float(recalls[1]),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def load_synthetics(folder: Path, seeds: list[int], mode: str):
    """Return pool sorted by class, with provenance for every generated trial."""
    arrays: list[list[np.ndarray]] = [[], []]
    provenance: list[list[dict]] = [[], []]
    per_seed_sizes = []
    for gen_seed in seeds:
        sizes = []
        for cl, name in enumerate(CH_NAMES):
            path = folder / f"seed_{gen_seed}" / name / f"{mode}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Synthetic EEG not found: {path}")
            x = validate_eeg(np.load(path, allow_pickle=False), str(path))
            arrays[cl].append(x)
            sizes.append(len(x))
            provenance[cl].extend({"seed": gen_seed, "file": str(path), "index": i}
                                  for i in range(len(x)))
        if sizes[0] != sizes[1]:
            raise ValueError(f"Unbalanced generated class sizes at seed={gen_seed}: {sizes}")
        per_seed_sizes.append(sizes[0])
    synthetic = [np.concatenate(part, axis=0) for part in arrays]
    if len(synthetic[0]) != len(synthetic[1]):
        raise ValueError("Class sizes differ in synthetic pool")
    return synthetic, provenance, per_seed_sizes


def select_real_base(y_train: np.ndarray, fraction: float, rep: int, seed: int):
    if fraction == 1:
        return np.arange(len(y_train), dtype=np.int64), np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed + 500003 * rep + int(round(fraction * 10000)) * 101)
    picked = []
    for c in (0, 1):
        ix = np.flatnonzero(y_train == c)
        n = max(2, min(len(ix), int(round(fraction * len(ix)))))
        picked.append(rng.choice(ix, size=n, replace=False))
    indexes = np.sort(np.concatenate(picked))
    remainder = np.setdiff1d(np.arange(len(y_train)), indexes, assume_unique=True)
    return indexes, remainder


def select_synthetic(pool: list[np.ndarray], provenance: list[list[dict]], count: int,
                     rep: int, seed: int, per_seed_sizes: list[int]):
    """Sample without replacement; at 16/seed use one *complete* generation seed.

    At pool-wide count, the pool is used once per real subset, never reported as
    independent repeated synthetic generations.
    """
    selected = []
    for c in (0, 1):
        n = len(pool[c])
        if count == n:
            ix = np.arange(n, dtype=np.int64)
        elif len(set(per_seed_sizes)) == 1 and count == per_seed_sizes[0] and rep < len(per_seed_sizes):
            offset = sum(per_seed_sizes[:rep])
            ix = np.arange(offset, offset + count, dtype=np.int64)
        else:
            rng = np.random.default_rng(seed + 200003 * rep + 1009 * count + 71 * c)
            ix = np.sort(rng.choice(n, size=count, replace=False))
        selected.append(ix)
    return selected


def make_train(x_real, y_real, real_ids, pool, fake_ids=None, extra_real_ids=None):
    parts_x, parts_y = [x_real[real_ids]], [y_real[real_ids]]
    if fake_ids is not None:
        for c in (0, 1):
            parts_x.append(pool[c][fake_ids[c]])
            parts_y.append(np.full(len(fake_ids[c]), c, dtype=np.int64))
    if extra_real_ids is not None and len(extra_real_ids):
        parts_x.append(x_real[extra_real_ids])
        parts_y.append(y_real[extra_real_ids])
    return np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0)


def load_test_subjects(data_dir: Path, n_test: int):
    """Use explicit contiguous recording order, otherwise omit subject summaries."""
    path = data_dir / "test" / "metadata.json"
    if not path.is_file():
        return None, "test/metadata.json absent"
    entries = json.loads(path.read_text(encoding="utf-8"))
    labels = []
    for entry in entries:
        name = entry.get("file", "")
        match = re.fullmatch(r"B(0[1-9])(0[45]E)\.gdf", name, flags=re.IGNORECASE)
        if match is None or entry.get("split") != "test":
            return None, "test metadata has unexpected recording IDs or split"
        labels.extend([int(match.group(1))] * int(entry["n_epochs"]))
    if len(labels) != n_test:
        return None, f"test metadata covers {len(labels)} of {n_test} epochs"
    return np.asarray(labels, dtype=int), "subject IDs reconstructed from test/metadata.json"


def summarize(rows: list[dict]):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["real_fraction"], row["condition"], row["synthetic_per_class"])].append(row)
    result = []
    for (fraction, condition, num), subset in sorted(groups.items()):
        acc = np.array([r["accuracy"] for r in subset], dtype=float)
        bacc = np.array([r["balanced_accuracy"] for r in subset], dtype=float)
        delta = np.array([r["delta_balanced_accuracy"] for r in subset], dtype=float)
        result.append({
            "real_fraction": fraction, "condition": condition, "synthetic_per_class": num,
            "n_runs": len(subset), "accuracy_mean": float(acc.mean()),
            "accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else float("nan"),
            "bacc_mean": float(bacc.mean()),
            "bacc_std": float(bacc.std(ddof=1)) if len(bacc) > 1 else float("nan"),
            "delta_bacc_mean": float(delta.mean()),
            "delta_bacc_std": float(delta.std(ddof=1)) if len(delta) > 1 else float("nan"),
            "note": "Within the same fixed generator pool; repeated subsets are not independent generative trainings",
        })
    return result


def figures(summary, folder: Path):
    fractions = sorted({v["real_fraction"] for v in summary}, reverse=True)
    for frac in fractions:
        subset = [r for r in summary if r["real_fraction"] == frac]
        f, ax = plt.subplots(figsize=(8, 4.8))
        for condition, display in (("real_only", "Real only"),
                                   ("real_plus_synthetic", "Real + synthetic"),
                                   ("real_plus_real", "Real + additional real")):
            ss = sorted((r for r in subset if r["condition"] == condition),
                        key=lambda r: r["synthetic_per_class"])
            if not ss:
                continue
            x = [r["synthetic_per_class"] for r in ss]
            y = [r["bacc_mean"] for r in ss]
            errors = np.array([r["bacc_std"] for r in ss], dtype=float)
            marker = "o" if condition == "real_plus_synthetic" else "s"
            ax.plot(x, y, marker=marker, lw=1.8, label=display)
            valid = np.isfinite(errors)
            if np.any(valid):
                ax.errorbar(np.asarray(x)[valid], np.asarray(y)[valid], yerr=errors[valid],
                            fmt="none", capsize=3, color=".4")
        ax.set(xlabel="Added samples per class (synthetic or additional real)",
               ylabel="Balanced accuracy on held-out real test sessions",
               ylim=(0, 1), title=f"EEG augmentation | real train fraction = {frac:g}")
        ax.grid(alpha=.22)
        ax.legend(loc="best")
        f.tight_layout()
        suffix = str(frac).replace(".", "p")
        for ext in ("png", "pdf"):
            f.savefig(folder / f"balanced_accuracy_fraction_{suffix}.{ext}",
                      dpi=170, bbox_inches="tight")
        plt.close(f)

        f, ax = plt.subplots(figsize=(8, 4.5))
        for condition, display in (("real_plus_synthetic", "Real + synthetic"),
                                   ("real_plus_real", "Real + additional real")):
            ss = sorted((r for r in subset if r["condition"] == condition),
                        key=lambda r: r["synthetic_per_class"])
            if ss:
                ax.plot([r["synthetic_per_class"] for r in ss],
                        [100*r["delta_bacc_mean"] for r in ss], marker="o", label=display)
        ax.axhline(0, color=".4", lw=1, linestyle="--")
        ax.set(xlabel="Added samples per class", ylabel="Paired change in balanced accuracy (percentage points)",
               title=f"Effect versus matched real-only baseline | fraction = {frac:g}")
        ax.grid(alpha=.2)
        ax.legend(loc="best")
        f.tight_layout()
        for ext in ("png", "pdf"):
            f.savefig(folder / f"paired_delta_fraction_{suffix}.{ext}",
                      dpi=170, bbox_inches="tight")
        plt.close(f)


def check_args(args, pool_length):
    if args.repeats < 1:
        raise ValueError("--repeats must be >=1")
    if len(args.real_fractions) != len(set(args.real_fractions)) or any(not 0 < f <= 1 for f in args.real_fractions):
        raise ValueError("--real-fractions must contain distinct numbers in (0,1]")
    if len(args.synthetic_per_class) != len(set(args.synthetic_per_class)):
        raise ValueError("--synthetic-per-class must not have duplicates")
    if any(n <= 0 or n > pool_length for n in args.synthetic_per_class):
        raise ValueError(f"Each --synthetic-per-class value must be within 1..{pool_length}")
    if not args.generation_seeds or len(set(args.generation_seeds)) != len(args.generation_seeds):
        raise ValueError("Generation seeds must be distinct and nonempty")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("../datasets/processed_BCICIV_2b_gdf"))
    parser.add_argument("--synthetic-dir", type=Path, default=Path("results/eeg_ddpm_quality_validation"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/mi_augmentation_study"))
    parser.add_argument("--generation-seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--mode", choices=("baseline_1_step", "original"), default="baseline_1_step")
    parser.add_argument("--feature-method", choices=("csp", "bandpower"), default="csp")
    parser.add_argument("--real-fractions", nargs="+", type=float, default=[1.0])
    parser.add_argument("--synthetic-per-class", nargs="+", type=int, default=[16, 40, 80])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--matched-real-control", action="store_true", help="Add equal-count extra real EEG if fraction<1")
    return parser.parse_args(argv)


def run(args):
    data_dir, syn_dir, out = resolve(args.data_dir), resolve(args.synthetic_dir), resolve(args.output_dir)
    if data_dir == out or syn_dir == out or data_dir in out.parents or syn_dir in out.parents:
        raise ValueError("Output directory must not be inside an input directory")
    out.mkdir(parents=True, exist_ok=True)
    print("[DATA] Loading train and test splits", flush=True)
    x_real, y_real = load_split(data_dir, "train")
    x_test, y_test = load_split(data_dir, "test")
    print(f"[DATA] train {x_real.shape}; test {x_test.shape}", flush=True)
    pool, provenance, per_seed = load_synthetics(syn_dir, args.generation_seeds, args.mode)
    check_args(args, len(pool[0]))
    subject_ids, subject_note = load_test_subjects(data_dir, len(y_test))
    print(f"[SYN] mode={args.mode}: {len(pool[0])} EEG/class from {len(per_seed)} generation seeds", flush=True)
    print("[MODEL] Frozen feature method: " + args.feature_method, flush=True)
    rows, subjects, manifests = [], [], []
    for fraction in args.real_fractions:
        cached_full_baseline = None
        for rep in range(args.repeats):
            real_ids, remainder = select_real_base(y_real, fraction, rep, args.seed)
            base_x, base_y = make_train(x_real, y_real, real_ids, pool)
            if fraction == 1.0 and cached_full_baseline is not None:
                base_stats, base_proba = cached_full_baseline
            else:
                print(f"[TRAIN] fraction={fraction:g} repeat={rep+1}/{args.repeats} "
                      f"real={len(base_x)}, real_only", flush=True)
                baseline = make_pipeline(args.feature_method, args.seed)
                baseline.fit(base_x, base_y)
                base_proba = baseline.predict_proba(x_test)[:, 1]
                base_stats = metrics(y_test, base_proba)
                if fraction == 1.0:
                    cached_full_baseline = (base_stats, base_proba)
            common = {"real_fraction": fraction, "repeat": rep, "feature_method": args.feature_method,
                      "n_real_train": len(base_x), "n_real_left": int((base_y == 0).sum()),
                      "n_real_right": int((base_y == 1).sum()), "n_test": len(y_test)}
            row = {**common, "condition": "real_only", "synthetic_per_class": 0,
                   "n_added": 0, "delta_balanced_accuracy": 0.,
                   **base_stats}
            if fraction != 1.0 or rep == 0:
                rows.append(row)
            manifests.append({"real_fraction": fraction, "repeat": rep,
                              "real_train_indices": real_ids.tolist(), "n_base_real": len(real_ids)})
            if subject_ids is not None and (fraction != 1.0 or rep == 0):
                for subj in sorted(set(subject_ids)):
                    mask = subject_ids == subj
                    if len(np.unique(y_test[mask])) == 2:
                        subject_stats = metrics(y_test[mask], base_proba[mask])
                        subjects.append({**common, "condition": "real_only", "synthetic_per_class": 0,
                                         "subject": int(subj), "balanced_accuracy": subject_stats["balanced_accuracy"],
                                         "accuracy": subject_stats["accuracy"]})
            for count in args.synthetic_per_class:
                # With the entire real train and all available fake signals, there
                # is only ONE unique training set; running further repeats would
                # fabricate a variability estimate from repeated identical data.
                if fraction == 1.0 and count == len(pool[0]) and rep > 0:
                    continue
                selected = select_synthetic(pool, provenance, count, rep, args.seed, per_seed)
                train_x, train_y = make_train(x_real, y_real, real_ids, pool, fake_ids=selected)
                print(f"[TRAIN] fraction={fraction:g} repeat={rep+1}/{args.repeats}, "
                      f"real+synthetic ({count} per class)", flush=True)
                model = make_pipeline(args.feature_method, args.seed)
                model.fit(train_x, train_y)
                prob = model.predict_proba(x_test)[:, 1]
                stat = metrics(y_test, prob)
                delta = stat["balanced_accuracy"] - base_stats["balanced_accuracy"]
                rows.append({**common, "condition": "real_plus_synthetic",
                             "synthetic_per_class": count, "n_added": 2 * count,
                             "delta_balanced_accuracy": float(delta), **stat})
                manifests.append({"real_fraction": fraction, "repeat": rep,
                                  "condition": "real_plus_synthetic", "n_per_class": count,
                                  "synthetic_provenance_by_class": {
                                      CH_NAMES[c]: [provenance[c][int(i)] for i in selected[c]] for c in (0, 1)
                                  }})
                print(f"[TEST] Real-only BAcc={base_stats['balanced_accuracy']:.4f}; "
                      f"real+synthetic BAcc={stat['balanced_accuracy']:.4f} "
                      f"(delta={delta:+.4f})", flush=True)
                if subject_ids is not None:
                    for subj in sorted(set(subject_ids)):
                        mask = subject_ids == subj
                        if len(np.unique(y_test[mask])) == 2:
                            subject_stats = metrics(y_test[mask], prob[mask])
                            base_subject = metrics(y_test[mask], base_proba[mask])
                            subjects.append({**common, "condition": "real_plus_synthetic",
                                             "synthetic_per_class": count,
                                             "subject": int(subj),
                                             "balanced_accuracy": subject_stats["balanced_accuracy"],
                                             "accuracy": subject_stats["accuracy"],
                                             "delta_balanced_accuracy": float(subject_stats["balanced_accuracy"] - base_subject["balanced_accuracy"])})
                if args.matched_real_control and fraction < 1.0:
                    extra = []
                    for cl in (0, 1):
                        candidate = remainder[y_real[remainder] == cl]
                        if len(candidate) < count:
                            raise ValueError(f"Insufficient unused class {cl} real EEG for n={count}")
                        rng = np.random.default_rng(args.seed + 19937*rep + 17*count + 509*cl)
                        extra.append(rng.choice(candidate, size=count, replace=False))
                    extras = np.concatenate(extra)
                    x_extra, y_extra = make_train(x_real, y_real, real_ids, pool,
                                                 extra_real_ids=extras)
                    model = make_pipeline(args.feature_method, args.seed)
                    print(f"[TRAIN] real+real ({count} per class)", flush=True)
                    model.fit(x_extra, y_extra)
                    p_extra = model.predict_proba(x_test)[:, 1]
                    stat_extra = metrics(y_test, p_extra)
                    rows.append({**common, "condition": "real_plus_real",
                                 "synthetic_per_class": count, "n_added": 2 * count,
                                 "delta_balanced_accuracy": float(stat_extra["balanced_accuracy"] - base_stats["balanced_accuracy"]),
                                 **stat_extra})
                    manifests.append({"real_fraction": fraction, "repeat": rep,
                                      "condition": "real_plus_real", "n_per_class": count,
                                      "extra_real_train_indices": extras.tolist()})
    summary = summarize(rows)
    write_csv(out / "results_by_run.csv", rows)
    write_csv(out / "summary_by_condition.csv", summary)
    write_csv(out / "per_subject.csv", subjects)
    # Audit trail contains index numbers and generation seeds, not EEG content.
    (out / "selection_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    caveats = [
        "No BioDiffusion retraining; only the discriminative MI classifier is refit.",
        "Generation trained on real train sessions 01T/02T/03T; real test 04E/05E has the SAME nine subjects.",
        "The test set was already inspected in prior experiments, so this is not a new, untouched external validation.",
        "CSP and logistic regression parameters are fixed from earlier train-only CV, not optimized on real test scores.",
        "One shared synthetic pool of at most 80 per class. Subsample repetitions are NOT independent generative models.",
        "At full real train and full synthetic pool, real+synthetic is evaluated exactly once; no fabricated seed variance.",
        "Comparisons are paired with the same real training subset and the identical real test set.",
        "On sub-100% real train, synthetic generator may have trained on real EEG not present in the classifier subset. Interpret this as a data-scarcity simulation, not fully independent sample availability.",
        "Results concern the classifier and dataset protocol, not clinical or physiological realism.",
    ]
    report = {
        "purpose": "Controlled real-only vs real+conditional-synthetic EEG augmentation",
        "data_dir": str(data_dir), "synthetic_dir": str(syn_dir),
        "mode": args.mode, "generation_seeds": args.generation_seeds,
        "synthetic_samples_per_class_available": len(pool[0]),
        "samples_per_generation_seed_per_class": per_seed,
        "real_train_size": len(x_real), "real_test_size": len(x_test),
        "real_train_class_counts": np.bincount(y_real, minlength=2).tolist(),
        "real_test_class_counts": np.bincount(y_test, minlength=2).tolist(),
        "test_subject_metadata": subject_note, "feature_method": args.feature_method,
        "classifier": "StandardScaler + LogisticRegression(C=1,class_weight='balanced',solver='liblinear')",
        "feature_extraction": "Filterbank CSP (8-13,13-20,20-30,8-30Hz), 2 filters/band, fitted from training only" if args.feature_method=="csp" else "Log bandpower",
        "real_fractions": args.real_fractions,
        "synthetic_per_class": args.synthetic_per_class,
        "requested_repeats": args.repeats,
        "matched_real_control": args.matched_real_control,
        "random_seed": args.seed, "caveats": caveats,
    }
    (out / "experiment.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    figures(summary, out)
    print("\n[SUMMARY] Balanced accuracy:", flush=True)
    for row in summary:
        print(f"  real_fraction={row['real_fraction']:g}, {row['condition']}, "
              f"n_per_class={row['synthetic_per_class']}: "
              f"{row['bacc_mean']:.4f} +/- {row['bacc_std']:.4f} (runs={row['n_runs']})", flush=True)
    print(f"[DONE] {out}", flush=True)


def main(argv=None):
    try:
        run(parse_args(argv))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
