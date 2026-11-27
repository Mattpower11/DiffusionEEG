from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, recall_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
NAMES = {0: "left_hand", 1: "right_hand"}
CHANNELS = ("C3", "Cz", "C4")
BANDS = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0), (8.0, 30.0))
FS = 250.0


def load_split(data_dir: Path, split: str):
    folder = data_dir / split
    px, py = folder / "X.npy", folder / "y.npy"
    if not px.is_file() or not py.is_file():
        raise FileNotFoundError(f"Dataset {split} non trovato: servono {px} e {py}")
    x = np.load(px, allow_pickle=False)
    y = np.load(py, allow_pickle=False).reshape(-1)
    if x.ndim != 3 or x.shape[1:] != (3, 500) or y.shape != (len(x),):
        raise ValueError(f"Dimensioni non valide in {split}: X={x.shape}, y={y.shape}")
    if not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
        raise ValueError(f"Valori non finiti o etichette diverse da 0/1 in {split}")
    if len(np.unique(y)) != 2:
        raise ValueError(f"Nel dataset {split} manca una delle due classi")
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int64)


def load_train_groups(data_dir: Path, n: int):
    path = data_dir / "train" / "metadata.json"
    if not path.is_file():
        return None, "metadata train assente: CV stratificata per epoch (potenziale sovrastima)"
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"metadata train inatteso: {path}")
    counts = [int(entry["n_epochs"]) for entry in entries]
    if sum(counts) != n:
        raise ValueError("La somma degli n_epochs nel metadata.json non coincide con train/X.npy. "
                         "Non e' sicuro costruire i gruppi per CV.")
    groups = np.concatenate([np.repeat(idx, count) for idx, count in enumerate(counts)])
    return groups, "GroupKFold per registrazione GDF (assunto ordine concatenazione metadata)"


def validate_eeg(x: np.ndarray, description: str):
    if x.ndim != 3 or x.shape[1:] != (3, 500) or not len(x):
        raise ValueError(f"Shape errata per {description}: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"NaN/Inf in {description}")
    return np.asarray(x, dtype=np.float32)


def bandpass(x: np.ndarray, band: tuple[float, float]):
    sos = butter(4, band, btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float64, copy=False)


class LogBandpowerFeatures(BaseEstimator, TransformerMixin):
    """Log-varianza per C3/Cz/C4 e contrasto C3-C4, in quattro bande MI."""
    def fit(self, x, y=None):
        return self

    def transform(self, x):
        features = []
        for band in BANDS:
            b = bandpass(x, band)
            logvar = np.log(np.var(b, axis=-1) + 1e-12)
            contrast = logvar[:, 0] - logvar[:, 2]
            features.append(np.column_stack((logvar, contrast)))
        return np.concatenate(features, axis=1)


class FilterbankCSPFeatures(BaseEstimator, TransformerMixin):
    """CSP con 2 filtri per banda, stimato esclusivamente sui dati di training."""
    def fit(self, x, y):
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("CSP richiede entrambe le classi")
        self.filters_ = []
        for band in BANDS:
            b = bandpass(x, band)
            cov = np.einsum("nct,ndt->ncd", b, b, optimize=True) / (b.shape[-1] - 1)
            # Covarianze per trial normalizzate per traccia, per limitare
            # il peso di singole epoche con ampiezza particolarmente elevata.
            trace = np.trace(cov, axis1=1, axis2=2)
            cov = cov / np.maximum(trace[:, None, None], 1e-12)
            c0, c1 = cov[y == 0].mean(axis=0), cov[y == 1].mean(axis=0)
            reg = np.eye(3) * 1e-5
            _, vec = eigh(c1 + reg, c0 + c1 + 2 * reg)
            self.filters_.append(vec[:, [0, -1]])
        return self

    def transform(self, x):
        if not hasattr(self, "filters_"):
            raise ValueError("CSP non ancora addestrato")
        all_features = []
        for band, w in zip(BANDS, self.filters_):
            b = bandpass(x, band)
            transformed = np.einsum("cf,nct->nft", w, b, optimize=True)
            all_features.append(np.log(np.var(transformed, axis=-1) + 1e-12))
        return np.concatenate(all_features, axis=1)


def make_pipeline(name: str, random_state: int):
    extractor = LogBandpowerFeatures() if name == "bandpower" else FilterbankCSPFeatures()
    return Pipeline([
        ("features", extractor),
        ("standard_scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, class_weight="balanced",
                                          solver="liblinear", max_iter=2000,
                                          random_state=random_state)),
    ])


def cv_select(x, y, groups, folds: int, method: str, random_state: int):
    methods = [method] if method != "auto" else ["bandpower", "csp"]
    if groups is not None:
        if folds > len(np.unique(groups)):
            raise ValueError("CV folds > numero registrazioni")
        splitter = GroupKFold(n_splits=folds)
        splits = list(splitter.split(x, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        splits = list(splitter.split(x, y))
    rows = []
    for name in methods:
        for i, (tr, va) in enumerate(splits, start=1):
            if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
                raise ValueError(f"CV fold {i} non contiene entrambe le classi")
            model = make_pipeline(name, random_state)
            model.fit(x[tr], y[tr])
            pred = model.predict(x[va])
            score = float(balanced_accuracy_score(y[va], pred))
            rows.append({"method": name, "fold": i,
                         "balanced_accuracy": score, "n_train": len(tr), "n_valid": len(va)})
            print(f"[CV] {name}, fold={i}/{folds}, balanced_accuracy={score:.4f}", flush=True)
    averages = {name: float(np.mean([r["balanced_accuracy"] for r in rows if r["method"] == name]))
                for name in methods}
    selected = max(methods, key=lambda name: averages[name])
    return selected, averages, rows


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def metrics(y, pred, prob):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "recall_left": float(recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)[0]),
        "recall_right": float(recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)[1]),
        "predicted_right_fraction": float(np.mean(pred == 1)),
        "p_right_for_requested_left": float(np.mean(prob[y == 0])) if (y == 0).any() else None,
        "p_right_for_requested_right": float(np.mean(prob[y == 1])) if (y == 1).any() else None,
        "p_right_gap_right_minus_left": float(np.mean(prob[y == 1]) - np.mean(prob[y == 0]))
        if (y == 0).any() and (y == 1).any() else None,
        "confusion_matrix": cm.tolist(),
    }


def perm_p_value(y: np.ndarray, pred: np.ndarray, repeats: int, seed: int) -> float:
    """Controllo esplorativo: etichette sintetiche permutate, predizioni congelate."""
    if repeats <= 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    score = balanced_accuracy_score(y, pred)
    exceedances = 0
    for _ in range(repeats):
        shuffled = rng.permutation(y)
        exceedances += int(balanced_accuracy_score(shuffled, pred) >= score - 1e-12)
    return float((exceedances + 1) / (repeats + 1))


def plot_confusions(matrices: dict, output: Path):
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 3.9), squeeze=False)
    for ax, (name, cm) in zip(axes.flat, matrices.items()):
        m = np.asarray(cm, dtype=int)
        ax.imshow(m, cmap="Blues")
        for (i, j), value in np.ndenumerate(m):
            ax.text(j, i, str(value), ha="center", va="center")
        ax.set_xticks([0, 1], ["Left", "Right"])
        ax.set_yticks([0, 1], ["Left", "Right"])
        ax.set_xlabel("Predetta")
        ax.set_ylabel("Richiesta / reale")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_by_seed(rows: list[dict], output: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mode in sorted({r["mode"] for r in rows}):
        subset = sorted((r for r in rows if r["mode"] == mode), key=lambda d: d["seed"])
        ax.plot([r["seed"] for r in subset], [r["balanced_accuracy"] for r in subset],
                marker="o", label=mode)
    ax.axhline(0.5, linestyle="--", linewidth=1, label="casuale (0.5)")
    ax.set_xlabel("Seed generativo")
    ax.set_ylabel("Balanced Accuracy (TRTS)")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Verifica fedelta' classi MI: train real, test real e synthetic")
    p.add_argument("--data-dir", type=Path,
                   default=PROJECT_ROOT / "datasets" / "processed_BCICIV_2b_gdf")
    p.add_argument("--results-dir", type=Path,
                   default=SRC_ROOT / "results" / "eeg_ddpm_quality_validation")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--modes", nargs="+", choices=["original", "baseline_1_step"],
                   default=["original", "baseline_1_step"])
    p.add_argument("--feature-method", choices=["auto", "bandpower", "csp"], default="auto")
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--real-bacc-warning-threshold", type=float, default=0.60)
    return p.parse_args()


def run(args):
    if args.cv_folds < 2:
        raise ValueError("Servono almeno 2 fold di cross-validation")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seed ripetuti in --seeds")
    results_dir = args.results_dir.resolve()
    data_dir = args.data_dir.resolve()
    out = (args.output_dir or (results_dir / "mi_class_fidelity")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("[DATA] Caricamento EEG reali train/test...", flush=True)
    xtrain, ytrain = load_split(data_dir, "train")
    xtest, ytest = load_split(data_dir, "test")
    groups, group_description = load_train_groups(data_dir, len(xtrain))
    print(f"[DATA] train={xtrain.shape}, test={xtest.shape}; CV={group_description}", flush=True)

    print("[CV] Selezione classificatore su dati SOLO di training...", flush=True)
    chosen, cv_means, cv_rows = cv_select(xtrain, ytrain, groups, args.cv_folds,
                                          args.feature_method, args.seed)
    write_csv(out / "cv_selection.csv", cv_rows)
    print(f"[TRAIN] Metodo selezionato: {chosen} (CV={cv_means[chosen]:.4f})", flush=True)
    model = make_pipeline(chosen, args.seed)
    model.fit(xtrain, ytrain)

    real_prob = model.predict_proba(xtest)[:, 1]
    real_pred = np.asarray(real_prob >= 0.5, dtype=np.int64)
    real_stats = metrics(ytest, real_pred, real_prob)
    print(f"[REAL TEST] balanced_accuracy={real_stats['balanced_accuracy']:.4f}, "
          f"recall_left={real_stats['recall_left']:.4f}, "
          f"recall_right={real_stats['recall_right']:.4f}", flush=True)

    synthetic_by_seed = []
    synthetic_pred_rows = []
    synthetic_aggregated = []
    matrices = {"Test reale": real_stats["confusion_matrix"]}
    for mode in args.modes:
        all_signals, all_labels = [], []
        for gen_seed in args.seeds:
            signals = []
            labels = []
            for label in (0, 1):
                file = results_dir / f"seed_{gen_seed}" / NAMES[label] / f"{mode}.npy"
                if not file.exists():
                    raise FileNotFoundError(f"Manca il segnale sintetico: {file}")
                arr = validate_eeg(np.load(file, allow_pickle=False), str(file))
                signals.append(arr)
                labels.append(np.full(len(arr), label, dtype=np.int64))
            x = np.concatenate(signals, axis=0)
            y = np.concatenate(labels)
            if len(signals[0]) != len(signals[1]):
                raise ValueError("I segnali sintetici delle due classi non sono bilanciati")
            prob = model.predict_proba(x)[:, 1]
            pred = (prob >= 0.5).astype(np.int64)
            stat = metrics(y, pred, prob)
            synthetic_by_seed.append({"mode": mode, "seed": gen_seed,
                                      **{k: v for k, v in stat.items() if k != "confusion_matrix"}})
            for i in range(len(y)):
                synthetic_pred_rows.append({"mode": mode, "generation_seed": gen_seed,
                                            "index_in_seed": i if y[i] == 0 else i - len(signals[0]),
                                            "requested_class": int(y[i]),
                                            "predicted_class": int(pred[i]),
                                            "p_right": float(prob[i])})
            all_signals.append(x)
            all_labels.append(y)
            print(f"[SYN] mode={mode}, seed={gen_seed}, balanced_accuracy={stat['balanced_accuracy']:.4f}",
                  flush=True)
        xall, yall = np.concatenate(all_signals), np.concatenate(all_labels)
        p_all = model.predict_proba(xall)[:, 1]
        pred_all = (p_all >= 0.5).astype(np.int64)
        stat_all = metrics(yall, pred_all, p_all)
        by_seed = [r["balanced_accuracy"] for r in synthetic_by_seed if r["mode"] == mode]
        stat_all["mode"] = mode
        stat_all["bacc_mean_across_generation_seeds"] = float(np.mean(by_seed))
        stat_all["bacc_std_across_generation_seeds"] = float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else 0.0
        stat_all["label_permutation_p_exploratory"] = perm_p_value(
            yall, pred_all, args.permutations, args.seed)
        matrices[mode] = stat_all["confusion_matrix"]
        synthetic_aggregated.append(stat_all)

    write_csv(out / "synthetic_by_seed.csv", synthetic_by_seed)
    write_csv(out / "synthetic_summary.csv", [
        {k: v for k, v in stat.items() if k != "confusion_matrix"}
        for stat in synthetic_aggregated
    ])
    write_csv(out / "synthetic_predictions.csv", synthetic_pred_rows)
    write_csv(out / "real_test_summary.csv", [
        {k: v for k, v in real_stats.items() if k != "confusion_matrix"}
    ])
    plot_confusions(matrices, out / "confusion_matrices.png")
    plot_by_seed(synthetic_by_seed, out / "balanced_accuracy_by_seed.png")
    warnings = []
    if real_stats["balanced_accuracy"] < args.real_bacc_warning_threshold:
        warnings.append("Classificatore debole sul test reale: non interpretare la performance sintetica "
                        "come prova di fedelta' alle classi. La soglia e' euristica, non un test statistico.")
    if abs(real_stats["recall_left"] - real_stats["recall_right"]) > 0.20:
        warnings.append("Recall reali sbilanciati: esaminare la matrice di confusione prima di "
                        "interpretare le predizioni sintetiche.")
    report = {
        "purpose": "Train on Real, Test on Synthetic (TRTS): fedelta' etichette MI",
        "real_training_size": int(len(xtrain)),
        "real_test_size": int(len(xtest)),
        "real_train_class_counts": np.bincount(ytrain, minlength=2).tolist(),
        "real_test_class_counts": np.bincount(ytest, minlength=2).tolist(),
        "sampling_rate_hz": FS, "channels": list(CHANNELS),
        "input_shape": "N,3,500", "input_scale": "EEG Z-score, nessuna ulteriore normalizzazione",
        "features": "log band power C3/Cz/C4 e contrasto; oppure CSP filterbank 8-30 Hz",
        "feature_bands_hz": [list(b) for b in BANDS],
        "selection_only_on_real_training": cv_means,
        "selected_features": chosen, "cross_validation": group_description,
        "random_seed": args.seed, "generation_seeds": args.seeds,
        "modes": args.modes, "real_test": real_stats,
        "synthetic": synthetic_aggregated,
        "warnings": warnings,
        "caveats": [
            "Il classificatore usa EEG da piu' soggetti, senza condizionamento sul soggetto. "
            "Se il test reale e' vicino al caso, il test sintetico non e' informativo.",
            "L'accuracy sintetica misura la coerenza con le etichette riconosciute da questo "
            "classificatore, non dimostra la fedelta' fisiologica o clinica.",
            "Le simulazioni original/baseline condividono il rumore nei seed; il confronto e' appaiato.",
            "Il test set reale non e' usato per addestramento o selezione delle feature.",
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Risultati salvati in {out}", flush=True)
    if warnings:
        for message in warnings:
            print(f"[WARNING] {message}", flush=True)


if __name__ == "__main__":
    run(parse_args())
