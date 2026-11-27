
from pathlib import Path
import numpy as np

base = Path("results")

old_dir = base / "eeg_zscore_ddpm_1000" / "cls_free"
new_dir = base / "label_original_regression" / "cls_free"

for cls in ["left_hand", "right_hand"]:
    old_path = old_dir / cls / "generated.npy"
    new_path = new_dir / cls / "generated.npy"

    old = np.load(old_path)
    new = np.load(new_path)

    print(f"\nClasse: {cls}")
    print("Dimensioni:", old.shape, new.shape)

    if old.shape != new.shape:
        print("ERRORE: dimensioni diverse")
        continue

    print("Differenza massima:",
          np.max(np.abs(old - new)))

    print("Errore medio:",
          np.mean(np.abs(old - new)))

    print("Identici:",
          np.array_equal(old, new))

    print("Coincidono entro tolleranza:",
          np.allclose(old, new, rtol=1e-5, atol=1e-5))

    for filename in ["labels.npy", "test_indices.npy"]:
        a = np.load(old_dir / cls / filename)
        b = np.load(new_dir / cls / filename)
        print(f"{filename} coincide:", np.array_equal(a, b))
