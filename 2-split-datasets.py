from __future__ import annotations

import csv
import random
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List

from sklearn.model_selection import StratifiedGroupKFold


# =========================================================
# Configuration
# =========================================================
STRUCTURED_ROOT = Path("dataset")
METADATA_DIR = STRUCTURED_ROOT / "metadata"
IMAGES_CSV = METADATA_DIR / "images.csv"

N_FOLDS = 5
RANDOM_SEED = 42
FRONT_ONLY = True


# =========================================================
# Helpers
# =========================================================
def read_csv_rows(csv_path: Path) -> List[dict]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(csv_path: Path, rows: List[dict], fieldnames: List[str]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_list(path: Path, items: List[str]):
    with path.open("w", encoding="utf-8") as f:
        for x in items:
            f.write(f"{x}\n")


def get_device_signature(rows: List[dict]) -> str:
    devices = sorted({r["camera"] for r in rows})
    return "+".join(devices)


# =========================================================
# Main
# =========================================================
def main():
    rows = read_csv_rows(IMAGES_CSV)

    # --- Filter: front only ---
    if FRONT_ONLY:
        rows = [r for r in rows if r["view"] == "front"]

    if not rows:
        raise RuntimeError("No data after filtering.")

    # --- Group by cow ---
    cow_to_rows = defaultdict(list)
    for r in rows:
        cow_to_rows[r["cow_id"]].append(r)

    cow_ids = sorted(cow_to_rows.keys())

    # --- Build stratification label (device signature per cow) ---
    cow_to_signature: Dict[str, str] = {
        cow_id: get_device_signature(cow_to_rows[cow_id])
        for cow_id in cow_ids
    }

    # Encode signatures as labels
    signature_list = [cow_to_signature[cow_id] for cow_id in cow_ids]

    # --- Prepare arrays for sklearn ---
    # X is dummy (not used), y = signature, groups = cow_id
    X = list(range(len(cow_ids)))
    y = signature_list
    groups = cow_ids

    sgkf = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    print(f"Total identities: {len(cow_ids)}")
    print(f"Using {N_FOLDS}-fold cross-validation")

    # =========================================================
    # Generate folds
    # =========================================================
    for fold_idx, (train_val_idx, test_idx) in enumerate(sgkf.split(X, y, groups)):
        fold_dir = METADATA_DIR / f"fold-{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # --- IDs ---
        train_val_ids = [cow_ids[i] for i in train_val_idx]
        test_ids = [cow_ids[i] for i in test_idx]

        # --- Split train_val into train/val (simple split) ---
        random.seed(RANDOM_SEED + fold_idx)
        shuffled = train_val_ids[:]
        random.shuffle(shuffled)

        val_size = max(1, int(0.15 * len(shuffled)))
        val_ids = shuffled[:val_size]
        train_ids = shuffled[val_size:]

        train_set = set(train_ids)
        val_set = set(val_ids)
        test_set = set(test_ids)

        # --- Assign rows ---
        train_rows, val_rows, test_rows = [], [], []

        for r in rows:
            cid = r["cow_id"]

            if cid in train_set:
                split = "train"
                out = train_rows
            elif cid in val_set:
                split = "val"
                out = val_rows
            elif cid in test_set:
                split = "test"
                out = test_rows
            else:
                raise RuntimeError("ID not found in any split")

            row = dict(r)
            row["split"] = split
            out.append(row)

        fieldnames = list(train_rows[0].keys()) if train_rows else list(rows[0].keys()) + ["split"]

        # --- Save ---
        write_csv(fold_dir / "train.csv", train_rows, fieldnames)
        write_csv(fold_dir / "val.csv", val_rows, fieldnames)
        write_csv(fold_dir / "test.csv", test_rows, fieldnames)

        write_list(fold_dir / "train_ids.txt", sorted(train_ids))
        write_list(fold_dir / "val_ids.txt", sorted(val_ids))
        write_list(fold_dir / "test_ids.txt", sorted(test_ids))

        # --- Summary ---
        def summarize(name, rws):
            ids = {r["cow_id"] for r in rws}
            devices = Counter(r["camera"] for r in rws)
            print(f"  {name}: {len(ids)} cows, {len(rws)} images, devices={dict(devices)}")

        print(f"\nFold {fold_idx}")
        summarize("TRAIN", train_rows)
        summarize("VAL", val_rows)
        summarize("TEST", test_rows)

    print("\nDone.")


if __name__ == "__main__":
    main()