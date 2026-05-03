from __future__ import annotations

import csv
import itertools
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


# =========================================================
# Configuration
# =========================================================
STRUCTURED_ROOT = Path("dataset")
METADATA_DIR = STRUCTURED_ROOT / "metadata"

N_FOLDS = 5
RANDOM_SEED = 42

# How many negative pairs relative to positive pairs
NEGATIVE_RATIO = 1.0  # 1.0 means same number of negatives as positives

# Whether to avoid pairing two images from the exact same camera for positives
# Set False if you want all possible same-cow pairs.
PREFER_CROSS_DEVICE_POSITIVES = False

# Optional cap to avoid gigantic pair files
MAX_POSITIVE_PAIRS_PER_SPLIT = None   # e.g. 5000
MAX_NEGATIVE_PAIRS_PER_SPLIT = None   # e.g. 5000


# =========================================================
# Helpers
# =========================================================
def read_csv_rows(csv_path: Path) -> List[dict]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(csv_path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def group_rows_by_cow(rows: List[dict]) -> Dict[str, List[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[r["cow_id"]].append(r)
    return dict(out)


def make_positive_pairs(
    rows: List[dict],
    rng: random.Random,
    prefer_cross_device: bool = False,
    max_pairs: int | None = None,
) -> List[dict]:
    """
    Generate positive pairs from the same cow_id.
    """
    cow_to_rows = group_rows_by_cow(rows)
    pairs = []

    for cow_id, cow_rows in cow_to_rows.items():
        if len(cow_rows) < 2:
            continue

        all_pairs = list(itertools.combinations(cow_rows, 2))

        if prefer_cross_device:
            cross_device = [
                (a, b) for a, b in all_pairs
                if a["camera"] != b["camera"]
            ]
            chosen = cross_device if cross_device else all_pairs
        else:
            chosen = all_pairs

        for a, b in chosen:
            pairs.append(build_pair_row(a, b, label=1))

    rng.shuffle(pairs)

    if max_pairs is not None:
        pairs = pairs[:max_pairs]

    return pairs


def make_negative_pairs(
    rows: List[dict],
    target_count: int,
    rng: random.Random,
    max_pairs: int | None = None,
) -> List[dict]:
    """
    Generate negative pairs from different cow IDs.

    We sample randomly to control file size.
    """
    cow_to_rows = group_rows_by_cow(rows)
    cow_ids = sorted(cow_to_rows.keys())

    if len(cow_ids) < 2:
        return []

    negatives = []
    seen = set()

    max_target = target_count
    if max_pairs is not None:
        max_target = min(max_target, max_pairs)

    attempts = 0
    max_attempts = max(1000, max_target * 50)

    while len(negatives) < max_target and attempts < max_attempts:
        attempts += 1

        cow_a, cow_b = rng.sample(cow_ids, 2)
        row_a = rng.choice(cow_to_rows[cow_a])
        row_b = rng.choice(cow_to_rows[cow_b])

        # canonical ordering to avoid duplicates like (a,b) and (b,a)
        p1 = row_a["image_path"]
        p2 = row_b["image_path"]
        key = tuple(sorted((p1, p2)))

        if key in seen:
            continue
        seen.add(key)

        negatives.append(build_pair_row(row_a, row_b, label=0))

    return negatives


def build_pair_row(a: dict, b: dict, label: int) -> dict:
    """
    Create a pair row with useful metadata for later analysis.
    """
    view_pair = f'{a["view"]}-{b["view"]}'
    camera_pair = "+".join(sorted([a["camera"], b["camera"]]))

    return {
        "img1": a["image_path"],
        "img2": b["image_path"],
        "label": label,
        "cow_id_1": a["cow_id"],
        "cow_id_2": b["cow_id"],
        "camera_1": a["camera"],
        "camera_2": b["camera"],
        "view_1": a["view"],
        "view_2": b["view"],
        "camera_pair": camera_pair,
        "view_pair": view_pair,
        "same_camera": int(a["camera"] == b["camera"]),
    }


def summarize_pairs(name: str, pairs: List[dict]) -> None:
    pos = sum(1 for p in pairs if int(p["label"]) == 1)
    neg = sum(1 for p in pairs if int(p["label"]) == 0)
    print(f"  {name}: {len(pairs)} pairs ({pos} positive, {neg} negative)")


def create_pairs_for_split(
    split_csv: Path,
    output_csv: Path,
    rng_seed: int,
) -> None:
    rng = random.Random(rng_seed)

    rows = read_csv_rows(split_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {split_csv}")

    # positives
    positives = make_positive_pairs(
        rows=rows,
        rng=rng,
        prefer_cross_device=PREFER_CROSS_DEVICE_POSITIVES,
        max_pairs=MAX_POSITIVE_PAIRS_PER_SPLIT,
    )

    # negatives
    target_negatives = int(round(len(positives) * NEGATIVE_RATIO))
    negatives = make_negative_pairs(
        rows=rows,
        target_count=target_negatives,
        rng=rng,
        max_pairs=MAX_NEGATIVE_PAIRS_PER_SPLIT,
    )

    pairs = positives + negatives
    rng.shuffle(pairs)

    if not pairs:
        raise RuntimeError(f"No pairs could be generated for {split_csv}")

    fieldnames = [
        "img1",
        "img2",
        "label",
        "cow_id_1",
        "cow_id_2",
        "camera_1",
        "camera_2",
        "view_1",
        "view_2",
        "camera_pair",
        "view_pair",
        "same_camera",
    ]
    write_csv_rows(output_csv, pairs, fieldnames)


# =========================================================
# Main
# =========================================================
def main() -> None:
    print("Generating val_pairs.csv and test_pairs.csv ...")

    for fold_idx in range(N_FOLDS):
        fold_dir = METADATA_DIR / f"fold-{fold_idx}"
        val_csv = fold_dir / "val.csv"
        test_csv = fold_dir / "test.csv"

        if not val_csv.exists():
            print(f"Skipping fold-{fold_idx}: missing {val_csv}")
            continue
        if not test_csv.exists():
            print(f"Skipping fold-{fold_idx}: missing {test_csv}")
            continue

        val_pairs_csv = fold_dir / "val_pairs.csv"
        test_pairs_csv = fold_dir / "test_pairs.csv"

        create_pairs_for_split(
            split_csv=val_csv,
            output_csv=val_pairs_csv,
            rng_seed=RANDOM_SEED + fold_idx * 10 + 1,
        )
        create_pairs_for_split(
            split_csv=test_csv,
            output_csv=test_pairs_csv,
            rng_seed=RANDOM_SEED + fold_idx * 10 + 2,
        )

        val_pairs = read_csv_rows(val_pairs_csv)
        test_pairs = read_csv_rows(test_pairs_csv)

        print(f"\nfold-{fold_idx}")
        summarize_pairs("val_pairs", val_pairs)
        summarize_pairs("test_pairs", test_pairs)

    print("\nDone.")


if __name__ == "__main__":
    main()