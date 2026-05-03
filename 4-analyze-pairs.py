from pathlib import Path
import csv
from collections import Counter, defaultdict


# =========================================================
# Config
# =========================================================
METADATA_DIR = Path("dataset/metadata")
N_FOLDS = 5


# =========================================================
# Helpers
# =========================================================
def read_csv(path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analyze_pairs(rows):
    stats = {}

    # Basic counts
    stats["total"] = len(rows)
    stats["positive"] = sum(1 for r in rows if int(r["label"]) == 1)
    stats["negative"] = sum(1 for r in rows if int(r["label"]) == 0)

    # Same vs cross device
    stats["same_camera"] = sum(1 for r in rows if int(r["same_camera"]) == 1)
    stats["cross_camera"] = sum(1 for r in rows if int(r["same_camera"]) == 0)

    # Breakdown by label + camera relation
    combo_counter = Counter(
        (r["label"], r["same_camera"]) for r in rows
    )

    # Camera pair distribution
    camera_pair_counter = Counter(r["camera_pair"] for r in rows)

    return stats, combo_counter, camera_pair_counter


def print_stats(name, stats, combo_counter, camera_pair_counter):
    print(f"\n{name}")
    print("=" * 50)

    total = stats["total"]
    print(f"Total pairs: {total}")
    print(f"Positive: {stats['positive']} ({stats['positive']/total:.2%})")
    print(f"Negative: {stats['negative']} ({stats['negative']/total:.2%})")

    print("\nCamera relation:")
    print(f"  Same camera : {stats['same_camera']} ({stats['same_camera']/total:.2%})")
    print(f"  Cross camera: {stats['cross_camera']} ({stats['cross_camera']/total:.2%})")

    print("\nLabel x Camera relation:")
    print("  (label, same_camera)")
    for k, v in combo_counter.items():
        print(f"    {k}: {v}")

    print("\nTop camera pairs:")
    for pair, count in camera_pair_counter.most_common(10):
        print(f"  {pair}: {count}")


# =========================================================
# Main
# =========================================================
def main():
    print("Analyzing pair distributions...")

    for fold_idx in range(N_FOLDS):
        fold_dir = METADATA_DIR / f"fold-{fold_idx}"

        val_path = fold_dir / "val_pairs.csv"
        test_path = fold_dir / "test_pairs.csv"

        if not val_path.exists() or not test_path.exists():
            print(f"\nSkipping fold-{fold_idx} (missing files)")
            continue

        val_rows = read_csv(val_path)
        test_rows = read_csv(test_path)

        val_stats, val_combo, val_camera = analyze_pairs(val_rows)
        test_stats, test_combo, test_camera = analyze_pairs(test_rows)

        print(f"\n================ FOLD {fold_idx} ================")
        print_stats("VAL", val_stats, val_combo, val_camera)
        print_stats("TEST", test_stats, test_combo, test_camera)


if __name__ == "__main__":
    main()