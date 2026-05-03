from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Optional


# =========================================================
# Configuration
# =========================================================
RAW_ROOT = Path("raw_data")
OUTPUT_ROOT = Path("dataset")

# Top-level folders to scan
CAMERA_FOLDERS = {
    "PhotoCow_Fuji": "fuji",
    "PhotoCow_Huawei": "huawei",
    "PhotoCow_iPhone": "iphone",
}

# Allowed image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif", ".tif", ".tiff"}


# =========================================================
# Helpers
# =========================================================
def sanitize_identity_name(name: str) -> str:
    """
    Convert raw cow folder names into filesystem-safe folder names.
    Keeps meaning while normalizing spaces and slashes.
    """
    name = name.strip()
    name = name.replace(" ", "_")
    name = name.replace("/", "-")
    name = name.replace("\\", "-")
    return name


def infer_view(filename: str) -> str:
    """
    Infer view from filename prefix.
    F_* -> front
    S_* -> side
    otherwise -> unknown
    """
    upper_name = filename.upper()
    if upper_name.startswith("F_"):
        return "front"
    if upper_name.startswith("S_"):
        return "side"
    return "unknown"


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def safe_copy(src: Path, dst: Path) -> None:
    """
    Copy file while preserving metadata. Create parent folders if needed.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def unique_destination(dst: Path) -> Path:
    """
    Avoid overwriting files if the same target name already exists.
    Adds _01, _02, ... before extension.
    """
    if not dst.exists():
        return dst

    stem = dst.stem
    suffix = dst.suffix
    parent = dst.parent

    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter:02d}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


# =========================================================
# Main structuring logic
# =========================================================
def restructure_dataset(raw_root: Path, output_root: Path) -> None:
    """
    Copy raw dataset into a structured identity-first layout:

    datasets_structured/
      images/
        <cow_id>/
          <camera>/
            <copied images>
      metadata/
        images.csv

    The original dataset is not modified.
    """
    images_root = output_root / "images"
    metadata_root = output_root / "metadata"
    metadata_root.mkdir(parents=True, exist_ok=True)

    csv_path = metadata_root / "images.csv"

    rows_written = 0
    missing_camera_roots = []

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "cow_id",
                "view",
                "camera",
                "original_camera_folder",
                "original_identity_folder",
                "original_filename",
                "original_full_path",
            ],
        )
        writer.writeheader()

        for raw_camera_folder, camera_name in CAMERA_FOLDERS.items():
            camera_root = raw_root / raw_camera_folder

            if not camera_root.exists():
                missing_camera_roots.append(str(camera_root))
                continue

            # Each direct child folder is assumed to be one cow identity folder
            for identity_dir in sorted(camera_root.iterdir()):
                if not identity_dir.is_dir():
                    continue

                raw_identity = identity_dir.name
                cow_id = sanitize_identity_name(raw_identity)

                for file_path in sorted(identity_dir.iterdir()):
                    if not is_image_file(file_path):
                        continue

                    view = infer_view(file_path.name)

                    # New filename keeps camera + original filename for traceability
                    new_name = f"{camera_name}_{file_path.name}"
                    dst = images_root / cow_id / camera_name / new_name
                    dst = unique_destination(dst)

                    safe_copy(file_path, dst)

                    writer.writerow(
                        {
                            "image_path": str(dst.as_posix()),
                            "cow_id": cow_id,
                            "view": view,
                            "camera": camera_name,
                            "original_camera_folder": raw_camera_folder,
                            "original_identity_folder": raw_identity,
                            "original_filename": file_path.name,
                            "original_full_path": str(file_path.resolve().as_posix()),
                        }
                    )
                    rows_written += 1

    print(f"Done. Copied {rows_written} images.")
    print(f"Structured dataset written to: {output_root.resolve()}")
    print(f"Metadata CSV written to: {csv_path.resolve()}")

    if missing_camera_roots:
        print("\nWarning: these camera folders were not found:")
        for p in missing_camera_roots:
            print(f"  - {p}")


# =========================================================
# Run
# =========================================================
if __name__ == "__main__":
    restructure_dataset(RAW_ROOT, OUTPUT_ROOT)