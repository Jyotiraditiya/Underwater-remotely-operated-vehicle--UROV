from pathlib import Path
from collections import Counter
import json
import random
import shutil

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "yolo_dataset"
OUTPUT = ROOT / "experiments" / "minority_balance"

SEED = 42
# Keep the exposure target reachable for the rarest classes without letting a
# small handful of source images dominate training. The old 250/3 settings left
# clothing, wrappers, and cups below target by 103, 55, and 181 images.
TARGET_IMAGES_PER_CLASS = 150
MAX_APPEARANCES_PER_IMAGE = 8

CLASS_NAMES = [
    "rov",
    "plant",
    "animal_fish",
    "animal_starfish",
    "animal_shells",
    "animal_crab",
    "animal_eel",
    "animal_etc",
    "trash_clothing",
    "trash_pipe",
    "trash_bottle",
    "trash_bag",
    "trash_snack_wrapper",
    "trash_can",
    "trash_cup",
    "trash_container",
    "trash_unknown_instance",
    "trash_branch",
    "trash_wreckage",
    "trash_tarp",
    "trash_rope",
    "trash_net",
]

NUM_CLASSES = len(CLASS_NAMES)
random.seed(SEED)


def read_image_classes(label_path):
    classes = set()

    for line in label_path.read_text().splitlines():
        fields = line.split()

        if not fields:
            continue

        if len(fields) != 5:
            raise ValueError(
                f"Invalid YOLO label format: {label_path}: {line}"
            )

        class_id = int(fields[0])

        if not 0 <= class_id < NUM_CLASSES:
            raise ValueError(
                f"Invalid class ID {class_id} in {label_path}"
            )

        classes.add(class_id)

    return classes


def clear_output_directory():
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            folder = OUTPUT / split / kind

            if folder.exists():
                shutil.rmtree(folder)

            folder.mkdir(parents=True, exist_ok=True)

    # Ultralytics caches label paths and counts. The new exposure list has
    # different filenames and must not reuse the previous experiment's cache.
    for split in ("train", "val"):
        cache = OUTPUT / split / "labels.cache"
        if cache.exists():
            cache.unlink()


def link_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() or destination.is_symlink():
        destination.unlink()

    destination.symlink_to(source.resolve())


def main():
    train_label_dir = SOURCE / "train" / "labels"
    train_image_dir = SOURCE / "train" / "images"
    val_label_dir = SOURCE / "val" / "labels"
    val_image_dir = SOURCE / "val" / "images"

    for folder in (
        train_label_dir,
        train_image_dir,
        val_label_dir,
        val_image_dir,
    ):
        if not folder.is_dir():
            raise FileNotFoundError(f"Required folder not found: {folder}")

    train_records = []
    train_object_counts = Counter()
    train_image_counts = Counter()
    val_object_counts = Counter()
    val_image_counts = Counter()

    # Validate original labels and establish image-level counts.
    for label_path in sorted(train_label_dir.glob("*.txt")):
        image_path = train_image_dir / f"{label_path.stem}.jpg"

        if not image_path.is_file():
            raise FileNotFoundError(f"Matching image missing: {image_path}")

        classes = read_image_classes(label_path)

        for class_id in classes:
            train_image_counts[class_id] += 1

        for line in label_path.read_text().splitlines():
            if line.strip():
                train_object_counts[int(line.split()[0])] += 1

        train_records.append({
            "stem": label_path.stem,
            "classes": sorted(classes),
            "label": label_path,
            "image": image_path,
            "appearances": 1,
        })

    # Confirm validation data is readable and count its classes.
    val_records = []

    for label_path in sorted(val_label_dir.glob("*.txt")):
        image_path = val_image_dir / f"{label_path.stem}.jpg"

        if not image_path.is_file():
            raise FileNotFoundError(f"Matching validation image missing: {image_path}")

        classes = read_image_classes(label_path)

        for class_id in classes:
            val_image_counts[class_id] += 1

        for line in label_path.read_text().splitlines():
            if line.strip():
                val_object_counts[int(line.split()[0])] += 1

        val_records.append({
            "stem": label_path.stem,
            "classes": sorted(classes),
            "label": label_path,
            "image": image_path,
        })

    if not train_records or not val_records:
        raise RuntimeError("Training or validation set is empty.")

    # Reject filename overlap between train and validation.
    train_stems = {record["stem"] for record in train_records}
    val_stems = {record["stem"] for record in val_records}
    overlap = train_stems & val_stems

    if overlap:
        raise RuntimeError(
            f"Train/validation filename overlap detected: {len(overlap)}"
        )

    # Multi-label-aware greedy oversampling.
    # Each extra appearance helps every class present in that image.
    deficits = {
        class_id: max(
            0,
            TARGET_IMAGES_PER_CLASS - train_image_counts[class_id]
        )
        for class_id in range(NUM_CLASSES)
    }

    while any(value > 0 for value in deficits.values()):
        candidates = []

        for index, record in enumerate(train_records):
            if record["appearances"] >= MAX_APPEARANCES_PER_IMAGE:
                continue

            gain = sum(
                min(deficits[class_id], 1)
                for class_id in record["classes"]
            )

            if gain > 0:
                candidates.append((gain, random.random(), index))

        if not candidates:
            break

        candidates.sort(reverse=True)
        best_gain = candidates[0][0]

        # Randomize among equal-gain candidates for reproducibility.
        best_candidates = [
            item for item in candidates if item[0] == best_gain
        ]
        _, _, selected_index = random.choice(best_candidates)

        selected = train_records[selected_index]
        selected["appearances"] += 1

        for class_id in selected["classes"]:
            if deficits[class_id] > 0:
                deficits[class_id] -= 1

    clear_output_directory()

    # Link each original training image and label once.
    for record in train_records:
        image_destination = OUTPUT / "train" / "images" / record["image"].name
        label_destination = OUTPUT / "train" / "labels" / record["label"].name

        link_file(record["image"], image_destination)
        link_file(record["label"], label_destination)

    # Add controlled extra appearances with distinct filenames.
    # Images and labels still point to the same original content.
    for record in train_records:
        extra_count = record["appearances"] - 1

        for copy_index in range(1, extra_count + 1):
            suffix = f"__oversample{copy_index:02d}"
            image_name = f"{record['stem']}{suffix}.jpg"
            label_name = f"{record['stem']}{suffix}.txt"

            link_file(
                record["image"],
                OUTPUT / "train" / "images" / image_name
            )
            link_file(
                record["label"],
                OUTPUT / "train" / "labels" / label_name
            )

    # Validation receives exactly one unchanged reference per original file.
    for record in val_records:
        link_file(
            record["image"],
            OUTPUT / "val" / "images" / record["image"].name
        )
        link_file(
            record["label"],
            OUTPUT / "val" / "labels" / record["label"].name
        )

    # Recalculate class exposure in the resulting training dataset.
    balanced_image_counts = Counter()
    balanced_object_counts = Counter()
    balanced_label_files = sorted(
        (OUTPUT / "train" / "labels").glob("*.txt")
    )

    for label_path in balanced_label_files:
        classes = read_image_classes(label_path)

        for class_id in classes:
            balanced_image_counts[class_id] += 1

        for line in label_path.read_text().splitlines():
            if line.strip():
                balanced_object_counts[int(line.split()[0])] += 1

    report = {
        "seed": SEED,
        "target_images_per_class": TARGET_IMAGES_PER_CLASS,
        "max_appearances_per_original_image": MAX_APPEARANCES_PER_IMAGE,
        "original_train_images": len(train_records),
        "balanced_train_image_appearances": len(balanced_label_files),
        "validation_images": len(val_records),
        "train_validation_filename_overlap": len(overlap),
        "classes": [],
    }

    for class_id, class_name in enumerate(CLASS_NAMES):
        report["classes"].append({
            "class_id": class_id,
            "class_name": class_name,
            "original_train_images": train_image_counts[class_id],
            "balanced_train_image_appearances": balanced_image_counts[class_id],
            "original_train_objects": train_object_counts[class_id],
            "balanced_train_objects": balanced_object_counts[class_id],
            "validation_images": val_image_counts[class_id],
            "validation_objects": val_object_counts[class_id],
            "remaining_image_deficit": max(
                0,
                TARGET_IMAGES_PER_CLASS - balanced_image_counts[class_id]
            ),
        })

    (OUTPUT / "dataset_report.json").write_text(
        json.dumps(report, indent=2)
    )

    yaml_lines = [
        f"path: {OUTPUT}",
        "train: train/images",
        "val: val/images",
        f"nc: {NUM_CLASSES}",
        "names:",
    ]

    for class_id, class_name in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {class_id}: {class_name}")

    (OUTPUT / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    notes = f"""# Minority-class balancing experiment

- Source dataset: `{SOURCE}`
- Original training images: {len(train_records)}
- Balanced training image appearances: {len(balanced_label_files)}
- Validation images: {len(val_records)}
- Target image appearances per class: {TARGET_IMAGES_PER_CLASS}
- Maximum appearances per original training image: {MAX_APPEARANCES_PER_IMAGE}
- Random seed: {SEED}
- Validation files were not oversampled or modified.
- Images and labels are symbolic links to the original dataset.
- This experiment balances image exposure, not just object counts.
- Oversampling is capped at {MAX_APPEARANCES_PER_IMAGE} appearances per source image.
- The source dataset and baseline checkpoint are untouched.

Review `dataset_report.json` before training. Some classes may remain below
the target because of the per-image appearance cap and multi-label overlap.
"""
    (OUTPUT / "experiment_notes.md").write_text(notes)

    print("\nDATASET BUILD COMPLETED")
    print(f"Original training images: {len(train_records)}")
    print(f"Balanced training appearances: {len(balanced_label_files)}")
    print(f"Validation images: {len(val_records)}")
    print(f"Report: {OUTPUT / 'dataset_report.json'}")
    print("\nClass exposure after balancing:")
    print(f"{'Class':<28}{'Before':>10}{'After':>10}{'Val':>10}")
    print("-" * 58)

    for class_id, name in enumerate(CLASS_NAMES):
        print(
            f"{name:<28}"
            f"{train_image_counts[class_id]:>10}"
            f"{balanced_image_counts[class_id]:>10}"
            f"{val_image_counts[class_id]:>10}"
        )

    print("\nRemaining deficits:")
    for class_id, name in enumerate(CLASS_NAMES):
        remaining = max(
            0, TARGET_IMAGES_PER_CLASS - balanced_image_counts[class_id]
        )
        if remaining:
            print(f"  {name}: {remaining}")


if __name__ == "__main__":
    main()
