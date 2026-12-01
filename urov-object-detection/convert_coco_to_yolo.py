import json
import os
import random
import shutil
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

JSON_FILE = "dataset/combined_data.json"
IMAGE_ROOT = "dataset/combined_image"
OUTPUT_ROOT = "yolo_dataset"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42


# ============================================================
# LOAD COCO JSON
# ============================================================

print("Loading COCO dataset...")

with open(JSON_FILE, "r") as f:
    data = json.load(f)

images = data["images"]
annotations = data["annotations"]
categories = data["categories"]

print(f"Images: {len(images)}")
print(f"Annotations: {len(annotations)}")
print(f"Categories: {len(categories)}")


# ============================================================
# CATEGORY MAPPING
# COCO category IDs -> YOLO 0-based IDs
# ============================================================

categories = sorted(categories, key=lambda x: x["id"])

category_map = {
    category["id"]: index
    for index, category in enumerate(categories)
}

print("\nClasses:")

for category in categories:
    print(
        f"{category_map[category['id']]} -> "
        f"{category['name']}"
    )


# ============================================================
# FIND ALL IMAGE FILES RECURSIVELY
# ============================================================

print("\nFinding image files...")

image_paths = {}

for root, dirs, files in os.walk(IMAGE_ROOT):

    for filename in files:

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_paths[filename] = os.path.join(
                root,
                filename
            )

print(f"Image files found: {len(image_paths)}")


# ============================================================
# GROUP IMAGES BY VIDEO ID
# ============================================================

print("\nGrouping images by video...")

video_groups = defaultdict(list)

for image in images:

    filename = image["file_name"]

    # Example:
    # vid_000159_frame0000008.jpg
    #
    # Split:
    # ["vid", "000159", "frame0000008.jpg"]

    parts = filename.split("_")

    if len(parts) < 2:

        print(
            f"WARNING: Cannot determine video ID: "
            f"{filename}"
        )

        continue

    video_id = parts[1]

    video_groups[video_id].append(image)


print(
    f"Unique videos: "
    f"{len(video_groups)}"
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

video_ids = list(video_groups.keys())

random.seed(RANDOM_SEED)

random.shuffle(video_ids)

split_index = int(
    len(video_ids) * TRAIN_RATIO
)

train_videos = set(
    video_ids[:split_index]
)

val_videos = set(
    video_ids[split_index:]
)

print(
    f"Training videos: "
    f"{len(train_videos)}"
)

print(
    f"Validation videos: "
    f"{len(val_videos)}"
)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

train_images_dir = os.path.join(
    OUTPUT_ROOT,
    "train",
    "images"
)

train_labels_dir = os.path.join(
    OUTPUT_ROOT,
    "train",
    "labels"
)

val_images_dir = os.path.join(
    OUTPUT_ROOT,
    "val",
    "images"
)

val_labels_dir = os.path.join(
    OUTPUT_ROOT,
    "val",
    "labels"
)


for directory in [

    train_images_dir,
    train_labels_dir,
    val_images_dir,
    val_labels_dir

]:

    os.makedirs(
        directory,
        exist_ok=True
    )


# ============================================================
# GROUP ANNOTATIONS BY IMAGE
# ============================================================

annotations_by_image = defaultdict(list)

for annotation in annotations:

    annotations_by_image[
        annotation["image_id"]
    ].append(annotation)


# ============================================================
# COCO -> YOLO CONVERSION FUNCTION
# ============================================================

def convert_image(
    image,
    images_dir,
    labels_dir
):

    image_id = image["id"]

    filename = image["file_name"]


    # --------------------------------------------------------
    # CHECK IMAGE EXISTS
    # --------------------------------------------------------

    if filename not in image_paths:

        print(
            f"WARNING: Image not found: "
            f"{filename}"
        )

        return False


    source_path = image_paths[filename]


    # --------------------------------------------------------
    # COPY IMAGE
    # --------------------------------------------------------

    destination_image = os.path.join(
        images_dir,
        filename
    )

    shutil.copy2(
        source_path,
        destination_image
    )


    # --------------------------------------------------------
    # IMAGE DIMENSIONS
    # --------------------------------------------------------

    width = image["width"]
    height = image["height"]


    # --------------------------------------------------------
    # CREATE LABEL FILE NAME
    # --------------------------------------------------------

    label_filename = (
        os.path.splitext(filename)[0]
        + ".txt"
    )

    label_path = os.path.join(
        labels_dir,
        label_filename
    )


    yolo_lines = []


    # ========================================================
    # PROCESS ALL ANNOTATIONS FOR THIS IMAGE
    # ========================================================

    for annotation in annotations_by_image.get(
        image_id,
        []
    ):

        category_id = annotation["category_id"]


        # ----------------------------------------------------
        # CHECK CATEGORY
        # ----------------------------------------------------

        if category_id not in category_map:

            continue


        # ----------------------------------------------------
        # COCO BOUNDING BOX
        #
        # Format:
        # [x_min, y_min, width, height]
        # ----------------------------------------------------

        x, y, box_width, box_height = (
            annotation["bbox"]
        )


        # ====================================================
        # CLIP BOUNDING BOX TO IMAGE BOUNDARIES
        # ====================================================

        x1 = max(
            0,
            x
        )

        y1 = max(
            0,
            y
        )

        x2 = min(
            width,
            x + box_width
        )

        y2 = min(
            height,
            y + box_height
        )


        # ----------------------------------------------------
        # CALCULATE CLIPPED WIDTH / HEIGHT
        # ----------------------------------------------------

        box_width = x2 - x1

        box_height = y2 - y1


        # ----------------------------------------------------
        # IGNORE INVALID / ZERO AREA BOXES
        # ----------------------------------------------------

        if (
            box_width <= 0
            or box_height <= 0
        ):

            continue


        # ====================================================
        # CONVERT COCO -> YOLO
        # ====================================================

        x_center = (
            x1 + x2
        ) / 2

        y_center = (
            y1 + y2
        ) / 2


        # ----------------------------------------------------
        # NORMALIZE TO 0-1
        # ----------------------------------------------------

        x_center = (
            x_center / width
        )

        y_center = (
            y_center / height
        )

        box_width = (
            box_width / width
        )

        box_height = (
            box_height / height
        )


        # ----------------------------------------------------
        # GET YOLO CLASS ID
        # ----------------------------------------------------

        class_id = category_map[
            category_id
        ]


        # ====================================================
        # CREATE YOLO LABEL
        #
        # class x_center y_center width height
        # ====================================================

        yolo_lines.append(

            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"

        )


    # ========================================================
    # WRITE LABEL FILE
    # ========================================================

    # Empty label files are valid for images
    # that contain no objects.

    with open(
        label_path,
        "w"
    ) as f:

        f.write(
            "\n".join(yolo_lines)
        )


    return True


# ============================================================
# PROCESS TRAINING DATA
# ============================================================

print(
    "\nCreating training dataset..."
)

train_count = 0

for video_id in train_videos:

    for image in video_groups[
        video_id
    ]:

        if convert_image(
            image,
            train_images_dir,
            train_labels_dir
        ):

            train_count += 1


# ============================================================
# PROCESS VALIDATION DATA
# ============================================================

print(
    "Creating validation dataset..."
)

val_count = 0

for video_id in val_videos:

    for image in video_groups[
        video_id
    ]:

        if convert_image(
            image,
            val_images_dir,
            val_labels_dir
        ):

            val_count += 1


# ============================================================
# CREATE data.yaml
# ============================================================

yaml_path = os.path.join(
    OUTPUT_ROOT,
    "data.yaml"
)


with open(
    yaml_path,
    "w"
) as f:

    # Dataset root
    f.write(
        f"path: {os.path.abspath(OUTPUT_ROOT)}\n"
    )

    # Training images
    f.write(
        "train: train/images\n"
    )

    # Validation images
    f.write(
        "val: val/images\n\n"
    )

    # Number of classes
    f.write(
        f"nc: {len(categories)}\n"
    )

    # Class names
    f.write(
        "names:\n"
    )

    for category in categories:

        f.write(
            f"  {category_map[category['id']]}: "
            f"{category['name']}\n"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n==================================="
)

print(
    "CONVERSION COMPLETE"
)

print(
    "==================================="
)

print(
    f"Training images: "
    f"{train_count}"
)

print(
    f"Validation images: "
    f"{val_count}"
)

print(
    f"Training videos: "
    f"{len(train_videos)}"
)

print(
    f"Validation videos: "
    f"{len(val_videos)}"
)

print(
    f"Classes: "
    f"{len(categories)}"
)

print(
    "\nYOLO dataset created at:"
)

print(
    os.path.abspath(OUTPUT_ROOT)
)

print(
    "\nConfiguration file:"
)

print(
    os.path.abspath(yaml_path)
)