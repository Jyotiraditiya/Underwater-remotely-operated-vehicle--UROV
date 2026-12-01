import os
import random
import cv2
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_DIR = "yolo_dataset/train/images"
LABEL_DIR = "yolo_dataset/train/labels"

NUM_IMAGES = 6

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


# ==========================================
# GET IMAGES
# ==========================================

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

random.seed(42)

selected_images = random.sample(
    image_files,
    min(NUM_IMAGES, len(image_files))
)


# ==========================================
# PROCESS IMAGES
# ==========================================

for image_file in selected_images:

    image_path = os.path.join(
        IMAGE_DIR,
        image_file
    )

    label_file = os.path.splitext(
        image_file
    )[0] + ".txt"

    label_path = os.path.join(
        LABEL_DIR,
        label_file
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        continue

    # Convert BGR -> RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    height, width = image.shape[:2]


    # ======================================
    # READ YOLO LABELS
    # ======================================

    if os.path.exists(label_path):

        with open(label_path, "r") as f:
            lines = f.read().strip().splitlines()

        for line in lines:

            if not line.strip():
                continue

            values = line.split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            x_center = float(values[1]) * width
            y_center = float(values[2]) * height
            box_width = float(values[3]) * width
            box_height = float(values[4]) * height


            # Convert YOLO -> pixel coordinates

            x1 = int(
                x_center - box_width / 2
            )

            y1 = int(
                y_center - box_height / 2
            )

            x2 = int(
                x_center + box_width / 2
            )

            y2 = int(
                y_center + box_height / 2
            )


            # Clip to image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width - 1, x2)
            y2 = min(height - 1, y2)


            # Draw bounding box

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )


            # Class name

            if 0 <= class_id < len(CLASS_NAMES):
                class_name = CLASS_NAMES[class_id]
            else:
                class_name = str(class_id)


            cv2.putText(
                image,
                class_name,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
                cv2.LINE_AA
            )


    # ======================================
    # DISPLAY
    # ======================================

    plt.figure(figsize=(10, 6))

    plt.imshow(image)

    plt.title(image_file)

    plt.axis("off")

    plt.show()
    