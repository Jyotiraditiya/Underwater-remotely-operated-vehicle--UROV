import json
import os

JSON_FILE = "dataset/combined_data.json"
IMAGE_ROOT = "dataset/combined_image"

# Load COCO JSON
with open(JSON_FILE, "r") as f:
    data = json.load(f)

# Create a lookup of all images in the dataset
image_paths = {}

for root, dirs, files in os.walk(IMAGE_ROOT):
    for filename in files:
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_paths.setdefault(filename, []).append(
                os.path.join(root, filename)
            )

# Check JSON images
found = 0
missing = 0
duplicates = 0

for image in data["images"]:
    filename = image["file_name"]

    if filename in image_paths:
        found += 1

        if len(image_paths[filename]) > 1:
            duplicates += 1
    else:
        missing += 1

print("===================================")
print("DATASET IMAGE CHECK")
print("===================================")

print("Images in JSON:", len(data["images"]))
print("Images found:", found)
print("Images missing:", missing)
print("Duplicate filenames:", duplicates)

print("\nExample image paths:")

count = 0

for image in data["images"]:
    filename = image["file_name"]

    if filename in image_paths:
        print(filename)
        print(" ->", image_paths[filename][0])

        count += 1

        if count == 10:
            break