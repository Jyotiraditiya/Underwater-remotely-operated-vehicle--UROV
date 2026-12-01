import os
from collections import Counter

root = "yolo_dataset"

bad = []
counts = Counter()
total = 0
empty = 0

for split in ["train", "val"]:

    labels_dir = os.path.join(root, split, "labels")

    files = [
        f for f in os.listdir(labels_dir)
        if f.endswith(".txt")
    ]

    print(f"{split} label files: {len(files)}")

    for filename in files:

        path = os.path.join(labels_dir, filename)

        with open(path, "r") as f:
            lines = f.read().strip().splitlines()

        # Images with no objects
        if not lines:
            empty += 1
            continue

        for line in lines:

            values = line.split()

            total += 1

            # YOLO format must contain 5 values
            if len(values) != 5:
                bad.append((filename, line))
                continue

            try:
                class_id, x, y, w, h = map(float, values)
            except ValueError:
                bad.append((filename, line))
                continue

            counts[int(class_id)] += 1

            # Check YOLO coordinates
            if not (
                0 <= class_id < 22
                and 0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
            ):
                bad.append((filename, line))


print("\n===================================")
print("YOLO LABEL CHECK")
print("===================================")

print("Total YOLO objects:", total)
print("Empty label files:", empty)
print("Invalid labels:", len(bad))

print("\nClass counts:")

for class_id in sorted(counts):
    print(f"{class_id}: {counts[class_id]}")

if bad:

    print("\nFirst 10 invalid labels:")

    for item in bad[:10]:
        print(item)

else:

    print("\nSUCCESS: All YOLO labels are valid.")