import argparse
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    choices=["baseline", "balanced"],
    required=True
)

parser.add_argument(
    "--root",
    type=Path,
    default=None
)

args = parser.parse_args()

default_roots = {
    "baseline": ROOT / "yolo_dataset",
    "balanced": ROOT / "experiments/minority_balance"
}

dataset_root = (
    args.root or default_roots[args.dataset]
).expanduser().resolve()

template = ROOT / "configs" / f"{args.dataset}.yaml"

config = yaml.safe_load(template.read_text())

config["path"] = str(dataset_root)

for split in ["train", "val"]:
    images = dataset_root / config[split]
    labels = images.parent / "labels"

    if not images.is_dir():
        raise FileNotFoundError(images)

    if not labels.is_dir():
        raise FileNotFoundError(labels)

output = ROOT / "configs" / f"{args.dataset}.local.yaml"

output.write_text(
    yaml.safe_dump(config, sort_keys=False)
)

print("Dataset:", dataset_root)
print("Classes:", config["nc"])
print("Configuration:", output)
