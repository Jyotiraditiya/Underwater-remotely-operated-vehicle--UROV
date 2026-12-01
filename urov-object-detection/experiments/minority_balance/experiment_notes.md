# Minority-class balancing experiment

- Source dataset: `/Users/jyotiraditiyamisra/UROV/urov-object-detection/yolo_dataset`
- Original training images: 5773
- Balanced training image appearances: 6197
- Validation images: 1439
- Target image appearances per class: 150
- Maximum appearances per original training image: 8
- Random seed: 42
- Validation files were not oversampled or modified.
- Images and labels are symbolic links to the original dataset.
- This experiment balances image exposure, not just object counts.
- Oversampling is capped at 8 appearances per source image.
- The source dataset and baseline checkpoint are untouched.

`dataset_report.json` records the exposure counts. The rebuilt dataset reaches
the 150-image target for all 22 classes under the per-image appearance cap.
