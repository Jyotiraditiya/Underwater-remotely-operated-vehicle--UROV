# U-ROV | Underwater Object Detection

A deep learning-based underwater object detection
subsystem for an Underwater Remotely Operated Vehicle
(U-ROV), developed using YOLO11n, PyTorch and Ultralytics.

## Project Overview

The project focuses on detecting underwater vehicles,
marine organisms and submerged debris in challenging
underwater environments.

The current repository contains the computer vision
subsystem, dataset preprocessing, minority-class
balancing, model training evidence and comparative
evaluation results.

## Technology Stack

- Python 3.11.5
- PyTorch 2.14.0
- Ultralytics 8.4.150
- YOLO11n
- OpenCV
- NumPy
- Apple Silicon M2 with MPS acceleration

## Dataset

| Parameter | Value |
|---|---:|
| Total original images | 7,212 |
| Training images | 5,773 |
| Validation images | 1,439 |
| Object classes | 22 |
| Balanced training appearances | 6,197 |
| Additional training appearances | 424 |
| Missing image-label pairs | 0 |
| Reported train-validation filename overlap | 0 |

The dataset is converted from COCO annotations to
YOLO bounding-box format.

Video-level splitting is implemented in the dataset
conversion script to reduce data leakage.

## Object Categories

The model supports 22 underwater object classes,
including underwater vehicles, aquatic plants,
marine animals and different categories of debris.

## Minority-Class Balancing

A custom dataset balancing algorithm was implemented
to improve the representation of underrepresented
object classes.

The balancing strategy uses:

- Target of 150 image appearances per class
- Maximum of 8 appearances per original image
- Random seed of 42
- Symbolic-link-based oversampling
- Preservation of the original validation dataset

All 22 classes reached the minimum appearance target.

Oversampling increases training appearances rather
than the number of unique source images.

## Training Configuration

| Parameter | Baseline | Balanced Fine-tune |
|---|---:|---:|
| Architecture | YOLO11n | YOLO11n |
| Epochs | 50 | 50 |
| Image size | 640 | 640 |
| Batch size | 4 | 8 |
| Workers | 2 | 4 |
| Device | MPS | MPS |
| Optimizer selection | Auto | Auto |
| Seed | 0 | 42 |
| Training duration | 10.138 h | 15.183 h |

The balanced experiment was initialized using the
baseline model's best checkpoint.

## Experimental Results

The following metrics are taken from the epoch with
the highest recorded mAP50-95 in each training run.

| Metric | Baseline | Balanced Fine-tune |
|---|---:|---:|
| Best epoch | 33 | 40 |
| Precision | 0.30228 | 0.17161 |
| Recall | 0.10450 | 0.14837 |
| mAP50 | 0.12811 | 0.13400 |
| mAP50-95 | 0.08140 | 0.08068 |

### Observations

- Relative recall improvement: 41.98%.
- Relative mAP50 improvement: 4.60%.
- Precision decreased by approximately 43.23%.
- mAP50-95 decreased by approximately 0.88%.
- Combined training duration: 25.321 hours.

The results indicate improved recall with a
precision trade-off. Changes in training parameters
prevent attributing the improvement exclusively
to class balancing.

These are training-log validation metrics, not
independent test-set performance measurements.

## Evaluation Visualizations

### Baseline Precision-Recall Curve

![Baseline PR Curve](urov-object-detection/results/comparison/baseline_original_val/BoxPR_curve.png)

### Balanced Model Precision-Recall Curve

![Balanced PR Curve](urov-object-detection/results/comparison/balanced_original_val/BoxPR_curve.png)

### Baseline Confusion Matrix

![Baseline Confusion Matrix](urov-object-detection/results/comparison/baseline_original_val/confusion_matrix_normalized.png)

### Balanced Model Confusion Matrix

![Balanced Confusion Matrix](urov-object-detection/results/comparison/balanced_original_val/confusion_matrix_normalized.png)

## Environment Setup

Create a Python 3.11 virtual environment:

    cd urov-object-detection
    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

The recorded dependency versions correspond to the
original macOS development environment.

## Repository Contents

- Dataset inspection and validation scripts
- COCO-to-YOLO annotation conversion
- Bounding-box visualization
- Minority-class balancing implementation
- Dataset balancing reports
- Baseline training metrics
- Fine-tuned training metrics
- Comparative evaluation visualizations

Raw datasets, generated symbolic links, model weights
and training caches are excluded from Git tracking.

## Current Limitations

- Significant class imbalance remains.
- Several classes have limited validation samples.
- Detection precision requires improvement.
- Independent test-set evaluation is pending.
- Real-time underwater video benchmarking is pending.
- Physical underwater deployment is not yet validated.

## Future Development

- Portable dataset configuration
- Reproducible training and evaluation scripts
- Dataset quality and annotation analysis
- Controlled hyperparameter optimization
- Underwater-specific image augmentation
- Real-time video inference
- Model deployment and performance benchmarking

## Project Status

Active development and experimental validation.

## Author

Jyotiraditiya Misra
