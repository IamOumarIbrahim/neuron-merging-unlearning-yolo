<div align="center">

# Residue of Bad Labels After Unlearning and Neuron Merging in YOLO Detectors

**Oumar Ibrahim** — University of Sharjah

![Status](https://img.shields.io/badge/Status-Research-black)
![Language](https://img.shields.io/badge/Python-3.12-black)
![Environment](https://img.shields.io/badge/Package_Manager-Pixi-black)
![License](https://img.shields.io/badge/License-AGPL--3.0-black)

<img src="assets/hero.svg" alt="neuron-merging-unlearning-yolo overview" width="800">

*Figure 1: Overview of machine unlearning and neuron merging pipeline to repair and compress YOLO detectors without full retraining.*

</div>

## Summary

Object detectors often learn from corrupted training labels and require model compression before real-world deployment. Full retraining fixes bad labels but incurs high computational and energy costs. This study evaluates whether You Only Look Once (YOLO) detectors can be repaired via machine unlearning and compressed through neuron merging without full retraining. We benchmark four unlearning algorithms and three compression techniques on PASCAL VOC (Pattern Analysis, Statistical Modelling and Computational Learning Visual Object Classes), evaluate execution order, and test for bad-label relapse.

## Key results

This study benchmarks four unlearning methods and three compression strategies across two YOLO architectures on PASCAL VOC.

| Pipeline Component | Method or Strategy | Target Architecture | Evaluation Scope | Reference Baseline |
|---|---|---|---|---|
| Unlearning | Fine-Tuning (FT) | YOLOv8n, YOLO11n | Forget set label removal | Exact retraining |
| Unlearning | NegGrad+ | YOLOv8n, YOLO11n | Forget set label removal | Exact retraining |
| Unlearning | SCRUB | YOLOv8n, YOLO11n | Forget set label removal | Exact retraining |
| Unlearning | Selective Synaptic Dampening (SSD) | YOLOv8n, YOLO11n | Forget set label removal | Exact retraining |
| Compression | Model Folding (Fold-AR) | YOLOv8n, YOLO11n | 20% to 50% channel reduction | Original model |
| Compression | NM-SiLU Merging | YOLOv8n, YOLO11n | 20% to 50% channel reduction | Original model |
| Compression | Batch Normalization Pruning | YOLOv8n, YOLO11n | 20% to 50% channel reduction | Original model |
| Compression | Weight Quantization (INT8, INT4) | YOLOv8n, YOLO11n | Weight precision reduction | Original model |
| Joint Pipeline | Unlearn Then Merge | YOLOv8n, YOLO11n | Relapse and accuracy trade-off | Retrain then merge |
| Joint Pipeline | Merge Then Unlearn | YOLOv8n, YOLO11n | Relapse and accuracy trade-off | Retrain then merge |

## Reproduce

Experiments require an NVIDIA GPU with CUDA support, the Pixi package manager, and dedicated disk space for datasets and checkpoints.

### 1. Environment setup

Clone the repository, configure the data directory, and install dependencies.

```bash
git clone https://github.com/IamOumarIbrahim/neuron-merging-unlearning-yolo.git
cd neuron-merging-unlearning-yolo

# Configure data directory
echo "NM_DATA_ROOT=/path/to/your/data/disk/folder" > .env

# Install dependencies and verify environment
pixi install --locked
pixi run gpu-check
pixi run test
```

### 2. Dataset and label preparation

Download PASCAL VOC 2007 and 2012, convert annotations to YOLO format, and generate label-flip splits.

```bash
# Download and build dataset views
pixi run python scripts/prepare_voc.py

# Generate uniform and class-confusion label flips
pixi run python scripts/make_flips.py --all
```

### 3. Pipeline execution and paper build

Run experimental pipelines, evaluate checkpoints, and build the manuscript.

```bash
# Run unit and integration tests
pixi run test

# Build LaTeX paper and verify numerical tables
bash scripts/build_paper.sh
```

<details>
<summary>Repository layout</summary>

```text
├── configs/     # Experiment, training, and unlearning configurations
├── docs/        # Study specification, project plan, and literature review
├── figures/     # R scripts for manuscript figure generation
├── paper/       # LaTeX source files, macros, and references
├── release/     # Fixed dataset splits, label flips, and checksums
├── results/     # Output metric tables and hypothesis test results
├── scripts/     # Data preparation, pipeline, and evaluation entry points
├── src/nmu/     # Core library for data, compression, unlearning, and evaluation
└── tests/       # Test suite for model operations and pipelines
```

</details>

## Citation

```bibtex
@misc{ibrahim2026neuron,
  author       = {Oumar Ibrahim},
  title        = {Residue of Bad Labels After Unlearning and Neuron Merging in YOLO Detectors},
  institution  = {University of Sharjah},
  year         = {2026},
  howpublished = {\url{https://github.com/IamOumarIbrahim/neuron-merging-unlearning-yolo}}
}
```

## Affiliation & License

Oumar Ibrahim, University of Sharjah. Released under the [GNU Affero General Public License v3.0](LICENSE).
