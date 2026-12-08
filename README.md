# Reliability-Aware Structural Consistency Learning for Unsupervised Multimodal Change Detection

RASC is an unsupervised framework for detecting changes between remote-sensing images acquired at different times or by different sensors. It combines feature differences, local correspondence, and compact structural relations.

> **Code release status:** This repository currently provides a partial release containing selected core implementation files. The remaining source code and supplementary components will be uploaded together after the paper is accepted.

## Project Structure

```text
RASC/
├── README.md
├── run.py
├── train.py
├── requirements.txt
├── configs/
│   └── datasets.example.json
├── rasc/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── datasets.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py
│   ├── inference/
│   │   ├── __init__.py
│   │   └── local_matching.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── network.py
│   └── training/
│       ├── __init__.py
│       ├── anchor_memory.py
│       ├── engine.py
│       └── variants.py
├── tests/
│   ├── test_data_no_gt.py
│   └── test_model_smoke.py
└── docs/
    ├── DATASET_SETUP.md
    ├── METHOD.md
    ├── PAPER_CODE_ALIGNMENT.md
    ├── REPRODUCIBILITY.md
    └── RELEASE_PLAN.md
```

## Requirements

- Python 3.9+
- PyTorch and the packages listed in `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data and Run

The datasets are not included. Set the local data paths in `configs/datasets.example.json`, then run:

```bash
python run.py --config configs/datasets.example.json --datasets all
```

To run selected datasets:

```bash
python run.py --config configs/datasets.example.json --datasets Italy,YellowRiver
```

Results are saved under `results/rasc/`.
