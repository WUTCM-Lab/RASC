# RASC

**Reliability-Aware Structural Consistency Learning for Unsupervised Multimodal Change Detection**

RASC is an unsupervised framework for detecting changes between remote-sensing images acquired at different times or by different sensors. It combines feature differences, local correspondence, and compact structural relations. An EMA teacher and reliability-guided learning are used during training; inference uses the Student model only.

## Requirements

- Python 3.9+
- PyTorch and the dependencies in `requirements.txt`

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

The datasets are not included in this repository. Place the images in your local data folders and update the paths in `configs/datasets.example.json`.

The configuration contains four dataset entries: `Italy`, `Gloucester`, `YellowRiver`, and `Mexico`.

## Run

Run all configured datasets:

```bash
python run.py --config configs/datasets.example.json --datasets all
```

Run selected datasets:

```bash
python run.py --config configs/datasets.example.json --datasets Italy,YellowRiver
```

The default protocol uses 30 training epochs and random seed 2025.

## Results

Results are saved under `results/rasc/`. The main files include per-dataset metrics, training history, prediction maps, and a summary of the completed runs.
