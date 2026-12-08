"""Run the fixed RASC protocol on one or more configured datasets."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATASET_ORDER = ["YellowRiver", "Italy", "Gloucester", "Mexico"]
SEED = 2025


def parse_args():
    parser = argparse.ArgumentParser(description="Run RASC on the configured datasets.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "datasets.example.json"))
    parser.add_argument("--datasets", default="all",
                        help="all or a comma-separated subset: YellowRiver,Italy,Gloucester,Mexico")
    parser.add_argument("--output_dir", default=str(ROOT / "results" / "rasc"))
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--test_batch_size", type=int, default=0)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--save_checkpoints", action="store_true",
                        help="Save the Student-only inference checkpoint.")
    parser.add_argument("--save_teacher_diagnostics", action="store_true",
                        help="Also save the EMA Teacher for post-hoc reliability visualization only.")
    parser.add_argument("--save_maps_mat", action="store_true")
    return parser.parse_args()


def resolve_datasets(spec: str):
    if spec.strip().lower() == "all":
        return list(DATASET_ORDER)
    selected = [name.strip() for name in spec.split(",") if name.strip()]
    unknown = [name for name in selected if name not in DATASET_ORDER]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}; expected one of {DATASET_ORDER}.")
    return selected


def load_config(path: str):
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {config_path}\n"
            "Copy configs/datasets.example.json and update the local data paths."
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for dataset in DATASET_ORDER:
        if dataset not in config:
            raise ValueError(f"Dataset config is missing '{dataset}'.")
        for key in ("data_name", "t1_path", "t2_path", "gt_path"):
            if key not in config[dataset]:
                raise ValueError(f"{dataset} config is missing '{key}'.")
        for key in ("t1_path", "t2_path", "gt_path"):
            path_value = Path(config[dataset][key]).expanduser()
            if not path_value.is_absolute():
                path_value = (ROOT / path_value).resolve()
            if not path_value.exists():
                raise FileNotFoundError(f"{dataset}: {key} does not exist: {path_value}")
            config[dataset][key] = str(path_value)
    return config


def run_dataset(dataset: str, dataset_config: dict, args, output_root: Path):
    dataset_output = output_root / dataset / f"seed_{SEED}" / "RASC"
    summary_path = dataset_output / "summary.json"
    if summary_path.exists() and not args.rerun:
        print(f"[SKIP] {dataset}: final summary already exists.")
        return 0

    command = [
        sys.executable,
        str(ROOT / "train.py"),
        "--dataset_id", dataset,
        "--data_name", str(dataset_config["data_name"]),
        "--t1_path", str(dataset_config["t1_path"]),
        "--t2_path", str(dataset_config["t2_path"]),
        "--gt_path", str(dataset_config["gt_path"]),
        "--output_root", str(dataset_output),
        "--epochs", "30",
        "--seed", str(SEED),
        "--batch_size", str(int(dataset_config.get("batch_size", args.batch_size))),
    ]
    test_batch_size = int(dataset_config.get("test_batch_size", args.test_batch_size))
    if test_batch_size > 0:
        command.extend(["--test_batch_size", str(test_batch_size)])
    if args.save_checkpoints:
        command.append("--save_checkpoints")
    if args.save_teacher_diagnostics:
        command.append("--save_teacher_diagnostics")
    if args.save_maps_mat:
        command.append("--save_maps_mat")

    print("\n>>>", " ".join(command), flush=True)
    return subprocess.run(command, cwd=str(ROOT), check=False).returncode


def write_aggregate_results(output_root: Path, datasets):
    rows = []
    for dataset in datasets:
        metrics_path = output_root / dataset / f"seed_{SEED}" / "RASC" / "final_metrics.csv"
        if metrics_path.exists():
            row = pd.read_csv(metrics_path).iloc[0].to_dict()
            row["dataset"] = dataset
            rows.append(row)

    if not rows:
        print("[WARN] No completed dataset results were found.")
        return

    frame = pd.DataFrame(rows)
    frame = frame[["dataset", "AUC", "OA", "KC", "F1", "Precision", "Recall", "epoch"]]
    frame.to_csv(output_root / "metrics_summary.csv", index=False)

    average = {"dataset": "Average"}
    for key in ("AUC", "OA", "KC", "F1", "Precision", "Recall"):
        average[key] = float(frame[key].mean())
    pd.DataFrame([average]).to_csv(output_root / "metrics_average.csv", index=False)

    print("\nFinal epoch-30 Student metrics (%):")
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nAverage:")
    print(pd.DataFrame([average]).to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def main():
    args = parse_args()
    datasets = resolve_datasets(args.datasets)
    config = load_config(args.config)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    failures = []
    for dataset in datasets:
        return_code = run_dataset(dataset, config[dataset], args, output_root)
        if return_code != 0:
            failures.append((dataset, return_code))
            if args.stop_on_error:
                break

    write_aggregate_results(output_root, datasets)
    if failures:
        print("\nFailed runs:")
        for dataset, return_code in failures:
            print(f"  {dataset}: exit code {return_code}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
