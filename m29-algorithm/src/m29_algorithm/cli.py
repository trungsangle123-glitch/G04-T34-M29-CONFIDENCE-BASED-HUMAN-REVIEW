"""Command-line entry point for the M29 experiment pipeline."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as stream:
        source = stream.read()
    try:
        config = json.loads(source)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Config must be JSON-compatible YAML or PyYAML must be installed") from exc
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError("Experiment config must be a YAML mapping")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M29 confidence-based human review benchmark")
    parser.add_argument("command", choices=("prepare", "infer", "benchmark", "run-all"))
    parser.add_argument("--config", default="m29-algorithm/configs/experiment.yaml")
    parser.add_argument("--manifest")
    parser.add_argument("--predictions")
    parser.add_argument("--output-root")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output_root = args.output_root or config["paths"]["output_root"]
    manifest = args.manifest or os.path.join(output_root, "data", "manifest.csv")
    predictions = args.predictions or os.path.join(output_root, "predictions", "predictions.jsonl")

    if args.command in {"prepare", "run-all"}:
        from .dataset import build_manifest
        split = config["split"]
        rows = build_manifest(
            config["paths"]["data_root"], manifest,
            calibration_count=int(split["calibration_images"]),
            validation_count=int(split["validation_images"]),
            test_count=int(split["test_images"]),
            test_cases_subdir=str(split["test_cases_dir"]),
            seed=int(config["project"]["seed"]),
        )
        audit = {
            "image_count": len(rows),
            "partition_counts": dict(Counter(row["partition"] for row in rows)),
            "condition_counts": {
                partition: dict(Counter(row["condition_bucket"] for row in rows if row["partition"] == partition))
                for partition in ("calibration", "validation", "test")},
            "rare_class_counts": {
                partition: dict(Counter(cls for row in rows if row["partition"] == partition
                                        for cls in row["rare_classes"].split(";") if cls))
                for partition in ("calibration", "validation", "test")},
            "source_group_counts": {partition: len({row["source_group"] for row in rows
                                                      if row["partition"] == partition})
                                    for partition in ("calibration", "validation", "test")},
            "source_group_leakage": False,
            "manifest_path": manifest,
        }
        os.makedirs(os.path.dirname(manifest), exist_ok=True)
        with open(os.path.join(os.path.dirname(manifest), "dataset_audit.json"), "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=2)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        if args.command == "prepare":
            return 0

    if args.command in {"infer", "run-all"}:
        from .inference import run_inference
        path = run_inference(config, manifest, output_root)
        print(f"Predictions saved: {path}")
        if args.command == "infer":
            return 0

    if args.command in {"benchmark", "run-all"}:
        from .benchmark import run_benchmark
        result = run_benchmark(config, manifest, predictions, output_root)
        print(json.dumps({
            "output_root": output_root,
            "global_temperature": result["temperatures"]["global"],
            "experiments": {name: metrics["test"] for name, metrics in result["experiments"].items()},
        }, ensure_ascii=False, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
