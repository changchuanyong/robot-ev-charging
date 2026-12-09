"""Train YOLO11 hole instance segmentation from an existing YOLO dataset YAML.

Relative YAML paths are resolved against the YAML's directory. Image-list entries
follow YOLO conventions: ./ is relative to the list, other relative paths to cwd.
Preparation validates data without importing Ultralytics or loading weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image

from ev_charging.file_io import atomic_persist_json, sha256_file
from ev_charging.paths import PROJECT_ROOT
from ev_charging.runtime import configure_caches, label_scan_scope
from ev_charging.vision.model_config import resolve_model_config

CONFIG_PATH = PROJECT_ROOT / "config/train_holes.json"
IMAGE_SUFFIXES = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm", ".heic"}


def _resolve_path(value: str | Path, parent: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else parent / path).resolve()


def _split_images(value, root: Path, split: str) -> list[Path]:
    entries = value if isinstance(value, list) else [value]
    images = []
    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"{split}: expected image directory, image path or .txt image list")
        source = _resolve_path(entry, root)
        if source.is_dir():
            found = sorted(p.resolve() for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            if not found:
                raise ValueError(f"{split}: no images in {source}")
            images.extend(found)
        elif source.is_file() and source.suffix.lower() == ".txt":
            for line_number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                parent = source.parent if line.startswith(("./", ".\\")) else Path.cwd()
                image = _resolve_path(line, parent)
                if image.suffix.lower() not in IMAGE_SUFFIXES:
                    raise ValueError(f"{source}:{line_number}: unsupported image extension")
                images.append(image)
        elif source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
            images.append(source)
        else:
            raise FileNotFoundError(f"{split}: image source missing or unsupported: {source}")
    if not images:
        raise ValueError(f"{split}: image split is empty")
    if len(set(images)) != len(images):
        raise ValueError(f"{split}: duplicate image paths")
    return sorted(images)


def _label_path(image: Path) -> Path:
    # Match Ultralytics img2label_paths, replacing the last images component.
    parts = list(image.parts)
    positions = [i for i, part in enumerate(parts[:-1]) if part == "images"]
    if positions:
        parts[positions[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def _validate_label(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"missing segmentation label: {path}")
    instances = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        location = f"{path}:{line_number}"
        if len(fields) == 5:
            raise ValueError(f"{location}: detection box label rejected; segmentation polygons required")
        if len(fields) < 7 or len(fields) % 2 != 1:
            raise ValueError(f"{location}: polygon requires at least 3 x/y points")
        try:
            values = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError(f"{location}: label contains a non-numeric value") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{location}: label values must be finite")
        if values[0] != 0:
            raise ValueError(f"{location}: only class 0 (hole) is supported")
        if any(value < 0 or value > 1 for value in values[1:]):
            raise ValueError(f"{location}: polygon coordinates must be normalized to [0, 1]")
        points = list(zip(values[1::2], values[2::2]))
        area = sum(x * ny - nx * y for (x, y), (nx, ny) in zip(points, points[1:] + points[:1]))
        if len(set(points)) < 3 or area == 0:
            raise ValueError(f"{location}: polygon is degenerate")
        instances += 1
    return instances


def validate_dataset(data_path: Path) -> tuple[dict, dict[str, list[Path]]]:
    """Check every train/val image and polygon; empty files represent backgrounds."""
    data_path = Path(data_path).resolve()
    data = yaml.safe_load(data_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("dataset YAML must contain a mapping")
    names = data.get("names")
    if names not in (["hole"], {0: "hole"}, {"0": "hole"}):
        raise ValueError("dataset names must define only class 0 as hole")
    if "nc" in data and (type(data["nc"]) is not int or data["nc"] != 1):
        raise ValueError("dataset nc must be 1")
    root_value = data.get("path") or str(data_path.parent)
    if not isinstance(root_value, str):
        raise ValueError("dataset path must be a string")
    root = _resolve_path(root_value, data_path.parent)
    images_by_split = {}
    train_fingerprints = {}
    summary = {"yaml": str(data_path), "yaml_sha256": sha256_file(data_path), "names": {"0": "hole"}}
    for split in ("train", "val"):
        images = _split_images(data.get(split), root, split)
        instances = 0
        backgrounds = 0
        for image in images:
            if not image.is_file():
                raise FileNotFoundError(f"{split}: missing image: {image}")
            try:
                with Image.open(image) as opened:
                    if min(opened.size) < 10:
                        raise ValueError("image dimensions must be at least 10 pixels")
                    opened.verify()
            except (OSError, ValueError, SyntaxError) as exc:
                raise ValueError(f"{split}: unreadable or invalid image {image}: {exc}") from exc
            count = _validate_label(_label_path(image))
            fingerprint = sha256_file(image)
            if split == "train":
                train_fingerprints.setdefault(fingerprint, image)
            elif fingerprint in train_fingerprints:
                raise ValueError(
                    f"train and val contain byte-identical images: {train_fingerprints[fingerprint]} and {image}"
                )
            instances += count
            backgrounds += count == 0
        if instances == 0:
            raise ValueError(
                f"{split}: no hole polygon instances; background-only split cannot train/validate holes"
            )
        images_by_split[split] = images
        summary[split] = {
            "images": len(images),
            "labels": len(images),
            "instances": instances,
            "background_images": backgrounds,
        }
    return summary, images_by_split


def _validate_model(model) -> None:
    """Verify the loaded architecture as well as its task, including renamed .pt files."""
    architecture = getattr(model.model, "yaml", {})
    layers = architecture.get("backbone", []) + architecture.get("head", [])
    modules = {layer[2] for layer in layers if isinstance(layer, (list, tuple)) and len(layer) >= 3}
    if model.task != "segment" or not {"C3k2", "C2PSA", "Segment"}.issubset(modules):
        raise ValueError("weights must contain a YOLO11 segmentation architecture (C3k2, C2PSA, Segment)")


def _write_training_yaml(output: Path, images: dict[str, list[Path]]) -> Path:
    # Absolute manifests make the validated files independent of Ultralytics' datasets_dir.
    normalized = {"path": str(output), "names": {0: "hole"}, "nc": 1}
    for split, paths in images.items():
        manifest = output / f"{split}.txt"
        manifest.write_text("".join(f"{path.as_posix()}\n" for path in paths), encoding="utf-8")
        normalized[split] = str(manifest)
    destination = output / "dataset.yaml"
    destination.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
    return destination


def run(args: argparse.Namespace) -> dict:
    dataset, images = validate_dataset(args.data)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "training_report.json"
    report = {
        "schema_version": 1,
        "status": "prepared",
        "task": "segment",
        "model_family": "yolo11",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output": str(output),
        "dataset": dataset,
        "initial_weights": str(args.weights),
        "initial_weights_exists": args.weights.is_file(),
        "weights_validation": "pending_training",
        "requested_epochs": args.epochs,
        "checkpoint_metric": args.checkpoint_metric,
        "training_parameters": {
            key: getattr(args, key) for key in ("epochs", "imgsz", "device", "batch", "workers")
        },
        "independent_validation": False,
    }
    if args.lr0 is not None:
        report["training_parameters"].update(
            optimizer="AdamW", lr0=args.lr0, momentum=0.9, warmup_bias_lr=0.0
        )
    if args.mask_ratio is not None:
        report["training_parameters"]["mask_ratio"] = args.mask_ratio
    if args.mosaic is not None:
        report["training_parameters"]["mosaic"] = args.mosaic
    if args.seed is not None:
        report["training_parameters"]["seed"] = args.seed
    atomic_persist_json(report_path, report)
    if args.prepare_only:
        return report
    try:
        if not args.weights.is_file() and not re.fullmatch(r"yolo11[nslmx]-seg\.pt", args.weights.name):
            raise FileNotFoundError(
                f"custom weights missing: {args.weights}; only official YOLO11-Seg names can download"
            )
        report["runtime_cache"] = configure_caches(PROJECT_ROOT)
        # Configure caches before importing Ultralytics, including its download helper.
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        if not args.weights.is_file():
            args.weights.parent.mkdir(parents=True, exist_ok=True)
            downloaded = Path(attempt_download_asset(str(args.weights))).resolve()
            if downloaded != args.weights or not downloaded.is_file():
                raise FileNotFoundError(f"official weights download did not produce {args.weights}")
        model = YOLO(str(args.weights), task="segment")
        _validate_model(model)
        report.update(
            weights_validation="passed",
            initial_weights_sha256=sha256_file(args.weights),
            ultralytics_version=ultralytics.__version__,
            python_version=sys.version,
        )
        frozen_images = {}
        frozen_files = {}
        for split, paths in images.items():
            frozen_images[split] = []
            for index, image in enumerate(paths):
                stem = f"{index:05d}_{image.stem}"
                frozen_image = output / "inputs" / "images" / split / (stem + image.suffix)
                frozen_label = _label_path(frozen_image)
                for source, target in ((image, frozen_image), (_label_path(image), frozen_label)):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    frozen_files[target.relative_to(output).as_posix()] = {
                        "source": str(source),
                        "sha256": sha256_file(target),
                    }
                frozen_images[split].append(frozen_image)
        input_manifest = output / "input_manifest.json"
        atomic_persist_json(input_manifest, frozen_files)
        training_yaml = _write_training_yaml(output, frozen_images)
        validate_dataset(training_yaml)
        report["input_manifest"] = str(input_manifest)
        report["input_manifest_sha256"] = sha256_file(input_manifest)
        report.update(status="training", training_data=str(training_yaml))
        atomic_persist_json(report_path, report)
        trainer_options = {}
        if args.checkpoint_metric == "mask-map50-95":
            from ultralytics.models.yolo.segment.train import SegmentationTrainer

            class MaskScoreTrainer(SegmentationTrainer):
                def validate(self):
                    previous = self.best_fitness
                    metrics, _ = super().validate()
                    if metrics is None:
                        return None, None
                    score = float(metrics["metrics/mAP50-95(M)"])
                    if not math.isfinite(score):
                        raise ValueError("validation mask mAP50-95 is not finite")
                    self.best_fitness = score if previous is None else max(previous, score)
                    if previous is None or score >= previous:
                        self.selected_mask_epoch = self.epoch + 1
                    return metrics, score

            trainer_options["trainer"] = MaskScoreTrainer
        with label_scan_scope():
            model.train(
                data=str(training_yaml),
                task="segment",
                project=str(output.parent),
                name=output.name,
                exist_ok=True,
                resume=False,
                save=True,
                val=True,
                patience=0,
                fliplr=0.0,
                flipud=0.0,
                **report["training_parameters"],
                **trainer_options,
            )
        trainer = model.trainer
        if trainer.args.task != "segment" or Path(trainer.save_dir).resolve() != output:
            raise ValueError("trainer task or output directory differs from the requested segmentation run")
        for relative, entry in frozen_files.items():
            if sha256_file(output / relative) != entry["sha256"]:
                raise ValueError(f"training input changed: {relative}")
        with (output / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
            results = list(csv.DictReader(stream, skipinitialspace=True))
        epochs = [int(row["epoch"]) for row in results]
        report["completed_epochs"] = len(epochs)
        if epochs != list(range(1, args.epochs + 1)):
            raise ValueError(f"expected {args.epochs} consecutive training epochs, got {epochs}")
        nonfinite_losses = [
            {"epoch": int(row["epoch"]), "metric": key.strip(), "value": value}
            for row in results
            for key, value in row.items()
            if key.strip().endswith("_loss") and not math.isfinite(float(value))
        ]
        report["nonfinite_losses"] = nonfinite_losses
        if nonfinite_losses:
            raise ValueError(f"found {len(nonfinite_losses)} non-finite training or validation loss values")
        if args.checkpoint_metric == "mask-map50-95":
            report["selected_epoch"] = trainer.selected_mask_epoch
            report["selected_mask_map50_95"] = float(
                results[trainer.selected_mask_epoch - 1]["metrics/mAP50-95(M)"]
            )
        best = output / "weights/best.pt"
        if not best.is_file():
            raise FileNotFoundError(f"training finished without best weights: {best}")
        # Reload the actual exported checkpoint before publishing its fingerprint.
        _validate_model(YOLO(str(best), task="segment"))
        fingerprint = sha256_file(best)
        best.with_suffix(".pt.sha256").write_text(f"{fingerprint}  best.pt\n", encoding="ascii")
        registry_path = output / "vision_hole_segmentation_model.json"
        registry = {
            "schema_version": 1,
            "task": "segment",
            "model_family": "yolo11",
            "names": {"0": "hole"},
            "weights": str(best),
            "weights_sha256": fingerprint,
            "training_run": str(output),
            "training_report": str(report_path),
        }
        resolve_model_config(registry, verify=True)
        atomic_persist_json(registry_path, registry)
        report.update(
            status="completed",
            finished_at=datetime.now(timezone.utc).isoformat(),
            best_weights=str(best),
            best_weights_sha256=fingerprint,
            model_config=str(registry_path),
        )
        atomic_persist_json(report_path, report)
    except BaseException as exc:
        report.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        atomic_persist_json(report_path, report)
        raise
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11-Seg for class 0 hole polygons")
    parser.add_argument(
        "--data", required=True, type=Path, help="existing standard YOLO segmentation dataset YAML"
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--weights", type=Path, help="local YOLO11-Seg .pt; default project-root yolo11n-seg.pt"
    )
    parser.add_argument(
        "--output", type=Path, help="new run directory; default runs/segment_holes_<timestamp>"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--lr0", type=float, help="Set the initial learning rate with AdamW")
    parser.add_argument("--mask-ratio", type=int, choices=(1, 2, 4), help="Training mask downsampling ratio")
    parser.add_argument("--mosaic", type=float, help="Override the mosaic augmentation probability")
    parser.add_argument("--seed", type=int, help="Training seed")
    parser.add_argument(
        "--checkpoint-metric",
        choices=("combined", "mask-map50-95"),
        default="combined",
        help="Metric used to select best.pt",
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="validate dataset without loading/downloading weights"
    )
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        parser.error("training config must be a JSON object")
    required = {"weights", "epochs", "imgsz", "batch", "workers", "device"}
    missing = required.difference(config)
    if missing:
        parser.error(f"training config missing fields: {', '.join(sorted(missing))}")
    if not isinstance(config["weights"], str) or not config["weights"].strip():
        parser.error("config weights must be a non-empty path string")
    for key in ("epochs", "imgsz", "batch", "workers", "device"):
        value = getattr(args, key)
        setattr(args, key, config[key] if value is None else value)
    for key in ("lr0", "mask_ratio", "mosaic"):
        if getattr(args, key) is None:
            setattr(args, key, config.get(key))
    if args.lr0 is not None and (
        type(args.lr0) not in (int, float) or not math.isfinite(args.lr0) or args.lr0 <= 0
    ):
        parser.error("lr0 must be finite and positive")
    if args.mask_ratio is not None and (type(args.mask_ratio) is not int or args.mask_ratio not in (1, 2, 4)):
        parser.error("mask_ratio must be 1, 2, or 4")
    if args.mosaic is not None and (type(args.mosaic) not in (int, float) or not 0 <= args.mosaic <= 1):
        parser.error("mosaic must be between 0 and 1")
    for key in ("epochs", "imgsz", "batch", "workers"):
        value = getattr(args, key)
        minimum = 0 if key == "workers" else 1
        if type(value) is not int or value < minimum:
            parser.error(f"{key} must be an integer >= {minimum}")
    if (
        not isinstance(args.device, (str, int))
        or isinstance(args.device, bool)
        or not str(args.device).strip()
    ):
        parser.error("device must be a non-empty string or integer")
    args.device = str(args.device)
    args.data = args.data.expanduser().resolve()
    args.weights = (
        args.weights.expanduser().resolve()
        if args.weights is not None
        else _resolve_path(config["weights"], PROJECT_ROOT)
    )
    if args.weights.suffix.lower() != ".pt":
        parser.error("weights must be a YOLO11-Seg .pt checkpoint")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else PROJECT_ROOT / "runs" / f"segment_holes_{timestamp}"
    )
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        report = run(parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError, yaml.YAMLError) as exc:
        print(f"Hole segmentation training failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
