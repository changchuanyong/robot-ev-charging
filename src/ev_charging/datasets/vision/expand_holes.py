"""Build an expanded circular-aperture dataset without overwriting reviewed polygons."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ev_charging.datasets.vision.prepare_holes import (
    DEFAULT_OUTPUT,
    ROOT,
    crop_record,
    export_dataset,
    group_for,
    read_entries,
    read_json,
    read_split,
)
from ev_charging.vision.algorithms.latest_candidate_contours import compute_candidate_features
from ev_charging.vision.algorithms.layout_prior import LAYOUT_TO_MODEL_LABEL
from ev_charging.vision.algorithms.observed_layout import select_observed_correspondences


def ellipse_polygon(points, shape):
    """Return sampled subpixel ellipse only when the measured contour supports it."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 5 or not np.isfinite(points).all() or cv2.contourArea(points) < 5:
        return None
    center, axes, degrees = cv2.fitEllipse(points)
    if min(axes) < 2 or max(axes) > 4.5 * min(axes):
        return None
    theta = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    angle = np.deg2rad(degrees)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    polygon = (np.column_stack((np.cos(theta), np.sin(theta))) * (np.asarray(axes) / 2)) @ rotation + center
    if (
        not np.isfinite(polygon).all()
        or np.any(polygon < 0)
        or np.any(polygon > np.asarray(shape[:2][::-1]) - 1)
    ):
        return None
    area_ratio = cv2.contourArea(points) / (np.pi * np.prod(axes) / 4)
    if not 0.7 <= area_ratio <= 1.22:
        return None
    return np.asarray(center), axes, degrees, polygon


def ellipse_candidate(points, shape, confidence):
    fit = ellipse_polygon(points, shape)
    if fit is None:
        return None
    center, axes, degrees, polygon = fit
    candidate = compute_candidate_features(np.rint(polygon).astype(np.int32)[:, None, :], shape)
    if candidate is None:
        return None
    return replace(
        candidate,
        fitted_center=tuple(center),
        aperture_center=tuple(center),
        ellipse_axes=axes,
        ellipse_angle=degrees,
        aperture_diameter_px=float(np.sqrt(np.prod(axes))),
        fit_valid=True,
        score=float(confidence),
    ), polygon


def label_predictions(primary, corroborating, enhanced, crop, bounds, previous, keypoints, prior):
    """Accept direct measurements with layout, model or keypoint corroboration."""
    offset = np.asarray(bounds[:2])
    proposals = []

    def add(points, score, origin, name=None):
        pair = ellipse_candidate(points, crop.shape[:2], score)
        if pair is None:
            return
        candidate, polygon = pair
        point = np.asarray(candidate.fitted_center)
        if any(
            np.linalg.norm(point - p["center"])
            < max(2, 0.33 * min(candidate.aperture_diameter_px, p["diameter"]))
            for p in proposals
        ):
            return
        candidate.hole_group_id = len(proposals)
        proposals.append(
            dict(
                candidate=candidate,
                polygon=polygon,
                center=point,
                source=origin,
                name=name,
                diameter=candidate.aperture_diameter_px,
                score=score,
            )
        )

    secondary = []
    if corroborating.masks is not None:
        for polygon in corroborating.masks.xy:
            fit = ellipse_polygon(polygon, crop.shape)
            if fit is not None:
                secondary.append((fit[0], float(np.sqrt(np.prod(fit[1])))))
    visible = {
        name: np.asarray(row["xy"]) - offset
        for name, row in keypoints.items()
        if row["visibility"] == "visible" and row.get("xy") is not None
    }
    for instance in previous.get("instances", []):
        name = instance.get("hole_name")
        points = np.asarray(instance["polygon"]) - offset
        fit = ellipse_polygon(points, crop.shape)
        if (
            fit is not None
            and name in visible
            and np.linalg.norm(fit[0] - visible[name]) <= max(2, 0.26 * min(fit[1]))
        ):
            add(points, 0.95, "keypoint_verified_boundary", name)
    enhanced_candidates = []
    if enhanced.masks is not None:
        for polygon in enhanced.masks.xy:
            fit = ellipse_polygon(polygon, crop.shape)
            if fit is not None:
                enhanced_candidates.append((fit[0], float(np.sqrt(np.prod(fit[1])))))
    raw_candidates = []
    for prediction in (primary, corroborating, enhanced):
        if prediction.masks is None:
            continue
        for polygon, score in zip(prediction.masks.xy, prediction.boxes.conf.cpu().tolist(), strict=True):
            fit = ellipse_polygon(polygon, crop.shape)
            if fit is None:
                continue
            center, axes, _, _ = fit
            diameter = np.sqrt(np.prod(axes))
            support = secondary + enhanced_candidates if prediction is primary else raw_candidates
            agree = any(
                np.linalg.norm(center - p) <= max(2, 0.25 * diameter) and 0.70 <= d / diameter <= 1.42
                for p, d in support
            )
            if prediction is primary:
                raw_candidates.append((center, diameter))
            nearest = min(visible, key=lambda n: np.linalg.norm(visible[n] - center), default=None)
            if nearest is not None and np.linalg.norm(visible[nearest] - center) > max(2, 0.31 * diameter):
                nearest = None
            if agree or nearest is not None or score >= 0.45:
                add(polygon, score, "consistent_mask_prediction" if agree else "segmentation_model", nearest)
    layout = select_observed_correspondences(
        [p["candidate"] for p in proposals], crop.shape, prior, prefitted=True
    )
    chosen = {p.hole_group_id: LAYOUT_TO_MODEL_LABEL[p.layout_name] for p in layout["candidates"]}
    reliable_layout = layout["diagnostics"].get("structural_support_ok") and len(chosen) >= 6
    instances = {}
    for index, proposal in enumerate(proposals):
        name = proposal["name"] or (chosen.get(index) if reliable_layout else None)
        if name is None or name in instances:
            continue
        if (
            proposal["source"] == "segmentation_model"
            and proposal["name"] is None
            and proposal["score"] < 0.55
        ):
            continue
        instances[name] = {
            "label": "hole",
            "hole_name": name,
            "polygon": (proposal["polygon"] + offset).round(4).tolist(),
            "evidence": proposal["source"],
            "confidence": proposal["score"],
        }
    return list(instances.values()), layout["diagnostics"]


def expand(output, weights, corroboration):
    from ultralytics import YOLO

    config = read_split(ROOT / "config/port_dataset_split.json")
    prior = read_json(ROOT / "config/observed_layout_prior.json")
    keys = {
        row["image_sha256"]: row["points"]
        for row in read_json(ROOT / "dataset/vision/keypoint_annotations.json")["images"]
    }
    records = [row for row in read_entries(ROOT / "dataset/vision") if row["status"] == "ready"]
    models = [YOLO(str(path), task="segment") for path in (weights, corroboration)]
    source_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (weights, corroboration)]
    summary = Counter()
    for start in range(0, len(records), 8):
        batch = []
        for record in records[start : start + 8]:
            group = group_for(record, config)
            split = config["groups"][group]["split"]
            digest = record["image_sha256"]
            original = DEFAULT_OUTPUT / "annotations" / split / f"{digest}.json"
            annotation = read_json(original) if original.is_file() else {}
            image, _, bounds = crop_record(record)
            bounds = annotation.get("roi_bbox_xyxy") or bounds
            x0, y0, x1, y1 = bounds
            crop = image[y0:y1, x0:x1]
            if annotation and not annotation.get("roi_bbox_xyxy"):
                annotation["roi_bbox_xyxy"] = list(bounds)
            if annotation and not annotation.get("excluded", False):
                for instance in annotation["instances"]:
                    fit = ellipse_polygon(np.asarray(instance["polygon"]) - bounds[:2], crop.shape)
                    if fit is not None:
                        instance["polygon"] = (fit[3] + bounds[:2]).round(4).tolist()
                        instance["boundary_representation"] = "fitted_ellipse"
                write_annotation(output, split, digest, annotation)
                summary[split, "existing"] += 1
                continue
            batch.append((record, group, split, digest, annotation, crop, bounds))
        if not batch:
            continue
        results = [
            model.predict(
                [item[-2] for item in batch],
                conf=0.12,
                imgsz=960,
                retina_masks=True,
                max_det=20,
                device=0,
                verbose=False,
            )
            for model in models
        ]
        gamma = np.rint(255 * (np.arange(256) / 255) ** 0.56).astype(np.uint8)
        enhanced_results = models[0].predict(
            [cv2.LUT(item[-2], gamma) for item in batch],
            conf=0.12,
            imgsz=960,
            retina_masks=True,
            max_det=20,
            device=0,
            verbose=False,
        )
        for item, primary, secondary, enhanced in zip(batch, *results, enhanced_results, strict=True):
            record, group, split, digest, previous, crop, bounds = item
            if previous.get("annotation_source") == "ai_visual_polygon" and previous.get("excluded"):
                instances, diagnostics = (
                    [],
                    {"reason": previous.get("exclusion_reason", "prior_visual_rejection")},
                )
            else:
                instances, diagnostics = label_predictions(
                    primary,
                    secondary,
                    enhanced,
                    crop,
                    bounds,
                    previous,
                    keys.get(digest, {}),
                    prior,
                )
            # Standard YOLO labels treat any omitted visible aperture as background.
            # Keep incomplete pseudo-labels for review; existing visual annotations
            # may intentionally describe fewer than nine visible apertures.
            included = len(instances) == 9
            annotation = {
                "image": "dataset/vision/" + record["image"],
                "image_sha256": digest,
                "width": record["width"],
                "height": record["height"],
                "split": split,
                "group_id": group,
                "roi_bbox_xyxy": list(bounds),
                "annotation_source": "ai_pseudo_labels_ellipse_with_structure_and_keypoints",
                "human_reviewed": False,
                "weights_sha256": source_hashes,
                "excluded": not included,
                "instances": instances,
                "diagnostics": diagnostics,
            }
            if not included:
                annotation["exclusion_reason"] = diagnostics.get("reason", "insufficient_verified_apertures")
            write_annotation(output, split, digest, annotation)
            summary[split, "added" if included else "unresolved"] += 1
        if start % 40 == 0:
            print(start, dict(summary), flush=True)
    print(dict(summary), flush=True)
    export_dataset(output)
    manifest_path = output / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["annotation_source"] = "Existing reviewed polygons and model-assisted ellipse annotations"
    manifest["library_ready_images"] = len(records)
    manifest["coverage"] = {f"{split}_{status}": count for (split, status), count in summary.items()}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_annotation(output, split, digest, annotation):
    path = output / "annotations" / split / f"{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(annotation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--corroboration", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from ev_charging.runtime import configure_caches

    configure_caches(ROOT)
    expand(args.output.resolve(), args.weights, args.corroboration)


if __name__ == "__main__":
    main()
