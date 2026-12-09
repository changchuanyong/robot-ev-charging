"""Author AI-assisted inner-aperture polygons and export ROI segmentation data."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ev_charging.datasets.vision.dataset_split import group_for, read_split
from ev_charging.datasets.vision.training_library import read_entries
from ev_charging.paths import PROJECT_ROOT
from ev_charging.vision.pipeline import padded_crop

ROOT = PROJECT_ROOT
DEFAULT_OUTPUT = ROOT / "dataset/vision/hole_segmentation"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def crop_record(record):
    image = cv2.imread(str(ROOT / "dataset/vision" / record["image"]))
    if image is None:
        raise ValueError("source_image_unreadable")
    label = (ROOT / "dataset/vision" / record["label"]).read_text().splitlines()[0].split()
    cx, cy, width, height = np.asarray(label[1:], float) * [image.shape[1], image.shape[0], image.shape[1], image.shape[0]]
    return image, *padded_crop(image, [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])


def seed_polygon(gray, center, spacing, hole_name=""):
    """Trace the visible dark-to-light transition around an aperture seed."""
    x, y = np.asarray(center, dtype=float)
    maximum = max(5.0, spacing * (0.65 if hole_name.startswith("DC") else 0.44))
    radii = np.arange(1.0, maximum, 0.3, dtype=np.float32)
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False, dtype=np.float32)
    map_x = x + np.cos(angles)[:, None] * radii
    map_y = y + np.sin(angles)[:, None] * radii
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.7)
    samples = cv2.remap(smooth.astype(np.float32), map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    profile = cv2.GaussianBlur(samples, (7, 1), 0)
    gradient = np.gradient(profile, 0.3, axis=1)
    median_gradient = np.median(gradient, axis=0)
    minimum = max(2.0, spacing * (0.16 if hole_name.startswith("DC") else 0.055))
    valid = (radii >= minimum) & (radii <= maximum - 1.0)
    if not valid.any():
        return None
    selected = np.where(valid, median_gradient, -np.inf)
    peak = int(np.argmax(selected))
    radius = float(radii[peak])
    if median_gradient[peak] < 0.35:
        return None
    search = np.abs(radii - radius) < max(1.4, radius * 0.28)
    weighted = gradient - np.abs(radii - radius)[None, :] * max(0.1, float(median_gradient[peak]) * 0.12)
    weighted[:, ~search] = -np.inf
    indices = np.argmax(weighted, axis=1)
    ray_radii = radii[indices]
    strengths = gradient[np.arange(len(angles)), indices]
    good = strengths >= max(0.25, float(median_gradient[peak]) * 0.2)
    if np.mean(good) < 0.65:
        return None
    polygon = np.column_stack([x + ray_radii * np.cos(angles), y + ray_radii * np.sin(angles)]).astype(np.float32)
    contrast = float(np.median(samples[:, min(len(radii)-1,peak+4)] - samples[:, max(0,peak-4)]))
    return float(np.mean(good)), polygon, contrast


def complete_seeds(row, template):
    points = {name: p["xy"] for name, p in row["points"].items() if p["visibility"] == "visible"}
    common = sorted(set(points) & set(template))
    if len(common) >= 4:
        homography, _ = cv2.findHomography(np.float32([template[n] for n in common]), np.float32([points[n] for n in common]), cv2.RANSAC, 5)
        if homography is not None:
            names = list(template)
            projected = cv2.perspectiveTransform(np.float32([template[n] for n in names]).reshape(-1, 1, 2), homography).reshape(-1, 2)
            for name, point in zip(names, projected):
                points.setdefault(name, point.tolist())
    return points


def annotate_train(output):
    config = read_split(ROOT / "config/port_dataset_split.json")
    records = {r["image_sha256"]: r for r in read_entries(ROOT / "dataset/vision") if r["status"] == "ready"}
    rows = read_json(ROOT / "dataset/vision/keypoint_annotations.json")["images"]
    template = read_json(ROOT / "config/observed_layout_prior.json")["fallback_centers"]
    orb = cv2.ORB_create(nfeatures=1800, fastThreshold=8)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    references = []
    keyed = {}
    for row in rows:
        record = records.get(row["image_sha256"])
        if record is None:
            continue
        group = group_for(record, config)
        if config["groups"][group]["split"] != "train":
            continue
        seeds = complete_seeds(row, template)
        if len(seeds) != 9:
            continue
        _, crop, bounds = crop_record(record)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        keys, descriptors = orb.detectAndCompute(gray, None)
        points = np.float32([key.pt for key in keys]) + bounds[:2]
        reference = {"sha": row["image_sha256"], "group": group, "seeds": seeds, "keys": points, "descriptors": descriptors}
        references.append(reference)
        keyed[row["image_sha256"]] = reference
    summary = []
    destination = output / "annotations/train"
    destination.mkdir(parents=True, exist_ok=True)
    for digest, record in records.items():
        group = group_for(record, config)
        if config["groups"][group]["split"] != "train":
            continue
        image, crop, bounds = crop_record(record)
        reference = keyed.get(digest)
        registration = None
        seeds = None
        if reference is not None:
            seeds = reference["seeds"]
            registration = {"source": "existing_keypoint_seeds", "reference_image_sha256": digest}
        else:
            keys, descriptors = orb.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None)
            target = np.float32([key.pt for key in keys]) + bounds[:2]
            best = None
            for candidate in references:
                if candidate["group"] != group or descriptors is None or candidate["descriptors"] is None:
                    continue
                matches = matcher.knnMatch(candidate["descriptors"], descriptors, k=2)
                good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
                if len(good) < 10:
                    continue
                source_points = candidate["keys"][[m.queryIdx for m in good]]
                target_points = target[[m.trainIdx for m in good]]
                homography, inliers = cv2.findHomography(source_points, target_points, cv2.RANSAC, 3)
                count = int(inliers.sum()) if inliers is not None else 0
                if homography is None or count < 8 or count / len(good) < 0.4:
                    continue
                if best is None or count > best[0]:
                    best = (count, homography, candidate)
            if best is not None:
                count, homography, reference = best
                names = list(reference["seeds"])
                projected = cv2.perspectiveTransform(np.float32(list(reference["seeds"].values())).reshape(-1, 1, 2), homography).reshape(-1, 2)
                if np.isfinite(projected).all():
                    seeds = dict(zip(names, projected.tolist()))
                    registration = {"source": "ORB_planar_registration", "reference_image_sha256": reference["sha"], "inlier_count": count}
        annotation = {"image": "dataset/vision/" + record["image"], "image_sha256": digest, "width": record["width"], "height": record["height"], "split": "train", "group_id": group, "annotation_source": "ai_assisted_seeded_intensity_polygon", "human_reviewed": False, "registration": registration, "instances": [], "roi_bbox_xyxy": list(bounds)}
        if seeds:
            points = np.asarray(list(seeds.values()))
            spacing = np.linalg.norm(points[:, None] - points[None, :], axis=2)
            np.fill_diagonal(spacing, np.inf)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for index, (name, point) in enumerate(seeds.items()):
                result = seed_polygon(gray, point, np.min(spacing[index]), name)
                if result is not None:
                    quality, polygon, contrast = result
                    annotation["instances"].append({"label": "hole", "hole_name": name, "polygon": polygon.tolist(), "contrast": contrast, "boundary_score": quality})
        annotation["excluded"] = len(annotation["instances"]) != 9
        annotation["review_notes"] = "AI-assisted draft; all accepted boundaries require visual overlay review. Incomplete images excluded from training."
        if annotation["excluded"]:
            annotation["exclusion_reason"] = "registration_or_aperture_boundary_incomplete"
        (destination / (digest + ".json")).write_text(json.dumps(annotation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary.append({"image_sha256": digest, "instances": len(annotation["instances"]), "excluded": annotation["excluded"], "group_id": group})
    report = {"attempted_images": len(summary), "accepted_images": sum(not r["excluded"] for r in summary), "instance_distribution": dict(Counter(r["instances"] for r in summary)), "images": summary}
    (output / "annotation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "images"})


def export_dataset(output):
    exported = []
    for source in sorted((output / "annotations").glob("*/*.json")):
        annotation = read_json(source)
        if annotation.get("excluded", False):
            continue
        image_path = ROOT / annotation["image"]
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != annotation["image_sha256"]:
            raise ValueError(f"source_hash_mismatch: {source}")
        image = cv2.imread(str(image_path))
        bounds = annotation.get("roi_bbox_xyxy")
        if bounds is None:
            record = read_json(ROOT / "dataset/vision/records" / (annotation["image_sha256"] + ".json"))
            _, _, bounds = crop_record(record)
        x0, y0, x1, y1 = bounds
        crop = image[y0:y1, x0:x1]
        labels = []
        for instance in annotation["instances"]:
            polygon = np.asarray(instance["polygon"], dtype=float)
            normalized = (polygon - [x0, y0]) / [x1 - x0, y1 - y0]
            if polygon.ndim != 2 or polygon.shape[0] < 3 or not np.isfinite(normalized).all() or np.any((normalized < 0) | (normalized > 1)):
                raise ValueError(f"invalid_polygon: {source}")
            labels.append("0 " + " ".join(f"{value:.8f}" for value in normalized.ravel()))
        split, digest = annotation["split"], annotation["image_sha256"]
        image_target = output / "images" / split / (digest + ".jpg")
        label_target = output / "labels" / split / (digest + ".txt")
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image_target), crop, [cv2.IMWRITE_JPEG_QUALITY, 98]):
            raise OSError(f"crop_write_failed: {image_target}")
        label_target.write_text("\n".join(labels) + "\n", encoding="utf-8")
        exported.append({"annotation": source.relative_to(ROOT).as_posix(), "annotation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "source_image_sha256": digest, "split": split, "group_id": annotation["group_id"], "roi_bbox_xyxy": list(bounds), "instance_count": len(labels), "image": image_target.relative_to(output).as_posix(), "label": label_target.relative_to(output).as_posix(), "image_sha256": hashlib.sha256(image_target.read_bytes()).hexdigest(), "label_sha256": hashlib.sha256(label_target.read_bytes()).hexdigest()})
    manifest = {"schema_version": 1, "feature_definition": "visible inner aperture region; outer rims and mounting holes excluded", "annotation_source": "AI-assisted polygons visually checked by AI; no human segmentation ground truth", "human_reviewed": False, "independent_test_set": False, "images": exported, "counts": dict(Counter(r["split"] for r in exported))}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # The training entry point resolves relative splits against this YAML's directory.
    (output / "dataset.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: hole\n", encoding="utf-8")
    print("exported", manifest["counts"], "instances", sum(r["instance_count"] for r in exported))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--annotate-train", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.annotate_train:
        annotate_train(args.output)
    if args.export:
        export_dataset(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
