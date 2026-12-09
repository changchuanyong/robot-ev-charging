"""Compare mask-only and refined aperture centers on confirmed human review rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ev_charging.file_io import atomic_persist_json, sha256_file
from ev_charging.paths import PROJECT_ROOT
from ev_charging.review.review_hole_ellipses import REVIEWS, read_json, validate_holes
from ev_charging.vision.algorithms.layout_prior import _minimum_assignment
from ev_charging.vision.algorithms.segmentation import extract_aperture_candidates
from ev_charging.vision.model_config import resolve_model_config


def compare_centers(reference, diagnostic):
    labels = [label for label, slot in reference.items() if slot["status"] == "visible"]
    fits = [row for row in diagnostic["instances"] if row["fit_valid"] and "mask_fitted_center" in row]
    truth = [reference[label]["ellipse"] for label in labels]
    points = np.asarray([(ellipse["cx"], ellipse["cy"]) for ellipse in truth])
    predictions = np.asarray([row["mask_fitted_center"] for row in fits]).reshape(-1, 2)
    errors = np.linalg.norm(points[:, None] - predictions[None, :], axis=2)
    radii = np.asarray([max(2.0, (ellipse["width"] * ellipse["height"]) ** 0.5 / 2) for ellipse in truth])
    normalized = errors / radii[:, None]
    cost = np.column_stack((np.where(normalized <= 1, normalized, 2), np.ones((len(labels), len(labels)))))
    assigned = _minimum_assignment(cost)
    rows = []
    for index, column in enumerate(assigned):
        if column >= len(fits) or normalized[index, column] > 1:
            continue
        row = fits[column]
        rows.append(
            {
                "hole": labels[index],
                "mask_only_px": float(errors[index, column]),
                "selected_fit_px": float(np.linalg.norm(points[index] - row["fitted_center"])),
                "local_edge_refined": row["contour_source"] == "segmentation_canny_refined",
            }
        )
    return {
        "visible": len(labels),
        "mask_count": diagnostic["mask_count"],
        "valid_fits": len(fits),
        "missed": len(labels) - len(rows),
        "unmatched_valid_fits": len(fits) - len(rows),
        "matched": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=REVIEWS)
    parser.add_argument("--model-registry", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new file")
    reviewed = [read_json(path) for path in sorted(args.reviews.glob("*.json"))]
    reviewed = [row for row in reviewed if row["review_status"] == "reviewed" and row["split"] == "val"]
    if not reviewed:
        parser.error("No confirmed validation images yet. Draft and excluded images are ignored.")
    config = resolve_model_config({"model_registry": args.model_registry}, verify=True)
    from ultralytics import YOLO

    predictor = YOLO(config["weights"], task="segment")
    results = []
    for row in reviewed:
        source = (PROJECT_ROOT / row["image"]).resolve()
        if not source.is_relative_to((PROJECT_ROOT / "dataset/vision/images").resolve()):
            raise ValueError(f"Invalid image path: {source}")
        if sha256_file(source) != row["image_sha256"]:
            raise ValueError(f"Image fingerprint changed: {source}")
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image: {source}")
        x0, y0, x1, y1 = bounds = row["roi_bbox_xyxy"]
        reference = validate_holes(row["holes"], bounds, "reviewed")
        _, diagnostic = extract_aperture_candidates(image[y0:y1, x0:x1], predictor)
        result = compare_centers(reference, diagnostic)
        results.append({"image_sha256": row["image_sha256"], **result})
    matched = [match for row in results for match in row["matched"]]
    refined = [match for match in matched if match["local_edge_refined"]]
    summaries = {}
    for name, subset in (("all_matches", matched), ("edge_refined_only", refined)):
        summaries[name] = {
            "count": len(subset),
            **{
                key: float(np.median([m[key] for m in subset])) if subset else None
                for key in ("mask_only_px", "selected_fit_px")
            },
        }
    atomic_persist_json(
        args.output,
        {
            "weights_sha256": config["weights_sha256"],
            "images": results,
            "summary_median": summaries,
            "evaluation_scope": "human-reviewed development validation; fixed ROI, paired geometric centers",
        },
    )
    print(f"{len(results)} images, {len(matched)} matched holes, {len(refined)} edge refinements")


if __name__ == "__main__":
    main()
