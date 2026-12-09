"""Convert YOLO instance masks into geometrically checked aperture candidates."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ev_charging.vision.algorithms.center_fit import fit_ellipse_on_kept_candidates
from ev_charging.vision.algorithms.enhance import adaptive_canny_pipeline
from ev_charging.vision.algorithms.latest_candidate_contours import compute_candidate_features


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _instance_masks(result, shape, class_id, confidence, diagnostics):
    """Prefer native raster masks, since xy polygons can bridge separate components."""
    masks = getattr(result, "masks", None)
    if masks is None:
        diagnostics["reason"] = "missing_masks"
        return []
    data = getattr(masks, "data", None)
    polygons = None if data is not None else getattr(masks, "xy", None)
    if data is not None:
        data = _array(data)
        if data.ndim != 3 or tuple(data.shape[1:]) != tuple(shape):
            diagnostics["reason"] = "mask_shape_must_match_roi"
            return []
        count = len(data)
        diagnostics["mask_source"] = "native_raster"
    elif polygons is not None:
        count = len(polygons)
        diagnostics["mask_source"] = "pixel_polygons"
    else:
        diagnostics["reason"] = "missing_mask_data"
        return []
    diagnostics["mask_count"] = count
    boxes = getattr(result, "boxes", None)
    classes = getattr(boxes, "cls", None)
    scores = getattr(boxes, "conf", None)
    if classes is None or scores is None:
        diagnostics["reason"] = "missing_instance_class_or_confidence"
        return []
    classes, scores = _array(classes), _array(scores)
    if classes.shape != (count,) or scores.shape != (count,):
        diagnostics["reason"] = "instance_metadata_count_mismatch"
        return []

    instances = []
    height, width = shape
    for index in range(count):
        detail = {"instance": index, "fit_valid": False}
        diagnostics["instances"].append(detail)
        label, score = float(classes[index]), float(scores[index])
        if not np.isfinite(label) or label < 0 or not label.is_integer():
            detail["reason"] = "invalid_instance_class"
            continue
        if not np.isfinite(score) or not 0 <= score <= 1:
            detail["reason"] = "invalid_instance_confidence"
            continue
        detail["confidence"] = score
        if int(label) != class_id:
            detail["reason"] = "class_filtered"
            continue
        if score < confidence:
            detail["reason"] = "confidence_filtered"
            continue
        if data is not None:
            raster = data[index]
            if not np.isfinite(raster).all():
                detail["reason"] = "nonfinite_mask"
                continue
            if np.any(raster < 0) or np.any(raster > 1):
                detail["reason"] = "invalid_mask_values"
                continue
            mask = (raster > 0.5).astype(np.uint8) * 255
        else:
            polygon = _array(polygons[index])
            if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                detail["reason"] = "invalid_polygon"
                continue
            if not np.isfinite(polygon).all():
                detail["reason"] = "nonfinite_polygon"
                continue
            if np.any(polygon < 0) or np.any(polygon > [width, height]):
                detail["reason"] = "polygon_outside_roi"
                continue
            polygon = np.rint(polygon).astype(np.int32)
            polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
            mask = np.zeros(shape, dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
        instances.append((mask, score, index, detail))
    return instances


def _refine_boundary(baseline, mask, edges, detail, verbose):
    """Fit individual ordered edge loops close to an already valid mask ellipse."""
    kernel = np.ones((7, 7), dtype=np.uint8)
    band = cv2.subtract(cv2.dilate(mask, kernel), cv2.erode(mask, kernel))
    local_edges = cv2.bitwise_and(edges, band)
    detail["boundary_edge_points"] = int(np.count_nonzero(local_edges))
    contours, _ = cv2.findContours(local_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    boundary = np.full(mask.shape, 255, dtype=np.uint8)
    cv2.drawContours(boundary, [baseline.contour], -1, 0, 1)
    distance = cv2.distanceTransform(boundary, cv2.DIST_L2, 3)
    accepted = []
    rejected = set()
    for contour in contours:
        # Open arcs traced forward and backward have no enclosing interior.
        if cv2.contourArea(contour) <= 1 or cv2.pointPolygonTest(contour, baseline.fitted_center, False) <= 0:
            rejected.add("boundary_does_not_enclose_mask_center")
            continue
        refined = replace(baseline, contour=contour, contour_source="segmentation_canny_refined")
        refined = fit_ellipse_on_kept_candidates([refined], verbose=verbose)[0]
        if not refined.fit_valid:
            rejected.add(refined.fit_reject_reason)
            continue
        axes = np.sort(baseline.ellipse_axes)
        center_shift = np.linalg.norm(np.subtract(refined.fitted_center, baseline.fitted_center))
        axes_shift = np.abs(np.sort(refined.ellipse_axes) - axes)
        if center_shift > min(3.0, 0.1 * axes[0]) or np.any(axes_shift > np.minimum(6.0, 0.2 * axes)):
            rejected.add("refinement_disagrees_with_mask")
            continue
        xy = contour[:, 0, :]
        accepted.append((float(distance[xy[:, 1], xy[:, 0]].mean()), refined.fit_residual_px, refined))
    detail["refinement_reject_reasons"] = sorted(rejected)
    if not accepted:
        detail["refinement_fallback_reason"] = (
            "no_local_edges" if not contours else "no_valid_closed_boundary"
        )
        return baseline
    return min(accepted, key=lambda item: item[:2])[2]


def extract_aperture_candidates(
    roi_bgr: np.ndarray,
    segmenter,
    *,
    class_id: int = 0,
    confidence: float = 0.25,
    verbose: bool = False,
) -> tuple[list, dict]:
    """Fit measured masks first, then optionally refine their ordered boundaries."""
    if roi_bgr.dtype != np.uint8 or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or min(roi_bgr.shape[:2]) == 0:
        raise ValueError("segmentation_requires_uint8_BGR_ROI")
    if type(class_id) is not int or class_id < 0:
        raise ValueError("invalid_hole_segmentation_class_id")
    if (
        isinstance(confidence, (bool, np.bool_))
        or not np.isfinite(float(confidence))
        or not 0 < float(confidence) <= 1
    ):
        raise ValueError("invalid_hole_segmentation_confidence")
    confidence = float(confidence)
    diagnostics = {"mask_count": 0, "candidate_count": 0, "fit_valid_count": 0, "instances": []}
    predictions = segmenter(roi_bgr, conf=confidence, retina_masks=True, verbose=False)
    if predictions is None or len(predictions) == 0:
        diagnostics["reason"] = "no_predictions"
        return [], diagnostics
    if len(predictions) != 1:
        diagnostics["reason"] = "expected_single_roi_prediction"
        return [], diagnostics
    instances = _instance_masks(predictions[0], roi_bgr.shape[:2], class_id, confidence, diagnostics)
    candidates = []
    edges = None
    edge_error = None
    for mask, score, index, detail in instances:
        component_count = cv2.connectedComponents(mask, connectivity=8)[0] - 1
        detail["component_count"] = component_count
        if component_count != 1:
            detail["reason"] = "empty_mask" if component_count == 0 else "multiple_mask_components"
            continue
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if any(entry[3] >= 0 for entry in hierarchy[0]):
            detail["reason"] = "mask_has_internal_holes"
            continue
        candidate = compute_candidate_features(contours[0], roi_bgr.shape[:2])
        if candidate is None:
            detail["reason"] = "degenerate_mask"
            continue
        candidate.contour_source = "segmentation_mask"
        candidate.score = score
        candidate.hole_group_id = index
        baseline = fit_ellipse_on_kept_candidates([candidate], verbose=verbose)[0]
        detail.update(
            mask_fit_valid=bool(baseline.fit_valid),
            mask_fit_reject_reason=baseline.fit_reject_reason,
            mask_fit_residual_px=baseline.fit_residual_px,
            mask_fit_coverage=baseline.fit_coverage,
        )
        if baseline.fit_valid:
            detail["mask_fitted_center"] = list(baseline.fitted_center)
            detail["mask_ellipse_axes"] = list(baseline.ellipse_axes)
            if edges is None and edge_error is None:
                try:
                    edges = adaptive_canny_pipeline(roi_bgr)[4]
                except (cv2.error, ValueError) as exc:
                    edge_error = f"edge_extraction_failed: {exc}"
            if edge_error is not None:
                detail["refinement_fallback_reason"] = edge_error
            else:
                try:
                    candidate = _refine_boundary(baseline, mask, edges, detail, verbose)
                except (cv2.error, ValueError) as exc:
                    detail["refinement_fallback_reason"] = f"boundary_refinement_failed: {exc}"
        else:
            detail["refinement_fallback_reason"] = "mask_baseline_rejected"
        if candidate.fit_valid:
            candidate.aperture_center = candidate.fitted_center
            candidate.aperture_diameter_px = float(np.sqrt(np.prod(candidate.ellipse_axes)))
            detail.update(
                fitted_center=list(candidate.fitted_center),
                ellipse_axes=list(candidate.ellipse_axes),
                ellipse_angle=candidate.ellipse_angle,
            )
        detail.update(
            fit_valid=bool(candidate.fit_valid),
            fit_reject_reason=candidate.fit_reject_reason,
            fit_residual_px=candidate.fit_residual_px,
            fit_coverage=candidate.fit_coverage,
            contour_source=candidate.contour_source,
        )
        candidates.append(candidate)
    diagnostics["candidate_count"] = len(candidates)
    diagnostics["fit_valid_count"] = sum(bool(candidate.fit_valid) for candidate in candidates)
    return candidates, diagnostics
