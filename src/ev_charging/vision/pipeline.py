"""One immutable frame through the existing vision algorithms, without latest-file races."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from ev_charging.paths import PROJECT_ROOT
from ev_charging.vision.contracts import (
    FramePacket,
    distort_normalized,
    empty_observation,
    intrinsics_signature,
    rectify_points,
    validate_camera,
)
from ev_charging.vision.model_config import resolve_model_config

ROOT = PROJECT_ROOT


def calibrated_visual_budget(
    spec: dict | None, camera: dict, rms_px: float, depth_m: float
) -> tuple[list | None, str | None]:
    """Retrieve an independently validated SI action budget within its calibration region.

    This is not a conversion of pixel residuals into position covariance. Missing
    or out-of-domain metadata leaves F-mode unavailable, while pose diagnostics
    can still be used independently.
    """
    if not isinstance(spec, dict) or spec.get("validated") is not True:
        return None, None
    try:
        values = np.asarray(spec["budget_m_rad"], dtype=float)
        depth_range = np.asarray(spec["depth_range_m"], dtype=float)
        max_rms = float(spec["max_reprojection_rms_px"])
        matches = (
            spec["camera_intrinsics_sha256"] == intrinsics_signature(camera)
            and spec.get("axes") == ["x", "y", "Rx", "Ry"]
            and spec.get("rules_version") == "finite-trial-v2"
            and bool(spec["version"])
            and bool(spec["source"])
        )
        if (
            values.shape != (4,)
            or not np.isfinite(values).all()
            or np.any(values <= 0)
            or depth_range.shape != (2,)
            or not np.isfinite(depth_range).all()
            or depth_range[0] <= 0
            or depth_range[0] >= depth_range[1]
            or not np.isfinite(max_rms)
            or max_rms <= 0
            or rms_px > max_rms
            or not depth_range[0] <= depth_m <= depth_range[1]
            or not matches
        ):
            return None, None
        return values.tolist(), str(spec["version"])
    except (KeyError, TypeError, ValueError):
        return None, None


def select_detection(boxes: list[dict], image_shape: tuple, target_window: list | None) -> dict:
    """A complete connector has one identity; confidence alone cannot select between two."""
    height, width = image_shape[:2]
    if target_window is not None:
        window = np.asarray(target_window, dtype=float)
        if (
            window.shape != (4,)
            or not np.isfinite(window).all()
            or np.any(window < 0)
            or np.any(window > 1)
            or window[0] >= window[2]
            or window[1] >= window[3]
        ):
            raise ValueError("target_window_requires_normalized_xyxy")
        candidates = []
        for box in boxes:
            x1, y1, x2, y2 = box["xyxy"]
            cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            if window[0] <= cx <= window[2] and window[1] <= cy <= window[3]:
                candidates.append(box)
    else:
        candidates = boxes
    if not candidates:
        raise ValueError("target_not_detected")
    if len(candidates) != 1:
        raise ValueError("ambiguous_complete_target_use_target_window")
    return candidates[0]


def padded_crop(image: np.ndarray, xyxy) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop online detections with the existing exclusive pixel bounds."""
    x1, y1, x2, y2 = xyxy
    padding = max(20, int(max(x2 - x1, y2 - y1) * 0.08))
    height, width = image.shape[:2]
    bounds = (
        max(0, int(x1) - padding),
        max(0, int(y1) - padding),
        min(width, int(x2) + padding),
        min(height, int(y2) + padding),
    )
    x1, y1, x2, y2 = bounds
    return image[y1:y2, x1:x2].copy(), bounds


def preprocess_candidates(crop: np.ndarray, *, diagnostics=None, prepare=True, verbose=False):
    """Share enhancement and measured contour extraction, without choosing hole identities."""
    import cv2

    from ev_charging.vision.algorithms import enhance
    from ev_charging.vision.algorithms import latest_candidate_contours as contours

    enhanced = cv2.cvtColor(enhance.preprocess_roi(crop)["final"], cv2.COLOR_GRAY2BGR)
    *_, edges, low, high, morph_threshold = enhance.adaptive_canny_pipeline(enhanced)
    candidates, _, _ = contours.filter_candidate_contours(
        contours.prepare_edges(edges) if prepare else edges,
        enhanced,
        apply_layout=False,
        diagnostics=diagnostics,
        gray_source=crop,
        verbose=verbose,
    )
    return enhanced, candidates, edges, (low, high, morph_threshold)


class PosePipeline:
    def __init__(self, config: dict, detector=None, segmenter=None):
        self.config = resolve_model_config(config)
        self.target_id = config["target_id"]
        if not isinstance(self.target_id, str) or not self.target_id.strip():
            raise ValueError("target_id_required")
        for key in ("max_frame_age_s", "max_reprojection_rms_px", "max_point_error_px"):
            if not np.isfinite(float(config[key])) or float(config[key]) <= 0:
                raise ValueError(f"positive_{key}_required")
        if not 0 < float(config["confidence"]) <= 1 or int(config["min_inliers"]) < 4:
            raise ValueError("invalid_detector_or_inlier_threshold")
        self.last_frame = None
        self._detector = detector
        self._segmenter = segmenter
        self._modules = None

    def _load(self):
        if self._modules is not None:
            return
        from ev_charging.vision.algorithms import pnp2, pose_correspondence

        modules = {
            "pnp2": pnp2,
            "pose_correspondence": pose_correspondence,
        }
        detector = self._detector
        if detector is None:
            from ultralytics import YOLO

            self.config = resolve_model_config(self.config, verify=True)
            weights = Path(self.config["weights"])
            print(f"检测模型: {weights}", flush=True)
            detector = YOLO(str(weights))
        segmentation_config = self.config.get("hole_segmentation")
        segmenter = self._segmenter
        self._segmentation_source = None
        if segmentation_config is not None or segmenter is not None:
            if segmentation_config is None:
                segmentation_config = {}
            if not isinstance(segmentation_config, dict):
                raise ValueError("hole_segmentation_config_must_be_mapping")
            segmentation_config = resolve_model_config(segmentation_config, verify=segmenter is None)
            segmentation_config.setdefault("class_id", 0)
            segmentation_config.setdefault("class_name", "hole")
            segmentation_config.setdefault("confidence", float(self.config["confidence"]))
            class_id = segmentation_config["class_id"]
            if type(class_id) is not int or class_id < 0:
                raise ValueError("invalid_hole_segmentation_class_id")
            threshold = segmentation_config["confidence"]
            if (
                isinstance(threshold, (bool, np.bool_))
                or not np.isfinite(float(threshold))
                or not 0 < float(threshold) <= 1
            ):
                raise ValueError("invalid_hole_segmentation_confidence")
            class_name = segmentation_config["class_name"]
            if not isinstance(class_name, str) or not class_name.strip():
                raise ValueError("invalid_hole_segmentation_class_name")
            if segmenter is None:
                from ultralytics import YOLO

                segmenter = YOLO(str(segmentation_config["weights"]))
            model_task = getattr(segmenter, "task", None)
            if model_task is not None and model_task != "segment":
                raise ValueError("hole_segmentation_checkpoint_must_be_segment_model")
            names = getattr(segmenter, "names", None)
            if names is not None:
                if isinstance(names, dict):
                    name = names.get(class_id, names.get(str(class_id)))
                elif class_id < len(names):
                    name = names[class_id]
                else:
                    name = None
                if name != class_name:
                    raise ValueError("hole_segmentation_checkpoint_class_name_mismatch")
            injected = self._segmenter is not None
            actual_weights = getattr(segmenter, "ckpt_path", None)
            if actual_weights is None and not injected:
                actual_weights = segmentation_config["weights"]
            self._segmentation_source = {
                "kind": "injected"
                if injected
                else segmentation_config.get("model_source", {}).get("kind", "explicit_weights"),
                "weights": str(actual_weights) if actual_weights is not None else None,
                "configured_weights": segmentation_config.get("weights"),
                "configured_model_source": segmentation_config.get("model_source"),
                "weights_sha256": None if injected else segmentation_config.get("weights_sha256"),
                "implementation": f"{type(segmenter).__module__}.{type(segmenter).__qualname__}",
                "task": model_task,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": float(threshold),
            }
        self.geometry_source = None
        if self.config.get("geometry_reference"):
            from ev_charging.vision.geometry_reference import load_geometry_reference

            model_path = Path(self.config["geometry_reference"])
            if not model_path.is_absolute():
                model_path = ROOT / model_path
            reference = load_geometry_reference(model_path)
            self.model = reference["points_mm"]
            self.geometry_source = {
                key: reference[key] for key in ("version", "status", "validated", "source_sha256")
            }
        else:
            model_path = Path(self.config["model_points"])
            if not model_path.is_absolute():
                model_path = ROOT / model_path
            with model_path.open(encoding="utf-8-sig", newline="") as stream:
                headers = csv.DictReader(stream).fieldnames or []
            if not {"x_mm", "y_mm", "z_mm"}.issubset(headers):
                raise ValueError("control_model_requires_explicit_mm_columns")
            self.model = modules["pnp2"].load_object_points_from_csv(model_path)
        if not np.isfinite(np.asarray(list(self.model.values()), dtype=float)).all():
            raise ValueError("nonfinite_model_points")
        self.observed_prior = None
        if self.config.get("observed_layout_prior"):
            prior_path = Path(self.config["observed_layout_prior"])
            if not prior_path.is_absolute():
                prior_path = ROOT / prior_path
            from ev_charging.vision.algorithms.observed_layout import load_prior

            self.observed_prior = load_prior(prior_path)
        self._modules, self._detector = modules, detector
        self._segmenter, self._segmentation_config = segmenter, segmentation_config

    def _extract_points(
        self, image: np.ndarray, *, projection: tuple, object_points=None, evidence=None, metadata=None
    ) -> tuple[dict, dict]:
        """Shared online extraction; diagnostics retain evidence from this same pass."""
        self._load()
        if metadata is None:
            metadata = {}
        if self._segmentation_source is not None:
            metadata["segmentation_model_source"] = dict(self._segmentation_source)
        result = self._detector(image, conf=float(self.config["confidence"]), verbose=False)
        boxes = [
            {"xyxy": [float(x) for x in box.xyxy[0].tolist()], "confidence": float(box.conf.item())}
            for detection in result
            for box in detection.boxes
            if int(box.cls.item()) == int(self.config["target_class"])
        ]
        if evidence is not None:
            evidence["detected_boxes"] = boxes
        selected = select_detection(boxes, image.shape, self.config.get("target_window"))
        crop, (x1, y1, x2, y2) = padded_crop(image, selected["xyxy"])
        if evidence is not None:
            evidence.update(
                selected_bbox_xyxy=list(selected["xyxy"]),
                roi_bbox_xyxy=[x1, y1, x2, y2],
                detection_score=selected["confidence"],
            )
        if x2 <= x1 or y2 <= y1:
            raise ValueError("invalid_detection_bbox")
        metadata.update(detection_score=selected["confidence"], crop_xyxy=[x1, y1, x2, y2])
        diagnostics = {}
        metadata["contour_diagnostics"] = diagnostics
        if self._segmenter is None:
            enhanced_bgr, candidates, _, _ = preprocess_candidates(crop, diagnostics=diagnostics)
            segmentation_diagnostics = None
        else:
            from ev_charging.vision.algorithms.segmentation import extract_aperture_candidates

            candidates, segmentation_diagnostics = extract_aperture_candidates(
                crop,
                self._segmenter,
                class_id=int(self._segmentation_config["class_id"]),
                confidence=float(self._segmentation_config["confidence"]),
            )
            enhanced_bgr = crop
            metadata["segmentation_diagnostics"] = segmentation_diagnostics
        if evidence is not None:
            if segmentation_diagnostics is not None:
                evidence["segmentation_diagnostics"] = segmentation_diagnostics
            for candidate in candidates:
                center = next(
                    (
                        value
                        for value in (candidate.aperture_center, candidate.fitted_center, candidate.center)
                        if value is not None
                    ),
                    None,
                )
                if np.asarray(center).shape == (2,) and np.isfinite(center).all():
                    evidence["candidate_points_raw_px"].append((np.asarray(center) + [x1, y1]).tolist())
            evidence["contour_diagnostics"] = diagnostics
        matrix, coefficients, distortion_model = projection
        selection = self._modules["pose_correspondence"].select_correspondences(
            candidates,
            enhanced_bgr.shape,
            self.model if object_points is None else object_points,
            matrix,
            np.zeros(5),
            (x1, y1),
            point_transform=lambda points: rectify_points(points, matrix, coefficients, distortion_model),
            max_mean_error_px=float(self.config["max_reprojection_rms_px"]),
            min_inlier_count=int(self.config["min_inliers"]),
            min_correspondence_count=max(6, int(self.config["min_inliers"])),
            observed_prior=self.observed_prior,
            prefitted=True,
        )
        details = selection["diagnostics"]
        metadata["correspondence_diagnostics"] = details
        if evidence is not None:
            evidence.update(
                correspondence_diagnostics=details,
                ambiguous=bool(details.get("ambiguous", False)),
                association_quality_ok=bool(
                    details.get("association_quality_ok", details.get("selection_quality_ok"))
                ),
            )
        if selection["best"] is None:
            raise ValueError("no_layout_variant")
        if evidence is not None:
            evidence.update(
                selection_quality_ok=bool(details.get("selection_quality_ok", False)),
                reason=selection["best"].get("pnp_error") or "ok",
            )
        return selection["best"]["image_points"], metadata

    def process(self, packet: FramePacket, now: float | None = None) -> dict:
        observation = empty_observation(packet, self.target_id, "not_processed")
        try:
            current = time.monotonic() if now is None else now
            if packet.frame_id == self.last_frame:
                raise ValueError("frame_already_processed")
            self.last_frame = packet.frame_id
            if packet.image.ndim != 3 or packet.image.shape[2] != 3 or packet.image.dtype != np.uint8:
                raise ValueError("BGR_uint8_frame_required")
            if packet.source != "offline":
                if not packet.time_sync_valid:
                    raise ValueError("camera_clock_not_synchronized")
                if not np.isfinite([packet.captured_at, packet.received_at, current]).all():
                    raise ValueError("invalid_frame_timestamp")
                if packet.captured_at > packet.received_at + 0.005 or current < packet.received_at:
                    raise ValueError("invalid_frame_time_order")
                if current - packet.captured_at > float(self.config["max_frame_age_s"]):
                    raise ValueError("frame_expired_before_processing")
            matrix, coefficients, model = validate_camera(packet.camera, packet.image.shape)
            observation["metadata"] = {}
            raw_points, metadata = self._extract_points(
                packet.image, projection=(matrix, coefficients, model), metadata=observation["metadata"]
            )
            labels = list(raw_points)
            if len(labels) < int(self.config["min_inliers"]):
                raise ValueError("insufficient_hole_correspondences")
            raw = np.asarray([raw_points[label] for label in labels])
            rectified = rectify_points(raw, matrix, coefficients, model)
            image_points = {label: tuple(point) for label, point in zip(labels, rectified)}
            pnp = self._modules["pnp2"]
            result = pnp.solve_target_pose(image_points, self.model, matrix, np.zeros(5))
            import cv2

            rotation = cv2.Rodrigues(result["rvec"])[0]
            translation_mm = np.asarray(result["tvec"]).reshape(3)
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation_mm / 1000.0
            ordered_labels = result["matched_names"]
            camera_points = (
                rotation @ np.asarray([self.model[x] for x in ordered_labels]).T
            ).T + translation_mm
            if np.any(camera_points[:, 2] <= 0) or not np.isfinite(camera_points).all():
                raise ValueError("invalid_camera_depth")
            projected = distort_normalized(
                camera_points[:, :2] / camera_points[:, 2, None], coefficients, model
            )
            projected = projected * [matrix[0, 0], matrix[1, 1]] + matrix[:2, 2]
            errors = np.linalg.norm(projected - np.asarray([raw_points[x] for x in ordered_labels]), axis=1)
            if not np.isfinite(projected).all() or not np.isfinite(errors).all():
                raise ValueError("nonfinite_raw_reprojection")
            calibrated = bool(packet.camera.get("validated") and packet.camera.get("version"))
            quality = {
                "reprojection_rms_px": float(np.sqrt(np.mean(errors**2))),
                "reprojection_mean_px": float(np.mean(errors)),
                "max_error_px": float(np.max(errors)),
                "inlier_count": int(np.count_nonzero(errors <= pnp.RANSAC_REPROJ_ERROR_PX)),
                "rectified_inlier_count": int(result["inlier_count"]),
                "inlier_threshold_px": pnp.RANSAC_REPROJ_ERROR_PX,
                "all_in_front": bool(result["all_in_front"]),
                "camera_calibrated": calibrated,
                "residual_frame": "raw_color_pixels",
                "method": result["method"],
                "per_point_error_px": dict(zip(ordered_labels, errors.tolist())),
                "intrinsic_source": packet.camera.get("source"),
                "intrinsic_calibration_version": packet.camera.get("version"),
                "geometry_reference": getattr(self, "geometry_source", None),
            }
            budget, budget_version = calibrated_visual_budget(
                self.config.get("visual_budget"),
                packet.camera,
                quality["reprojection_rms_px"],
                transform[2, 3],
            )
            quality.update(
                {
                    "visual_budget": budget,
                    "budget_version": budget_version,
                    "budget_source": self.config.get("visual_budget", {}).get("source")
                    if budget is not None
                    else None,
                }
            )
            observation.update(
                {
                    "T_camera_target": transform.tolist(),
                    "quality": quality,
                    "image_points_full": {k: list(v) for k, v in raw_points.items()},
                    "matched_labels": ordered_labels,
                    "metadata": metadata,
                }
            )
            reasons = []
            if metadata.get("correspondence_diagnostics", {}).get("ambiguous", False):
                reasons.append("ambiguous_correspondences")
            if metadata.get("correspondence_diagnostics", {}).get("selection_quality_ok") is False:
                reasons.append("correspondence_quality_rejected")
            if not calibrated:
                reasons.append("intrinsics_not_independently_validated")
            if self.config.get("geometry_reference") and not (
                self.geometry_source["status"] == "measured_print" and self.geometry_source["validated"]
            ):
                reasons.append("print_geometry_not_measured_and_validated")
            if quality["inlier_count"] < int(self.config["min_inliers"]):
                reasons.append("insufficient_inliers")
            if quality["reprojection_rms_px"] > float(self.config["max_reprojection_rms_px"]):
                reasons.append("reprojection_rms_exceeded")
            if quality["max_error_px"] > float(self.config["max_point_error_px"]):
                reasons.append("point_error_exceeded")
            finished = time.monotonic() if now is None else now
            if packet.source != "offline" and finished - packet.captured_at > float(
                self.config["max_frame_age_s"]
            ):
                reasons.append("frame_expired_during_processing")
            observation["valid"] = not reasons
            observation["reason"] = ";".join(reasons) if reasons else "ok"
        except Exception as exc:
            observation["reason"] = f"{type(exc).__name__}: {exc}"
            observation["valid"] = False
            observation["T_camera_target"] = None
        observation["processed_at"] = time.monotonic() if now is None else now
        return observation
