"""Offline-only, fixed-correspondence Gemini 2 geometry comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ev_charging.file_io import atomic_json, sha256_file
from ev_charging.paths import PROJECT_ROOT
from ev_charging.runtime import configure_caches
from ev_charging.vision.algorithms import pnp2
from ev_charging.vision.contracts import intrinsics_signature, validate_camera
from ev_charging.vision.geometry_reference import load_geometry_reference

ZERO = np.zeros(5)
PLANAR_CSV = Path("config/charging_port_model.csv")
THREE_LEVEL = Path("config/geometry_cad_socket_openings.json")
DEFAULT_CONFIG = PROJECT_ROOT / "config/realsense_segmentation.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_batch(directory):
    """Require a batch manifest and matching raw/rectified camera identities."""
    report = read_json(directory / "report.json")
    camera = read_json(directory / "intrinsics.json")
    if report.get("mode") == "live" or camera != report.get("camera"):
        raise ValueError(f"not_a_matched_batch:{directory}")
    if camera.get("source") != "orbbec_sdk_raw_color_profile":
        raise ValueError("expected_orbbec_raw_color_profile")
    rectified = report["rectified_camera"]
    for value in (camera, rectified):
        if intrinsics_signature(value) != value.get("intrinsics_sha256"):
            raise ValueError("intrinsics_signature_mismatch")
    for key in ("serial", "stream", "image_width", "image_height", "camera_matrix"):
        if camera[key] != rectified[key]:
            raise ValueError(f"rectification_profile_mismatch:{key}")
    size = camera["image_width"], camera["image_height"]
    matrix, _, model = validate_camera(rectified, (size[1], size[0], 3))
    dist = np.asarray(camera["dist_coeffs"], dtype=float)
    if model != "none" or camera["distortion_model"] != "OBCameraDistortionModel.BROWN_CONRADY_K6":
        raise ValueError("expected_raw_brown_k6_and_zero_distortion_replay")
    if dist.shape != (8,) or not np.isfinite(dist).all():
        raise ValueError("invalid_raw_brown_k6")
    filenames = [row["image"] for row in report["frames"]]
    if (
        not filenames
        or len(set(filenames)) != len(filenames)
        or any(
            Path(name).name != name or not name.startswith("rgb_") or Path(name).suffix != ".jpg"
            for name in filenames
        )
    ):
        raise ValueError("invalid_batch_frame_list")
    return rectified, filenames, cv2.initUndistortRectifyMap(matrix, dist, None, matrix, size, cv2.CV_32FC1)


def overlay(image, points):
    result = image.copy()
    for label, (x, y) in points.items():
        xy = round(x), round(y)
        cv2.drawMarker(result, xy, (0, 255, 255), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
        for color, width in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(
                result,
                label,
                (xy[0] + 5, xy[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                color,
                width,
                cv2.LINE_AA,
            )
    return result


def freeze(batches, config, output):
    """Extract once. Blank review status is never treated as human approval."""
    from ev_charging.vision.pipeline import PosePipeline

    configure_caches()
    pipeline = PosePipeline(read_json(config))
    pipeline._load()
    if pipeline._segmenter is None:
        raise ValueError("hole_segmentation_required")
    output.mkdir(parents=True, exist_ok=False)
    payload = {
        "pixel_frame": "rectified_color_px_same_K_zero_distortion",
        "control_authorized": False,
        "config_sha256": sha256_file(config),
        "detector_sha256": sha256_file(pipeline.config["weights"]),
        "segmenter_sha256": sha256_file(pipeline._segmentation_config["weights"]),
        "batches": [],
    }
    for directory in batches:
        directory = directory.resolve()
        camera, filenames, maps = load_batch(directory)
        K = np.asarray(camera["camera_matrix"], dtype=float)
        frames = []
        target = output / directory.name
        target.mkdir()
        for name in filenames:
            path = directory / name
            raw = cv2.imread(str(path))
            if raw is None or raw.shape[:2] != (camera["image_height"], camera["image_width"]):
                raise ValueError(f"missing_image_or_wrong_resolution:{path}")
            image = cv2.remap(raw, *maps, cv2.INTER_LINEAR)
            evidence = {"candidate_points_raw_px": []}
            try:
                points, _ = pipeline._extract_points(image, projection=(K, ZERO, "none"), evidence=evidence)
                points = {name: np.asarray(xy).tolist() for name, xy in points.items()}
                reason = evidence["reason"]
            except ValueError as exc:
                points, reason = {}, str(exc)
            frames.append(
                {
                    "image": name,
                    "image_sha256": sha256_file(path),
                    "points_px": points,
                    "front_end": {key: value for key, value in evidence.items() if key != "reason"},
                    "extraction_reason": reason,
                    "review_status": "unreviewed_automatic",
                }
            )
            if not cv2.imwrite(str(target / name), overlay(image, points)):
                raise OSError(f"cannot_write_review_overlay:{path}")
        payload["batches"].append(
            {
                "directory": str(directory),
                "report_sha256": sha256_file(directory / "report.json"),
                "intrinsics_file_sha256": sha256_file(directory / "intrinsics.json"),
                "rectified_camera": camera,
                "frames": frames,
            }
        )
        print(directory.name, len(frames), "frames frozen", flush=True)
    atomic_json(output / "points.json", payload)


def rotation_delta_deg(a, b):
    matrix = cv2.Rodrigues(a)[0] @ cv2.Rodrigues(b)[0].T
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))))


def pose_dict(pose):
    return {
        "method": pose["method"],
        "rms_px": pose["reproj_rms_error"],
        "per_point_px": pose["per_point_errors_px"],
        "inliers": pose["inlier_names"],
        "rvec": pose["rvec"].ravel().tolist(),
        "tvec_mm_model_origin": pose["tvec"].ravel().tolist(),
    }


def planar_candidates(result, K):
    X, pixels = result["object_points"], result["image_points"]
    try:
        _, rotations, translations, _ = cv2.solvePnPGeneric(X, pixels, K, ZERO, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    candidates = []
    for r, t in zip(rotations, translations):
        seed = pnp2.evaluate_pose_candidate(X, pixels, r, t, K, ZERO, "IPPE")
        candidate = pnp2.refine_pose_candidate(seed, X, pixels, K, ZERO)
        if candidate is not None:
            candidates.append(
                {
                    "rms_px": candidate["reproj_rms_error"],
                    "seed_rms_px": seed["reproj_rms_error"],
                    "delta_rotation_from_winner_deg": rotation_delta_deg(candidate["rvec"], result["rvec"]),
                    "rvec": candidate["rvec"].ravel().tolist(),
                    "tvec_mm": candidate["tvec"].ravel().tolist(),
                }
            )
    return sorted(candidates, key=lambda row: row["rms_px"])


def common_solver_rms(points, geometry, K):
    """Sensitivity check with the same SQPnP + LM path for both geometries."""
    _, X, pixels = pnp2.build_correspondences(geometry, points)
    pnp2.validate_pnp_inputs(X, pixels, K, ZERO)
    _, rotations, translations, _ = cv2.solvePnPGeneric(X, pixels, K, ZERO, flags=cv2.SOLVEPNP_SQPNP)
    scores = []
    for r, t in zip(rotations, translations):
        candidate = pnp2.evaluate_pose_candidate(X, pixels, r, t, K, ZERO, "SQPNP")
        candidate = pnp2.refine_pose_candidate(candidate, X, pixels, K, ZERO)
        if candidate is not None:
            scores.append(candidate["reproj_rms_error"])
    return min(scores, default=None)


def compare_frame(points, K, models):
    out, poses = {}, {}
    for name, geometry in models.items():
        try:
            cv2.setRNGSeed(0)
            pose = pnp2.solve_target_pose(points, geometry, K, ZERO)
        except (ValueError, RuntimeError, cv2.error) as exc:
            out[name] = {"reason": str(exc)}
            continue
        out[name] = pose_dict(pose)
        try:
            out[name]["common_solver_rms_px"] = common_solver_rms(points, geometry, K)
        except (ValueError, cv2.error):
            out[name]["common_solver_rms_px"] = None
        poses[name] = pose
        if name == "planar":
            out[name]["ippe_candidates"] = planar_candidates(pose, K)
        # Compare the same physical feature instead of subtracting different model origins.
        anchor = (np.asarray(geometry["DC_neg"]) + geometry["DC_pos"]) / 2.0
        out[name]["dc_midpoint_camera_mm"] = (
            cv2.Rodrigues(pose["rvec"])[0] @ anchor + pose["tvec"].ravel()
        ).tolist()
    if len(poses) == 2:
        a, b = out["planar"], out["three_level"]
        out["model_delta"] = {
            "three_level_minus_planar_rms_px": b["rms_px"] - a["rms_px"],
            "rotation_deg": rotation_delta_deg(poses["planar"]["rvec"], poses["three_level"]["rvec"]),
            "dc_midpoint_mm": float(
                np.linalg.norm(np.subtract(a["dc_midpoint_camera_mm"], b["dc_midpoint_camera_mm"]))
            ),
        }
    return out


def compare(frozen, output):
    payload = read_json(frozen)
    if payload["pixel_frame"] != "rectified_color_px_same_K_zero_distortion":
        raise ValueError("expected_rectified_frozen_points")
    planar, stepped = PROJECT_ROOT / PLANAR_CSV, PROJECT_ROOT / THREE_LEVEL
    reference = load_geometry_reference(stepped)
    models = {"planar": pnp2.load_object_points_from_csv(planar), "three_level": reference["points_mm"]}
    rows = []
    for batch in payload["batches"]:
        directory = Path(batch["directory"])
        if (
            sha256_file(directory / "report.json") != batch["report_sha256"]
            or sha256_file(directory / "intrinsics.json") != batch["intrinsics_file_sha256"]
        ):
            raise ValueError(f"batch_provenance_changed:{directory}")
        camera, filenames, _ = load_batch(directory)
        if camera != batch["rectified_camera"] or filenames != [f["image"] for f in batch["frames"]]:
            raise ValueError(f"frozen_batch_frames_or_camera_changed:{directory}")
        K, _, _ = validate_camera(camera, (camera["image_height"], camera["image_width"], 3))
        for frame in batch["frames"]:
            if sha256_file(directory / frame["image"]) != frame["image_sha256"]:
                raise ValueError(f"image_changed:{frame['image']}")
            points = frame["points_px"]
            if any(label not in models["planar"] for label in points):
                raise ValueError("unknown_hole_label")
            row = {
                "batch": directory.name,
                **{
                    k: frame[k]
                    for k in (
                        "image",
                        "review_status",
                        "extraction_reason",
                        "points_px",
                    )
                },
            }
            row["baseline_association_quality_ok"] = frame["front_end"].get("association_quality_ok")
            row["baseline_selection_quality_ok"] = frame["front_end"].get("selection_quality_ok")
            if len(points) >= 7:
                row.update(compare_frame(points, K, models))
            rows.append(row)
    if output.exists():
        raise FileExistsError(output)
    atomic_json(
        output,
        {
            "control_authorized": False,
            "independent_6d_truth": False,
            "opencv": cv2.__version__,
            "points_sha256": sha256_file(frozen),
            "model_sha256": {
                "planar": sha256_file(planar),
                "three_level": reference["source_sha256"],
            },
            "three_level_geometry_validated": reference["validated"],
            "frames": rows,
        },
    )
    print(sum("model_delta" in row for row in rows), "/", len(rows), "paired fits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("freeze")
    extract.add_argument("batches", nargs="+", type=Path)
    extract.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    extract.add_argument("--output", required=True, type=Path)
    evaluate = commands.add_parser("compare")
    evaluate.add_argument("points", type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.batches, args.config, args.output)
    else:
        compare(args.points, args.output)


if __name__ == "__main__":
    main()
