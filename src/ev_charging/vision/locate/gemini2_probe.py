"""Read-only Gemini 2 RGB capture and segmentation diagnostics."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ev_charging.vision.contracts import FramePacket, intrinsics_signature
from ev_charging.vision.pipeline import ROOT, PosePipeline


def render_hole_overlay(image: np.ndarray, metadata: dict) -> np.ndarray:
    """Draw measured ellipses in the rectified frame using ROI-relative fit evidence."""
    overlay = image.copy()
    x0, y0, x1, y1 = metadata["crop_xyxy"]
    cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (255, 180, 0), 2, cv2.LINE_AA)
    for instance in metadata.get("segmentation_diagnostics", {}).get("instances", []):
        if not instance["fit_valid"]:
            continue
        cx, cy = instance["fitted_center"]
        # The RotatedRect overload takes full axis lengths and the cv2.fitEllipse angle.
        ellipse = ((cx + x0, cy + y0), tuple(instance["ellipse_axes"]), instance["ellipse_angle"])
        cv2.ellipse(overlay, ellipse, (0, 255, 120), 2, cv2.LINE_AA)
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/realsense_segmentation.json")
    args = parser.parse_args()
    import pyorbbecsdk as sdk

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    pipeline = PosePipeline(config)
    pipeline._load()

    context = sdk.Context()
    devices = context.query_devices()
    print("Orbbec devices:", devices.get_count(), flush=True)
    if devices.get_count() != 1:
        raise RuntimeError("Expected exactly one Orbbec camera")
    device = devices.get_device_by_index(0)
    info = device.get_device_info()
    serial = info.get_serial_number()
    print(info.get_name(), serial, flush=True)
    reader = sdk.Pipeline(device)
    profiles = reader.get_stream_profile_list(sdk.OBSensorType.COLOR_SENSOR)
    profile = profiles.get_video_stream_profile(1280, 720, sdk.OBFormat.MJPG, 30)
    config_rgb = sdk.Config()
    config_rgb.enable_stream(profile)
    captured = []
    reader.start(config_rgb)
    try:
        use_profile = profile.as_video_stream_profile()
        intr = use_profile.get_intrinsic()
        dist = use_profile.get_distortion()
        distortion_name = str(dist.model)
        if not distortion_name.endswith(("BROWN_CONRADY", "BROWN_CONRADY_K6", "NONE")):
            raise ValueError(f"Unsupported RGB distortion model: {distortion_name}")
        coefficients = [dist.k1, dist.k2, dist.p1, dist.p2, dist.k3, dist.k4, dist.k5, dist.k6]
        camera = {
            "stream": "color",
            "serial": serial,
            "image_width": intr.width,
            "image_height": intr.height,
            "camera_matrix": [[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]],
            "dist_coeffs": coefficients,
            "distortion_model": distortion_name,
            "validated": False,
            "version": None,
            "source": "orbbec_sdk_raw_color_profile",
        }
        camera["intrinsics_sha256"] = intrinsics_signature(camera)
        for i in range(80):
            frames = reader.wait_for_frames(1000)
            if frames is None or i < 15 or (i - 15) % 3:
                continue
            frame = frames.get_color_frame()
            if frame is None:
                continue
            image = cv2.imdecode(np.frombuffer(frame.get_data(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                captured.append(image)
            if len(captured) >= 15:
                break
    finally:
        reader.stop()

    print("RGB frames:", len(captured), "camera:", camera, flush=True)
    if not captured:
        raise RuntimeError("No decodable Gemini 2 RGB frames")
    (out / "intrinsics.json").write_text(json.dumps(camera, indent=2), encoding="utf-8")
    rectified_camera = {
        **camera,
        "dist_coeffs": [0.0] * 5,
        "distortion_model": "none",
        "source": "orbbec_sdk_color_rectified_with_opencv",
    }
    rectified_camera["intrinsics_sha256"] = intrinsics_signature(rectified_camera)
    matrix = np.asarray(camera["camera_matrix"], dtype=float)
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix,
        np.asarray(coefficients),
        None,
        matrix,
        (camera["image_width"], camera["image_height"]),
        cv2.CV_32FC1,
    )
    report = []
    for i, image in enumerate(captured):
        cv2.imwrite(str(out / f"rgb_{i:02}.jpg"), image)
        image = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
        now = time.monotonic()
        row = {"image": f"rgb_{i:02}.jpg"}
        packet = FramePacket(image, str(i), now, now, "offline", False, rectified_camera)
        result = pipeline.process(packet)
        metadata = result.get("metadata", {})
        row.update({key: result[key] for key in ("valid", "reason", "quality", "T_camera_target")})
        row["matched_labels"] = result.get("matched_labels", [])
        detection = pipeline._detector(image, conf=config["confidence"], verbose=False)[0]
        boxes = [
            {"xyxy": b.xyxy[0].tolist(), "confidence": float(b.conf.item())}
            for b in detection.boxes
            if int(b.cls.item()) == config["target_class"]
        ]
        row["port_boxes"] = boxes
        segmentation = metadata.get("segmentation_diagnostics", {})
        row["masks"] = segmentation.get("mask_count", 0)
        row["valid_ellipses"] = segmentation.get("fit_valid_count", 0)
        if "crop_xyxy" in metadata:
            overlay = render_hole_overlay(image, metadata)
            cv2.imwrite(str(out / f"overlay_{i:02}.jpg"), overlay)
        row["metadata"] = metadata
        report.append(row)
        print(i, row.get("reason"), len(boxes), row.get("masks"), row.get("matched_labels"), flush=True)
    (out / "report.json").write_text(
        json.dumps(
            {
                "camera": camera,
                "rectified_camera": rectified_camera,
                "frames": report,
                "pose_mode": "captured frames rectified with SDK intrinsics and replayed offline",
                "overlay": "valid fitted ellipses on rectified RGB",
            },
            indent=2,
            default=lambda value: value.tolist(),
        ),
        encoding="utf-8",
    )
    print("Reasons:", Counter(row.get("reason") for row in report))


if __name__ == "__main__":
    main()
