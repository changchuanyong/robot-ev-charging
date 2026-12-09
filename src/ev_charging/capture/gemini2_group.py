"""Capture a complete Gemini 2 RGB batch for one declared dataset split."""

from __future__ import annotations

import argparse
import itertools
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ev_charging.file_io import atomic_persist_json, sha256_file
from ev_charging.vision.contracts import intrinsics_signature


class Gemini2RGB:
    """One Orbbec Gemini 2 color stream; SDK intrinsics, 1280x720 MJPG 30 fps."""

    def __init__(self, *, warmup_frames: int = 15, exposure: int | None = None, gain: int | None = None):
        self.warmup_frames = warmup_frames
        self.exposure = exposure
        self.gain = gain
        self.camera = None
        self._reader = None

    def __enter__(self):
        import pyorbbecsdk as sdk

        context = sdk.Context()
        devices = context.query_devices()
        if devices.get_count() != 1:
            raise RuntimeError(f"Expected one Orbbec camera, found {devices.get_count()}")
        device = devices.get_device_by_index(0)
        info = device.get_device_info()
        reader = sdk.Pipeline(device)
        profiles = reader.get_stream_profile_list(sdk.OBSensorType.COLOR_SENSOR)
        profile = profiles.get_video_stream_profile(1280, 720, sdk.OBFormat.MJPG, 30)
        config = sdk.Config()
        config.enable_stream(profile)
        reader.start(config)
        if self.exposure is not None or self.gain is not None:
            device.set_bool_property(sdk.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, False)
            if self.exposure is not None:
                device.set_int_property(sdk.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, self.exposure)
            if self.gain is not None:
                device.set_int_property(sdk.OBPropertyID.OB_PROP_COLOR_GAIN_INT, self.gain)
        try:
            stream = profile.as_video_stream_profile()
            intr = stream.get_intrinsic()
            dist = stream.get_distortion()
            distortion = str(dist.model)
            if not distortion.endswith(("BROWN_CONRADY", "BROWN_CONRADY_K6", "NONE")):
                raise ValueError(f"Unsupported RGB distortion model: {distortion}")
            camera = {
                "stream": "color",
                "model": info.get_name(),
                "serial": info.get_serial_number(),
                "image_width": intr.width,
                "image_height": intr.height,
                "camera_matrix": [[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]],
                "dist_coeffs": [dist.k1, dist.k2, dist.p1, dist.p2, dist.k3, dist.k4, dist.k5, dist.k6],
                "distortion_model": distortion,
                "validated": False,
                "version": None,
                "source": "orbbec_sdk_raw_color_profile",
            }
            camera["intrinsics_sha256"] = intrinsics_signature(camera)
        except BaseException:
            reader.stop()
            raise
        self._reader, self.camera = reader, camera
        return self

    def __exit__(self, *exc):
        if self._reader is not None:
            self._reader.stop()
            self._reader = None

    def _read(self):
        if self._reader is None:
            raise RuntimeError("camera stream is not open")
        frames = self._reader.wait_for_frames(1000)
        if frames is None:
            return None
        frame = frames.get_color_frame()
        if frame is None:
            return None
        return cv2.imdecode(np.frombuffer(frame.get_data(), dtype=np.uint8), cv2.IMREAD_COLOR)

    def frames(self):
        """Yield (image, captured_at) continuously after warmup."""
        for index in itertools.count():
            image = self._read()
            if image is None or index < self.warmup_frames:
                continue
            yield image, datetime.now(timezone.utc).isoformat()

    def capture(self, count: int, step_frames: int):
        captured = []
        for index, frame in enumerate(self.frames()):
            if index >= count * step_frames + 30:
                break
            if index % step_frames:
                continue
            captured.append(frame)
            if len(captured) == count:
                break
        if len(captured) != count:
            raise RuntimeError(f"Requested {count} RGB frames but collected {len(captured)}")
        return captured


def capture_gemini2_rgb(count, step_frames, *, warmup_frames=15, exposure=None, gain=None):
    """Capture only RGB, leaving robot control and model inference out of acquisition."""
    with Gemini2RGB(warmup_frames=warmup_frames, exposure=exposure, gain=gain) as camera:
        return camera.camera, camera.capture(count, step_frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New capture directory")
    parser.add_argument("--group", required=True, help="Identifier shared by related captures")
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--condition", required=True, help="Physical setup and lighting")
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--step-frames", type=int, default=24)
    parser.add_argument("--exposure", type=int, help="Manual color exposure; disables hardware AE")
    parser.add_argument("--gain", type=int, help="Manual color gain; disables hardware AE")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", args.group):
        parser.error("--group must contain only letters, digits, hyphens and underscores")
    if not 1 <= args.frames <= 30 or not 1 <= args.step_frames <= 150:
        parser.error("--frames must be 1–30 and --step-frames must be 1–150")
    if args.output.exists():
        parser.error("--output must be a new directory")
    camera, captured = capture_gemini2_rgb(
        args.frames,
        args.step_frames,
        exposure=args.exposure,
        gain=args.gain,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (image, captured_at) in enumerate(captured):
        path = args.output / f"rgb_{index:02}.jpg"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 98]):
            raise OSError(f"Could not save {path}")
        rows.append({"file": path.name, "captured_at": captured_at, "source_image_sha256": sha256_file(path)})
    atomic_persist_json(
        args.output / "manifest.json",
        {
            "schema_version": 1,
            "split": args.split,
            "group_id": args.group,
            "condition": args.condition,
            "camera": camera,
            "images": rows,
            "annotation_status": "pending_visual_review",
        },
    )
    print(f"{len(rows)} RGB frames: {args.output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
