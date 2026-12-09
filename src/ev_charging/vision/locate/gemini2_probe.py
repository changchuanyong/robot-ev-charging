"""Read-only Gemini 2 RGB capture and segmentation diagnostics."""

import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from ev_charging.capture.gemini2_group import Gemini2RGB
from ev_charging.vision.contracts import FramePacket, intrinsics_signature
from ev_charging.vision.pipeline import ROOT, PosePipeline

WINDOW = "Gemini 2 probe"
QUIT_KEYS = (27, ord("q"), ord("Q"))


def _show(frame: np.ndarray, label: str) -> int:
    """Display one frame; return the pressed key, 255 when no key is pending."""
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness, cv2.LINE_AA)
    cv2.imshow(WINDOW, frame)
    return cv2.waitKey(1) & 0xFF


def _closed() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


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


def _label(index, row):
    reason = str(row.get("reason")).split(";")[0]
    return f"{index:04d}  {reason}  masks={row.get('masks')}  ellipses={row.get('valid_ellipses')}"


class Gemini2Probe:
    """Rectified Gemini 2 diagnostic; one camera session, optional display."""

    def __init__(
        self,
        config: dict,
        out: Path,
        *,
        show: bool = False,
        exposure: int | None = None,
        gain: int | None = None,
    ):
        self.config = config
        self.out = Path(out)
        self.show = show
        self.exposure = exposure
        self.gain = gain
        self.pipeline = PosePipeline(config)
        self.pipeline._load()
        self.rectified_camera = None
        self.map_x = self.map_y = None

    def _prepare(self, camera: dict) -> None:
        self.rectified_camera = {
            **camera,
            "dist_coeffs": [0.0] * 5,
            "distortion_model": "none",
            "source": "orbbec_sdk_color_rectified_with_opencv",
        }
        self.rectified_camera["intrinsics_sha256"] = intrinsics_signature(self.rectified_camera)
        matrix = np.asarray(camera["camera_matrix"], dtype=float)
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            matrix,
            np.asarray(camera["dist_coeffs"]),
            None,
            matrix,
            (camera["image_width"], camera["image_height"]),
            cv2.CV_32FC1,
        )
        (self.out / "intrinsics.json").write_text(json.dumps(camera, indent=2), encoding="utf-8")

    def _analyze(self, image, frame_id, image_name=None):
        now = time.monotonic()
        packet = FramePacket(image, str(frame_id), now, now, "offline", False, self.rectified_camera)
        result = self.pipeline.process(packet)
        metadata = result.get("metadata", {})
        row = {"image": image_name}
        row.update({key: result[key] for key in ("valid", "reason", "quality", "T_camera_target")})
        row["matched_labels"] = result.get("matched_labels", [])
        detection = self.pipeline._detector(image, conf=self.config["confidence"], verbose=False)[0]
        row["port_boxes"] = [
            {"xyxy": b.xyxy[0].tolist(), "confidence": float(b.conf.item())}
            for b in detection.boxes
            if int(b.cls.item()) == self.config["target_class"]
        ]
        segmentation = metadata.get("segmentation_diagnostics", {})
        row["masks"] = segmentation.get("mask_count", 0)
        row["valid_ellipses"] = segmentation.get("fit_valid_count", 0)
        row["metadata"] = metadata
        overlay = render_hole_overlay(image, metadata) if "crop_xyxy" in metadata else image
        return row, overlay

    def _rectify(self, image):
        return cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR)

    def _display(self, overlay, index, row) -> int:
        return _show(overlay, _label(index, row))

    def _write_report(self, camera, frames, pose_mode, *, mode=None, processed=None):
        payload = {
            "camera": camera,
            "rectified_camera": self.rectified_camera,
            "frames": frames,
            "pose_mode": pose_mode,
            "overlay": "valid fitted ellipses on rectified RGB",
        }
        if mode is not None:
            payload.update(mode=mode, frames_processed=processed)
        (self.out / "report.json").write_text(
            json.dumps(payload, indent=2, default=lambda value: value.tolist()), encoding="utf-8"
        )

    def run_batch(self, count: int = 15, step: int = 3) -> None:
        with Gemini2RGB(exposure=self.exposure, gain=self.gain) as camera:
            captured = camera.capture(count, step)
            print("RGB frames:", len(captured), "camera:", camera.camera, flush=True)
            self._prepare(camera.camera)
            report = []
            stopped = False
            for i, (image, _) in enumerate(captured):
                cv2.imwrite(str(self.out / f"rgb_{i:02}.jpg"), image)
                row, overlay = self._analyze(self._rectify(image), i, f"rgb_{i:02}.jpg")
                if "crop_xyxy" in row["metadata"]:
                    cv2.imwrite(str(self.out / f"overlay_{i:02}.jpg"), overlay)
                report.append(row)
                print(i, row.get("reason"), len(row["port_boxes"]), row.get("masks"), row.get("matched_labels"), flush=True)
                if self.show:
                    key = self._display(overlay, i, row)
                    if key in QUIT_KEYS or _closed():
                        stopped = True
                        break
            self._write_report(camera.camera, report, "captured frames rectified with SDK intrinsics and replayed offline")
            print("Reasons:", Counter(row.get("reason") for row in report))
            if self.show:
                if not stopped:
                    print("按任意键关闭窗口", flush=True)
                    if not _closed():
                        cv2.waitKey(0)
                cv2.destroyAllWindows()

    def run_live(self) -> None:
        rows = deque(maxlen=200)
        processed = 0
        camera = None
        try:
            with Gemini2RGB(exposure=self.exposure, gain=self.gain) as camera:
                for index, (image, _) in enumerate(camera.frames()):
                    if self.rectified_camera is None:
                        self._prepare(camera.camera)
                        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                    if index == 0:
                        cv2.imwrite(str(self.out / "rgb_00.jpg"), image)
                    row, overlay = self._analyze(self._rectify(image), index)
                    if index == 0:
                        cv2.imwrite(str(self.out / "overlay_00.jpg"), overlay)
                    rows.append(
                        {key: row[key] for key in ("valid", "reason", "masks", "valid_ellipses", "matched_labels", "port_boxes")}
                    )
                    processed += 1
                    key = self._display(overlay, index, row)
                    if key in QUIT_KEYS or _closed():
                        break
                    print(index, row.get("reason"), len(row["port_boxes"]), row.get("masks"), row.get("matched_labels"), flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            self._write_report(
                camera.camera if camera is not None else None,
                list(rows),
                "live frames rectified with SDK intrinsics",
                mode="live",
                processed=processed,
            )
        print("Reasons:", Counter(row.get("reason") for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/realsense_segmentation.json")
    parser.add_argument("--show", action="store_true", help="Open a live OpenCV window; Esc/Q quits early")
    parser.add_argument("--live", action="store_true", help="Keep capturing until Esc/Ctrl+C; implies --show")
    parser.add_argument("--exposure", type=int, help="Manual color exposure; disables hardware AE")
    parser.add_argument("--gain", type=int, help="Manual color gain; disables hardware AE")
    args = parser.parse_args()
    if args.live:
        args.show = True
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    probe = Gemini2Probe(
        config,
        out,
        show=args.show,
        exposure=args.exposure,
        gain=args.gain,
    )
    probe.run_live() if args.live else probe.run_batch()


if __name__ == "__main__":
    main()
