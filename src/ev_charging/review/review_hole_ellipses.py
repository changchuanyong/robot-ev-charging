"""Reuse the local review transport for editable hole-aperture ellipses."""

from __future__ import annotations

import argparse
import json
import math
import secrets
from datetime import datetime, timezone
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from ev_charging.file_io import atomic_persist_json, sha256_file
from ev_charging.paths import PROJECT_ROOT
from ev_charging.review.http import ReviewRequestHandler, serve_review

ROOT = PROJECT_ROOT
DATASET = ROOT / "dataset/vision/hole_segmentation_ellipse_v2"
REVIEWS = ROOT / "artifacts/hole_segmentation/human_ellipse_reviews"
TEMPLATE = Path(__file__).with_name("hole_ellipse_review.html")
LABELS = ("S_neg", "CC2", "S_pos", "CC1", "DC_neg", "DC_pos", "A_neg", "PE", "A_pos")
ELLIPSE_FIELDS = ("cx", "cy", "width", "height", "angle")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def shape_from_polygon(polygon, bounds):
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    points -= np.asarray(bounds[:2], dtype=np.float32)
    if len(points) < 5 or not np.isfinite(points).all():
        return None
    (cx, cy), (width, height), angle = cv2.fitEllipse(points)
    return dict(zip(ELLIPSE_FIELDS, (cx, cy, width, height, angle), strict=True))


def validate_holes(holes, bounds, status):
    if not isinstance(holes, dict) or set(holes) != set(LABELS):
        raise ValueError("需要保留九个孔位的状态。")
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    cleaned = {}
    for label in LABELS:
        hole = holes[label]
        visibility = hole.get("status") if isinstance(hole, dict) else None
        if visibility not in {"visible", "occluded", "uncertain", "unset"}:
            raise ValueError(f"{label} 的状态无效。")
        if status == "reviewed" and visibility in {"uncertain", "unset"}:
            raise ValueError(f"请确认 {label} 可见或遮挡。无法确认时保存草稿。")
        cleaned[label] = {"status": visibility}
        if visibility != "visible":
            continue
        ellipse = hole.get("ellipse")
        if not isinstance(ellipse, dict) or set(ellipse) != set(ELLIPSE_FIELDS):
            raise ValueError(f"请给 {label} 绘制椭圆。")
        if any(type(ellipse[k]) not in (int, float) or not math.isfinite(ellipse[k]) for k in ELLIPSE_FIELDS):
            raise ValueError(f"{label} 的椭圆坐标无效。")
        cx, cy, full_x, full_y, degrees = (float(ellipse[k]) for k in ELLIPSE_FIELDS)
        theta = math.radians(degrees % 180)
        radius_x = math.hypot(full_x * math.cos(theta), full_y * math.sin(theta)) / 2
        radius_y = math.hypot(full_x * math.sin(theta), full_y * math.cos(theta)) / 2
        if min(full_x, full_y) < 1 or not (
            0 <= cx - radius_x and cx + radius_x <= width and 0 <= cy - radius_y and cy + radius_y <= height
        ):
            raise ValueError(f"{label} 的椭圆太小或越出复核图像。")
        cleaned[label]["ellipse"] = dict(
            zip(ELLIPSE_FIELDS, (cx, cy, full_x, full_y, degrees % 180), strict=True)
        )
    if status == "reviewed" and not any(hole["status"] == "visible" for hole in cleaned.values()):
        raise ValueError("没有可见孔时请排除此图，并记录原因。")
    return cleaned


class EllipseReviewStore:
    def __init__(self, dataset: Path, output: Path, *, image_root=ROOT / "dataset/vision/images"):
        self.output = output.resolve()
        image_root = image_root.resolve()
        self.rows = {}
        for path in sorted((dataset / "annotations").glob("*/*.json")):
            row = read_json(path)
            if row["image_sha256"] != path.stem or path.stem in self.rows:
                raise ValueError(f"图像索引冲突：{path}")
            image = (ROOT / row["image"]).resolve()
            if not image.is_relative_to(image_root):
                raise ValueError(f"图像在图库之外：{path}")
            row["image_path"] = image
            self.rows[path.stem] = row
        if not self.rows:
            raise ValueError(f"找不到标注目录：{dataset}")

    def saved_path(self, digest):
        return self.output / f"{digest}.json"

    def snapshot(self):
        def priority(row):
            return (
                row["split"] != "val",
                not row.get("excluded"),
                -len(row["instances"]),
                row["image_sha256"],
            )

        items = []
        for row in sorted(self.rows.values(), key=priority):
            digest = row["image_sha256"]
            path = self.saved_path(digest)
            saved = read_json(path) if path.is_file() else None
            bounds = row["roi_bbox_xyxy"]
            holes = {label: {"status": "unset"} for label in LABELS}
            for instance in row["instances"]:
                label = instance.get("hole_name")
                if label in holes:
                    ellipse = shape_from_polygon(instance["polygon"], bounds)
                    if ellipse is not None:
                        holes[label] = {"status": "visible", "ellipse": ellipse}
            count = sum(hole["status"] == "visible" for hole in holes.values())
            items.append(
                {
                    "image_sha256": digest,
                    "split": row["split"],
                    "roi_bbox_xyxy": bounds,
                    "reason": f"待补标或复核 · {count}/9 个自动候选"
                    if row.get("excluded")
                    else f"已有 AI 轮廓 · {count}/9 个自动候选",
                    "holes": holes if saved is None else saved["holes"],
                    "review_status": "pending" if saved is None else saved["review_status"],
                    "reviewer": "" if saved is None else saved["reviewer"],
                    "exclusion_reason": "" if saved is None else saved.get("exclusion_reason", ""),
                    "revision": "" if saved is None else sha256_file(path),
                    "needs_review": bool(row.get("excluded")) or row["split"] == "val",
                }
            )
        return items

    def image(self, digest):
        row = self.rows[digest]
        source = row["image_path"]
        if sha256_file(source) != digest:
            raise ValueError("原图指纹已改变。")
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解码原图。")
        x0, y0, x1, y1 = row["roi_bbox_xyxy"]
        if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
            raise ValueError("无效的原图裁剪范围。")
        ok, encoded = cv2.imencode(".png", image[y0:y1, x0:x1])
        if not ok:
            raise ValueError("无法转换原图。")
        return encoded.tobytes()

    def save(self, message):
        digest = message.get("image_sha256")
        row = self.rows.get(digest)
        if row is None:
            raise ValueError("图像不在复核队列。")
        path = self.saved_path(digest)
        current_revision = sha256_file(path) if path.is_file() else ""
        if message.get("revision", "") != current_revision:
            raise ValueError("此图已在另一页面保存，请刷新后重试。")
        if sha256_file(row["image_path"]) != digest:
            raise ValueError("原图指纹已改变。")
        status = message.get("review_status")
        reviewer = message.get("reviewer", "")
        reason = message.get("exclusion_reason", "")
        if status not in {"draft", "reviewed", "excluded"}:
            raise ValueError("未知的复核状态。")
        if (
            not isinstance(reviewer, str)
            or len(reviewer) > 100
            or (status != "draft" and not reviewer.strip())
        ):
            raise ValueError("确认或排除时请填写复核人。")
        if not isinstance(reason, str) or len(reason) > 500 or (status == "excluded" and not reason.strip()):
            raise ValueError("排除时请注明原因。")
        data = {
            "image_sha256": digest,
            "image": row["image"],
            "split": row["split"],
            "group_id": row["group_id"],
            "roi_bbox_xyxy": row["roi_bbox_xyxy"],
            "review_status": status,
            "reviewer": reviewer.strip(),
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "exclusion_reason": reason.strip() if status == "excluded" else "",
            "holes": validate_holes(message.get("holes"), row["roi_bbox_xyxy"], status),
        }
        atomic_persist_json(path, data)
        return sha256_file(path)


def create_server(dataset, output, port=0, *, image_root=ROOT / "dataset/vision/images"):
    store = EllipseReviewStore(dataset, output, image_root=image_root)
    token = secrets.token_urlsafe(32)

    class Handler(ReviewRequestHandler):
        def do_GET(self):
            if not self.valid_host():
                self.reply(403, {"error": "请使用本机复核地址。"})
                return
            route = urlsplit(self.path).path
            try:
                if route == "/":
                    payload = json.dumps({"token": token, "items": store.snapshot()}, ensure_ascii=False)
                    page = TEMPLATE.read_text(encoding="utf-8-sig").replace(
                        "__HOLE_REVIEW_BOOTSTRAP__", payload.replace("<", "\\u003c")
                    )
                    self.reply(200, page.encode("utf-8"), "text/html; charset=utf-8")
                elif route.startswith("/image/") and route[7:] in store.rows:
                    self.reply(200, store.image(route[7:]), "image/png")
                else:
                    self.reply(404, {"error": "未找到复核内容。"})
            except (ValueError, OSError, TypeError, cv2.error) as exc:
                self.reply(409, {"error": str(exc)})

        def do_POST(self):
            if not self.valid_write_token(token):
                self.reply(403, {"error": "页面已失效，请刷新。"})
                return
            if urlsplit(self.path).path != "/api/save":
                self.reply(404, {"error": "未知操作。"})
                return
            try:
                revision = store.save(self.read_json())
                self.reply(200, {"saved": True, "revision": revision})
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self.reply(409, {"error": str(exc)})

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=REVIEWS)
    parser.add_argument("--image-root", type=Path, default=ROOT / "dataset/vision/images")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = create_server(args.dataset, args.output, args.port, image_root=args.image_root)
    print(f"http://127.0.0.1:{server.server_port}/", flush=True)
    serve_review(server, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
