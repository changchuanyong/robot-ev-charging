"""Inspect hole-segmentation training runs and recommend keep/archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ev_charging.paths import PROJECT_ROOT

RUNS = PROJECT_ROOT / "runs"
CONFIG = PROJECT_ROOT / "config"
DEFAULT_KEEP = frozenset(
    {
        "hole_seg_final40",
        "hole_seg_map90_1280_r2_b2_s0",
        "hole_seg_map90_960_r2_s0",
        "hole_seg_ellipse960",
        "detect_split_20261104T141428Z_0ba4dbaf",
    }
)


def _active_runs() -> set[str]:
    try:
        import psutil
    except ImportError:
        return set()
    names = set()
    for process in psutil.process_iter(["cmdline"]):
        try:
            cmdline = process.info.get("cmdline") or []
        except psutil.Error:
            continue
        for index, part in enumerate(cmdline):
            if part == "--output" and index + 1 < len(cmdline):
                path = Path(cmdline[index + 1])
                if path.parent.name == "runs":
                    names.add(path.name)
    return names


def _report(path: Path) -> dict:
    report = path / "training_report.json"
    if not report.is_file():
        return {}
    try:
        return json.loads(report.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def _last_metrics(path: Path) -> dict:
    csv = path / "results.csv"
    if not csv.is_file():
        return {}
    lines = csv.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 2:
        return {}
    header = [value.strip() for value in lines[0].split(",")]
    return {key: value.strip() for key, value in zip(header, lines[-1].split(","))}


def _referenced(name: str) -> bool:
    for path in CONFIG.glob("*.json"):
        try:
            if name in path.read_text(encoding="utf-8-sig"):
                return True
        except OSError:
            continue
    return False


def _tracked(name: str) -> bool:
    import subprocess

    try:
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", f"runs/{name}/weights/best.pt"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return result.returncode == 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="append", default=[], help="Extra run to keep")
    parser.add_argument("--active", action="append", default=[], help="Run currently training")
    parser.add_argument("--no-default-keep", action="store_true", help="Ignore the built-in keep set")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    active = _active_runs() | set(args.active)
    keep = (set() if args.no_default_keep else set(DEFAULT_KEEP)) | set(args.keep) | active
    completed = [path for path in RUNS.iterdir() if path.is_dir() and _report(path).get("status") == "completed"]
    newest = max(completed, key=lambda path: path.stat().st_mtime, default=None)
    if newest is not None:
        keep.add(newest.name)
    rows = []
    for path in sorted(RUNS.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
        if not path.is_dir() or path.name.startswith("."):
            continue
        report, metrics = _report(path), _last_metrics(path)
        params = report.get("training_parameters") or {}
        reasons = []
        if path.name in active:
            reasons.append("active")
        if _tracked(path.name):
            reasons.append("tracked")
        if _referenced(path.name):
            reasons.append("config")
        if newest is not None and path.name == newest.name:
            reasons.append("newest")
        if path.name in keep:
            reasons.append("keep-list")
        rows.append(
            {
                "run": path.name,
                "action": "KEEP" if reasons else "ARCHIVE",
                "reason": ",".join(reasons) or "unreferenced",
                "status": report.get("status"),
                "epochs": f"{report.get('completed_epochs')}/{report.get('requested_epochs')}",
                "mask_map50_95": metrics.get("metrics/mAP50-95(M)"),
                "imgsz": params.get("imgsz"),
                "batch": params.get("batch"),
                "data": Path(str(report.get("dataset", {}).get("yaml") or "")).parent.name,
            }
        )
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        print(
            f"{row['action']:7s} {row['run']:42s} {row['reason']:22s} "
            f"{str(row['status']):10s} ep={row['epochs']:8s} "
            f"mask={str(row['mask_map50_95']):8s} imgsz={row['imgsz']} "
            f"b={row['batch']} data={row['data']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
