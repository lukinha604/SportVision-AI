from __future__ import annotations

import argparse
import json
import math
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def load_sport_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Sport config must be a YAML object: {path}")
    classes = config.get("classes")
    field_size = config.get("field_size_m")
    if not isinstance(classes, dict) or not classes:
        raise ValueError("Sport config must define a non-empty 'classes' mapping")
    if not isinstance(field_size, dict) or not all(
        math.isfinite(float(field_size.get(key, 0))) and float(field_size[key]) > 0
        for key in ("length", "width")
    ):
        raise ValueError("Sport config field_size_m must contain positive length and width")
    return config


def load_homography(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    with path.open(encoding="utf-8") as file:
        calibration = json.load(file)

    image_points = np.asarray(calibration.get("image_points"), dtype=np.float32)
    field_points = np.asarray(calibration.get("field_points_m"), dtype=np.float32)
    if (
        image_points.ndim != 2
        or field_points.ndim != 2
        or image_points.shape != field_points.shape
        or image_points.shape[1] != 2
        or image_points.shape[0] < 4
        or not np.isfinite(image_points).all()
        or not np.isfinite(field_points).all()
    ):
        raise ValueError(
            "Calibration requires matching finite image_points and field_points_m arrays "
            "with at least four 2D correspondences"
        )

    homography, _ = cv2.findHomography(image_points, field_points, method=0)
    if homography is None or not np.isfinite(homography).all():
        raise ValueError("Could not compute homography from calibration points")
    return homography


def project_to_field(
    point: tuple[float, float], homography: np.ndarray
) -> tuple[float, float]:
    source = np.asarray([[[point[0], point[1]]]], dtype=np.float32)
    projected = cv2.perspectiveTransform(source, homography)[0, 0]
    return float(projected[0]), float(projected[1])


def analyze_video(
    input_path: Path,
    output_dir: Path,
    model_path: str,
    sport_config_path: Path,
    calibration_path: Path | None,
    confidence: float,
    image_size: int,
    device: str | None,
) -> dict[str, Any]:
    config = load_sport_config(sport_config_path)
    homography = load_homography(calibration_path)
    class_ids = sorted({int(value) for value in config["classes"].values()})

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"Video reports an invalid frame rate ({fps})")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    session_started_at = datetime.now(timezone.utc)
    session_id = str(uuid.uuid4())
    output_dir.mkdir(parents=True, exist_ok=True)
    detections_path = output_dir / f"{input_path.stem}.detections.jsonl"
    model = YOLO(model_path)
    tracks: dict[int, dict[str, Any]] = {}
    class_counts: Counter[str] = Counter()
    processed_frames = 0

    try:
        with detections_path.open("w", encoding="utf-8") as detections_file:
            frame_number = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=class_ids,
                    conf=confidence,
                    imgsz=image_size,
                    device=device,
                    verbose=False,
                )
                observed_at = session_started_at + timedelta(seconds=frame_number / fps)
                result = results[0]
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    coordinates = boxes.xyxy.cpu().tolist()
                    class_values = boxes.cls.int().cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    track_ids = (
                        boxes.id.int().cpu().tolist()
                        if boxes.id is not None
                        else [None] * len(coordinates)
                    )
                    for detection_index, (xyxy, class_id, score, track_id) in enumerate(
                        zip(coordinates, class_values, confidences, track_ids, strict=True)
                    ):
                        x1, y1, x2, y2 = (float(value) for value in xyxy)
                        class_name = str(result.names.get(class_id, class_id))
                        field_x_m: float | None = None
                        field_y_m: float | None = None
                        speed_kmh: float | None = None
                        distance_m: float | None = None

                        # The bottom-center of a detection approximates its ground contact point.
                        if homography is not None:
                            field_x_m, field_y_m = project_to_field(
                                ((x1 + x2) / 2.0, y2), homography
                            )
                            if track_id is not None:
                                track_id = int(track_id)
                                track = tracks.setdefault(
                                    track_id,
                                    {
                                        "track_id": track_id,
                                        "class_name": class_name,
                                        "distance_m": 0.0,
                                        "max_speed_kmh": 0.0,
                                        "last_position": None,
                                    },
                                )
                                previous = track["last_position"]
                                if previous is not None:
                                    elapsed = (observed_at - previous["observed_at"]).total_seconds()
                                    if elapsed > 0:
                                        displacement = math.hypot(
                                            field_x_m - previous["x_m"],
                                            field_y_m - previous["y_m"],
                                        )
                                        speed_kmh = displacement / elapsed * 3.6
                                        track["distance_m"] += displacement
                                        track["max_speed_kmh"] = max(
                                            track["max_speed_kmh"], speed_kmh
                                        )
                                track["last_position"] = {
                                    "x_m": field_x_m,
                                    "y_m": field_y_m,
                                    "observed_at": observed_at,
                                }
                                distance_m = track["distance_m"]

                        record = {
                            "session_id": session_id,
                            "observed_at": observed_at.isoformat(),
                            "frame_number": frame_number,
                            "detection_index": detection_index,
                            "track_id": int(track_id) if track_id is not None else None,
                            "class_name": class_name,
                            "confidence": float(score),
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "field_x_m": field_x_m,
                            "field_y_m": field_y_m,
                            "speed_kmh": speed_kmh,
                            "distance_m": distance_m,
                        }
                        detections_file.write(json.dumps(record, separators=(",", ":")) + "\n")
                        class_counts[class_name] += 1

                processed_frames += 1
                frame_number += 1
    finally:
        capture.release()

    summary = {
        "session_id": session_id,
        "source": str(input_path),
        "sport": config.get("sport", "unknown"),
        "started_at": session_started_at.isoformat(),
        "fps": fps,
        "source_frame_count": frame_count,
        "processed_frame_count": processed_frames,
        "duration_seconds": processed_frames / fps,
        "homography_applied": homography is not None,
        "detection_counts_by_class": dict(class_counts),
        "tracks": [
            {
                "track_id": track["track_id"],
                "class_name": track["class_name"],
                "distance_m": track["distance_m"],
                "max_speed_kmh": track["max_speed_kmh"],
            }
            for track in sorted(tracks.values(), key=lambda item: item["track_id"])
        ],
        "detections_file": str(detections_path),
    }
    summary_path = output_dir / f"{input_path.stem}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a sports video with YOLO and ByteTrack")
    parser.add_argument("--input", type=Path, required=True, help="Path to a video file")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model name or weights path")
    parser.add_argument(
        "--sport-config", type=Path, default=Path("configs/sports/futebol.yaml")
    )
    parser.add_argument("--calibration", type=Path, help="JSON image-to-field point correspondences")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", help="Ultralytics device, e.g. '0' or 'cpu'")
    args = parser.parse_args()
    if not 0.0 < args.confidence <= 1.0:
        parser.error("--confidence must be greater than 0 and at most 1")
    if args.image_size <= 0:
        parser.error("--image-size must be positive")
    if not args.input.is_file():
        parser.error(f"Input video does not exist or is not a file: {args.input}")
    if not args.sport_config.is_file():
        parser.error(f"Sport config does not exist: {args.sport_config}")
    if args.calibration is not None and not args.calibration.is_file():
        parser.error(f"Calibration file does not exist: {args.calibration}")
    return args


def main() -> None:
    args = parse_args()
    summary = analyze_video(
        input_path=args.input,
        output_dir=args.output_dir,
        model_path=args.model,
        sport_config_path=args.sport_config,
        calibration_path=args.calibration,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
