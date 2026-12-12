"""Curved lane detection demo using OpenCV.

Usage from the project root:
    python src/lane_detection.py --input data/solidWhiteRight.mp4

This is an educational video-processing demo, not a safety system.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


# Adjust these settings for your camera/video if the bird's-eye view is off.
LANE_WIDTH_METERS = 3.7
DEPARTURE_LIMIT_METERS = 0.45
SMOOTHING_FRAMES = 7
MIN_LANE_PIXELS = 250


def make_binary_mask(frame: np.ndarray) -> np.ndarray:
    """Combine white/yellow color masks with a horizontal-gradient mask."""
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    h_channel, l_channel, s_channel = cv2.split(hls)

    white = (l_channel >= 180) & (s_channel <= 120)
    yellow = (h_channel >= 12) & (h_channel <= 40)
    yellow &= (s_channel >= 70) & (l_channel >= 70)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    abs_sobel = np.absolute(sobel_x)
    max_value = float(abs_sobel.max())
    if max_value > 0:
        scaled = np.uint8(255 * abs_sobel / max_value)
        gradient = (scaled >= 20) & (scaled <= 120)
    else:
        gradient = np.zeros_like(gray, dtype=bool)

    combined = white | yellow | (gradient & (l_channel >= 60))
    mask = (combined.astype(np.uint8) * 255)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def perspective_matrices(width: int, height: int):
    src = np.float32([
        [0.43 * width, 0.63 * height],
        [0.57 * width, 0.63 * height],
        [0.96 * width, 0.98 * height],
        [0.04 * width, 0.98 * height],
    ])
    dst = np.float32([
        [0.25 * width, 0],
        [0.75 * width, 0],
        [0.75 * width, height - 1],
        [0.25 * width, height - 1],
    ])
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)


def fit_lane_pixels(binary_warped: np.ndarray, previous=None):
    """Find lane pixels with sliding windows, or search near prior fits."""
    height, width = binary_warped.shape
    histogram = np.sum(binary_warped[height // 2 :, :], axis=0)
    midpoint = width // 2
    left_base = int(np.argmax(histogram[:midpoint]))
    right_base = int(np.argmax(histogram[midpoint:]) + midpoint)
    nonzero_y, nonzero_x = binary_warped.nonzero()

    if previous is not None:
        left_fit, right_fit = previous
        margin = max(45, width // 18)
        left_keep = (nonzero_x > (np.polyval(left_fit, nonzero_y) - margin)) & (nonzero_x < (np.polyval(left_fit, nonzero_y) + margin))
        right_keep = (nonzero_x > (np.polyval(right_fit, nonzero_y) - margin)) & (nonzero_x < (np.polyval(right_fit, nonzero_y) + margin))
        left_inds, right_inds = np.flatnonzero(left_keep), np.flatnonzero(right_keep)
    else:
        n_windows = 9
        window_height = max(1, height // n_windows)
        margin = max(50, width // 12)
        min_pixels = 40
        left_inds_list, right_inds_list = [], []
        left_current, right_current = left_base, right_base
        for window in range(n_windows):
            y_low = height - (window + 1) * window_height
            y_high = height - window * window_height
            lx = np.flatnonzero((nonzero_y >= y_low) & (nonzero_y < y_high) & (nonzero_x >= left_current - margin) & (nonzero_x < left_current + margin))
            rx = np.flatnonzero((nonzero_y >= y_low) & (nonzero_y < y_high) & (nonzero_x >= right_current - margin) & (nonzero_x < right_current + margin))
            left_inds_list.append(lx)
            right_inds_list.append(rx)
            if len(lx) > min_pixels:
                left_current = int(np.mean(nonzero_x[lx]))
            if len(rx) > min_pixels:
                right_current = int(np.mean(nonzero_x[rx]))
        left_inds = np.concatenate(left_inds_list) if left_inds_list else np.array([], dtype=int)
        right_inds = np.concatenate(right_inds_list) if right_inds_list else np.array([], dtype=int)

    if len(left_inds) < MIN_LANE_PIXELS or len(right_inds) < MIN_LANE_PIXELS:
        return previous

    left_fit = np.polyfit(nonzero_y[left_inds], nonzero_x[left_inds], 2)
    right_fit = np.polyfit(nonzero_y[right_inds], nonzero_x[right_inds], 2)
    # Reject clearly implausible pairs, which helps avoid fitting road clutter.
    y_eval = height - 1
    lane_width = np.polyval(right_fit, y_eval) - np.polyval(left_fit, y_eval)
    if not (0.20 * width <= lane_width <= 0.85 * width):
        return previous
    return left_fit, right_fit


def lane_metrics(left_fit, right_fit, height: int, width: int):
    y_meters = np.linspace(0, height - 1, height) * (30.0 / height)
    xm_per_pix = LANE_WIDTH_METERS / (0.50 * width)
    ym_per_pix = 30.0 / height
    left_m = np.polyfit(y_meters, left_fit[0] * (np.arange(height) ** 2) * xm_per_pix + left_fit[1] * np.arange(height) * xm_per_pix + left_fit[2] * xm_per_pix, 2)
    right_m = np.polyfit(y_meters, right_fit[0] * (np.arange(height) ** 2) * xm_per_pix + right_fit[1] * np.arange(height) * xm_per_pix + right_fit[2] * xm_per_pix, 2)
    y_eval = (height - 1) * ym_per_pix

    def radius(fit):
        a, b = fit[0], fit[1]
        denom = abs(2 * a)
        return float("inf") if denom < 1e-9 else ((1 + (2 * a * y_eval + b) ** 2) ** 1.5) / denom

    left_radius, right_radius = radius(left_m), radius(right_m)
    curvature = (left_radius + right_radius) / 2
    lane_center = (np.polyval(left_fit, height - 1) + np.polyval(right_fit, height - 1)) / 2
    offset = (width / 2 - lane_center) * xm_per_pix  # positive means car is left of lane center
    return curvature, float(offset)


def render_overlay(frame, left_fit, right_fit, matrix_inverse, curvature, offset):
    height, width = frame.shape[:2]
    plot_y = np.linspace(0, height - 1, height).astype(np.int32)
    left_x = np.clip(np.polyval(left_fit, plot_y), 0, width - 1).astype(np.int32)
    right_x = np.clip(np.polyval(right_fit, plot_y), 0, width - 1).astype(np.int32)

    lane_warped = np.zeros_like(frame)
    polygon = np.vstack((np.column_stack((left_x, plot_y)), np.column_stack((right_x[::-1], plot_y[::-1]))))
    cv2.fillPoly(lane_warped, [polygon.astype(np.int32)], (40, 180, 40))
    left_points = np.column_stack((left_x, plot_y)).reshape(-1, 1, 2)
    right_points = np.column_stack((right_x, plot_y)).reshape(-1, 1, 2)
    cv2.polylines(lane_warped, [left_points, right_points], False, (0, 0, 255), 8)
    unwarped = cv2.warpPerspective(lane_warped, matrix_inverse, (width, height))
    output = cv2.addWeighted(frame, 1.0, unwarped, 0.32, 0)

    warning = abs(offset) >= DEPARTURE_LIMIT_METERS
    if warning:
        side = "LEFT" if offset > 0 else "RIGHT"
        status = f"DEMO WARNING: vehicle {side} of lane center"
        color = (0, 0, 255)
    else:
        status = "Lane position: OK"
        color = (0, 220, 0)
    curve_text = "straight / unknown" if curvature > 100000 else f"{curvature:.0f} m"
    cv2.putText(output, f"Curvature: {curve_text}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output, f"Offset: {abs(offset):.2f} m {'left' if offset > 0 else 'right'} of center", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output, status, (30, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 3, cv2.LINE_AA)
    return output


def process_video(input_path: Path, output_path: Path):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        raise SystemExit("The video has invalid frame dimensions.")

    matrix, matrix_inverse = perspective_matrices(width, height)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"Could not create output video: {output_path}")

    fit_history = deque(maxlen=SMOOTHING_FRAMES)
    previous = None
    frames = 0
    start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        binary = make_binary_mask(frame)
        warped = cv2.warpPerspective(binary, matrix, (width, height), flags=cv2.INTER_NEAREST)
        fits = fit_lane_pixels(warped, previous)
        if fits is None:
            output = frame.copy()
            cv2.putText(output, "Lane not detected - adjust thresholds/ROI", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            fit_history.append(fits)
            left_fit = np.mean([item[0] for item in fit_history], axis=0)
            right_fit = np.mean([item[1] for item in fit_history], axis=0)
            previous = (left_fit, right_fit)
            curvature, offset = lane_metrics(left_fit, right_fit, height, width)
            output = render_overlay(frame, left_fit, right_fit, matrix_inverse, curvature, offset)
        writer.write(output)
        frames += 1
        if frames % 100 == 0:
            print(f"Processed {frames} frames...")

    elapsed = time.perf_counter() - start
    cap.release()
    writer.release()
    print(f"Saved {frames} frames to: {output_path}")
    if frames and elapsed > 0:
        print(f"Processing speed: {frames / elapsed:.1f} FPS ({frames} frames in {elapsed:.1f} s, {width}x{height})")


def main():
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    parser = argparse.ArgumentParser(description="Curved lane detection ADAS demo")
    parser.add_argument("--input", type=Path, default=project_dir / "data/challenge.mp4", help="Input road video")
    parser.add_argument("--output", type=Path, default=project_dir / "output" / "lane_curved_adas.mp4", help="Output annotated video")
    args = parser.parse_args()
    process_video(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
