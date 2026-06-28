import argparse
import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


HSVRange = Tuple[Tuple[int, int, int], Tuple[int, int, int]]
Rect = Tuple[int, int, int, int]
RGB = Tuple[int, int, int]
BGR = Tuple[int, int, int]


@dataclass(frozen=True)
class ColorRule:
    name: str
    ranges: Sequence[HSVRange]
    bgr: BGR
    text_bgr: BGR = (255, 255, 255)


@dataclass(frozen=True)
class SampleResult:
    name: str
    rgb: RGB
    hsv: Tuple[float, float, float]
    rect: Rect
    confidence: float


@dataclass(frozen=True)
class Detection:
    area: int
    rule: ColorRule
    contour: np.ndarray
    rect: Rect
    label: str
    rgb: RGB
    confidence: float


COLOR_RULES: Sequence[ColorRule] = (
    ColorRule("Black", (((0, 0, 0), (179, 255, 55)),), (20, 20, 20)),
    ColorRule("White", (((0, 0, 205), (179, 45, 255)),), (245, 245, 245), (20, 20, 20)),
    ColorRule("Gray", (((0, 0, 56), (179, 45, 204)),), (150, 150, 150)),
    ColorRule("Brown", (((0, 55, 45), (24, 255, 155)),), (42, 90, 165)),
    ColorRule(
        "Red",
        (((0, 70, 70), (10, 255, 255)), ((170, 70, 70), (179, 255, 255))),
        (35, 35, 230),
    ),
    ColorRule("Orange", (((11, 75, 110), (22, 255, 255)),), (0, 140, 255)),
    ColorRule("Yellow", (((23, 65, 115), (35, 255, 255)),), (0, 230, 255), (20, 20, 20)),
    ColorRule("Green", (((36, 50, 60), (85, 255, 255)),), (60, 190, 60)),
    ColorRule("Cyan", (((86, 50, 70), (99, 255, 255)),), (220, 210, 45), (20, 20, 20)),
    ColorRule("Blue", (((100, 55, 60), (130, 255, 255)),), (230, 90, 40)),
    ColorRule("Purple", (((131, 45, 60), (150, 255, 255)),), (190, 65, 180)),
    ColorRule("Pink", (((151, 45, 80), (169, 255, 255)),), (205, 85, 255), (20, 20, 20)),
)
COLOR_RULE_BY_NAME = {rule.name: rule for rule in COLOR_RULES}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect the color of an object shown to the webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index. Usually 0.")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height.")
    parser.add_argument(
        "--mode",
        choices=("focus", "all"),
        default="focus",
        help="focus detects the centered object; all scans the whole frame.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=2500,
        help="Smallest colored region to outline.",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.55,
        help="Ignore huge regions, usually the background. Range: 0.0 to 1.0.",
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=6,
        help="Maximum labels shown in all-scan mode.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=70,
        help="Center sample square size in pixels.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Do not mirror the webcam image.",
    )
    return parser.parse_args()


def make_mask(hsv_frame: np.ndarray, ranges: Iterable[HSVRange]) -> np.ndarray:
    mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        lower_bound = np.array(lower, dtype=np.uint8)
        upper_bound = np.array(upper, dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_frame, lower_bound, upper_bound))
    return mask


def clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def rule_for_name(name: str) -> ColorRule:
    return COLOR_RULE_BY_NAME.get(name, COLOR_RULE_BY_NAME["Gray"])


def classify_hsv(hsv_pixel: Sequence[float]) -> str:
    hue, saturation, value = hsv_pixel

    if value <= 55:
        return "Black"
    if saturation <= 45 and value >= 205:
        return "White"
    if saturation <= 45:
        return "Gray"
    if value <= 155 and (hue <= 24 or hue >= 170):
        return "Brown"
    if hue <= 10 or hue >= 170:
        return "Red"
    if hue <= 22:
        return "Orange"
    if hue <= 35:
        return "Yellow"
    if hue <= 85:
        return "Green"
    if hue <= 99:
        return "Cyan"
    if hue <= 130:
        return "Blue"
    if hue <= 150:
        return "Purple"
    return "Pink"


def bgr_to_rgb_tuple(bgr: Sequence[float]) -> RGB:
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def average_color(frame: np.ndarray, hsv_frame: np.ndarray, mask: np.ndarray) -> Tuple[str, RGB]:
    mean_hsv = cv2.mean(hsv_frame, mask=mask)[:3]
    mean_bgr = cv2.mean(frame, mask=mask)[:3]
    return classify_hsv(mean_hsv), bgr_to_rgb_tuple(mean_bgr)


def sample_center_color(frame: np.ndarray, hsv_frame: np.ndarray, sample_size: int) -> SampleResult:
    height, width = frame.shape[:2]
    half = max(15, sample_size // 2)
    center_x, center_y = width // 2, height // 2
    x1, y1 = max(0, center_x - half), max(0, center_y - half)
    x2, y2 = min(width, center_x + half), min(height, center_y + half)

    roi_bgr = frame[y1:y2, x1:x2]
    roi_hsv = hsv_frame[y1:y2, x1:x2]
    flat_bgr = roi_bgr.reshape(-1, 3)
    flat_hsv = roi_hsv.reshape(-1, 3)

    saturation = flat_hsv[:, 1]
    value = flat_hsv[:, 2]
    dark_mask = value <= 55
    light_neutral_mask = (saturation <= 45) & (value >= 190)
    colorful_mask = (saturation > 45) & (value > 55)

    if np.mean(dark_mask) >= 0.55:
        chosen_mask = dark_mask
    elif np.mean(light_neutral_mask) >= 0.55:
        chosen_mask = light_neutral_mask
    elif np.mean(colorful_mask) >= 0.18:
        chosen_mask = colorful_mask
    else:
        chosen_mask = np.ones(flat_hsv.shape[0], dtype=bool)

    chosen_hsv = flat_hsv[chosen_mask]
    chosen_bgr = flat_bgr[chosen_mask]
    median_hsv = np.median(chosen_hsv, axis=0)
    median_bgr = np.median(chosen_bgr, axis=0)
    name = classify_hsv(median_hsv)

    rule_mask = make_mask(roi_hsv, rule_for_name(name).ranges)
    confidence = cv2.countNonZero(rule_mask) / float(rule_mask.size)

    return SampleResult(
        name=name,
        rgb=bgr_to_rgb_tuple(median_bgr),
        hsv=(float(median_hsv[0]), float(median_hsv[1]), float(median_hsv[2])),
        rect=(x1, y1, x2, y2),
        confidence=confidence,
    )


def find_focus_object(
    frame: np.ndarray,
    hsv_frame: np.ndarray,
    sample: SampleResult,
    min_area: int,
    max_area_ratio: float,
) -> Optional[Detection]:
    rule = rule_for_name(sample.name)
    mask = clean_mask(make_mask(hsv_frame, rule.ranges))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_area = frame.shape[0] * frame.shape[1]
    max_area = frame_area * max_area_ratio
    focus_min_area = max(250, min_area // 3)
    sx1, sy1, sx2, sy2 = sample.rect
    sample_area = max(1, (sx2 - sx1) * (sy2 - sy1))
    center_x = (sx1 + sx2) / 2.0
    center_y = (sy1 + sy2) / 2.0

    best_detection: Optional[Detection] = None
    best_score = -1.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < focus_min_area or area > max_area:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        if width < 12 or height < 12:
            continue

        contour_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        overlap = cv2.countNonZero(contour_mask[sy1:sy2, sx1:sx2])
        center_inside = cv2.pointPolygonTest(contour, (center_x, center_y), False) >= 0
        if overlap <= 0 and not center_inside:
            continue

        object_name, object_rgb = average_color(frame, hsv_frame, contour_mask)
        distance = math.hypot((x + width / 2.0) - center_x, (y + height / 2.0) - center_y)
        overlap_score = overlap / sample_area
        score = overlap_score * 100000.0 + min(area, 60000.0) - distance * 25.0

        confidence = max(sample.confidence, min(1.0, overlap_score))
        detection = Detection(
            area=int(area),
            rule=rule,
            contour=contour,
            rect=(x, y, width, height),
            label=object_name if object_name != rule.name else rule.name,
            rgb=object_rgb,
            confidence=confidence,
        )

        if score > best_score:
            best_score = score
            best_detection = detection

    return best_detection


def find_colored_objects(
    frame: np.ndarray,
    hsv_frame: np.ndarray,
    min_area: int,
    max_area_ratio: float,
    max_detections: int,
) -> List[Detection]:
    frame_area = frame.shape[0] * frame.shape[1]
    max_area = frame_area * max_area_ratio
    detections: List[Detection] = []
    assigned = np.zeros(frame.shape[:2], dtype=np.uint8)

    for rule in COLOR_RULES:
        mask = make_mask(hsv_frame, rule.ranges)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(assigned))
        mask = clean_mask(mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            if width < 24 or height < 24:
                continue

            object_mask = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(object_mask, [contour], -1, 255, -1)
            sampled_name, sampled_rgb = average_color(frame, hsv_frame, object_mask)
            label = sampled_name if sampled_name != rule.name else rule.name
            confidence = min(1.0, area / max(1.0, frame_area * 0.08))
            detections.append(
                Detection(
                    area=int(area),
                    rule=rule,
                    contour=contour,
                    rect=(x, y, width, height),
                    label=label,
                    rgb=sampled_rgb,
                    confidence=confidence,
                )
            )
            cv2.drawContours(assigned, [contour], -1, 255, -1)

    detections.sort(key=lambda item: item.area, reverse=True)
    return detections[:max(1, max_detections)]


def draw_label(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color: BGR,
    text_color: BGR = (255, 255, 255),
) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    top_left = (max(0, x), max(0, y - height - baseline - 8))
    bottom_right = (min(frame.shape[1] - 1, x + width + 12), min(frame.shape[0] - 1, y + 4))

    cv2.rectangle(frame, top_left, bottom_right, color, -1)
    cv2.putText(
        frame,
        text,
        (top_left[0] + 6, bottom_right[1] - baseline - 3),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_detections(frame: np.ndarray, detections: Sequence[Detection]) -> None:
    for detection in detections:
        x, y, width, height = detection.rect
        cv2.drawContours(frame, [detection.contour], -1, detection.rule.bgr, 2)
        cv2.rectangle(frame, (x, y), (x + width, y + height), detection.rule.bgr, 2)
        draw_label(
            frame,
            f"{detection.label} RGB{detection.rgb}",
            (x, y),
            detection.rule.bgr,
            detection.rule.text_bgr,
        )


def draw_center_target(frame: np.ndarray, sample: SampleResult) -> None:
    x1, y1, x2, y2 = sample.rect
    rule = rule_for_name(sample.name)
    color = rule.bgr
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.line(frame, (center_x - 14, center_y), (center_x + 14, center_y), color, 2)
    cv2.line(frame, (center_x, center_y - 14), (center_x, center_y + 14), color, 2)


def put_text(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    scale: float,
    color: BGR,
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_focus_panel(
    frame: np.ndarray,
    sample: SampleResult,
    detection: Optional[Detection],
    mode: str,
    mirrored: bool,
) -> None:
    active_name = detection.label if detection else sample.name
    active_rgb = detection.rgb if detection else sample.rgb
    active_confidence = detection.confidence if detection else sample.confidence
    active_rule = rule_for_name(active_name)

    x, y, width, height = 18, 18, 430, 126
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (28, 28, 28), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0, frame)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (235, 235, 235), 1)

    cv2.rectangle(frame, (x + 18, y + 22), (x + 82, y + 86), active_rule.bgr, -1)
    cv2.rectangle(frame, (x + 18, y + 22), (x + 82, y + 86), (235, 235, 235), 2)

    put_text(frame, "Detected color", (x + 102, y + 36), 0.52, (210, 210, 210), 1)
    put_text(frame, active_name, (x + 102, y + 76), 1.12, (255, 255, 255), 2)
    put_text(frame, f"RGB {active_rgb}", (x + 102, y + 108), 0.62, (235, 235, 235), 1)

    status = "locked" if detection else "center sample"
    mirror_text = "mirror on" if mirrored else "mirror off"
    footer = f"{mode} mode | {status} | confidence {active_confidence * 100:.0f}% | {mirror_text}"
    put_text(frame, footer, (x + 18, y + height - 12), 0.46, (205, 205, 205), 1)


def draw_focus_result(
    frame: np.ndarray,
    sample: SampleResult,
    detection: Optional[Detection],
    mode: str,
    mirrored: bool,
) -> None:
    if detection:
        x, y, width, height = detection.rect
        cv2.drawContours(frame, [detection.contour], -1, detection.rule.bgr, 3)
        cv2.rectangle(frame, (x, y), (x + width, y + height), detection.rule.bgr, 2)

    draw_center_target(frame, sample)
    draw_focus_panel(frame, sample, detection, mode, mirrored)


def draw_all_panel(frame: np.ndarray, detections: Sequence[Detection], mirrored: bool) -> None:
    x, y, width, height = 18, 18, 310, 74
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (28, 28, 28), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0, frame)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (235, 235, 235), 1)
    put_text(frame, "All-scan mode", (x + 16, y + 30), 0.62, (255, 255, 255), 2)
    mirror_text = "mirror on" if mirrored else "mirror off"
    put_text(frame, f"objects {len(detections)} | {mirror_text}", (x + 16, y + 58), 0.5, (215, 215, 215), 1)


def save_screenshot(frame: np.ndarray) -> str:
    output_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    filename = f"color_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    path = os.path.join(output_dir, filename)
    cv2.imwrite(path, frame)
    return path


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(camera_index)

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    return capture


def main() -> None:
    args = parse_args()
    min_area = max(100, args.min_area)
    max_area_ratio = min(max(args.max_area_ratio, 0.05), 1.0)
    max_detections = max(1, args.max_detections)
    sample_size = max(30, args.sample_size)
    mirrored = not args.no_mirror
    mode = args.mode

    capture = open_camera(args.camera, args.width, args.height)
    if not capture.isOpened():
        raise SystemExit(
            f"Could not open camera {args.camera}. Try --camera 1 or check webcam permissions."
        )

    window_name = "Real-Time Colour Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = capture.read()
        if not ok:
            print("Could not read from the webcam.")
            break

        if mirrored:
            frame = cv2.flip(frame, 1)

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv_frame = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        sample = sample_center_color(frame, hsv_frame, sample_size)
        if mode == "all":
            detections = find_colored_objects(
                frame,
                hsv_frame,
                min_area,
                max_area_ratio,
                max_detections,
            )
            draw_detections(frame, detections)
            draw_center_target(frame, sample)
            draw_all_panel(frame, detections, mirrored)
        else:
            detection = find_focus_object(frame, hsv_frame, sample, min_area, max_area_ratio)
            draw_focus_result(frame, sample, detection, mode, mirrored)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q")):
            break
        if key == ord("s"):
            path = save_screenshot(frame)
            print(f"Saved screenshot: {path}")
        elif key in (ord("+"), ord("=")):
            min_area += 200
        elif key in (ord("-"), ord("_")):
            min_area = max(100, min_area - 200)
        elif key == ord("m"):
            mirrored = not mirrored
        elif key == ord("a"):
            mode = "all" if mode == "focus" else "focus"

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
