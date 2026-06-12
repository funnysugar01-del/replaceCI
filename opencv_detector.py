"""OpenCV 템플릿 매칭 기반 로고 탐지 (로컬 Python Vision)."""

from pathlib import Path

import cv2
import numpy as np

from gemini_analyzer import BoundingBox, DetectionResult, LogoDetection


class OpenCVDetectionError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def detect_logos(
    image_path: str,
    ref_path: str,
    company_hint: str = "",
    threshold: float = 0.75,
    max_logos: int = 10,
) -> DetectionResult:
    """단일 참조 이미지로 탐지한다."""
    return detect_logos_from_refs(
        image_path=image_path,
        refs=[("참조 로고", ref_path)],
        company_hint=company_hint,
        threshold=threshold,
        max_logos=max_logos,
    )


def detect_logos_from_refs(
    image_path: str,
    refs: list[tuple[str, str]],
    company_hint: str = "",
    threshold: float = 0.75,
    max_logos: int = 10,
) -> DetectionResult:
    """
    참조 로고 이미지(들)로 원본에서 매칭 위치를 찾는다.

    이미지마다 크기·위치가 달라도 매 실행 시 템플릿 매칭으로 동적 탐지한다.
    참조가 여러 개이면 각각에서 최적 매칭 1건을 찾는다 (상단/하단 등).
    """
    source_file = Path(image_path)
    if not source_file.is_file():
        raise OpenCVDetectionError(f"원본 이미지를 찾을 수 없습니다: {image_path}")
    if not refs:
        raise OpenCVDetectionError("참조 로고 이미지가 없습니다.")

    source_bgr = _imread_unicode(source_file)
    if source_bgr is None:
        raise OpenCVDetectionError("원본 이미지를 읽을 수 없습니다.")

    source_gray = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2GRAY)
    source_h, source_w = source_gray.shape[:2]

    logos: list[LogoDetection] = []
    for label, ref in refs:
        ref_file = Path(ref)
        if not ref_file.is_file():
            raise OpenCVDetectionError(f"참조 로고를 찾을 수 없습니다: {ref}")

        template_bgr = _imread_unicode(ref_file)
        if template_bgr is None:
            raise OpenCVDetectionError(f"참조 로고를 읽을 수 없습니다: {ref}")

        template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        matches = _match_multiscale(
            source_gray,
            template_gray,
            threshold,
            max_logos=1,
        )
        filtered = _reject_background_matches(matches, source_w, source_h)
        if not filtered:
            continue

        best = filtered[0]
        logos.append(
            LogoDetection(
                logo_box=best["box"],
                location=label,
                confidence=best["score"],
            )
        )

    logos = _deduplicate_logos(logos)

    if not logos:
        raise OpenCVDetectionError(
            "OpenCV로 로고를 찾지 못했습니다. "
            "refs/ 폴더의 참조 이미지를 동그라미 친 브랜딩 영역으로 다시 잘라 주세요. "
            "crop-ref 명령을 사용할 수 있습니다."
        )

    avg_confidence = sum(item.confidence for item in logos) / len(logos)
    return DetectionResult(
        logos=logos,
        company_hint=company_hint,
        confidence=avg_confidence,
    )


def _imread_unicode(image_file: Path) -> np.ndarray | None:
    """Windows 한글 경로를 포함한 이미지 파일을 읽는다."""
    file_bytes = np.fromfile(str(image_file), dtype=np.uint8)
    if file_bytes.size == 0:
        return None
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def _reject_background_matches(
    matches: list[dict],
    source_w: int,
    source_h: int,
) -> list[dict]:
    """사진 바깥 여백(배경)에 잡힌 오탐을 제거한다."""
    margin_x = source_w * 0.08
    margin_y = source_h * 0.04
    kept: list[dict] = []

    for match in matches:
        box = match["box"]
        center_x = box["x"] + box["width"] / 2
        center_y = box["y"] + box["height"] / 2
        if center_x < margin_x or center_x > source_w - margin_x:
            continue
        if center_y < margin_y or center_y > source_h - margin_y:
            continue
        kept.append(match)

    return kept


def _match_multiscale(
    source_gray: np.ndarray,
    template_gray: np.ndarray,
    threshold: float,
    max_logos: int,
) -> list[dict]:
    source_h, source_w = source_gray.shape[:2]
    template_h, template_w = template_gray.shape[:2]
    candidates: list[dict] = []

    scales = np.linspace(0.5, 1.6, 12)

    for scale in scales:
        scaled_w = max(8, int(template_w * scale))
        scaled_h = max(8, int(template_h * scale))
        if scaled_w >= source_w or scaled_h >= source_h:
            continue

        resized_template = cv2.resize(
            template_gray,
            (scaled_w, scaled_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
        result = cv2.matchTemplate(source_gray, resized_template, cv2.TM_CCOEFF_NORMED)
        peaks = _extract_local_peaks(result, threshold, scaled_w, scaled_h)

        for x, y, score in peaks:
            candidates.append(
                {
                    "box": {
                        "x": int(x),
                        "y": int(y),
                        "width": scaled_w,
                        "height": scaled_h,
                    },
                    "score": score,
                }
            )

    merged = _non_max_suppression(candidates, overlap_threshold=0.35)
    min_distance = max(200, int(min(source_w, source_h) * 0.08))
    return _filter_distinct_locations(merged, max_logos=max_logos, min_distance=min_distance)


def _extract_local_peaks(
    result: np.ndarray,
    threshold: float,
    template_w: int,
    template_h: int,
) -> list[tuple[int, int, float]]:
    """겹치는 픽셀 대신 국소 최대값만 후보로 사용한다."""
    peaks: list[tuple[int, int, float]] = []
    step = max(12, min(template_w, template_h) // 2)
    height, width = result.shape

    for y in range(0, height, step):
        for x in range(0, width, step):
            y2 = min(height, y + step)
            x2 = min(width, x + step)
            patch = result[y:y2, x:x2]
            if patch.size == 0:
                continue
            _, max_val, _, max_loc = cv2.minMaxLoc(patch)
            if max_val < threshold:
                continue
            peak_x = x + max_loc[0]
            peak_y = y + max_loc[1]
            peaks.append((peak_x, peak_y, float(max_val)))

    return peaks


def _filter_distinct_locations(
    candidates: list[dict],
    max_logos: int,
    min_distance: float,
) -> list[dict]:
    sorted_candidates = sorted(candidates, key=lambda item: item["score"], reverse=True)
    kept: list[dict] = []

    for candidate in sorted_candidates:
        center_x = candidate["box"]["x"] + candidate["box"]["width"] / 2
        center_y = candidate["box"]["y"] + candidate["box"]["height"] / 2
        is_distinct = True
        for selected in kept:
            selected_x = selected["box"]["x"] + selected["box"]["width"] / 2
            selected_y = selected["box"]["y"] + selected["box"]["height"] / 2
            distance = ((center_x - selected_x) ** 2 + (center_y - selected_y) ** 2) ** 0.5
            if distance < min_distance:
                is_distinct = False
                break
        if is_distinct:
            kept.append(candidate)
        if len(kept) >= max_logos:
            break

    return kept


def _deduplicate_logos(logos: list[LogoDetection]) -> list[LogoDetection]:
    kept: list[LogoDetection] = []
    for candidate in logos:
        if any(
            _intersection_over_union(candidate.logo_box, selected.logo_box) > 0.35
            for selected in kept
        ):
            continue
        kept.append(candidate)
    return kept


def _non_max_suppression(
    candidates: list[dict],
    overlap_threshold: float = 0.3,
) -> list[dict]:
    if not candidates:
        return []

    sorted_candidates = sorted(candidates, key=lambda item: item["score"], reverse=True)
    kept: list[dict] = []

    for candidate in sorted_candidates:
        if all(
            _intersection_over_union(candidate["box"], selected["box"]) < overlap_threshold
            for selected in kept
        ):
            kept.append(candidate)

    return kept


def _intersection_over_union(a: BoundingBox, b: BoundingBox) -> float:
    ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
    bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
    inter_x1 = max(a["x"], b["x"])
    inter_y1 = max(a["y"], b["y"])
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = a["width"] * a["height"]
    area_b = b["width"] * b["height"]
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0
