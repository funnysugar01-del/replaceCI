"""Gemini Vision API 호출 및 bounding box 좌표 추출."""

import base64
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image

MODEL_NAME = "gemini-2.5-flash"
MAX_DETECTION_SIZE = 1920
_ENV_PATH = Path(__file__).resolve().parent / ".env"

MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class BoundingBox(TypedDict):
    x: int
    y: int
    width: int
    height: int


@dataclass
class LogoDetection:
    """탐지된 로고 1건."""

    logo_box: BoundingBox
    location: str
    confidence: float


@dataclass
class DetectionResult:
    """Gemini API 탐지 결과 (복수 로고 지원)."""

    logos: list[LogoDetection]
    company_hint: str
    confidence: float

    @property
    def logo_boxes(self) -> list[BoundingBox]:
        return [item.logo_box for item in self.logos]


class DetectionError(Exception):
    """로고 영역 탐지 실패."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def detect_logos(image_path: str, company_hint: str) -> DetectionResult:
    """
    원본 이미지에서 교체 대상인 기존 로고(CI)를 모두 탐지한다.

    이미지마다 좌표가 달라질 수 있으므로 매 실행 시 Gemini로 동적 탐지한다.

    company_hint: 기존 로고를 식별하는 회사명 힌트 (예: IBK 기업은행)
    """
    company_hint = company_hint.strip()
    if not company_hint:
        raise DetectionError("기존 로고 회사명 힌트가 비어 있습니다.")

    image_file = Path(image_path)
    if not image_file.is_file():
        raise DetectionError(f"원본 이미지 파일을 찾을 수 없습니다: {image_path}")

    original_width, original_height = _read_image_size(image_file)
    (
        image_base64,
        image_bytes,
        mime_type,
        detection_width,
        detection_height,
        scale_factor,
    ) = _prepare_detection_payload(image_file)

    prompt = _build_prompt(company_hint, detection_width, detection_height)
    response_text = _call_gemini_api(
        prompt=prompt,
        image_base64=image_base64,
        image_bytes=image_bytes,
        mime_type=mime_type,
    )
    payload = _parse_response_json(response_text)

    if "error" in payload:
        raise DetectionError(str(payload["error"]))

    logos = _parse_logo_list(payload, detection_width, detection_height)
    if scale_factor != 1.0:
        logos = [_scale_detection(logo, scale_factor) for logo in logos]
    logos = [
        logo
        for logo in logos
        if _is_valid_logo_box(logo.logo_box, original_width, original_height)
    ]
    if not logos:
        raise DetectionError("기존 로고 영역을 찾을 수 없습니다.")

    confidence = float(payload.get("confidence", 0.0))
    return DetectionResult(
        logos=logos,
        company_hint=company_hint,
        confidence=confidence,
    )


def detect_logo_region(image_path: str, company_hint: str) -> DetectionResult:
    """하위 호환용 별칭. detect_logos()와 동일."""
    return detect_logos(image_path, company_hint)


def _get_api_key() -> str:
    load_dotenv(_ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and api_key != "your_key_here":
        return api_key

    if _ENV_PATH.is_file() and _ENV_PATH.stat().st_size == 0:
        raise DetectionError(
            ".env 파일이 비어 있습니다. 저장(Ctrl+S) 후 "
            "GEMINI_API_KEY=발급받은_키 형식으로 입력하세요."
        )

    raise DetectionError(
        "GEMINI_API_KEY가 설정되지 않았습니다. "
        f".env 파일({_ENV_PATH})에 GEMINI_API_KEY=발급받은_키 형식으로 저장하세요."
    )


def _resolve_mime_type(image_file: Path) -> str:
    mime_type = MIME_TYPES.get(image_file.suffix.lower())
    if mime_type is None:
        raise DetectionError(
            f"지원하지 않는 이미지 형식입니다: {image_file.suffix} (PNG, JPG, JPEG만 지원)"
        )
    return mime_type


def _prepare_detection_payload(
    image_file: Path,
) -> tuple[str, bytes, str, int, int, float]:
    """고해상도 이미지는 탐지 정확도를 위해 축소 후 API에 전송한다."""
    mime_type = _resolve_mime_type(image_file)
    with Image.open(image_file) as image:
        original_width, original_height = image.size
        scale_factor = min(1.0, MAX_DETECTION_SIZE / max(original_width, original_height))

        if scale_factor < 1.0:
            detection_width = max(1, round(original_width * scale_factor))
            detection_height = max(1, round(original_height * scale_factor))
            resized = image.convert("RGB").resize(
                (detection_width, detection_height),
                Image.Resampling.LANCZOS,
            )
            buffer = io.BytesIO()
            resized.save(buffer, format="JPEG", quality=92)
            image_bytes = buffer.getvalue()
            mime_type = "image/jpeg"
        else:
            detection_width, detection_height = original_width, original_height
            image_bytes = image_file.read_bytes()

    image_base64 = base64.b64encode(image_bytes).decode("ascii")
    return (
        image_base64,
        image_bytes,
        mime_type,
        detection_width,
        detection_height,
        1.0 / scale_factor if scale_factor < 1.0 else 1.0,
    )


def _scale_detection(logo: LogoDetection, scale_factor: float) -> LogoDetection:
    box = logo.logo_box
    return LogoDetection(
        logo_box={
            "x": round(box["x"] * scale_factor),
            "y": round(box["y"] * scale_factor),
            "width": round(box["width"] * scale_factor),
            "height": round(box["height"] * scale_factor),
        },
        location=logo.location,
        confidence=logo.confidence,
    )


def _read_image_size(image_file: Path) -> tuple[int, int]:
    with Image.open(image_file) as image:
        return image.size


def _build_prompt(company_hint: str, image_width: int, image_height: int) -> str:
    return f"""역할: 키오스크·제품·제안서 이미지 내 기업 로고(CI) 탐지 전문가
목적: 원본 이미지에서 '{company_hint}'에 해당하는 **모든** 기존 로고 위치를 찾아 좌표 반환
이미지 크기: {image_width} x {image_height} 픽셀 (좌표는 이 크기 기준 픽셀 단위)
기존 로고 힌트: '{company_hint}'

지시사항:
  - 이미지 전체를 스캔하여 '{company_hint}' 브랜드의 로고(CI 심볼마크)가 보이는 위치를 **모두** 찾아라
  - 같은 브랜드 로고가 2개 이상이면 logos 배열에 각각 따로 넣어라 (1개만 반환하지 마라)
  - logo_box는 새 로고로 교체할 영역이며, **CI 심볼마크 전체**를 빠짐없이 포함해야 한다
  - 로고 옆 회사명 텍스트·DIGITAL DESK 등 문구는 logo_box에 포함하지 마라 (심볼만)
  - 키오스크 본체·받침대 등 실제 제품 표면에 있는 로고만 찾고, 사진 바깥 여백은 제외하라
  - 각 항목에 위치 설명(location)을 한국어로 적어라 (예: 상단 좌측, 우측 받침대)
  - 좌표는 이미지 왼쪽 상단 (0, 0) 기준 정수 픽셀
  - 이미지마다 좌표는 달라질 수 있으므로 반드시 이 이미지에서 직접 측정하라
  - 결과는 반드시 아래 JSON 형식으로만 반환하라 (다른 텍스트 없음)
  {{
    "logos": [
      {{
        "location": "상단 좌측",
        "logo_box": {{"x": 0, "y": 0, "width": 0, "height": 0}},
        "confidence": 0.0
      }}
    ],
    "confidence": 0.0
  }}
  - 탐지 실패 시: {{"error": "탐지 실패 사유"}}"""


def _call_gemini_api(
    prompt: str,
    image_base64: str,
    image_bytes: bytes,
    mime_type: str,
) -> str:
    _ = image_base64  # F-06: API 전송 전 base64 인코딩 수행

    try:
        genai.configure(api_key=_get_api_key())
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(
            [
                prompt,
                {
                    "mime_type": mime_type,
                    "data": image_bytes,
                },
            ],
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
    except DetectionError:
        raise
    except Exception as error:
        raise DetectionError(f"Gemini API 호출 실패: {error}") from error

    if not response.text:
        raise DetectionError("Gemini API가 빈 응답을 반환했습니다.")

    return response.text.strip()


def _parse_response_json(response_text: str) -> dict[str, Any]:
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    code_block_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        response_text,
        flags=re.DOTALL,
    )
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1))
        except json.JSONDecodeError as error:
            raise DetectionError("API 응답 JSON 파싱에 실패했습니다.") from error

    start = response_text.find("{")
    end = response_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise DetectionError("API 응답에서 JSON을 찾을 수 없습니다.")

    try:
        return json.loads(response_text[start : end + 1])
    except json.JSONDecodeError as error:
        raise DetectionError("API 응답 JSON 파싱에 실패했습니다.") from error


def _parse_logo_list(
    payload: dict[str, Any],
    image_width: int,
    image_height: int,
) -> list[LogoDetection]:
    raw_logos = payload.get("logos")
    if not isinstance(raw_logos, list):
        # 이전 단일 logo_box 응답 호환
        if isinstance(payload.get("logo_box"), dict):
            box = _parse_box_dict(payload["logo_box"], image_width, image_height)
            if _is_valid_logo_box(box, image_width, image_height):
                return [
                    LogoDetection(
                        logo_box=box,
                        location="탐지됨",
                        confidence=float(payload.get("confidence", 0.0)),
                    )
                ]
        raise DetectionError("응답에 logos 배열이 없습니다.")

    detections: list[LogoDetection] = []
    for index, item in enumerate(raw_logos, start=1):
        if not isinstance(item, dict):
            continue
        raw_box = item.get("logo_box")
        if not isinstance(raw_box, dict):
            continue
        box = _parse_box_dict(raw_box, image_width, image_height)
        if not _is_valid_logo_box(box, image_width, image_height):
            continue
        location = str(item.get("location") or f"로고 {index}")
        item_confidence = float(item.get("confidence", payload.get("confidence", 0.0)))
        detections.append(
            LogoDetection(
                logo_box=box,
                location=location,
                confidence=item_confidence,
            )
        )

    return _deduplicate_boxes(detections)


def _parse_box_dict(
    raw_box: dict[str, Any],
    image_width: int,
    image_height: int,
) -> BoundingBox:
    try:
        x = int(raw_box["x"])
        y = int(raw_box["y"])
        width = int(raw_box["width"])
        height = int(raw_box["height"])
    except (KeyError, TypeError, ValueError) as error:
        raise DetectionError("logo_box 좌표 형식이 올바르지 않습니다.") from error

    x = max(0, min(x, max(image_width - 1, 0)))
    y = max(0, min(y, max(image_height - 1, 0)))
    width = max(0, min(width, image_width - x))
    height = max(0, min(height, image_height - y))

    return {"x": x, "y": y, "width": width, "height": height}


def _is_valid_logo_box(box: BoundingBox, image_width: int, image_height: int) -> bool:
    if box["width"] <= 0 or box["height"] <= 0:
        return False
    min_side = max(24, int(min(image_width, image_height) * 0.008))
    return box["width"] >= min_side or box["height"] >= min_side


def _deduplicate_boxes(detections: list[LogoDetection]) -> list[LogoDetection]:
    """겹치는 탐지 결과를 제거한다."""
    unique: list[LogoDetection] = []
    for candidate in detections:
        if any(_boxes_overlap(candidate.logo_box, kept.logo_box) for kept in unique):
            continue
        unique.append(candidate)
    return unique


def _boxes_overlap(a: BoundingBox, b: BoundingBox) -> bool:
    ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
    bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
    return not (ax2 <= b["x"] or bx2 <= a["x"] or ay2 <= b["y"] or by2 <= a["y"])
