"""로고 탐지 통합 모듈 (OpenCV / Gemini)."""

from pathlib import Path

from gemini_analyzer import DetectionError, DetectionResult, detect_logos as detect_with_gemini
from opencv_detector import OpenCVDetectionError, detect_logos_from_refs

REFS_DIR = Path(__file__).resolve().parent / "refs"


def resolve_ref_paths(company_hint: str, ref_path: str | None) -> list[tuple[str, str]]:
    """참조 로고 경로 목록을 결정한다."""
    if ref_path:
        return [("참조 로고", ref_path)]

    slug = _hint_to_slug(company_hint)
    top_ref = REFS_DIR / f"{slug}_top.png"
    pedestal_ref = REFS_DIR / f"{slug}_pedestal.png"

    if top_ref.is_file() and pedestal_ref.is_file():
        return [
            ("상단 좌측 브랜딩", str(top_ref.resolve())),
            ("우측 받침대 로고", str(pedestal_ref.resolve())),
        ]

    single_candidates = [
        ("참조 로고", REFS_DIR / f"{slug}.png"),
        ("참조 로고", REFS_DIR / "ibk.png"),
    ]
    for label, candidate in single_candidates:
        if candidate.is_file():
            return [(label, str(candidate.resolve()))]

    raise DetectionError(
        "참조 로고 이미지가 없습니다. "
        f"refs/{slug}_top.png, refs/{slug}_pedestal.png 를 추가하거나 "
        "--ref 옵션으로 지정하세요. crop-ref 명령으로 원본에서 잘라 만들 수 있습니다."
    )


def detect_logos(
    image_path: str,
    company_hint: str,
    method: str = "opencv",
    ref_path: str | None = None,
    threshold: float = 0.75,
    max_logos: int = 10,
) -> DetectionResult:
    """
    method:
      - opencv: 로컬 OpenCV 템플릿 매칭 (기본, API 불필요)
      - gemini: Gemini Vision API
      - auto: OpenCV 시도 후 실패 시 Gemini
    """
    if method == "gemini":
        return detect_with_gemini(image_path, company_hint)

    if method in ("opencv", "auto"):
        try:
            refs = resolve_ref_paths(company_hint, ref_path)
            return detect_logos_from_refs(
                image_path,
                refs,
                company_hint=company_hint,
                threshold=threshold,
                max_logos=max_logos,
            )
        except (OpenCVDetectionError, DetectionError) as error:
            if method == "opencv":
                if isinstance(error, DetectionError):
                    raise
                raise DetectionError(error.message) from error
            return detect_with_gemini(image_path, company_hint)

    raise DetectionError(f"지원하지 않는 탐지 방식입니다: {method}")


def _hint_to_slug(company_hint: str) -> str:
    lowered = company_hint.lower().strip()
    if "ibk" in lowered or "기업" in company_hint:
        return "ibk"
    compact = "".join(ch for ch in company_hint.lower() if ch.isalnum())
    return compact or "logo"
