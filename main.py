"""
은행 CI 자동 교체 툴 — 실행 진입점.

User Flow:
  Step 1~3  ui.collect_user_input()       — 원본·새 로고 선택, 기존 로고 힌트 입력
  Step 4    logo_detector.detect_logos()  — 기존 로고 브랜딩 영역 탐지 (OpenCV / Gemini)
  Step 5~7  image_processor               — 리사이즈, 합성, PNG 저장
"""

import argparse
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

import image_processor
import logo_detector
import ui
from gemini_analyzer import BoundingBox, DetectionError, DetectionResult, LogoDetection


def run() -> int:
    """전체 처리 흐름을 제어한다."""
    _print_startup_status()
    return 0


def run_phase1(
    source_path: str,
    logo_path: str,
    logo_box: BoundingBox,
    output_path: str | None = None,
) -> int:
    """Phase 1: 하드코딩 좌표로 로고 교체 파이프라인을 검증한다."""
    try:
        source_path = resolve_image_path(source_path, "원본 이미지")
        logo_path = resolve_image_path(logo_path, "새 로고")
    except DetectionError as error:
        print(f"[오류] {error.message}")
        return 1

    try:
        saved_path = image_processor.replace_logo(
            source_path,
            logo_path,
            logo_box,
            output_path,
        )
    except image_processor.ImageProcessError as error:
        print(f"[오류] {error.message}")
        return 1

    with image_processor._open_image(source_path) as source_image:
        source_size = source_image.size
        source_dpi = source_image.info.get("dpi", (72, 72))

    with image_processor._open_image(saved_path) as result_image:
        result_size = result_image.size
        result_dpi = result_image.info.get("dpi", (72, 72))

    print("[Phase 1] 로고 교체 완료")
    print(f"  저장 경로: {saved_path}")
    print(f"  원본 크기: {source_size[0]} x {source_size[1]} px")
    print(f"  결과 크기: {result_size[0]} x {result_size[1]} px")
    print(f"  원본 DPI: {source_dpi}")
    print(f"  결과 DPI: {result_dpi}")

    if source_size != result_size:
        print("[경고] 결과 이미지 크기가 원본과 다릅니다.")
        return 1

    return 0


def _preview_path(source_path: str, suffix: str) -> str:
    source = Path(source_path)
    return str(source.with_name(f"{source.stem}_{suffix}.png"))


def resolve_image_path(path: str, label: str = "이미지") -> str:
    """입력 경로를 실제 파일 경로로 해석한다."""
    candidates = [Path(path)]
    if not Path(path).is_absolute():
        candidates.append(Path.cwd() / path)

  # 흔한 오타: '기업은행 디지털데스크' 띄어쓰기 누락
    if "기업은행디지털데스크" in path:
        candidates.append(Path(path.replace("기업은행디지털데스크", "기업은행 디지털데스크")))
    if "기업은행 디지털데스크" in path:
        candidates.append(Path(path.replace("기업은행 디지털데스크", "기업은행디지털데스크")))

    for candidate in candidates:
        if candidate.is_file():
            if candidate.name != Path(path).name:
                print(f"[안내] 파일명 자동 보정: {candidate.name}")
            return str(candidate.resolve())

    raise DetectionError(
        f"{label} 파일을 찾을 수 없습니다: {path}\n"
        f"  현재 폴더: {Path.cwd()}\n"
        "  팁: 실제 파일명은 '기업은행 디지털데스크.png' 처럼 띄어쓰기가 있을 수 있습니다."
    )


def run_detect(
    source_path: str,
    company_hint: str,
    new_logo_path: str | None = None,
    output_path: str | None = None,
    save_preview: bool = True,
    method: str = "opencv",
    ref_path: str | None = None,
    threshold: float = 0.75,
    max_logos: int = 10,
    logo_scale: float = image_processor.DEFAULT_LOGO_SCALE,
    manual_boxes: list[BoundingBox] | None = None,
) -> int:
    """원본 이미지에서 기존 로고 위치를 모두 찾고, 새 로고로 교체한다."""
    try:
        source_path = resolve_image_path(source_path, "원본 이미지")
        if new_logo_path:
            new_logo_path = resolve_image_path(new_logo_path, "새 로고")
    except DetectionError as error:
        print(f"[오류] {error.message}")
        return 1

    if manual_boxes:
        detection = DetectionResult(
            logos=[
                LogoDetection(logo_box=box, location="수동 지정 영역", confidence=1.0)
                for box in manual_boxes
            ],
            company_hint=company_hint,
            confidence=1.0,
        )
        method = "manual"
    else:
        try:
            detection = logo_detector.detect_logos(
                source_path,
                company_hint,
                method=method,
                ref_path=ref_path,
                threshold=threshold,
                max_logos=max_logos,
            )
        except DetectionError as error:
            print(f"[오류] {error.message}")
            if method == "opencv":
                print("참조 로고: refs/ibk.png 또는 --ref 옵션으로 지정하세요.")
            else:
                print("기존 로고 회사명 힌트를 확인한 뒤 다시 시도하세요.")
            return 1

    print(f"[탐지 완료] 방식: {method}")
    print(f"  기존 로고 힌트: {company_hint}")
    print(f"  발견 개수: {len(detection.logos)}개")
    print(f"  전체 confidence: {detection.confidence:.2f}")
    for index, logo in enumerate(detection.logos, start=1):
        print(f"  [{index}] {logo.location}")
        print(f"       logo_box: {logo.logo_box}")
        print(f"       confidence: {logo.confidence:.2f}")

    if save_preview:
        preview_path = _preview_path(source_path, "detected")
        image_processor.save_detection_preview(
            source_path,
            detection.logo_boxes,
            preview_path,
        )
        print(f"  미리보기: {preview_path}")

    if new_logo_path is None:
        return 0

    print()
    print(f"[교체 시작] {len(detection.logos)}개 위치에 새 로고 합성")
    print(f"  로고 크기: 원래 영역의 {logo_scale:.0%}")
    try:
        saved_path = image_processor.replace_logos(
            source_path,
            new_logo_path,
            detection.logo_boxes,
            output_path,
            size_scale=logo_scale,
        )
    except image_processor.ImageProcessError as error:
        print(f"[오류] {error.message}")
        return 1

    with image_processor._open_image(source_path) as source_image:
        source_size = source_image.size
    with image_processor._open_image(saved_path) as result_image:
        result_size = result_image.size

    print("[교체 완료]")
    print(f"  저장 경로: {saved_path}")
    print(f"  원본 크기: {source_size[0]} x {source_size[1]} px")
    print(f"  결과 크기: {result_size[0]} x {result_size[1]} px")
    return 0 if source_size == result_size else 1


def run_crop_ref(
    source_path: str,
    logo_box: BoundingBox,
    output_path: str,
) -> int:
    """원본 이미지에서 참조 로고(심볼) 영역을 잘라 저장한다."""
    try:
        source_path = resolve_image_path(source_path, "원본 이미지")
        with image_processor._open_image(source_path) as source_image:
            cropped = source_image.crop(
                (
                    logo_box["x"],
                    logo_box["y"],
                    logo_box["x"] + logo_box["width"],
                    logo_box["y"] + logo_box["height"],
                )
            )
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(str(output), format="PNG")
    except Exception as error:
        print(f"[오류] 참조 로고 저장 실패: {error}")
        return 1

    print("[참조 로고 저장 완료]")
    print(f"  경로: {Path(output_path).resolve()}")
    print(f"  크기: {logo_box['width']} x {logo_box['height']} px")
    print("  이 파일로 OpenCV 탐지: python main.py detect ... --method opencv --ref ...")
    return 0


def run_phase1_demo() -> int:
    """샘플 이미지를 생성해 Phase 1 파이프라인을 자동 검증한다."""
    temp_dir = Path(tempfile.mkdtemp(prefix="ci_replacer_demo_"))

    source_path = temp_dir / "proposal_sample.png"
    logo_path = temp_dir / "new_bank_logo.png"
    output_path = temp_dir / "proposal_sample_replaced.png"

    source = Image.new("RGB", (640, 200), "white")
    draw = ImageDraw.Draw(source)
    draw.rectangle((40, 60, 120, 140), fill="#0046FF")
    draw.text((140, 85), "NH농협은행", fill="black")
    draw.text((40, 20), "금융 제안서 샘플", fill="#333333")
    source.save(source_path, format="PNG", dpi=(150, 150))

    logo = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    logo_draw = ImageDraw.Draw(logo)
    logo_draw.ellipse((20, 20, 180, 180), fill="#E60012")
    logo_draw.text((70, 85), "NEW", fill="white")
    logo.save(logo_path, format="PNG")

    logo_box: BoundingBox = {
        "x": 40,
        "y": 60,
        "width": 80,
        "height": 80,
    }

    print(f"[데모] 샘플 이미지 생성: {temp_dir}")
    return run_phase1(
        str(source_path),
        str(logo_path),
        logo_box,
        str(output_path),
    )


def _parse_logo_box(values: list[str]) -> BoundingBox:
    if len(values) != 4:
        raise argparse.ArgumentTypeError("logo_box는 x y width height 4개 값이 필요합니다.")

    try:
        x, y, width, height = (int(value) for value in values)
    except ValueError as error:
        raise argparse.ArgumentTypeError("logo_box 값은 정수여야 합니다.") from error

    return {"x": x, "y": y, "width": width, "height": height}


def _parse_boxes(raw: str) -> list[BoundingBox]:
    """'x,y,w,h;x,y,w,h' 형식의 수동 박스 문자열을 파싱한다."""
    boxes: list[BoundingBox] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [part.strip() for part in chunk.split(",")]
        if len(parts) != 4:
            raise argparse.ArgumentTypeError(
                f"각 박스는 x,y,w,h 4개 값이 필요합니다: '{chunk}'"
            )
        try:
            x, y, width, height = (int(part) for part in parts)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"박스 좌표는 정수여야 합니다: '{chunk}'"
            ) from error
        boxes.append({"x": x, "y": y, "width": width, "height": height})
    if not boxes:
        raise argparse.ArgumentTypeError("최소 한 개의 박스가 필요합니다.")
    return boxes


def _add_detect_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--method",
        choices=["opencv", "gemini", "auto"],
        default="opencv",
        help="탐지 방식 (기본: opencv, 로컬 Python Vision)",
    )
    parser.add_argument(
        "--ref",
        help="OpenCV용 참조 로고 경로 (예: refs/ibk.png)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="OpenCV 매칭 임계값 (0~1, 기본 0.75)",
    )
    parser.add_argument(
        "--max-logos",
        type=int,
        default=10,
        help="최대 탐지 로고 개수 (기본 10)",
    )
    parser.add_argument(
        "--logo-scale",
        type=float,
        default=image_processor.DEFAULT_LOGO_SCALE,
        help="새 로고 크기 비율 0~1 (기본 0.78, 원래 영역보다 작게)",
    )
    parser.add_argument(
        "--boxes",
        help='수동 로고 영역 지정 (탐지 건너뜀). 형식: "x,y,w,h;x,y,w,h"',
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="은행 CI 자동 교체 툴 (PoC)")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("status", help="프로젝트 준비 상태 출력")
    subparsers.add_parser("ui", help="GUI 실행: 마우스로 로고 영역을 찍어 교체")

    phase1_parser = subparsers.add_parser(
        "phase1",
        help="Phase 1: 하드코딩 좌표로 로고 교체 테스트",
    )
    phase1_parser.add_argument("source", help="원본 이미지 경로")
    phase1_parser.add_argument("logo", help="새 로고 이미지 경로")
    phase1_parser.add_argument(
        "logo_box",
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        type=int,
        help="교체할 CI 영역 좌표 (픽셀)",
    )
    phase1_parser.add_argument(
        "-o",
        "--output",
        help="저장 경로 (기본값: {원본파일명}_replaced.png)",
    )

    crop_ref_parser = subparsers.add_parser(
        "crop-ref",
        help="원본에서 참조 로고(심볼) 영역을 잘라 OpenCV용 ref 파일 생성",
    )
    crop_ref_parser.add_argument("source", help="원본 이미지 경로")
    crop_ref_parser.add_argument(
        "logo_box",
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        type=int,
        help="심볼 영역 좌표",
    )
    crop_ref_parser.add_argument(
        "-o",
        "--output",
        default="refs/ibk.png",
        help="저장 경로 (기본: refs/ibk.png)",
    )

    subparsers.add_parser("demo", help="Phase 1 자동 데모 실행")

    replace_parser = subparsers.add_parser(
        "replace",
        help="기존 로고 탐지 후 새 로고로 교체",
    )
    replace_parser.add_argument("source", help="원본 이미지 경로 (키오스크·제품 사진 등)")
    replace_parser.add_argument("new_logo", help="교체할 새 회사 로고 경로")
    replace_parser.add_argument(
        "company_hint",
        help='기존 로고 회사명 힌트 (예: "IBK 기업은행")',
    )
    replace_parser.add_argument(
        "-o",
        "--output",
        help="저장 경로 (기본값: {원본파일명}_replaced.png)",
    )
    _add_detect_options(replace_parser)

    detect_parser = subparsers.add_parser(
        "detect",
        help="기존 로고 위치만 탐지",
    )
    detect_parser.add_argument("source", help="원본 이미지 경로")
    detect_parser.add_argument(
        "company_hint",
        help='기존 로고 회사명 힌트 (예: "IBK 기업은행")',
    )
    detect_parser.add_argument(
        "--no-preview",
        action="store_true",
        help="탐지 영역 미리보기 이미지 저장 안 함",
    )
    _add_detect_options(detect_parser)

    phase2_parser = subparsers.add_parser(
        "phase2",
        help="(호환) detect와 동일",
    )
    phase2_parser.add_argument("source", help="원본 이미지 경로")
    phase2_parser.add_argument("company_hint", help="기존 로고 회사명 힌트")
    phase2_parser.add_argument("--logo", help="지정 시 탐지 후 로고 교체까지 수행")
    phase2_parser.add_argument("-o", "--output", help="저장 경로")
    _add_detect_options(phase2_parser)
    return parser


def _print_startup_status() -> None:
    """현재 구현 상태를 출력한다."""
    modules = (ui, logo_detector, image_processor)
    loaded = ", ".join(module.__name__ for module in modules)

    print("=" * 50)
    print("은행 CI 자동 교체 툴 (PoC)")
    print("=" * 50)
    print()
    print("[준비 상태]")
    print(f"  로드된 모듈: {loaded}")
    print("  탐지: OpenCV (기본, 로컬) / Gemini (선택)")
    print()
    print("사용 예시:")
    print("  # GUI: 마우스로 로고 영역을 직접 드래그해 교체 (가장 쉬움)")
    print("  python main.py ui")
    print()
    print("  # 권장(CLI): 로고 좌표를 직접 지정해 교체 (탐지 오탐 없이 가장 안정적)")
    print('  python main.py replace "기업은행 디지털데스크.png" koreapost.png "IBK기업은행" \\')
    print('      --boxes "1385,470,345,75;3880,2505,520,90" --logo-scale 0.85')
    print()
    print("  # 자동 탐지 방식 (참조 이미지 기반)")
    print('  python main.py detect kiosk.png "IBK 기업은행"')
    print('  python main.py replace kiosk.png koreapost.png "IBK 기업은행"')
    print('  python main.py detect kiosk.png "IBK 기업은행" --method gemini')


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "ui":
        exit_code = ui.launch_app()
    elif args.command == "phase1":
        logo_box = _parse_logo_box([str(value) for value in args.logo_box])
        exit_code = run_phase1(args.source, args.logo, logo_box, args.output)
    elif args.command == "crop-ref":
        logo_box = _parse_logo_box([str(value) for value in args.logo_box])
        exit_code = run_crop_ref(args.source, logo_box, args.output)
    elif args.command == "demo":
        exit_code = run_phase1_demo()
    elif args.command == "replace":
        manual_boxes = _parse_boxes(args.boxes) if args.boxes else None
        exit_code = run_detect(
            args.source,
            args.company_hint,
            args.new_logo,
            args.output,
            method=args.method,
            ref_path=args.ref,
            threshold=args.threshold,
            max_logos=args.max_logos,
            logo_scale=args.logo_scale,
            manual_boxes=manual_boxes,
        )
    elif args.command == "detect":
        exit_code = run_detect(
            args.source,
            args.company_hint,
            save_preview=not args.no_preview,
            method=args.method,
            ref_path=args.ref,
            threshold=args.threshold,
            max_logos=args.max_logos,
            logo_scale=getattr(args, "logo_scale", image_processor.DEFAULT_LOGO_SCALE),
        )
    elif args.command == "phase2":
        exit_code = run_detect(
            args.source,
            args.company_hint,
            args.logo,
            args.output,
            method=args.method,
            ref_path=args.ref,
            threshold=args.threshold,
            max_logos=args.max_logos,
            logo_scale=args.logo_scale,
        )
    elif args.command == "status" or args.command is None:
        exit_code = run()
    else:
        parser.print_help()
        exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
