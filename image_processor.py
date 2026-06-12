"""이미지 리사이즈, 합성, PNG 저장 처리."""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from gemini_analyzer import BoundingBox

DEFAULT_LOGO_SCALE = 0.5


class ImageProcessError(Exception):
    """이미지 처리 중 발생한 오류."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def _ensure_file_exists(path: str, label: str) -> None:
    if not Path(path).is_file():
        raise ImageProcessError(f"{label} 파일을 찾을 수 없습니다: {path}")


def _open_image(image_path: str) -> Image.Image:
    """Windows 한글 경로에서도 이미지를 연다."""
    path = Path(image_path)
    with path.open("rb") as image_file:
        return Image.open(io.BytesIO(image_file.read()))


def _load_rgba(image_path: str) -> Image.Image:
    _ensure_file_exists(image_path, "이미지")
    with _open_image(image_path) as image:
        return image.convert("RGBA")


def _trim_transparent_bounds(
    image: Image.Image,
    alpha_threshold: int = 8,
) -> Image.Image:
    """투명 여백을 제거해 실제 로고 영역만 남긴다."""
    alpha = image.split()[3]
    bbox = alpha.point(lambda value: 255 if value > alpha_threshold else 0).getbbox()
    if bbox:
        return image.crop(bbox)
    return image


def _remove_light_background(
    image: Image.Image,
    white_threshold: int = 235,
    gray_threshold: int = 175,
) -> Image.Image:
    """불투명 흰색·밝은 회색 배경을 투명으로 변환한다."""
    pixels = image.load()
    width, height = image.size
    for y in range(height):
        for x in range(width):
            red, green, blue, alpha = pixels[x, y]
            if alpha < 16:
                pixels[x, y] = (0, 0, 0, 0)
                continue
            is_bright = red >= white_threshold and green >= white_threshold and blue >= white_threshold
            is_light_gray = (
                abs(red - green) < 18
                and abs(green - blue) < 18
                and red >= gray_threshold
            )
            if is_bright or is_light_gray:
                pixels[x, y] = (0, 0, 0, 0)
    return image


def _clean_transparent_pixels(image: Image.Image) -> Image.Image:
    """리사이즈 시 색 번짐을 막기 위해 투명 픽셀 RGB를 0으로 정리한다."""
    pixels = image.load()
    width, height = image.size
    for y in range(height):
        for x in range(width):
            red, green, blue, alpha = pixels[x, y]
            if alpha < 16:
                pixels[x, y] = (0, 0, 0, 0)
    return image


def _prepare_logo_image(logo_path: str) -> Image.Image:
    """합성 전 로고를 트리밍·배경 제거·알파 정리한다."""
    logo = _load_rgba(logo_path)
    logo = _trim_transparent_bounds(logo)
    logo = _remove_light_background(logo)
    logo = _trim_transparent_bounds(logo)
    return _clean_transparent_pixels(logo)


def _collect_background_samples(
    image: Image.Image,
    logo_box: BoundingBox,
) -> list[tuple[int, int, int]]:
    """로고 박스 바로 바깥 배경 색을 샘플링한다."""
    pixels = image.load()
    image_width, image_height = image.size
    x = logo_box["x"]
    y = logo_box["y"]
    width = logo_box["width"]
    height = logo_box["height"]
    pad = max(4, min(width, height) // 16)

    sample_points: list[tuple[int, int]] = []
    left = max(0, x - pad)
    right = min(image_width - 1, x + width + pad)
    top = max(0, y - pad)
    bottom = min(image_height - 1, y + height + pad)
    y_step = max(1, height // 24)
    x_step = max(1, width // 24)

    center_x = x + width // 2
    if width >= height * 1.4:
        if center_x <= image_width // 2:
            edge_x = left
        else:
            edge_x = right
        for py in range(y, y + height, y_step):
            sample_points.append((edge_x, py))
    else:
        for px in range(x, x + width, x_step):
            if top != y:
                sample_points.append((px, top))
            if bottom != y + height:
                sample_points.append((px, bottom))
        for py in range(y, y + height, y_step):
            sample_points.append((left, py))
            sample_points.append((right, py))

    colors: list[tuple[int, int, int]] = []
    for px, py in sample_points:
        red, green, blue, _alpha = pixels[px, py]
        colors.append((red, green, blue))
    return colors


def _estimate_background_color(
    image: Image.Image,
    logo_box: BoundingBox,
) -> tuple[int, int, int, int]:
    """로고 영역 주변 색을 샘플링해 원본 배경색을 추정한다."""
    colors = _collect_background_samples(image, logo_box)
    if not colors:
        return (255, 255, 255, 255)

    reds = sorted(color[0] for color in colors)
    greens = sorted(color[1] for color in colors)
    blues = sorted(color[2] for color in colors)
    mid = len(colors) // 2
    return (reds[mid], greens[mid], blues[mid], 255)


def _background_is_uniform(
    image: Image.Image,
    logo_box: BoundingBox,
    tolerance: int = 24,
) -> bool:
    """로고 주변 배경이 단색에 가까운지 확인한다."""
    colors = _collect_background_samples(image, logo_box)
    if len(colors) < 4:
        return True

    reds = [color[0] for color in colors]
    greens = [color[1] for color in colors]
    blues = [color[2] for color in colors]
    return (
        max(reds) - min(reds) <= tolerance
        and max(greens) - min(greens) <= tolerance
        and max(blues) - min(blues) <= tolerance
    )


def _erase_logo_region(image: Image.Image, logo_box: BoundingBox) -> None:
    """탐지된 영역의 기존 로고를 지운다."""
    x = logo_box["x"]
    y = logo_box["y"]
    width = logo_box["width"]
    height = logo_box["height"]
    if width <= 0 or height <= 0:
        return

    if _background_is_uniform(image, logo_box):
        background = _estimate_background_color(image, logo_box)
        erase_layer = Image.new("RGBA", (width, height), background)
        image.paste(erase_layer, (x, y))
        return

    rgb = np.array(image.convert("RGB"))
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[y : y + height, x : x + width] = 255
    healed = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)

    healed_region = Image.fromarray(healed[y : y + height, x : x + width], mode="RGB")
    image.paste(healed_region.convert("RGBA"), (x, y))


def _composite_logo_with_alpha(
    base: Image.Image,
    logo: Image.Image,
    paste_x: int,
    paste_y: int,
) -> None:
    """알파 채널을 사용해 배경 없이 로고만 합성한다."""
    alpha = logo.split()[3]
    if alpha.getextrema()[1] < 8:
        return

    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    layer.paste(logo, (paste_x, paste_y), alpha)
    base.alpha_composite(layer)


def resize_logo_to_fit(
    logo_path: str,
    target_box: BoundingBox,
    size_scale: float = DEFAULT_LOGO_SCALE,
) -> tuple[Image.Image, int, int]:
    """
    새 로고를 타겟 영역보다 약간 작게(Fit) 리사이즈하고,
    원래 로고 박스 안에서 중앙 배치할 오프셋을 반환한다.
    """
    target_width = target_box["width"]
    target_height = target_box["height"]
    if target_width <= 0 or target_height <= 0:
        raise ImageProcessError("타겟 영역 크기가 올바르지 않습니다.")

    scale = max(0.1, min(size_scale, 1.0))
    inner_width = max(1, round(target_width * scale))
    inner_height = max(1, round(target_height * scale))

    logo = _prepare_logo_image(logo_path)
    logo_width, logo_height = logo.size
    fit_scale = min(inner_width / logo_width, inner_height / logo_height)
    fitted_width = max(1, round(logo_width * fit_scale))
    fitted_height = max(1, round(logo_height * fit_scale))

    fitted_logo = _clean_transparent_pixels(
        logo.resize(
            (fitted_width, fitted_height),
            Image.Resampling.LANCZOS,
        )
    )

    offset_x = (target_width - fitted_width) // 2
    offset_y = (target_height - fitted_height) // 2
    return fitted_logo, offset_x, offset_y


def _apply_logo_replacement(
    result: Image.Image,
    new_logo_path: str,
    logo_box: BoundingBox,
    size_scale: float = DEFAULT_LOGO_SCALE,
) -> None:
    """기존 로고를 지우고 같은 위치 중앙에 새 로고를 합성한다."""
    _erase_logo_region(result, logo_box)
    fitted_logo, offset_x, offset_y = resize_logo_to_fit(
        new_logo_path,
        logo_box,
        size_scale=size_scale,
    )
    paste_x = logo_box["x"] + offset_x
    paste_y = logo_box["y"] + offset_y
    _composite_logo_with_alpha(result, fitted_logo, paste_x, paste_y)


def composite_and_save(
    source_image_path: str,
    resized_logo: Image.Image,
    logo_box: BoundingBox,
    output_path: str,
    paste_offset: tuple[int, int] = (0, 0),
    erase_first: bool = True,
) -> str:
    """원본 위에 새 로고를 합성하고 PNG로 저장한다."""
    with _open_image(source_image_path) as source_image:
        dpi = source_image.info.get("dpi", (72, 72))
        result = source_image.convert("RGBA").copy()

    if erase_first:
        _erase_logo_region(result, logo_box)

    paste_x = logo_box["x"] + paste_offset[0]
    paste_y = logo_box["y"] + paste_offset[1]
    _composite_logo_with_alpha(result, resized_logo, paste_x, paste_y)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(output), format="PNG", dpi=dpi)
    return str(output.resolve())


def build_output_path(source_image_path: str) -> str:
    """원본 파일명 기준으로 `{원본파일명}_replaced.png` 경로를 생성한다."""
    source = Path(source_image_path)
    return str(source.with_name(f"{source.stem}_replaced.png"))


def composite_logos_on_image(
    source_image: Image.Image,
    new_logo_path: str,
    logo_boxes: list[BoundingBox],
    size_scale: float = DEFAULT_LOGO_SCALE,
) -> Image.Image:
    """원본 이미지에서 기존 로고를 지우고 새 로고를 같은 위치에 합성한다."""
    result = source_image.convert("RGBA").copy()
    for logo_box in logo_boxes:
        _apply_logo_replacement(result, new_logo_path, logo_box, size_scale=size_scale)
    return result


def replace_logos(
    source_image_path: str,
    new_logo_path: str,
    logo_boxes: list[BoundingBox],
    output_path: str | None = None,
    size_scale: float = DEFAULT_LOGO_SCALE,
) -> str:
    """탐지된 모든 로고 영역을 새 로고로 교체한다."""
    if not logo_boxes:
        raise ImageProcessError("교체할 로고 영역이 없습니다.")

    destination = output_path or build_output_path(source_image_path)
    with _open_image(source_image_path) as source_image:
        dpi = source_image.info.get("dpi", (72, 72))
        result = composite_logos_on_image(
            source_image,
            new_logo_path,
            logo_boxes,
            size_scale=size_scale,
        )

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(output), format="PNG", dpi=dpi)
    return str(output.resolve())


def replace_logo(
    source_image_path: str,
    new_logo_path: str,
    logo_box: BoundingBox,
    output_path: str | None = None,
    size_scale: float = DEFAULT_LOGO_SCALE,
) -> str:
    """단일 로고 영역 교체."""
    return replace_logos(
        source_image_path,
        new_logo_path,
        [logo_box],
        output_path,
        size_scale=size_scale,
    )


def save_detection_preview(
    source_image_path: str,
    logo_boxes: list[BoundingBox],
    output_path: str,
) -> str:
    """탐지된 로고 영역을 빨간 박스로 표시한 미리보기를 저장한다."""
    with _open_image(source_image_path) as source_image:
        preview = source_image.convert("RGB").copy()

    draw = ImageDraw.Draw(preview)
    for index, logo_box in enumerate(logo_boxes, start=1):
        x1 = logo_box["x"]
        y1 = logo_box["y"]
        x2 = x1 + logo_box["width"]
        y2 = y1 + logo_box["height"]
        draw.rectangle((x1, y1, x2, y2), outline="red", width=max(4, preview.width // 400))
        draw.text((x1 + 8, y1 + 8), str(index), fill="red")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(str(output), format="PNG")
    return str(output.resolve())
