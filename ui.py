"""tkinter 기반 로고 영역 선택 UI.

사용자가 원본 이미지를 화면에 띄운 뒤, 마우스 드래그로 기존 로고가 있는
영역을 직접 사각형으로 지정하고, 새 로고로 교체까지 수행하는 GUI.

- 고해상도 원본을 화면에 맞게 축소 표시하고, 드래그 좌표를 원본 픽셀 좌표로 환산한다.
- 여러 영역(상단·받침대 등)을 박스로 추가할 수 있다.
- '교체 실행' 시 image_processor.replace_logos()로 결과 PNG를 저장한다.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

import image_processor
from gemini_analyzer import BoundingBox


@dataclass
class UserInput:
    """사용자가 UI에서 입력한 값 (하위 호환용)."""

    source_image_path: str
    new_logo_path: str
    existing_company_hint: str


# 화면 표시용 최대 크기 (원본은 이 안에 들어가도록 축소)
MAX_DISPLAY_WIDTH = 1100
MAX_DISPLAY_HEIGHT = 720
SUPPORTED_TYPES = [("이미지 파일", "*.png *.jpg *.jpeg"), ("모든 파일", "*.*")]


def _load_image(path: str) -> Image.Image:
    """한글 경로에서도 이미지를 RGB로 연다."""
    with Path(path).open("rb") as image_file:
        return Image.open(io.BytesIO(image_file.read())).convert("RGB")


class LogoPickerApp:
    """드래그로 로고 영역을 지정하고 교체하는 메인 앱."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("은행 CI 자동 교체 — 로고 영역 직접 선택")
        # 일부 환경에서 창이 뒤로 가거나 안 보이는 문제 방지: 화면 중앙에 띄우고 맨 앞으로
        self.root.geometry("+80+40")

        self.source_path: Optional[str] = None
        self.new_logo_path: Optional[str] = None

        self.display_image: Optional[ImageTk.PhotoImage] = None
        self.scale_factor: float = 1.0
        self.original_size: tuple[int, int] = (0, 0)

        # 원본 픽셀 좌표 기준 박스 목록과, 캔버스에 그려진 사각형 id 목록
        self.boxes: list[BoundingBox] = []
        self.rect_ids: list[int] = []

        # 드래그 상태
        self._drag_start: Optional[tuple[int, int]] = None
        self._temp_rect: Optional[int] = None

        self._build_widgets()

    # ---------------------------------------------------------------- UI 구성
    def _build_widgets(self) -> None:
        toolbar = tk.Frame(self.root, padx=8, pady=6)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        tk.Button(toolbar, text="① 원본 이미지 선택", command=self.choose_source).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(toolbar, text="② 새 로고 선택", command=self.choose_logo).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(toolbar, text="마지막 박스 취소", command=self.undo_box).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(toolbar, text="전체 지우기", command=self.clear_boxes).pack(
            side=tk.LEFT, padx=4
        )

        tk.Label(toolbar, text="로고 크기").pack(side=tk.LEFT, padx=(16, 2))
        self.scale_var = tk.DoubleVar(value=image_processor.DEFAULT_LOGO_SCALE)
        tk.Scale(
            toolbar,
            from_=0.3,
            to=1.0,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.scale_var,
            length=160,
        ).pack(side=tk.LEFT)

        tk.Button(
            toolbar,
            text="③ 교체 실행",
            command=self.run_replace,
            bg="#1769FF",
            fg="white",
        ).pack(side=tk.RIGHT, padx=4)

        # 캔버스 (이미지 표시 + 드래그)
        self.canvas = tk.Canvas(
            self.root,
            width=MAX_DISPLAY_WIDTH,
            height=MAX_DISPLAY_HEIGHT,
            bg="#222222",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(side=tk.TOP, padx=8, pady=4)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        self.status_var = tk.StringVar(
            value="원본 이미지와 새 로고를 선택한 뒤, 로고 위를 드래그하세요."
        )
        tk.Label(
            self.root,
            textvariable=self.status_var,
            anchor=tk.W,
            padx=8,
            pady=4,
            fg="#333333",
        ).pack(side=tk.BOTTOM, fill=tk.X)

    # ------------------------------------------------------------- 파일 선택
    def choose_source(self) -> None:
        path = filedialog.askopenfilename(title="원본 이미지 선택", filetypes=SUPPORTED_TYPES)
        if not path:
            return
        self.source_path = path
        self.clear_boxes()
        self._render_source()

    def choose_logo(self) -> None:
        path = filedialog.askopenfilename(title="새 로고 선택", filetypes=SUPPORTED_TYPES)
        if not path:
            return
        self.new_logo_path = path
        self._update_status(f"새 로고: {Path(path).name}")

    def _render_source(self) -> None:
        """원본을 화면에 맞게 축소해 캔버스에 표시한다."""
        try:
            image = _load_image(self.source_path)
        except Exception as error:  # noqa: BLE001 - 사용자 안내용
            messagebox.showerror("오류", f"이미지를 열 수 없습니다:\n{error}")
            return

        self.original_size = image.size
        original_width, original_height = image.size
        self.scale_factor = min(
            MAX_DISPLAY_WIDTH / original_width,
            MAX_DISPLAY_HEIGHT / original_height,
            1.0,
        )
        display_width = max(1, round(original_width * self.scale_factor))
        display_height = max(1, round(original_height * self.scale_factor))

        resized = image.resize((display_width, display_height), Image.Resampling.LANCZOS)
        self.display_image = ImageTk.PhotoImage(resized)

        self.canvas.config(width=display_width, height=display_height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.display_image)
        self.rect_ids.clear()

        self._update_status(
            f"원본: {Path(self.source_path).name}  "
            f"({original_width}x{original_height}px, 표시 배율 {self.scale_factor:.1%})"
        )

    # --------------------------------------------------------- 드래그 이벤트
    def _on_press(self, event: tk.Event) -> None:
        if self.display_image is None:
            return
        self._drag_start = (event.x, event.y)
        self._temp_rect = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="red", width=2
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._temp_rect is None or self._drag_start is None:
            return
        start_x, start_y = self._drag_start
        self.canvas.coords(self._temp_rect, start_x, start_y, event.x, event.y)

    def _on_release(self, event: tk.Event) -> None:
        if self._temp_rect is None or self._drag_start is None:
            return

        start_x, start_y = self._drag_start
        end_x, end_y = event.x, event.y
        self._drag_start = None
        temp_rect = self._temp_rect
        self._temp_rect = None

        left, right = sorted((start_x, end_x))
        top, bottom = sorted((start_y, end_y))

        # 너무 작은 드래그는 무시
        if right - left < 5 or bottom - top < 5:
            self.canvas.delete(temp_rect)
            return

        box = self._canvas_to_original(left, top, right, bottom)
        self.boxes.append(box)
        self.rect_ids.append(temp_rect)
        index = len(self.boxes)
        self.canvas.create_text(
            left + 4, top + 4, anchor=tk.NW, text=str(index), fill="red"
        )
        self._update_status(
            f"영역 {index} 추가: x={box['x']}, y={box['y']}, "
            f"{box['width']}x{box['height']}px  (현재 {index}개)"
        )

    def _canvas_to_original(
        self, left: int, top: int, right: int, bottom: int
    ) -> BoundingBox:
        """캔버스 좌표를 원본 픽셀 좌표로 환산한다."""
        scale = self.scale_factor if self.scale_factor else 1.0
        original_left = round(left / scale)
        original_top = round(top / scale)
        original_right = round(right / scale)
        original_bottom = round(bottom / scale)
        return {
            "x": original_left,
            "y": original_top,
            "width": original_right - original_left,
            "height": original_bottom - original_top,
        }

    # ----------------------------------------------------------- 박스 관리
    def undo_box(self) -> None:
        if not self.boxes:
            return
        self.boxes.pop()
        rect_id = self.rect_ids.pop()
        self.canvas.delete(rect_id)
        # 텍스트 라벨까지 깔끔히 지우려면 전체 다시 그리는 편이 단순함
        self._redraw_boxes()
        self._update_status(f"마지막 영역 취소 (현재 {len(self.boxes)}개)")

    def clear_boxes(self) -> None:
        self.boxes.clear()
        self.rect_ids.clear()
        if self.display_image is not None:
            self._redraw_boxes()
        self._update_status("모든 영역을 지웠습니다.")

    def _redraw_boxes(self) -> None:
        """캔버스를 이미지부터 다시 그려 박스/번호를 정리한다."""
        self.canvas.delete("all")
        if self.display_image is not None:
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.display_image)
        self.rect_ids = []
        for index, box in enumerate(self.boxes, start=1):
            scale = self.scale_factor
            left = box["x"] * scale
            top = box["y"] * scale
            right = (box["x"] + box["width"]) * scale
            bottom = (box["y"] + box["height"]) * scale
            rect_id = self.canvas.create_rectangle(
                left, top, right, bottom, outline="red", width=2
            )
            self.rect_ids.append(rect_id)
            self.canvas.create_text(
                left + 4, top + 4, anchor=tk.NW, text=str(index), fill="red"
            )

    # ------------------------------------------------------------- 교체 실행
    def run_replace(self) -> None:
        if not self.source_path:
            messagebox.showwarning("안내", "원본 이미지를 먼저 선택하세요.")
            return
        if not self.new_logo_path:
            messagebox.showwarning("안내", "새 로고를 먼저 선택하세요.")
            return
        if not self.boxes:
            messagebox.showwarning("안내", "교체할 로고 영역을 최소 1개 드래그하세요.")
            return

        self._update_status("교체 중...")
        self.root.update_idletasks()
        try:
            saved_path = image_processor.replace_logos(
                self.source_path,
                self.new_logo_path,
                self.boxes,
                size_scale=float(self.scale_var.get()),
            )
        except Exception as error:  # noqa: BLE001 - 사용자 안내용
            messagebox.showerror("교체 실패", str(error))
            self._update_status("교체 실패")
            return

        self._update_status(f"완료: {saved_path}")
        if messagebox.askyesno("완료", f"저장되었습니다:\n{saved_path}\n\n결과를 열까요?"):
            self._open_file(saved_path)

    @staticmethod
    def _open_file(path: str) -> None:
        try:
            os.startfile(path)  # type: ignore[attr-defined]  # Windows 전용
        except (AttributeError, OSError):
            pass

    def _update_status(self, message: str) -> None:
        self.status_var.set(message)


def _bring_to_front(root: tk.Tk) -> None:
    """창을 화면 맨 앞으로 강제로 끌어올린다 (안 보이는 문제 방지)."""
    root.update_idletasks()
    root.deiconify()
    root.lift()
    root.attributes("-topmost", True)
    root.focus_force()
    # 잠시 후 topmost 해제해야 다른 창을 다시 위로 올릴 수 있음
    root.after(600, lambda: root.attributes("-topmost", False))


def launch_app() -> int:
    """GUI를 실행한다."""
    root = tk.Tk()
    LogoPickerApp(root)
    _bring_to_front(root)
    root.mainloop()
    return 0


def collect_user_input() -> Optional[UserInput]:
    """(하위 호환) Step 1~3 입력 수집. 새 UI는 launch_app()을 사용한다."""
    raise NotImplementedError("collect_user_input 대신 launch_app()을 사용하세요.")
