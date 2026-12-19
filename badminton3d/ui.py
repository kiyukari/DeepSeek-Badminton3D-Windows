"""OpenGL 2D UI 系统: 日式暖木和纸运动美学配色、弹簧弹出过渡动画、水波纹按压回弹点击动效与赛事 HUD。"""
from contextlib import contextmanager
from collections import OrderedDict
from dataclasses import dataclass, replace
import math
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pygame
from OpenGL import GL
from OpenGL.GL import (
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_DEPTH_TEST,
    GL_FOG,
    GL_LIGHTING,
    GL_LINEAR,
    GL_LINES,
    GL_LINE_LOOP,
    GL_MODELVIEW,
    GL_MULTISAMPLE,
    GL_NEAREST,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_PROJECTION,
    GL_QUADS,
    GL_RGB,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_TRIANGLE_FAN,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glColor4f,
    glDeleteTextures,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glIsEnabled,
    glLineWidth,
    glLoadIdentity,
    glMatrixMode,
    glOrtho,
    glPixelStorei,
    glPopMatrix,
    glPushMatrix,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glTexSubImage2D,
    glVertex2f,
)

from .camera_devices import COMMON_CAPTURE_SIZES, CameraInfo
from .config import HIT_RANGE_LIMITS, OPPONENT_NAMES, ROOT, Settings, find_cjk_font_path, resolve_opponent_name
from .eye_tracker import DEFAULT_PREVIEW_SIZE, EyeSample, RacketState
from .geometry import CourtCameraPose, diagonal_inch, size_from_diagonal
from .lobby import LOGO_DELAY, LOGO_DESCENT
from .match import MatchSnapshot, PlayerHitReading
from .scene import draw_shuttlecock


def _find_cjk_font_path() -> Optional[str]:
    found = find_cjk_font_path()
    if found:
        return found
    return pygame.font.match_font("pingfangsc,hiraginosansgb,microsoftyahei,notosanscjk,simhei,arialunicode")


# =============================================================================
# 日式体育馆统一柔和配色板 (和纸暖白 / 桧木琥珀金 / 青竹翡翠 / 茜朱珊瑚 / 墨青松灰)
# =============================================================================
POINT_WIN_COLOR = (118, 228, 168)       # 若竹青翠 (柔和赢球色)
POINT_LOSS_COLOR = (242, 128, 114)      # 茜珊瑚红 (柔和失分色)

TEXT_CREAM = (248, 242, 230)            # 和纸暖象牙白主文字
TEXT_SAND = (210, 200, 182)             # 亚麻暖灰副文字
TEXT_MUTED = (172, 165, 150)            # 柔和说明小字
TEXT_AMBER = (244, 202, 124)            # 桧木暖琥珀金强调文字
TEXT_JADE = (134, 226, 182)             # 球场青竹绿状态文字

BG_PANEL = (0.13, 0.16, 0.16, 0.92)     # 墨青松木半透底板
BG_HEADER = (0.19, 0.24, 0.23, 0.96)    # 温润青松顶栏
BG_SUBCARD = (0.16, 0.20, 0.20, 0.90)   # 内层卡片底色
BG_INPUT = (0.11, 0.14, 0.14, 0.95)     # 输入框底色
BG_BTN = (0.19, 0.25, 0.24, 0.94)       # 常态按钮底色
BG_BTN_HOVER = (0.26, 0.35, 0.32, 0.98) # 悬停按钮底色
BG_ACCENT = (0.20, 0.44, 0.36, 0.96)    # 青竹主操作按钮底色
BG_ACCENT_HOV = (0.25, 0.54, 0.44, 0.99)
BG_WARM_BTN = (0.44, 0.32, 0.18, 0.95)  # 琥珀桧木按钮底色
BG_DANGER_BTN = (0.46, 0.23, 0.22, 0.94)# 茜红重置按钮底色

BD_GOLD = (0.84, 0.68, 0.42, 0.90)      # 桧木金主边框
BD_WARM = (0.74, 0.66, 0.52, 0.68)      # 柔和暖沙细边框
BD_JADE = (0.44, 0.82, 0.66, 0.92)      # 青竹高亮边框
BD_AKANE = (0.92, 0.50, 0.45, 0.92)     # 茜红高亮边框

_UI_ALPHA_MUL: float = 1.0
# 纯 Python 2D 变换栈 (cx, cy, sx, sy, dx, dy), 避免无 GL 上下文单测时调用 C 层矩阵栈崩溃
_UI_XFORM_STACK: List[Tuple[float, float, float, float, float, float]] = []


def _xf_pt(x: float, y: float) -> Tuple[float, float]:
    for cx, cy, sx, sy, dx, dy in _UI_XFORM_STACK:
        x = cx + (x - cx) * sx + dx
        y = cy + (y - cy) * sy + dy
    return x, y


def _xf_rect(x: float, y: float, w: float, h: float) -> Tuple[float, float, float, float]:
    if not _UI_XFORM_STACK:
        return x, y, w, h
    x0, y0 = _xf_pt(x, y)
    x1, y1 = _xf_pt(x + w, y + h)
    return x0, y0, x1 - x0, y1 - y0


def _xf_scale() -> float:
    s = 1.0
    for _, _, sx, sy, _, _ in _UI_XFORM_STACK:
        s *= 0.5 * (sx + sy)
    return s


@contextmanager
def _ui_transform(cx: float = 0.0, cy: float = 0.0, sx: float = 1.0, sy: float = 1.0, dx: float = 0.0, dy: float = 0.0):
    if abs(sx - 1.0) < 1e-4 and abs(sy - 1.0) < 1e-4 and abs(dx) < 1e-3 and abs(dy) < 1e-3:
        yield
        return
    _UI_XFORM_STACK.append((cx, cy, sx, sy, dx, dy))
    try:
        yield
    finally:
        _UI_XFORM_STACK.pop()


def _ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - u) ** 3


def _ease_out_back(t: float, overshoot: float = 1.28) -> float:
    u = max(0.0, min(1.0, t)) - 1.0
    return 1.0 + u * u * ((overshoot + 1.0) * u + overshoot)


def _spring_press_scale(elapsed: float, duration: float = 0.30) -> float:
    """按钮点击按压与微回弹缩放曲线: 0->0.06s 按下至 0.93, 随后弹簧回弹至 1.035 并归位 1.0。"""
    if elapsed < 0.0 or elapsed >= duration:
        return 1.0
    if elapsed < 0.065:
        k = elapsed / 0.065
        return 1.0 - 0.075 * math.sin(k * math.pi * 0.5)
    u = (elapsed - 0.065) / (duration - 0.065)
    return 1.0 + 0.055 * math.exp(-4.2 * u) * math.sin(u * math.pi * 2.2 - 0.45)


def _layout_scale(win_size: Tuple[int, int]) -> float:
    """所有 HUD 尺寸均以 1280×720 为基准，等比映射到当前窗口。"""
    w, h = win_size
    return min(max(1, w) / 1280.0, max(1, h) / 720.0)


def _ellipsize(text: str, max_units: int = 24) -> str:
    """按中英文视觉宽度裁剪过长字符串, 防止超出边框。"""
    units = 0
    out: List[str] = []
    for ch in text:
        w = 2 if ord(ch) > 127 else 1
        if units + w > max_units:
            return "".join(out) + "…"
        out.append(ch)
        units += w
    return text


def _resolution_label(size):
    w, h = size
    factor = math.gcd(w, h)
    return f"{w}×{h}  ({w // factor}:{h // factor})"


class _GLTextCache:
    """将 Pygame 渲染的抗锯齿中英文文本缓存为 OpenGL RGBA 纹理。"""

    def __init__(self, dpi_scale: float = 1.0, max_items: int = 720) -> None:
        pygame.font.init()
        self.dpi_scale = dpi_scale
        self.max_items = max_items
        self._font_path = _find_cjk_font_path()
        self._fonts: Dict[int, pygame.font.Font] = {}
        self._cache = OrderedDict()

    def set_dpi_scale(self, scale: float) -> None:
        if scale != self.dpi_scale:
            self.clear()
            self.dpi_scale = scale
            self._fonts.clear()

    def _get_font(self, real_px: int) -> pygame.font.Font:
        real_px = max(1, int(real_px))
        f = self._fonts.get(real_px)
        if f is None:
            if self._font_path:
                f = pygame.font.Font(self._font_path, real_px)
            else:
                f = pygame.font.SysFont(None, real_px)
            self._fonts[real_px] = f
        return f

    def fitted_size(self, text: str, preferred: int, max_width: float) -> int:
        font = self._get_font(round(preferred * self.dpi_scale))
        width = font.size(text)[0] / self.dpi_scale
        return max(1, int(preferred * min(1.0, max_width / max(1.0, width))))

    def draw(
        self,
        text: str,
        x: float,
        y: float,
        size: int = 14,
        color: Tuple[int, int, int] = TEXT_CREAM,
        align: str = "left",
        scale: float = 1.0,
        alpha: float = 1.0,
        bold: bool = False,
    ) -> Tuple[float, float]:
        eff_alpha = alpha * _UI_ALPHA_MUL
        if not text or eff_alpha <= 0.01:
            return 0.0, 0.0
        if _UI_XFORM_STACK:
            x, y = _xf_pt(x, y)
            scale = scale * _xf_scale()
        is_scaled = abs(scale - 1.0) >= 1e-3 or _UI_ALPHA_MUL < 0.999
        key = (text, size, color, is_scaled, bold)
        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            tex_id, w_log, h_log = entry
        else:
            tex_scale = max(2.0, self.dpi_scale * 1.5) if is_scaled else self.dpi_scale
            real_px = max(1, round(size * tex_scale))
            font = self._get_font(real_px)
            font.set_bold(bold)
            surf = font.render(text, True, color)
            font.set_bold(False)
            raw = pygame.image.tostring(surf, "RGBA", False)
            tw, th = surf.get_size()
            tex_id = int(glGenTextures(1))
            glBindTexture(GL_TEXTURE_2D, tex_id)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            filt = GL_LINEAR if is_scaled else GL_NEAREST
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filt)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filt)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, tw, th, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
            w_log = tw / tex_scale
            h_log = th / tex_scale
            self._cache[key] = (tex_id, w_log, h_log)
            while len(self._cache) > self.max_items:
                _, (old_tex, _, _) = self._cache.popitem(last=False)
                glDeleteTextures([old_tex])

        w_draw = w_log * scale
        h_draw = h_log * scale
        dx = x
        if align == "center":
            dx = x - w_draw * 0.5
        elif align == "right":
            dx = x - w_draw
        dy = y - (h_draw - h_log) * 0.5

        if not is_scaled:
            snap = self.dpi_scale
            dx = round(dx * snap) / snap
            dy = round(dy * snap) / snap

        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glColor4f(1.0, 1.0, 1.0, max(0.0, min(1.0, eff_alpha)))
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(dx, dy)
        glTexCoord2f(1.0, 0.0); glVertex2f(dx + w_draw, dy)
        glTexCoord2f(1.0, 1.0); glVertex2f(dx + w_draw, dy + h_draw)
        glTexCoord2f(0.0, 1.0); glVertex2f(dx, dy + h_draw)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        return w_draw, h_draw

    def clear(self) -> None:
        if self._cache:
            tex_ids = [v[0] for v in self._cache.values()]
            glDeleteTextures(tex_ids)
            self._cache.clear()


def _auto_radius(w: float, h: float) -> float:
    m = min(w, h)
    if m < 9.0 or w > 1200.0 and h > 680.0:
        return 0.0
    if m < 28.0:
        return min(4.5, m * 0.22)
    if m < 70.0:
        return min(6.5, m * 0.20)
    return 8.5


def _rounded_contour(x: float, y: float, w: float, h: float, r: float, segs: int = 4) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    corners = (
        (x + w - r, y + r, -math.pi * 0.5, 0.0),
        (x + w - r, y + h - r, 0.0, math.pi * 0.5),
        (x + r, y + h - r, math.pi * 0.5, math.pi),
        (x + r, y + r, math.pi, math.pi * 1.5),
    )
    for cx, cy, a0, a1 in corners:
        for i in range(segs + 1):
            a = a0 + (a1 - a0) * (i / float(segs))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _fill_rect(x: float, y: float, w: float, h: float, rgba: Tuple[float, float, float, float]) -> None:
    if _UI_XFORM_STACK:
        x, y, w, h = _xf_rect(x, y, w, h)
    a = rgba[3] * _UI_ALPHA_MUL
    if a <= 0.004 or w <= 0.0 or h <= 0.0:
        return
    glColor4f(rgba[0], rgba[1], rgba[2], a)
    r = _auto_radius(w, h)
    if r <= 0.5:
        glBegin(GL_QUADS)
        glVertex2f(x, y)
        glVertex2f(x + w, y)
        glVertex2f(x + w, y + h)
        glVertex2f(x, y + h)
        glEnd()
        return
    pts = _rounded_contour(x, y, w, h, r, segs=4)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(x + w * 0.5, y + h * 0.5)
    for px, py in pts:
        glVertex2f(px, py)
    glVertex2f(*pts[0])
    glEnd()


def _stroke_rect(
    x: float, y: float, w: float, h: float, rgba: Tuple[float, float, float, float], width: float = 1.2
) -> None:
    if _UI_XFORM_STACK:
        x, y, w, h = _xf_rect(x, y, w, h)
    a = rgba[3] * _UI_ALPHA_MUL
    if a <= 0.004 or w <= 0.0 or h <= 0.0:
        return
    glColor4f(rgba[0], rgba[1], rgba[2], a)
    glLineWidth(width)
    r = _auto_radius(w, h)
    if r <= 0.5:
        glBegin(GL_LINE_LOOP)
        glVertex2f(x, y)
        glVertex2f(x + w, y)
        glVertex2f(x + w, y + h)
        glVertex2f(x, y + h)
        glEnd()
        return
    pts = _rounded_contour(x, y, w, h, r, segs=4)
    glBegin(GL_LINE_LOOP)
    for px, py in pts:
        glVertex2f(px, py)
    glEnd()


def _draw_corner_brackets(
    x: float,
    y: float,
    w: float,
    h: float,
    arm: float,
    rgba: Tuple[float, float, float, float],
    width: float = 2.4,
) -> None:
    """绘制日式木框角花折线装饰。"""
    if _UI_XFORM_STACK:
        x, y, w, h = _xf_rect(x, y, w, h)
        arm *= _xf_scale()
    a = rgba[3] * _UI_ALPHA_MUL
    if a <= 0.004:
        return
    glColor4f(rgba[0], rgba[1], rgba[2], a)
    glLineWidth(width)
    glBegin(GL_LINES)
    for px, dx in ((x, arm), (x + w, -arm)):
        for py, dy in ((y, arm), (y + h, -arm)):
            glVertex2f(px, py)
            glVertex2f(px + dx, py)
            glVertex2f(px, py)
            glVertex2f(px, py + dy)
    glEnd()


def _draw_chevron(cx: float, cy: float, up: bool, rgba: Tuple[float, float, float, float], scale: float = 1.0) -> None:
    if _UI_XFORM_STACK:
        cx, cy = _xf_pt(cx, cy)
        scale *= _xf_scale()
    a = rgba[3] * _UI_ALPHA_MUL
    if a <= 0.004:
        return
    glColor4f(rgba[0], rgba[1], rgba[2], a)
    glBegin(GL_TRIANGLES)
    if up:
        glVertex2f(cx - 5.0 * scale, cy + 3.0 * scale)
        glVertex2f(cx + 5.0 * scale, cy + 3.0 * scale)
        glVertex2f(cx, cy - 3.5 * scale)
    else:
        glVertex2f(cx - 5.0 * scale, cy - 2.8 * scale)
        glVertex2f(cx + 5.0 * scale, cy - 2.8 * scale)
        glVertex2f(cx, cy + 3.6 * scale)
    glEnd()


@dataclass
class _SliderSpec:
    key: str
    label: str
    unit: str
    vmin: float
    vmax: float
    fmt: str
    rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class _ButtonSpec:
    key: str
    label: str
    rect: Tuple[float, float, float, float]
    accent: bool = False


@dataclass
class _ClickRipple:
    cx: float
    cy: float
    rect: Tuple[float, float, float, float]
    started_at: float
    accent: bool = False


class GameUI:
    """管理开局摄像头设置界面、胜负分屏大字比分动画框、赛事记分牌、测试视窗与参数面板 (全界面弹出与点击动画)。"""

    def __init__(
        self,
        settings: Settings,
        on_action: Callable[[str], None],
        on_select_camera: Callable[[int], None],
        opponent_name: Optional[str] = None,
        on_click: Callable[[], None] = lambda: None,
    ) -> None:
        self.settings = settings
        self.on_action = on_action
        self.on_select_camera = on_select_camera
        self.displayed_enrollment = None
        self._last_swing_reading: Optional[PlayerHitReading] = None
        self._last_swing_started_at: Optional[float] = None
        self.on_click = on_click
        self.opponent_name: str = (opponent_name or resolve_opponent_name()).strip() or "要乐奈"
        self.text = _GLTextCache(dpi_scale=1.0)

        self._cam_tex: Optional[int] = None
        self._cam_tex_shape: Tuple[int, int] = (0, 0)
        self._last_uploaded_seq: int = -1

        self.cameras: List[CameraInfo] = []
        self.dropdown_open: bool = False
        self.resolution_menu_open = False
        self._resolution_page = 0
        self._dropdown_btn_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._dropdown_item_rects: List[Tuple[int, Tuple[float, float, float, float]]] = []
        self._mouse_pos: Tuple[float, float] = (-1.0, -1.0)
        self._panel_interactive: bool = True
        self._continue_rect: Optional[pygame.Rect] = None
        self._exit_choice: Optional[int] = None
        self._exit_started_at = 0.0
        self._portraits: Dict[str, int] = {}

        # 动画状态追踪 (面板开合、弹窗进场、下拉展开、悬停缓动、点击回弹与水波纹)
        self._last_anim_ts: Optional[float] = None
        self._panel_anim: float = 1.0 if settings.show_panel else 0.0
        self._debug_box_anim: float = 1.0 if settings.show_debug else 0.0
        self._cam_modal_anim: float = 0.0
        self._dropdown_anim: float = 0.0
        self._res_menu_anim: float = 0.0
        self._game_result_anim: float = 0.0
        self._toast_started_at: float = 0.0
        self._hover_t: Dict[str, float] = {}
        self._press_ts: Dict[str, float] = {}
        self._ripples: List[_ClickRipple] = []

        self._dragging_slider: Optional[str] = None
        self._sliders: List[_SliderSpec] = [
            _SliderSpec("move_sensitivity", "身体前后左右移动灵敏度", "x", 0.5, 2.0, "{:.2f}"),
            _SliderSpec("swing_sensitivity", "球拍挥击力度灵敏度", "x", 0.5, 2.2, "{:.2f}"),
            _SliderSpec("eye_distance_cm", "基准人眼-屏幕距离 Z", "cm", 20.0, 120.0, "{:.1f}"),
            _SliderSpec("parallax_scale", "空间视差强度倍率", "x", 1.0, 6.0, "{:.2f}"),
            _SliderSpec("view_scale", "球场视窗视野倍率", "x", 1.0, 2.6, "{:.2f}"),
            _SliderSpec("camera_hfov_deg", "摄像头水平视场角", "°", 45.0, 95.0, "{:.0f}"),
            _SliderSpec("smoothing", "轨迹滤波平滑度", "", 0.0, 0.92, "{:.2f}"),
        ]

        self._hit_sliders = [
            _SliderSpec(key, label, "m", *HIT_RANGE_LIMITS[key], "{:.2f}")
            for key, label in (
                ("hit_reach_front_m", "身前距离（向球网）"),
                ("hit_reach_back_m", "身后距离（向底线）"),
                ("hit_reach_x_m", "左右距离（每侧）"),
                ("hit_min_y_m", "最低击球高度"),
                ("hit_max_y_m", "最高击球高度"),
            )
        ]

        self.active_input: Optional[str] = None
        self.input_w_str: str = ""
        self.input_h_str: str = ""
        self._w_box_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._h_box_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._buttons: List[_ButtonSpec] = []
        self._status_toast: str = ""
        self._toast_until: float = 0.0

    def _trigger_press_effect(
        self,
        key: str,
        rect: Optional[Tuple[float, float, float, float]] = None,
        click_pos: Optional[Tuple[float, float]] = None,
        accent: bool = False,
    ) -> None:
        now = time.perf_counter()
        self._press_ts[key] = now
        if rect is None:
            for b in self._buttons:
                if b.key == key:
                    rect = b.rect
                    accent = accent or b.accent
                    break
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            cx = click_pos[0] if click_pos is not None else rect[0] + rect[2] * 0.5
            cy = click_pos[1] if click_pos is not None else rect[1] + rect[3] * 0.5
            cx = max(rect[0], min(rect[0] + rect[2], cx))
            cy = max(rect[1], min(rect[1] + rect[3], cy))
            self._ripples.append(_ClickRipple(cx=cx, cy=cy, rect=rect, started_at=now, accent=accent))
            if len(self._ripples) > 16:
                self._ripples = self._ripples[-16:]

    def _button_motion(
        self, key: str, rect: Tuple[float, float, float, float], now: float, dt: float
    ) -> Tuple[float, float, float]:
        """计算控件的 (悬停度 hover_u, 按压缩放 press_scale, 垂直微浮偏移 dy)。"""
        mx, my = self._mouse_pos
        rx, ry, rw, rh = rect
        hovered = rw > 0 and rh > 0 and (rx <= mx <= rx + rw) and (ry <= my <= ry + rh)
        cur_h = self._hover_t.get(key, 0.0)
        target_h = 1.0 if hovered else 0.0
        step = min(1.0, dt * 11.0)
        cur_h = cur_h + (target_h - cur_h) * step
        self._hover_t[key] = cur_h

        t_press = self._press_ts.get(key, -10.0)
        p_scale = _spring_press_scale(now - t_press)
        lift_dy = -1.4 * cur_h + (1.0 - p_scale) * 8.0
        return cur_h, p_scale, lift_dy

    def _draw_styled_button(
        self,
        key: str,
        label: str,
        rect: Tuple[float, float, float, float],
        now: float,
        dt: float,
        *,
        base_bg: Tuple[float, float, float, float] = BG_BTN,
        hover_bg: Tuple[float, float, float, float] = BG_BTN_HOVER,
        border_rgba: Tuple[float, float, float, float] = BD_WARM,
        hover_border: Tuple[float, float, float, float] = BD_GOLD,
        text_color: Tuple[int, int, int] = TEXT_CREAM,
        font_size: int = 12,
        text_y_offset: Optional[float] = None,
        accent: bool = False,
        register: bool = True,
    ) -> None:
        """统一绘制带悬停缓动、按压回弹缩放与顶缘暖光层次的日式按钮。"""
        bx, by, bw, bh = rect
        hov, p_scale, lift_dy = self._button_motion(key, _xf_rect(*rect), now, dt)

        bg = tuple(base_bg[i] + (hover_bg[i] - base_bg[i]) * hov for i in range(4))
        bd = tuple(border_rgba[i] + (hover_border[i] - border_rgba[i]) * hov for i in range(4))
        press_age = now - self._press_ts.get(key, -10.0)
        if 0.0 <= press_age < 0.24:
            flash = (1.0 - press_age / 0.24) * 0.28
            bg = (min(1.0, bg[0] + flash), min(1.0, bg[1] + flash * 0.85), min(1.0, bg[2] + flash * 0.55), bg[3])
            bd = (min(1.0, bd[0] + flash), min(1.0, bd[1] + flash * 0.9), min(1.0, bd[2] + flash * 0.6), min(1.0, bd[3] + 0.2))

        with _ui_transform(bx + bw * 0.5, by + bh * 0.5, p_scale, p_scale, 0.0, lift_dy):
            if hov > 0.05:
                _fill_rect(bx + 1.5, by + 2.5, bw, bh, (0.03, 0.04, 0.04, 0.28 * hov))
            _fill_rect(bx, by, bw, bh, bg)
            _stroke_rect(bx, by, bw, bh, bd, 1.15 + 0.55 * hov)
            ty = by + (text_y_offset if text_y_offset is not None else max(2.0, (bh - font_size * 1.32) * 0.5))
            self.text.draw(label, bx + bw * 0.5, ty, size=font_size, color=text_color, align="center")

            if register:
                self._buttons.append(_ButtonSpec(key, label, _xf_rect(*rect), accent=accent))

    def _draw_click_ripples(self, now: float) -> None:
        """绘制点击瞬间向外扩散的柔和金色/翠玉水波纹光环。"""
        if not self._ripples:
            return
        alive: List[_ClickRipple] = []
        dur = 0.40
        for rp in self._ripples:
            age = now - rp.started_at
            if age < 0.0 or age >= dur:
                continue
            alive.append(rp)
            u = age / dur
            ease = _ease_out_cubic(u)
            fade = (1.0 - u) ** 1.65
            rx, ry, rw, rh = rp.rect
            max_r = min(68.0, max(rw, rh) * 0.62)
            rad = 6.0 + max_r * ease

            base_rgb = (0.52, 0.94, 0.76) if rp.accent else (0.98, 0.84, 0.52)
            # 1. 中心扩散柔光圆波
            glColor4f(*base_rgb, 0.22 * fade)
            glBegin(GL_TRIANGLE_FAN)
            glVertex2f(rp.cx, rp.cy)
            segs = 20
            for i in range(segs + 1):
                a = 2.0 * math.pi * i / segs
                px = max(rx, min(rx + rw, rp.cx + rad * math.cos(a)))
                py = max(ry, min(ry + rh, rp.cy + rad * math.sin(a)))
                glVertex2f(px, py)
            glEnd()

            # 2. 控件边框同步向外轻扩光晕框
            expand = 5.5 * ease
            _stroke_rect(
                rx - expand, ry - expand, rw + expand * 2.0, rh + expand * 2.0,
                (*base_rgb, 0.58 * fade), 1.6,
            )
        self._ripples = alive

    def set_cameras(self, cameras: List[CameraInfo]) -> None:
        self.cameras = list(cameras)

    def toggle_panel(self) -> None:
        self.settings.show_panel = not self.settings.show_panel
        self.dropdown_open = False
        self.resolution_menu_open = False
        self.active_input = None
        self._continue_rect = None
        if self._dragging_slider is not None:
            self._dragging_slider = None
            self.settings.save()

    def sync_screen_inputs(self, w_cm: float, h_cm: float) -> None:
        if self.active_input != "w":
            self.input_w_str = f"{w_cm:.1f}"
        if self.active_input != "h":
            self.input_h_str = f"{h_cm:.1f}"

    def show_toast(self, msg: str, duration: float = 2.6) -> None:
        now = time.perf_counter()
        self._status_toast = msg
        self._toast_started_at = now
        self._toast_until = now + duration

    def cleanup(self) -> None:
        if self._dragging_slider is not None:
            self.settings.save()
        self.text.clear()
        if self._portraits:
            glDeleteTextures(list(self._portraits.values()))
            self._portraits.clear()
        if self._cam_tex is not None:
            glDeleteTextures([self._cam_tex])
            self._cam_tex = None

    def _current_camera_label(self) -> str:
        cur_idx = self.settings.camera_index
        for c in self.cameras:
            if c.index == cur_idx:
                return c.display_label
        return f"[{cur_idx}] 摄像头 {cur_idx}"

    @property
    def exit_dialog_open(self) -> bool:
        return self._exit_choice is not None

    def open_exit_dialog(self) -> None:
        if self._dragging_slider is not None:
            self._dragging_slider = None
            self.settings.save()
        self._exit_choice = 0  # 默认继续，避免误退。
        self._exit_started_at = time.perf_counter()
        self._mouse_pos = (-1.0, -1.0)
        self.on_click()

    @staticmethod
    def _exit_buttons(w, h):
        cx, cy = w / 2, h / 2
        return ((cx - 190, cy + 30, 182, 48), (cx + 8, cy + 30, 182, 48))

    def handle_exit_event(self, event: pygame.event.Event, win_size: Tuple[int, int]) -> bool:
        """只在明确选择退出时返回 True。鼠标命中与绘制共用同一套逻辑坐标。"""
        if self._exit_choice is None:
            return False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self._exit_choice = 0
            elif event.key == pygame.K_TAB:
                self._exit_choice = 1 - self._exit_choice
                return False
            elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                self._exit_choice = int(event.key == pygame.K_RIGHT)
                return False
            elif event.key not in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return False
        elif event.type == pygame.MOUSEMOTION or (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1):
            scale = _layout_scale(win_size)
            x, y = event.pos[0] / scale, event.pos[1] / scale
            buttons = self._exit_buttons(win_size[0] / scale, win_size[1] / scale)
            for index, (bx, by, bw, bh) in enumerate(buttons):
                # 金色选中边框同样可以点击。
                if bx - 4 <= x < bx + bw + 4 and by - 4 <= y < by + bh + 4:
                    self._exit_choice = index
                    break
            else:
                return False
            if event.type == pygame.MOUSEMOTION:
                return False
        else:
            return False

        confirmed = self._exit_choice == 1
        self._exit_choice = None
        self.on_click()
        return confirmed

    def handle_event(
        self,
        event: pygame.event.Event,
        win_size: Tuple[int, int],
        aspect_wh: Tuple[int, int],
    ) -> bool:
        """处理下拉选单、滑块拖动、输入框与按钮点击 (同步触发点击动效)。"""
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            scale = _layout_scale(win_size)
            self._mouse_pos = (event.pos[0] / scale, event.pos[1] / scale)
        if self.resolution_menu_open and event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.resolution_menu_open = False
            return True
        if self._continue_rect is not None and event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self._trigger_press_effect("continue_game", tuple(self._continue_rect), accent=True)
                self.activate_button("continue_game", aspect_wh)
            return event.key not in (pygame.K_ESCAPE, pygame.K_TAB, pygame.K_h, pygame.K_v)

        if event.type == pygame.MOUSEMOTION:
            if self._dragging_slider is not None and self._panel_interactive:
                mx = self._mouse_pos[0]
                for sl in self._sliders + self._hit_sliders:
                    if sl.key == self._dragging_slider:
                        self._update_slider_by_mouse(sl, mx)
                        return True
            if self.dropdown_open:
                return True

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = self._mouse_pos
            if self.resolution_menu_open:
                for btn in reversed(self._buttons):
                    if btn.key.startswith("resolution_") and pygame.Rect(btn.rect).collidepoint(mx, my):
                        self._trigger_press_effect(btn.key, btn.rect, (mx, my), accent=True)
                        self.activate_button(btn.key, aspect_wh)
                        return True
                self.resolution_menu_open = False
                return True

            if self.dropdown_open and self._panel_interactive:
                for cam_idx, (ix, iy, iw, ih) in self._dropdown_item_rects:
                    if ix <= mx <= ix + iw and iy <= my <= iy + ih:
                        self.on_click()
                        self._trigger_press_effect(f"cam_item_{cam_idx}", (ix, iy, iw, ih), (mx, my), accent=True)
                        self.dropdown_open = False
                        self.on_select_camera(cam_idx)
                        return True
                dx, dy, dw, dh = self._dropdown_btn_rect
                if dx <= mx <= dx + dw and dy <= my <= dy + dh:
                    self.on_click()
                    self._trigger_press_effect("camera_dropdown", self._dropdown_btn_rect, (mx, my))
                    self.dropdown_open = False
                    return True
                self.dropdown_open = False
                return True

            if self._panel_interactive and self._dropdown_btn_rect[2] > 0:
                dx, dy, dw, dh = self._dropdown_btn_rect
                if dx <= mx <= dx + dw and dy <= my <= dy + dh:
                    self.on_click()
                    self.active_input = None
                    self._trigger_press_effect("camera_dropdown", self._dropdown_btn_rect, (mx, my))
                    self.dropdown_open = not self.dropdown_open
                    return True

            for btn in self._buttons:
                if btn.key.startswith("resolution_") and btn.key != "resolution_menu":
                    continue
                bx, by, bw, bh = btn.rect
                if bx <= mx <= bx + bw and by <= my <= by + bh:
                    self.active_input = None
                    self._trigger_press_effect(btn.key, btn.rect, (mx, my), accent=btn.accent)
                    self.activate_button(btn.key, aspect_wh)
                    return True

            if self._continue_rect is not None:
                if self._continue_rect.collidepoint(mx, my):
                    self._trigger_press_effect("continue_game", tuple(self._continue_rect), (mx, my), accent=True)
                    self.activate_button("continue_game", aspect_wh)
                return True

            if not (self._panel_interactive and self.settings.show_panel):
                self.active_input = None
                return False

            wx, wy, ww, wh = self._w_box_rect
            hx, hy, hw, hh = self._h_box_rect
            if ww > 0 and wx <= mx <= wx + ww and wy <= my <= wy + wh:
                self.on_click()
                self._trigger_press_effect("input_w", self._w_box_rect, (mx, my))
                self.active_input = "w"
                return True
            if hw > 0 and hx <= mx <= hx + hw and hy <= my <= hy + hh:
                self.on_click()
                self._trigger_press_effect("input_h", self._h_box_rect, (mx, my))
                self.active_input = "h"
                return True

            if self.active_input is not None:
                self.active_input = None

            for sl in self._sliders + self._hit_sliders:
                sx, sy, sw, sh = sl.rect
                if sw > 0 and sx - 6 <= mx <= sx + sw + 6 and sy - 8 <= my <= sy + sh + 8:
                    self.on_click()
                    self._trigger_press_effect(sl.key, (sx, sy - 6, sw, sh + 12), (mx, my))
                    self._dragging_slider = sl.key
                    self._update_slider_by_mouse(sl, mx)
                    return True

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._dragging_slider is not None:
                self._dragging_slider = None
                self.settings.save()
                return True

        elif event.type == pygame.KEYDOWN:
            if self.dropdown_open and event.key == pygame.K_ESCAPE:
                self.dropdown_open = False
                return True

            if self.active_input is not None:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.activate_button("apply_wh", aspect_wh)
                    self.active_input = None
                    return True
                if event.key == pygame.K_TAB:
                    self.active_input = "h" if self.active_input == "w" else "w"
                    return True
                if event.key == pygame.K_ESCAPE:
                    self.active_input = None
                    return True
                if event.key == pygame.K_BACKSPACE:
                    if self.active_input == "w":
                        self.input_w_str = self.input_w_str[:-1]
                    else:
                        self.input_h_str = self.input_h_str[:-1]
                    return True
                ch = event.unicode
                if ch and (ch.isdigit() or ch == "."):
                    cur = self.input_w_str if self.active_input == "w" else self.input_h_str
                    if ch == "." and "." in cur:
                        return True
                    if len(cur) < 7:
                        if self.active_input == "w":
                            self.input_w_str += ch
                        else:
                            self.input_h_str += ch
                    return True
                return True

        return self._continue_rect is not None and event.type in (pygame.MOUSEMOTION, pygame.MOUSEWHEEL)

    def _update_slider_by_mouse(self, sl: _SliderSpec, mx: float) -> None:
        sx, _, sw, _ = sl.rect
        if sw <= 1.0:
            return
        ratio = max(0.0, min(1.0, (mx - sx) / sw))
        val = sl.vmin + ratio * (sl.vmax - sl.vmin)
        if sl.key == "hit_min_y_m":
            val = min(val, self.settings.hit_max_y_m)
        elif sl.key == "hit_max_y_m":
            val = max(val, self.settings.hit_min_y_m)
        setattr(self.settings, sl.key, round(val, 2 if sl.key in HIT_RANGE_LIMITS else 3))
        if sl.key == "smoothing":
            self.on_action("update_smoothing")

    def _apply_manual_screen_size(self) -> None:
        try:
            w = float(self.input_w_str.strip())
            h = float(self.input_h_str.strip())
        except ValueError:
            self.show_toast("请输入有效的屏幕宽高数值 (cm)")
            return
        if not (10.0 <= w <= 260.0 and 6.0 <= h <= 160.0):
            self.show_toast("屏幕尺寸范围需在 10~260 cm 之间")
            return
        self.settings.manual_screen_w_cm = round(w, 2)
        self.settings.manual_screen_h_cm = round(h, 2)
        self.settings.save()
        self.on_action("refresh_screen_size")
        self.show_toast(f"已应用手动屏幕尺寸: {w:.1f} × {h:.1f} cm ({diagonal_inch(w, h):.1f}寸)")

    def activate_button(self, key: str, aspect_wh: Tuple[int, int]) -> None:
        self.on_click()
        if time.perf_counter() - self._press_ts.get(key, -10.0) > 0.02:
            self._trigger_press_effect(key)
        if key == "resolution_menu":
            self.resolution_menu_open = not self.resolution_menu_open
            self._resolution_page = 0
        elif key in ("resolution_prev", "resolution_next"):
            self._resolution_page += 1 if key == "resolution_next" else -1
        elif key == "apply_wh":
            self._apply_manual_screen_size()
        elif key == "auto_wh":
            self.settings.manual_screen_w_cm = None
            self.settings.manual_screen_h_cm = None
            self.settings.save()
            self.on_action("refresh_screen_size")
            self.show_toast("已恢复自动获取/默认14寸屏幕尺寸")
        elif key.startswith("preset_"):
            inch = float(key.split("_")[1])
            w, h = size_from_diagonal(inch, float(aspect_wh[0]), float(aspect_wh[1]))
            self.settings.manual_screen_w_cm = round(w, 2)
            self.settings.manual_screen_h_cm = round(h, 2)
            self.input_w_str = f"{w:.1f}"
            self.input_h_str = f"{h:.1f}"
            self.settings.save()
            self.on_action("refresh_screen_size")
            self.show_toast(f"已切换为 {inch:.0f} 寸屏幕 ({w:.1f} × {h:.1f} cm)")
        elif key == "reset_50cm":
            self.settings.eye_distance_cm = 50.0
            self.settings.save()
            self.show_toast("基准人眼距离 Z 已恢复默认 50.0 cm")
        else:
            self.on_action(key)

    def _upload_camera_frame(self, rgb: np.ndarray, seq: int) -> None:
        if seq == self._last_uploaded_seq and self._cam_tex is not None:
            return
        h, w = rgb.shape[:2]
        rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        if self._cam_tex is None:
            self._cam_tex = int(glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, self._cam_tex)
        if self._cam_tex_shape != (w, h):
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb_c)
            self._cam_tex_shape = (w, h)
        else:
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, rgb_c)
        self._last_uploaded_seq = seq

    def _step_animations(
        self, now: float, camera_setup: bool, in_lobby: bool, phase: str
    ) -> float:
        global _UI_ALPHA_MUL
        _UI_ALPHA_MUL = 1.0
        if self._last_anim_ts is None:
            dt = 1.0 / 60.0
        else:
            dt = max(0.0, min(0.08, now - self._last_anim_ts))
        self._last_anim_ts = now

        def _approach(cur: float, target: float, speed_in: float, speed_out: float) -> float:
            rate = speed_in if target > cur else speed_out
            if target > cur:
                return min(target, cur + dt * rate)
            return max(target, cur - dt * rate)

        self._panel_anim = _approach(self._panel_anim, 1.0 if self.settings.show_panel else 0.0, 4.2, 5.2)
        self._debug_box_anim = _approach(self._debug_box_anim, 1.0 if self.settings.show_debug else 0.0, 4.5, 5.5)
        self._cam_modal_anim = _approach(self._cam_modal_anim, 1.0 if camera_setup else 0.0, 3.6, 5.0)
        self._dropdown_anim = _approach(self._dropdown_anim, 1.0 if self.dropdown_open else 0.0, 5.4, 6.5)
        self._res_menu_anim = _approach(self._res_menu_anim, 1.0 if self.resolution_menu_open else 0.0, 5.4, 6.5)
        is_game_res = (not camera_setup) and (not in_lobby) and (not self.settings.show_panel) and phase == "GAME_RESULT"
        self._game_result_anim = _approach(self._game_result_anim, 1.0 if is_game_res else 0.0, 3.4, 5.5)
        return dt

    def render(
        self,
        win_size: Tuple[int, int],
        dpi_scale: float,
        sample: EyeSample,
        active_racket: RacketState,
        debug_rgb: Optional[np.ndarray],
        frame_seq: int,
        pose: CourtCameraPose,
        match_snap: MatchSnapshot,
        screen_size_cm: Tuple[float, float],
        screen_source: str,
        render_fps: float,
        camera_setup: bool = False,
        startup_setup: bool = False,
        fps_limit: int = Settings.fps_limit,
        lobby_players: Optional[Dict[str, MatchSnapshot]] = None,
        lobby_time: float = 0.0,
        last_player_hit: Optional[PlayerHitReading] = None,
        safe_top: float = 0.0,
        recording: bool = False,
        selected_swing: Optional[RacketState] = None,
    ) -> None:
        global _UI_ALPHA_MUL
        motion = selected_swing or active_racket
        reading = PlayerHitReading.from_swing(motion, self.settings.swing_sensitivity)
        if reading is not None:
            previous = self._last_swing_reading
            if previous is not None and motion.swing_started_at == self._last_swing_started_at:
                reading = replace(reading, yaw_deg=previous.yaw_deg)
            self._last_swing_reading = reading
            self._last_swing_started_at = motion.swing_started_at

        scale = _layout_scale(win_size)
        win_w, win_h = win_size[0] / scale, win_size[1] / scale
        point_overlay = match_snap.phase == "POINT_ZOOM" and match_snap.closeup_blend > 0.16
        self.text.set_dpi_scale(dpi_scale * scale)
        self._continue_rect = None
        self.displayed_enrollment = None
        self._buttons.clear()
        self._dropdown_item_rects.clear()
        self._dropdown_btn_rect = (0.0, 0.0, 0.0, 0.0)
        self._w_box_rect = (0.0, 0.0, 0.0, 0.0)
        self._h_box_rect = (0.0, 0.0, 0.0, 0.0)

        msaa_was_on = bool(glIsEnabled(GL_MULTISAMPLE))
        if msaa_was_on:
            glDisable(GL_MULTISAMPLE)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0.0, win_w, win_h, 0.0, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        now = time.perf_counter()
        in_lobby = lobby_players is not None
        dt = self._step_animations(now, camera_setup, in_lobby, match_snap.phase)

        if camera_setup:
            self._panel_interactive = True
            self._draw_camera_setup_modal(win_w, win_h, sample, debug_rgb, frame_seq, startup_setup, now, dt)
        else:
            self._panel_interactive = self.settings.show_panel
            if in_lobby:
                self._draw_lobby(win_w, win_h, lobby_time, pose, lobby_players, now, dt, safe_top / scale)
            if self._panel_anim > 0.01 and pose is not None:
                _UI_ALPHA_MUL = _ease_out_cubic(self._panel_anim)
                self._draw_top_telemetry(win_w, pose, sample, render_fps)
                _UI_ALPHA_MUL = 1.0
            elif not in_lobby and match_snap.phase == "GAME_RESULT":
                self._draw_game_result(win_w, win_h, match_snap, now, dt)
            elif not in_lobby and match_snap.phase in ("POINT_REPLAY", "POINT_ZOOM"):
                if point_overlay:
                    self._draw_point_result_overlay(win_w, win_h, match_snap, now)
                hint = "按空格跳过"
                if match_snap.phase == "POINT_REPLAY":
                    label = "得分瞬间" if match_snap.replay_frozen else "慢动作回放"
                    hint = f"{label} · {hint}"
                _fill_rect(24, 22, 232, 36, BG_PANEL)
                _stroke_rect(24, 22, 232, 36, BD_WARM, 1.1)
                _fill_rect(24, 22, 5, 36, BD_GOLD)
                self.text.draw(hint, 142, 28, size=16, align="center", color=TEXT_AMBER)

            if not in_lobby and not self.settings.show_panel and match_snap.phase in ("PLAYER_SERVE", "OPPONENT_SERVE"):
                _fill_rect(win_w / 2 - 172, win_h - 54, 344, 34, BG_PANEL)
                _stroke_rect(win_w / 2 - 172, win_h - 54, 344, 34, BD_GOLD, 1.2)
                self.text.draw(
                    f"{match_snap.banner_title} · {match_snap.banner_sub}",
                    win_w / 2, win_h - 46, size=14, align="center", color=TEXT_CREAM,
                )

            if self.settings.show_debug:
                self._draw_debug_camera_box(
                    win_w,
                    win_h,
                    sample,
                    active_racket,
                    debug_rgb,
                    frame_seq,
                    last_player_hit,
                )

            if self._panel_anim > 0.01:
                self._draw_control_panel(
                    win_w, screen_size_cm, screen_source, fps_limit, in_lobby,
                    recording=recording, anim_progress=self._panel_anim, now=now, dt=dt,
                )

        if sample.camera_ok and sample.eye_pairs is not None and sample.eye_pairs != 1:
            warning = (
                "检测到多双眼睛，请保持单人入镜" if sample.eye_pairs > 1
                else "未识别到双眼，请回到镜头范围内"
            )
            y = 10
            if not camera_setup and (self.settings.show_panel or self.settings.show_debug):
                y = 76
            elif not camera_setup and not in_lobby and match_snap.phase in ("POINT_REPLAY", "POINT_ZOOM"):
                y = 64
            _fill_rect(18, y, 212, 24, (0.20, 0.16, 0.12, 0.88))
            _stroke_rect(18, y, 212, 24, BD_GOLD, 1.0)
            self.text.draw(warning, 26, y + 3, size=12, color=TEXT_AMBER)

        if self._status_toast and now < self._toast_until:
            in_u = _ease_out_back(min(1.0, (now - self._toast_started_at) / 0.24), 1.15)
            out_u = _ease_out_cubic(min(1.0, (self._toast_until - now) / 0.28))
            t_alpha = min(1.0, max(0.0, min(in_u, out_u)))
            slide_y = (1.0 - in_u) * 26.0 + (1.0 - out_u) * 14.0
            tw = 456.0
            tx = (win_w - tw) * 0.5
            ty = win_h - 58.0 + slide_y
            _UI_ALPHA_MUL = t_alpha
            _fill_rect(tx + 3.0, ty + 4.0, tw, 38.0, (0.04, 0.04, 0.04, 0.38))
            _fill_rect(tx, ty, tw, 38.0, BG_HEADER)
            _stroke_rect(tx, ty, tw, 38.0, BD_GOLD, 1.5)
            self.text.draw(
                self._status_toast, tx + tw * 0.5, ty + 9.0, size=13, color=TEXT_AMBER, align="center"
            )
            _UI_ALPHA_MUL = 1.0

        # 绘制全局按钮点击水波纹与边框光晕
        self._draw_click_ripples(now)
        _UI_ALPHA_MUL = 1.0
        if self.exit_dialog_open:
            self._draw_exit_dialog(win_w, win_h, now, dt)

        if recording:
            _fill_rect(18, win_h - 31, 154, 22, BG_PANEL)
            self.text.draw("日志和摄像头记录中", 25, win_h - 28, size=12, color=TEXT_AMBER)

        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glEnable(GL_DEPTH_TEST)
        if msaa_was_on:
            glEnable(GL_MULTISAMPLE)

    def _draw_exit_dialog(self, w, h, now, dt):
        cx, cy = w / 2, h / 2
        fade = _ease_out_cubic((now - self._exit_started_at) / 0.16)
        _fill_rect(0, 0, w, h, (0.025, 0.055, 0.055, 0.56 * fade))
        x, y = cx - 226, cy - 106
        _fill_rect(x + 5, y + 8, 452, 212, (0.02, 0.03, 0.03, 0.44))
        _fill_rect(x, y, 452, 212, (0.105, 0.155, 0.15, 0.98))
        _stroke_rect(x, y, 452, 212, BD_GOLD, 1.8)
        _draw_corner_brackets(x - 3, y - 3, 458, 218, 20, BD_GOLD)
        for dx in (-141, 45):
            _fill_rect(cx + dx, y + 46, 96, 1, BD_GOLD)
        self._draw_logo_shuttle(cx - 7, y + 52, 0.0)
        self.text.draw("确定要退出游戏吗？", cx, y + 84, size=26, color=TEXT_CREAM, align="center", bold=True)

        buttons = self._exit_buttons(w, h)
        for i, (key, label, base, highlight, border) in enumerate((
            ("resume", "继续游戏", BG_ACCENT, BG_ACCENT_HOV, BD_JADE),
            ("quit", "退出游戏", BG_DANGER_BTN, (0.60, 0.27, 0.24, 1.0), BD_AKANE),
        )):
            selected = self._exit_choice == i
            if selected:
                bx, by, bw, bh = buttons[i]
                _stroke_rect(bx - 4, by - 4, bw + 8, bh + 8, BD_GOLD, 2.2)
            self._draw_styled_button(
                key, label, buttons[i], now, dt, base_bg=highlight if selected else base,
                border_rgba=border, font_size=18, register=False,
            )

    def _draw_portrait(self, key, x, y, size):
        if key not in self._portraits:
            surf = pygame.image.load(str(ROOT / "assets" / "portraits" / (key + ".png")))
            tex = int(glGenTextures(1))
            self._portraits[key] = tex
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(
                GL_TEXTURE_2D, 0, GL_RGBA, *surf.get_size(), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                pygame.image.tostring(surf, "RGBA"),
            )
        px, py, pw, ph = _xf_rect(x, y, size, size)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self._portraits[key])
        glColor4f(1.0, 1.0, 1.0, _UI_ALPHA_MUL)
        glBegin(GL_QUADS)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            glTexCoord2f(u, v)
            glVertex2f(px + u * pw, py + v * ph)
        glEnd()
        glDisable(GL_TEXTURE_2D)

    def _draw_lobby(self, w, h, elapsed, pose, players, now: float = 0.0, dt: float = 1 / 60,
                    safe_top: float = 0.0):
        global _UI_ALPHA_MUL
        u = min(1.0, max(0.0, (elapsed - LOGO_DELAY) / LOGO_DESCENT))
        bounce = math.sin(u * math.pi) * 6.0 * (1.0 - u)
        cx, y = w / 2, max(23, safe_top + 4) - 180 * (1 - u) ** 2 + bounce

        # 日式运动番斜切木金铭牌标题栏 (与球馆桧木、青竹绿及和纸白呼应)
        def slab(left, top, width, height, skew, color):
            glColor4f(color[0], color[1], color[2], color[3] * _UI_ALPHA_MUL)
            glBegin(GL_QUADS)
            for dx, dy in ((skew, 0), (width + skew, 0), (width, height), (0, height)):
                glVertex2f(cx + left + dx, y + top + dy)
            glEnd()

        slab(-214, 9, 420, 78, 20, (0.08, 0.09, 0.09, 0.56))
        slab(-219, 0, 420, 78, 20, (0.15, 0.24, 0.22, 0.97))
        slab(-219, 0, 420, 4, 20, (0.88, 0.72, 0.44, 0.96))
        slab(-223, 0, 8, 78, 20, (0.88, 0.72, 0.44, 1.0))
        slab(-209, 0, 3, 78, 20, (0.48, 0.86, 0.70, 1.0))

        self._draw_logo_shuttle(cx - 162, y + 37, elapsed)
        self.text.draw("羽毛球对决！", cx + 30, y + 2, size=52, color=TEXT_CREAM, align="center", bold=True)
        slab(-122, 68, 262, 35, 10, (0.90, 0.74, 0.42, 1.0))
        self.text.draw("大肥鱼！最终对决！", cx + 14, y + 69, size=22, align="center", color=(32, 36, 34), bold=True)

        if self.settings.show_panel:
            return

        # 右上角「重设球拍」按钮 (带弹出与按压回弹)
        reset = (w - 156, 20, 132, 38)
        btn_enter = _ease_out_back(min(1.0, elapsed / 0.45), 1.18)
        _UI_ALPHA_MUL = min(1.0, elapsed / 0.30)
        with _ui_transform(dy=-16.0 * (1.0 - btn_enter)):
            self._draw_styled_button(
                "open_camera_setup", "重设球拍", reset, now, dt,
                base_bg=BG_PANEL, hover_bg=BG_BTN_HOVER,
                border_rgba=BD_GOLD, hover_border=BD_JADE,
                text_color=TEXT_CREAM, font_size=16, text_y_offset=7.5,
            )
        _UI_ALPHA_MUL = 1.0

        # 选人头像铭牌 (标题落下后依次弹簧弹出 + 悬停微浮发光 + 点击水波回弹)
        cards_elapsed = max(0.0, elapsed - (LOGO_DELAY + LOGO_DESCENT))
        for idx, (key, snap) in enumerate(players.items()):
            x, z = snap.opponent_pos
            feet = pose.project((x, 0.0, z), w, h)
            top = pose.project((x, 1.99, z), w, h)
            if feet is None or top is None:
                continue
            sx, sy = feet
            height = max(32.0, sy - top[1])
            body = (min(sx, top[0]) - height * 0.30, top[1], abs(sx - top[0]) + height * 0.60, height)
            width = 188 if key == "deepseek-chan" else 142
            tag = pygame.Rect(round(sx - width / 2), round(sy + 6), width, 50)

            card_key = "challenge_" + key
            body_hover = pygame.Rect(body).collidepoint(self._mouse_pos)
            hov, p_scale, lift_dy = self._button_motion(card_key, tuple(tag), now, dt)
            if body_hover:
                hov = min(1.0, max(hov, 0.85))
                lift_dy = min(lift_dy, -2.0)

            stagger_u = max(0.0, min(1.0, (cards_elapsed - idx * 0.10) / 0.34))
            pop_s = _ease_out_back(stagger_u, 1.32) * p_scale
            _UI_ALPHA_MUL = _ease_out_cubic(stagger_u)

            accent_bd = (0.48, 0.84, 0.78, 0.96) if key == "deepseek-chan" else (0.92, 0.70, 0.50, 0.96)
            bg_c = (0.20, 0.28, 0.26, 0.97) if hov > 0.3 else BG_PANEL

            ps = max(0.01, pop_s)
            with _ui_transform(
                tag.x + tag.w * 0.5, tag.y + tag.h * 0.5,
                ps, ps, 0.0, lift_dy + (1.0 - stagger_u) * 14.0,
            ):
                tag_rect = _xf_rect(*tag)
                _fill_rect(tag.x + 2, tag.y + 4, tag.w, tag.h, (0.04, 0.04, 0.04, 0.35))
                _fill_rect(*tag, bg_c)
                _stroke_rect(*tag, accent_bd, 1.3 + 0.9 * hov)
                _fill_rect(tag.x + 3, tag.y + 3, 44, 44, (0.10, 0.13, 0.13, 0.90))
                self._draw_portrait(key, tag.x + 4, tag.y + 4, 42)
                _stroke_rect(tag.x + 3, tag.y + 3, 44, 44, BD_WARM, 1.0)
                self.text.draw(
                    snap.opponent_name, tag.x + 56, tag.y + 13, size=16,
                    color=TEXT_AMBER if hov > 0.4 else TEXT_CREAM,
                )
            _UI_ALPHA_MUL = 1.0

            for rect in (body, tag_rect):
                self._buttons.append(_ButtonSpec(card_key, snap.opponent_name, rect, accent=True))

        if players:
            tip_u = max(0.0, min(1.0, (cards_elapsed - 0.16) / 0.32))
            _UI_ALPHA_MUL = _ease_out_cubic(tip_u)
            slide_x = (1.0 - _ease_out_back(tip_u, 1.15)) * 28.0
            bx_tip, by_tip = w - 266 + slide_x, h - 74
            _fill_rect(bx_tip + 2, by_tip + 4, 240, 46, (0.04, 0.04, 0.04, 0.36))
            _fill_rect(bx_tip, by_tip, 240, 46, BG_PANEL)
            _stroke_rect(bx_tip, by_tip, 240, 46, BD_WARM, 1.1)
            _fill_rect(bx_tip, by_tip, 5, 46, BD_GOLD)
            self.text.draw("点击角色发起挑战！", bx_tip + 123, by_tip + 9, size=19, align="center", color=TEXT_CREAM)
            _UI_ALPHA_MUL = 1.0

    @staticmethod
    def _draw_logo_shuttle(x, y, elapsed):
        GL.glPushAttrib(
            GL.GL_ENABLE_BIT | GL.GL_LIGHTING_BIT | GL.GL_DEPTH_BUFFER_BIT
            | GL.GL_CURRENT_BIT | GL.GL_LINE_BIT
        )
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        GL.glScalef(1, 1, 0.01)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        GL.glDepthRange(0.0, 0.01)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL.GL_COLOR_MATERIAL)
        glEnable(GL.GL_NORMALIZE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (-0.5, -0.7, 1.0, 0.0))
        GL.glTranslatef(x, y, 0)
        GL.glRotatef(25, 0, 0, 1)
        GL.glRotatef(-60, 1, 0, 0)
        GL.glRotatef(elapsed * 1980 % 360, 0, 0, 1)
        GL.glScalef(680, 680, 680)
        GL.glTranslatef(0, 0, 0.017)
        draw_shuttlecock(logo_feathers=True)
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        GL.glPopAttrib()

    # =========================================================================
    # 开局前 / 比赛中: 摄像头与球拍录入弹窗 (带弹簧缩放弹出动画)
    # =========================================================================
    def _draw_camera_setup_modal(
        self,
        win_w: float,
        win_h: float,
        sample: EyeSample,
        debug_rgb: Optional[np.ndarray],
        frame_seq: int,
        startup: bool,
        now: float = 0.0,
        dt: float = 1 / 60,
    ) -> None:
        global _UI_ALPHA_MUL
        u = max(0.05, self._cam_modal_anim)
        fade = _ease_out_cubic(u)
        pop = 0.90 + 0.10 * _ease_out_back(u, 1.24)
        rise_y = (1.0 - _ease_out_cubic(u)) * 22.0

        _fill_rect(0.0, 0.0, win_w, win_h, (0.08, 0.09, 0.09, 0.64 * fade))

        mw = min(880.0, max(660.0, win_w * 0.66))
        mh = min(560.0, max(470.0, win_h * 0.68))
        mx = (win_w - mw) * 0.5
        my = (win_h - mh) * 0.5

        _UI_ALPHA_MUL = fade
        with _ui_transform(mx + mw * 0.5, my + mh * 0.5, pop, pop, 0.0, rise_y):
            _fill_rect(mx + 6.0, my + 9.0, mw, mh, (0.03, 0.04, 0.04, 0.48))
            _fill_rect(mx, my, mw, mh, BG_PANEL)
            _stroke_rect(mx, my, mw, mh, BD_GOLD, 1.8)
            _draw_corner_brackets(mx - 3.0, my - 3.0, mw + 6.0, mh + 6.0, 22.0, BD_GOLD, 2.4)

            # 顶部日式木金标题栏
            _fill_rect(mx + 3.0, my + 3.0, mw - 6.0, 56.0, BG_HEADER)
            _fill_rect(mx + 3.0, my + 57.0, mw - 6.0, 2.0, BD_GOLD)
            if not startup:
                back = (mx + 12, my + 11, 78, 36)
                self._draw_styled_button(
                    "cancel_camera_setup", "‹  返回", back, now, dt,
                    base_bg=BG_BTN, hover_bg=BG_BTN_HOVER,
                    border_rgba=BD_WARM, hover_border=BD_GOLD,
                    text_color=TEXT_CREAM, font_size=15, text_y_offset=6.5,
                )
            self.text.draw(
                "摄像头与球拍录入",
                mx + mw * 0.5,
                my + 8.0,
                size=20,
                color=TEXT_AMBER,
                align="center",
                bold=True,
            )
            self.text.draw(
                "先留空右侧高亮框，再将拍头放入框内。按 B 可重采背景。",
                mx + mw * 0.5,
                my + 34.0,
                size=13,
                color=TEXT_SAND,
                align="center",
            )

            # 左侧实时预览画面
            pad = 18.0
            body_y = my + 68.0
            body_h = mh - 84.0
            fw, fh = sample.frame_size if min(sample.frame_size) > 0 else DEFAULT_PREVIEW_SIZE
            cam_h = min(body_h - 32.0, (mw * 0.56) * (fh / float(fw)))
            cam_w = cam_h * (fw / float(fh))
            cx = mx + pad
            cy = body_y + 4.0

            if debug_rgb is not None:
                self._upload_camera_frame(debug_rgb, frame_seq)
                tcx, tcy, tcw, tch = _xf_rect(cx, cy, cam_w, cam_h)
                glEnable(GL_TEXTURE_2D)
                glBindTexture(GL_TEXTURE_2D, self._cam_tex)
                glColor4f(1.0, 1.0, 1.0, _UI_ALPHA_MUL)
                glBegin(GL_QUADS)
                glTexCoord2f(0.0, 0.0); glVertex2f(tcx, tcy)
                glTexCoord2f(1.0, 0.0); glVertex2f(tcx + tcw, tcy)
                glTexCoord2f(1.0, 1.0); glVertex2f(tcx + tcw, tcy + tch)
                glTexCoord2f(0.0, 1.0); glVertex2f(tcx, tcy + tch)
                glEnd()
                glDisable(GL_TEXTURE_2D)
            else:
                _fill_rect(cx, cy, cam_w, cam_h, BG_INPUT)
                self.text.draw("正在开启摄像头...", cx + cam_w * 0.5, cy + cam_h * 0.46, size=15, align="center")

            _stroke_rect(cx, cy, cam_w, cam_h, BD_GOLD, 1.5)

            if not sample.camera_ok:
                self.text.draw(
                    "摄像头不可用，请连接或更换设备" if sample.error_msg else "正在连接摄像头…",
                    cx + cam_w / 2, cy + cam_h + 7, size=12, color=TEXT_SAND, align="center",
                )

            rx = cx + cam_w + 18.0
            rw = mx + mw - pad - rx
            ry = cy

            _fill_rect(rx, ry, rw, body_h, BG_SUBCARD)
            _stroke_rect(rx, ry, rw, body_h, BD_WARM, 1.1)

            ix = rx + 14.0
            iw = rw - 28.0
            cur_y = ry + 12.0

            self.text.draw("摄像头", ix, cur_y + 6, size=14, color=TEXT_AMBER)
            cur_y += 32
            self._dropdown_btn_rect = (ix, cur_y, iw, 36)
            dd_hov, dd_scale, _ = self._button_motion("camera_dropdown", self._dropdown_btn_rect, now, dt)
            with _ui_transform(ix + iw * 0.5, cur_y + 18.0, dd_scale, dd_scale):
                _fill_rect(*self._dropdown_btn_rect, BG_BTN_HOVER if (self.dropdown_open or dd_hov > 0.3) else BG_BTN)
                _stroke_rect(*self._dropdown_btn_rect, BD_GOLD if (self.dropdown_open or dd_hov > 0.3) else BD_WARM, 1.3)
                label = _ellipsize(self._current_camera_label(), 30)
                self.text.draw(label, ix + 9, cur_y + 7, size=self.text.fitted_size(label, 14, iw - 36), color=TEXT_CREAM)
                _draw_chevron(ix + iw - 14, cur_y + 18, self.dropdown_open, BD_GOLD)

            self._draw_resolution_menu(ix, cur_y + 48, iw, sample, scale=1.0, now=now, dt=dt)
            profile = sample.enrollment_profile
            ready = sample.camera_ok and (profile is not None or sample.manual_roi is not None)
            if ready:
                self.displayed_enrollment = sample
            if profile is not None:
                swatch = tuple(channel / 255 for channel in profile.rgb_swatch)
                _fill_rect(ix, cur_y + 99, 22, 18, (*swatch, 1.0))
                _stroke_rect(ix, cur_y + 99, 22, 18, BD_WARM, 1.0)
                self.text.draw(f"拍框颜色 · {profile.color_name}", ix + 30, cur_y + 98, size=14, color=TEXT_CREAM)
            else:
                self.text.draw(sample.enrollment_status, ix, cur_y + 98, size=14, color=TEXT_SAND)

            button = (ix, ry + body_h - 63, iw, 46)
            if ready:
                self._draw_styled_button(
                    "confirm_camera_setup", "确定", button, now, dt,
                    base_bg=BG_ACCENT, hover_bg=BG_ACCENT_HOV,
                    border_rgba=BD_JADE, hover_border=BD_GOLD,
                    text_color=TEXT_CREAM, font_size=20, text_y_offset=9.0,
                    accent=True, register=True,
                )
            else:
                _fill_rect(*button, (0.18, 0.20, 0.20, 0.85))
                _stroke_rect(*button, BD_WARM, 1.0)
                self.text.draw("确定", ix + iw / 2, button[1] + 9, size=20, color=TEXT_MUTED, align="center")

            if self._dropdown_anim > 0.01:
                self._draw_camera_dropdown_popup(ix, iw, anim_u=self._dropdown_anim)
        _UI_ALPHA_MUL = 1.0

    # =========================================================================
    # 胜负结算分屏界面: 左侧对手表情特写 + 右侧日式木金计分框与原因大字动画
    # =========================================================================
    def _draw_point_result_overlay(
        self,
        win_w: float,
        win_h: float,
        snap: MatchSnapshot,
        now: float,
    ) -> None:
        global _UI_ALPHA_MUL
        t = snap.point_anim_time
        total = max(1.0, snap.point_anim_total)
        enter_u = max(0.0, min(1.0, t / 0.36))
        enter_ease = _ease_out_cubic(enter_u)
        enter_pop = 0.93 + 0.07 * _ease_out_back(enter_u, 1.25)
        exit_u = max(0.0, min(1.0, (total - t) / 0.36))
        exit_ease = 1.0 - (1.0 - exit_u) ** 2
        vis_alpha = min(enter_ease, exit_ease)
        if vis_alpha <= 0.02:
            return

        is_win = snap.point_winner == "player"
        result_color = POINT_WIN_COLOR if is_win else POINT_LOSS_COLOR
        opp_name = (snap.opponent_name or self.opponent_name).strip() or "要乐奈"

        # ---- A. 左半屏底部: 对手角色实时表情铭牌 ----
        lx_center = win_w * 0.26
        tag_w, tag_h = 312.0, 44.0
        tag_x = max(18.0, lx_center - tag_w * 0.5)
        tag_y = win_h - 74.0 + (1.0 - enter_ease) * 18.0
        if is_win:
            l_bg = (0.13, 0.21, 0.19, 0.91 * vis_alpha)
            l_bd = (*BD_JADE[:3], 0.94 * vis_alpha)
            mood_txt = f"{opp_name} · 触身暴怒" if snap.opponent_mood == "furious" else f"{opp_name} · 本球失利"
        else:
            l_bg = (0.23, 0.14, 0.14, 0.91 * vis_alpha)
            l_bd = (*BD_AKANE[:3], 0.94 * vis_alpha)
            mood_txt = f"{opp_name} · 拿下这一分"

        _fill_rect(tag_x + 3.0, tag_y + 4.0, tag_w, tag_h, (0.04, 0.04, 0.04, 0.36 * vis_alpha))
        _fill_rect(tag_x, tag_y, tag_w, tag_h, l_bg)
        _stroke_rect(tag_x, tag_y, tag_w, tag_h, l_bd, 1.6)
        _draw_corner_brackets(tag_x, tag_y, tag_w, tag_h, 10.0, (*BD_GOLD[:3], 0.90 * vis_alpha), 1.8)
        self.text.draw(
            mood_txt,
            tag_x + tag_w * 0.5,
            tag_y + 11.0,
            size=15,
            color=result_color,
            align="center",
            alpha=vis_alpha,
        )

        # ---- B. 右半屏中央: 日式木金框显大字比分变化动画 + 原因面板 ----
        right_zone_x = win_w * 0.48
        right_zone_w = win_w * 0.50
        card_w = min(630.0, max(430.0, right_zone_w - 28.0))
        card_h = min(408.0, max(336.0, win_h * 0.46))
        slide_dx = (1.0 - enter_ease) * 48.0
        cx = right_zone_x + (right_zone_w - card_w) * 0.5 + slide_dx
        cy = (win_h - card_h) * 0.53

        if is_win:
            frame_bg = (0.12, 0.17, 0.16, 0.94 * vis_alpha)
            frame_bd = (*BD_GOLD[:3], 0.95 * vis_alpha)
            inner_bd = (*BD_JADE[:3], 0.58 * vis_alpha)
            corner_c = (*BD_GOLD[:3], 1.0 * vis_alpha)
            head_bg = (0.17, 0.32, 0.26, 0.94 * vis_alpha)
            head_txt = "★ 本球获胜 · POINT WIN ★"
        else:
            frame_bg = (0.18, 0.13, 0.13, 0.94 * vis_alpha)
            frame_bd = (*BD_GOLD[:3], 0.95 * vis_alpha)
            inner_bd = (*BD_AKANE[:3], 0.58 * vis_alpha)
            corner_c = (*BD_AKANE[:3], 0.96 * vis_alpha)
            head_bg = (0.34, 0.16, 0.16, 0.94 * vis_alpha)
            head_txt = "◆ 本球失分 · POINT LOST ◆"

        with _ui_transform(cx + card_w * 0.5, cy + card_h * 0.5, enter_pop, enter_pop):
            _fill_rect(cx + 8.0, cy + 10.0, card_w, card_h, (0.03, 0.04, 0.04, 0.48 * vis_alpha))
            _fill_rect(cx, cy, card_w, card_h, frame_bg)
            _stroke_rect(cx, cy, card_w, card_h, frame_bd, 2.2)
            _stroke_rect(cx + 6.0, cy + 6.0, card_w - 12.0, card_h - 12.0, inner_bd, 1.1)
            _draw_corner_brackets(cx - 4.0, cy - 4.0, card_w + 8.0, card_h + 8.0, 24.0, corner_c, 2.8)

            # 1. 顶部胜负横幅
            _fill_rect(cx + 10.0, cy + 10.0, card_w - 20.0, 52.0, head_bg)
            head_pop = 1.0 + 0.07 * math.sin(min(1.0, t / 0.42) * math.pi)
            self.text.draw(
                head_txt,
                cx + card_w * 0.5,
                cy + 15.0,
                size=27,
                color=result_color,
                align="center",
                scale=head_pop,
                alpha=vis_alpha,
                bold=True,
            )

            # 2. 中央大字比分变化动画舱
            anim_start = 0.42
            anim_dur = 0.62
            u_roll = max(0.0, min(1.0, (t - anim_start) / anim_dur))
            ease_roll = _ease_out_cubic(u_roll)
            pop_scale = 1.0 + 0.22 * math.sin(u_roll * math.pi) if 0.0 < u_roll < 1.0 else 1.0
            pulse = 0.5 + 0.5 * math.sin(now * 8.0)

            sc_y = cy + 74.0
            sc_h = 152.0
            pad_x = 22.0
            box_w = (card_w - pad_x * 2 - 54.0) * 0.5
            p_box_x = cx + pad_x
            o_box_x = cx + card_w - pad_x - box_w

            p_scoring = is_win
            p_bd = (*BD_JADE[:3], (0.76 + 0.24 * pulse) * vis_alpha) if p_scoring else (*BD_WARM[:3], 0.52 * vis_alpha)
            p_bg = (0.15, 0.27, 0.23, 0.88 * vis_alpha) if p_scoring else (0.11, 0.14, 0.14, 0.78 * vis_alpha)
            _fill_rect(p_box_x, sc_y, box_w, sc_h, p_bg)
            _stroke_rect(p_box_x, sc_y, box_w, sc_h, p_bd, 2.0 if p_scoring else 1.1)
            self.text.draw(
                "我方 PLAYER",
                p_box_x + box_w * 0.5,
                sc_y + 10.0,
                size=15,
                color=POINT_WIN_COLOR if p_scoring else TEXT_SAND,
                align="center",
                alpha=vis_alpha,
            )

            o_scoring = not is_win
            o_bd = (*BD_AKANE[:3], (0.76 + 0.24 * pulse) * vis_alpha) if o_scoring else (*BD_WARM[:3], 0.52 * vis_alpha)
            o_bg = (0.28, 0.14, 0.14, 0.88 * vis_alpha) if o_scoring else (0.13, 0.12, 0.12, 0.78 * vis_alpha)
            _fill_rect(o_box_x, sc_y, box_w, sc_h, o_bg)
            _stroke_rect(o_box_x, sc_y, box_w, sc_h, o_bd, 2.0 if o_scoring else 1.1)
            self.text.draw(
                f"对手 {opp_name}",
                o_box_x + box_w * 0.5,
                sc_y + 10.0,
                size=15,
                color=POINT_LOSS_COLOR if o_scoring else TEXT_SAND,
                align="center",
                alpha=vis_alpha,
            )

            self.text.draw(
                ":",
                cx + card_w * 0.5,
                sc_y + 42.0,
                size=58,
                color=TEXT_AMBER,
                align="center",
                alpha=vis_alpha,
            )

            self._draw_animated_score_digits(
                box_x=p_box_x,
                box_y=sc_y,
                box_w=box_w,
                prev_val=snap.prev_player_score,
                new_val=snap.player_score,
                is_scoring=p_scoring,
                ease_roll=ease_roll,
                pop_scale=pop_scale,
                color=POINT_WIN_COLOR if p_scoring else TEXT_CREAM,
                vis_alpha=vis_alpha,
            )
            self._draw_animated_score_digits(
                box_x=o_box_x,
                box_y=sc_y,
                box_w=box_w,
                prev_val=snap.prev_opponent_score,
                new_val=snap.opponent_score,
                is_scoring=o_scoring,
                ease_roll=ease_roll,
                pop_scale=pop_scale,
                color=POINT_LOSS_COLOR if o_scoring else TEXT_CREAM,
                vis_alpha=vis_alpha,
            )

            # 3. 下方原因文字舱
            rsn_y = sc_y + sc_h + 14.0
            rsn_h = card_h - (rsn_y - cy) - 14.0
            _fill_rect(cx + pad_x, rsn_y, card_w - pad_x * 2, rsn_h, (0.10, 0.13, 0.13, 0.90 * vis_alpha))
            _stroke_rect(cx + pad_x, rsn_y, card_w - pad_x * 2, rsn_h, inner_bd, 1.4)
            _draw_corner_brackets(cx + pad_x, rsn_y, card_w - pad_x * 2, rsn_h, 11.0, corner_c, 2.0)

            self.text.draw(
                snap.point_reason,
                cx + card_w * 0.5,
                rsn_y + max(4.0, (rsn_h - 80.0) * 0.5),
                size=self.text.fitted_size(snap.point_reason, 35, card_w - pad_x * 2 - 16),
                color=result_color,
                align="center",
                alpha=vis_alpha,
                bold=True,
            )
            self.text.draw(
                snap.point_extra,
                cx + card_w * 0.5,
                rsn_y + rsn_h - 32.0,
                size=self.text.fitted_size(snap.point_extra, 15, card_w - pad_x * 2 - 16),
                color=TEXT_SAND,
                align="center",
                alpha=vis_alpha,
            )

    def _draw_game_result(
        self, win_w: float, win_h: float, snap: MatchSnapshot, now: float = 0.0, dt: float = 1 / 60
    ) -> None:
        global _UI_ALPHA_MUL
        u = max(0.05, self._game_result_anim)
        fade = _ease_out_cubic(u)
        pop = 0.88 + 0.12 * _ease_out_back(u, 1.26)
        slide_y = (1.0 - fade) * 24.0

        win = snap.point_winner == "player"
        color = POINT_WIN_COLOR if win else POINT_LOSS_COLOR
        accent_bd = BD_JADE if win else BD_AKANE
        w = min(580, win_w * 0.50) if win_w >= 760 else win_w * 0.90
        h = min(362, win_h * 0.92)
        center = win_w * (0.73 if win_w >= 760 else 0.5)
        x = center - w / 2
        y = (win_h - h) / 2

        _fill_rect(0, 0, win_w, win_h, (0.07, 0.08, 0.08, 0.30 * fade))

        _UI_ALPHA_MUL = fade
        with _ui_transform(center, y + h * 0.5, pop, pop, 0.0, slide_y):
            _fill_rect(x + 7, y + 9, w, h, (0.03, 0.04, 0.04, 0.46))
            _fill_rect(x, y, w, h, BG_PANEL)
            _stroke_rect(x, y, w, h, BD_GOLD, 2.0)
            _stroke_rect(x + 6, y + 6, w - 12, h - 12, accent_bd, 1.1)
            _draw_corner_brackets(x - 3, y - 3, w + 6, h + 6, 20.0, BD_GOLD, 2.4)

            games_played = snap.player_games + snap.opponent_games
            self.text.draw(f"第 {games_played} 局结算", center, y + h * 0.05, size=17, color=TEXT_AMBER, align="center")
            title = ("全场" if snap.match_finished else "本局") + ("获胜" if win else "失利")
            self.text.draw(title, center, y + h * 0.14, size=36, color=color, align="center", bold=True)
            for side, score, name, s_col in (
                (0.26, snap.player_score, "我方", POINT_WIN_COLOR if win else TEXT_CREAM),
                (0.74, snap.opponent_score, snap.opponent_name, POINT_LOSS_COLOR if not win else TEXT_CREAM),
            ):
                sx = x + w * side
                self.text.draw(name, sx, y + h * 0.33, size=17, color=TEXT_SAND, align="center")
                self.text.draw(str(score), sx, y + h * 0.40, size=52, color=s_col, align="center", bold=True)
            self.text.draw(":", center, y + h * 0.41, size=44, color=TEXT_AMBER, align="center")
            self.text.draw(
                f"总局分   {snap.player_games} : {snap.opponent_games}", center, y + h * 0.65,
                size=20, color=TEXT_CREAM, align="center",
            )

            rect = pygame.Rect(round(x + w * 0.16), round(y + h * 0.80), round(w * 0.68), round(h * 0.15))
            self._continue_rect = pygame.Rect(_xf_rect(*rect))
            label = "重新选择对手" if snap.match_finished else "开始下一局"
            self._draw_styled_button(
                "continue_game", f"{label}  ·  Enter / 空格", tuple(rect), now, dt,
                base_bg=BG_ACCENT if win else BG_WARM_BTN,
                hover_bg=BG_ACCENT_HOV if win else (0.54, 0.40, 0.22, 0.99),
                border_rgba=accent_bd, hover_border=BD_GOLD,
                text_color=TEXT_CREAM, font_size=18, accent=True, register=False,
            )
        _UI_ALPHA_MUL = 1.0

    def _draw_animated_score_digits(
        self,
        box_x: float,
        box_y: float,
        box_w: float,
        prev_val: int,
        new_val: int,
        is_scoring: bool,
        ease_roll: float,
        pop_scale: float,
        color: Tuple[int, int, int],
        vis_alpha: float,
    ) -> None:
        cx = box_x + box_w * 0.5
        base_y = box_y + 36.0
        if not is_scoring or prev_val == new_val:
            self.text.draw(
                f"{new_val:02d}",
                cx,
                base_y,
                size=64,
                color=color,
                align="center",
                alpha=vis_alpha,
            )
            return

        if ease_roll < 0.99:
            old_y = base_y - 44.0 * ease_roll
            old_scale = max(0.65, 1.0 - 0.30 * ease_roll)
            old_alpha = vis_alpha * (1.0 - ease_roll)
            self.text.draw(
                f"{prev_val:02d}",
                cx,
                old_y,
                size=64,
                color=color,
                align="center",
                scale=old_scale,
                alpha=old_alpha,
            )

        if ease_roll > 0.01:
            new_y = base_y + 44.0 * (1.0 - ease_roll)
            self.text.draw(
                f"{new_val:02d}",
                cx,
                new_y,
                size=64,
                color=color,
                align="center",
                scale=pop_scale,
                alpha=vis_alpha * ease_roll,
            )

            plus_y = box_y + 34.0 - 12.0 * ease_roll
            self.text.draw(
                "+1",
                box_x + box_w - 16.0,
                plus_y,
                size=26,
                color=TEXT_AMBER,
                align="right",
                scale=0.9 + 0.2 * math.sin(ease_roll * math.pi),
                alpha=vis_alpha * min(1.0, ease_roll * 1.4),
                bold=True,
            )

        self.text.draw(
            f"{prev_val:02d} → {new_val:02d}",
            cx,
            box_y + 123.0,
            size=13,
            color=TEXT_SAND,
            align="center",
            alpha=vis_alpha,
        )

    # =========================================================================
    # 常规比赛 HUD 与参数面板
    # =========================================================================
    def _draw_top_telemetry(
        self,
        win_w: float,
        pose: CourtCameraPose,
        sample: EyeSample,
        render_fps: float,
    ) -> None:
        right_reserved = 368.0 if self.settings.show_panel else 168.0
        if win_w - right_reserved < 720.0:
            return
        bx, by, bw, bh = 18.0, 14.0, 308.0, 56.0
        _fill_rect(bx, by, bw, bh, BG_PANEL)
        _stroke_rect(bx, by, bw, bh, BD_GOLD, 1.1)

        px, pz = pose.player_pos_m
        at_x, at_z = pose.at_bound_xy
        bound_tag = " [已达边界]" if (at_x or at_z) else ""
        self.text.draw(
            f"[体感追踪] 球场坐标 X={px:+.2f}m, Z={pz:.2f}m{bound_tag}",
            bx + 11.0,
            by + 7.0,
            size=12,
            color=TEXT_AMBER if (at_x or at_z) else TEXT_CREAM,
        )
        self.text.draw(
            f"拍框检测 · {sample.infer_ms:.1f}ms · {render_fps:.0f}FPS",
            bx + 11.0,
            by + 30.0,
            size=11,
            color=TEXT_JADE,
        )

    def _draw_match_scoreboard(
        self, win_w: float, snap: MatchSnapshot, now: float, compact_banner: bool = False
    ) -> None:
        """在画面顶部中央绘制日式体育馆风格赛事记分牌。"""
        right_reserved = 366.0 if (self.settings.show_panel and not compact_banner) else 40.0
        left_reserved = 332.0 if (win_w - right_reserved >= 760.0 and not compact_banner) else 40.0
        avail_w = max(360.0, win_w - left_reserved - right_reserved)
        sb_w = min(468.0, avail_w)
        sb_x = left_reserved + (avail_w - sb_w) * 0.5 if not compact_banner else (win_w - sb_w) * 0.5
        sb_y = 12.0
        sb_h = 62.0

        _fill_rect(sb_x, sb_y, sb_w, sb_h, BG_PANEL)
        _stroke_rect(sb_x, sb_y, sb_w, sb_h, BD_GOLD, 1.6)

        mid_x = sb_x + sb_w * 0.5
        _fill_rect(sb_x + 3.0, sb_y + 3.0, sb_w * 0.5 - 43.0, sb_h - 6.0, (0.14, 0.25, 0.21, 0.62))
        _fill_rect(mid_x + 40.0, sb_y + 3.0, sb_w * 0.5 - 43.0, sb_h - 6.0, (0.26, 0.14, 0.14, 0.62))

        p_srv = "● 发球 " if snap.server == "player" else ""
        self.text.draw(
            f"{p_srv}我方 PLAYER",
            sb_x + 14.0,
            sb_y + 8.0,
            size=13,
            color=TEXT_JADE if snap.server == "player" else TEXT_CREAM,
        )
        self.text.draw(
            f"局分 {snap.player_games}",
            sb_x + 14.0,
            sb_y + 34.0,
            size=12,
            color=TEXT_SAND,
        )
        self.text.draw(
            f"{snap.player_score:02d}",
            mid_x - 24.0,
            sb_y + 9.0,
            size=32,
            color=POINT_WIN_COLOR,
            align="right",
        )

        self.text.draw(":", mid_x, sb_y + 8.0, size=30, color=TEXT_AMBER, align="center")
        self.text.draw("21分制", mid_x, sb_y + 42.0, size=10, color=TEXT_MUTED, align="center")

        self.text.draw(
            f"{snap.opponent_score:02d}",
            mid_x + 24.0,
            sb_y + 9.0,
            size=32,
            color=POINT_LOSS_COLOR,
            align="left",
        )
        o_srv = " ● 发球" if snap.server == "opponent" else ""
        opp_name_sb = (snap.opponent_name or self.opponent_name).strip() or "要乐奈"
        self.text.draw(
            f"{opp_name_sb}{o_srv}",
            sb_x + sb_w - 14.0,
            sb_y + 8.0,
            size=13,
            color=TEXT_AMBER if snap.server == "opponent" else TEXT_CREAM,
            align="right",
        )
        self.text.draw(
            f"局分 {snap.opponent_games}",
            sb_x + sb_w - 14.0,
            sb_y + 34.0,
            size=12,
            color=TEXT_SAND,
            align="right",
        )

        if compact_banner:
            return

        bn_y = sb_y + sb_h + 6.0
        bn_h = 44.0
        pulse = 0.5 + 0.5 * math.sin(now * 10.0)

        if snap.in_hit_zone:
            bg_c = (0.16, 0.28 + 0.06 * pulse, 0.24 + 0.04 * pulse, 0.92)
            bd_c = (*BD_GOLD[:3], 0.85 + 0.15 * pulse)
            title_c = TEXT_AMBER
        else:
            bg_c = BG_PANEL
            bd_c = BD_WARM
            title_c = TEXT_CREAM

        _fill_rect(sb_x, bn_y, sb_w, bn_h, bg_c)
        _stroke_rect(sb_x, bn_y, sb_w, bn_h, bd_c, 1.3)
        self.text.draw(_ellipsize(snap.banner_title, 44), mid_x, bn_y + 4.0, size=13, color=title_c, align="center")
        self.text.draw(_ellipsize(snap.banner_sub, 52), mid_x, bn_y + 24.0, size=11, color=TEXT_SAND, align="center")

    def _draw_debug_camera_box(
        self,
        win_w: float,
        win_h: float,
        sample: EyeSample,
        racket: RacketState,
        debug_rgb: Optional[np.ndarray],
        frame_seq: int,
        last_player_hit: Optional[PlayerHitReading],
    ) -> None:
        """在左下角预览中显示球拍检测和最近一次向上挥拍的偏角 (严格保持顶点调用顺序兼容单测)。"""
        scale = 0.5
        cam_w = scale * max(348.0, min(388.0, win_w * 0.255))
        fw, fh = sample.frame_size if min(sample.frame_size) > 0 else DEFAULT_PREVIEW_SIZE
        cam_h = min(cam_w * fh / fw, (win_h - 305.0) * scale)
        image_w = cam_h * fw / fh
        header_h = 28.0 * scale
        footer_h = 130.0 * scale
        pad = 8.0 * scale
        box_w = cam_w + pad * 2.0
        box_h = header_h + cam_h + footer_h + pad * 2.0

        bx = 18.0
        by = win_h - box_h - 52.0

        _fill_rect(bx, by, box_w, box_h, BG_PANEL)
        _stroke_rect(bx, by, box_w, box_h, BD_GOLD, 1.4)
        _fill_rect(bx + scale, by + scale, box_w - 2 * scale, header_h, BG_HEADER)

        if racket.detected:
            status_txt = "● 球拍已锁定"
            status_col = POINT_WIN_COLOR
        elif sample.detected:
            status_txt = "● 人体已锁定"
            status_col = TEXT_JADE
        elif sample.camera_ok:
            status_txt = "○ 待检测"
            status_col = TEXT_AMBER
        else:
            status_txt = "× 摄像头异常"
            status_col = POINT_LOSS_COLOR

        cam_short = _ellipsize(self._current_camera_label(), 18)
        self.text.draw(
            f"摄像头预览 · {cam_short}", bx + 10.0 * scale, by + 6.0 * scale, size=12 * scale, color=TEXT_CREAM
        )
        self.text.draw(
            status_txt, bx + box_w - 10.0 * scale, by + 6.0 * scale, size=11 * scale, color=status_col, align="right"
        )

        vx = bx + pad + (cam_w - image_w) / 2
        vy = by + header_h + 4.0 * scale
        if debug_rgb is not None:
            self._upload_camera_frame(debug_rgb, frame_seq)
            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, self._cam_tex)
            glColor4f(1.0, 1.0, 1.0, 1.0)
            glBegin(GL_QUADS)
            glTexCoord2f(0.0, 0.0)
            glVertex2f(vx, vy)
            glTexCoord2f(1.0, 0.0)
            glVertex2f(vx + image_w, vy)
            glTexCoord2f(1.0, 1.0)
            glVertex2f(vx + image_w, vy + cam_h)
            glTexCoord2f(0.0, 1.0)
            glVertex2f(vx, vy + cam_h)
            glEnd()
            glDisable(GL_TEXTURE_2D)
        else:
            _fill_rect(vx, vy, image_w, cam_h, BG_INPUT)
            self.text.draw("正在初始化摄像头...", vx + image_w * 0.5, vy + cam_h * 0.46, size=13 * scale, align="center")

        if self._last_swing_reading is not None:
            yaw = math.radians(self._last_swing_reading.yaw_deg)
            start_x, start_y = vx + image_w * 0.5, vy + cam_h * 0.82
            length = min(image_w, cam_h) * 0.5
            dx, dy = math.sin(yaw), -math.cos(yaw)
            tip = (start_x + length * dx, start_y + length * dy)
            head_length, head_half_width = length * 0.22, length * 0.13
            head_x, head_y = tip[0] - head_length * dx, tip[1] - head_length * dy
            wings = (
                (head_x - head_half_width * dy, head_y + head_half_width * dx),
                (head_x + head_half_width * dy, head_y - head_half_width * dx),
            )
            for width, color in ((5.0, (0.08, 0.08, 0.08, 0.88)), (2.5, (0.98, 0.86, 0.42, 1.0))):
                glLineWidth(width)
                glColor4f(*color)
                glBegin(GL_LINES)
                glVertex2f(start_x, start_y)
                glVertex2f(*tip)
                for wing in wings:
                    glVertex2f(*wing)
                    glVertex2f(*tip)
                glEnd()

        _stroke_rect(vx, vy, image_w, cam_h, BD_WARM, 1.0)
        vx = bx + pad

        ty0 = vy + cam_h + 5.0 * scale
        for label, reading, y, size, color in (
            ("最近挥拍", self._last_swing_reading, ty0, 13, TEXT_AMBER),
            ("上次命中", last_player_hit, ty0 + 45 * scale, 12, TEXT_JADE),
        ):
            if reading is None:
                continue
            yaw = round(reading.yaw_deg, 1) or 0.0
            direction = "向左" if yaw < 0 else "向右" if yaw > 0 else "正前方"
            line = (
                f"{label}  {reading.shot_style}  力度 {reading.power:.1%}  "
                f"偏角 {direction} {abs(yaw):.1f}°"
            )
            if reading.pitch_deg is not None:
                line += f"  仰角 {reading.pitch_deg:+.1f}°"
            self.text.draw(
                line, vx + 2 * scale, y,
                size=self.text.fitted_size(line, size, cam_w / scale - 4) * scale, color=color,
            )
        metrics = f"球拍检测 {sample.infer_ms:.1f} ms   相机 {sample.cam_fps:.0f} fps"
        if self._last_swing_reading is not None:
            recent = self._last_swing_reading
            metrics = f"轨迹长度 {recent.trail_length_px:.1f} px   拍速 {recent.raw_speed_px_s:.1f} px/s   {metrics}"
        self.text.draw(
            metrics, vx + 2 * scale, ty0 + 21 * scale,
            size=self.text.fitted_size(metrics, 11, cam_w / scale - 4) * scale, color=TEXT_SAND,
        )
        if last_player_hit is not None:
            metrics = (
                f"轨迹长度 {last_player_hit.trail_length_px:.1f} px   原速 {last_player_hit.raw_speed_px_s:.1f} px/s"
                f"   采纳速度 {last_player_hit.effective_speed_px_s:.1f} px/s"
            )
            self.text.draw(
                metrics, vx + 2 * scale, ty0 + 65 * scale,
                size=self.text.fitted_size(metrics, 11, cam_w / scale - 4) * scale, color=TEXT_JADE,
            )
        self._draw_resolution_menu(vx, ty0 + 91 * scale, cam_w, sample, scale)

    def _draw_resolution_menu(self, x, y, width, sample, scale=1.0, now: float = 0.0, dt: float = 1 / 60):
        global _UI_ALPHA_MUL
        row_h = 30 * scale
        rect = (x, y, width, row_h)
        current = sample.capture_size
        label = _resolution_label(current) if current else ("未连接" if sample.error_msg else "连接中…")
        hov, p_scale, _ = self._button_motion("resolution_menu", rect, now or time.perf_counter(), dt)
        with _ui_transform(x + width * 0.5, y + row_h * 0.5, p_scale, p_scale):
            _fill_rect(*rect, BG_BTN_HOVER if (self.resolution_menu_open or hov > 0.3) else BG_BTN)
            _stroke_rect(*rect, BD_GOLD if (self.resolution_menu_open or hov > 0.3) else BD_WARM, 1.1)
            self.text.draw(f"采集分辨率    {label}", x + 10 * scale, y + 5 * scale, size=14 * scale, color=TEXT_CREAM)
            _draw_chevron(x + width - 15 * scale, y + 15 * scale, self.resolution_menu_open, BD_GOLD, scale)
        self._buttons.append(_ButtonSpec("resolution_menu", label, rect))

        anim_u = self._res_menu_anim if not self.resolution_menu_open else max(0.15, self._res_menu_anim)
        if not self.resolution_menu_open and anim_u <= 0.02:
            return
        camera = next((c for c in self.cameras if c.index == self.settings.camera_index), None)
        sizes = list((camera.resolutions if camera else ()) or COMMON_CAPTURE_SIZES)
        if current and current not in sizes:
            sizes.append(current)
        pages = (len(sizes) + 7) // 8
        page = self._resolution_page = max(0, min(self._resolution_page, pages - 1))
        choices = sizes[page * 8:page * 8 + 8]
        top = y - 4 * scale - row_h * ((len(choices) + 1) // 2 + (pages > 1))

        saved_alpha = _UI_ALPHA_MUL
        _UI_ALPHA_MUL = saved_alpha * _ease_out_cubic(anim_u)
        pop_sy = 0.85 + 0.15 * _ease_out_back(anim_u, 1.18)
        with _ui_transform(x + width * 0.5, y, 1.0, pop_sy):
            _fill_rect(x, top, width, y - top - 2 * scale, BG_PANEL)
            _stroke_rect(x, top, width, y - top - 2 * scale, BD_GOLD, 1.2)
            mx, my = self._mouse_pos
            for i, size in enumerate(choices):
                left = x + i % 2 * width / 2
                row = top + row_h * (i // 2)
                item = (left + 1.5 * scale, row + 1 * scale, width / 2 - 3 * scale, row_h - 2 * scale)
                hovered = item[0] <= mx <= item[0] + item[2] and item[1] <= my <= item[1] + item[3]
                if size == current:
                    _fill_rect(*item, BG_ACCENT)
                elif hovered:
                    _fill_rect(*item, BG_BTN_HOVER)
                text = _resolution_label(size)
                self.text.draw(
                    text, left + 7 * scale, row + 5 * scale,
                    size=self.text.fitted_size(text, 14, width / (2 * scale) - 14) * scale,
                    color=TEXT_AMBER if size == current else TEXT_CREAM,
                )
                if self.resolution_menu_open:
                    self._buttons.append(_ButtonSpec(f"resolution_{size[0]}x{size[1]}", text, item))
            if pages > 1:
                for i, (key, text, enabled) in enumerate((
                    ("prev", "‹ 上一页", page > 0),
                    ("next", "下一页 ›", page + 1 < pages),
                )):
                    if enabled:
                        left = x + i * width / 2
                        self.text.draw(text, left + 8 * scale, y - 28 * scale, size=13 * scale, color=TEXT_AMBER)
                        if self.resolution_menu_open:
                            self._buttons.append(
                                _ButtonSpec("resolution_" + key, text, (left, y - 34 * scale, width / 2, row_h))
                            )
        _UI_ALPHA_MUL = saved_alpha

    def _draw_sliders(self, sliders, ix, cur_y, iw, now: float = 0.0):
        mx, my = self._mouse_pos
        for idx, sl in enumerate(sliders):
            val = float(getattr(self.settings, sl.key))
            val_txt = f"{sl.fmt.format(val)} {sl.unit}".strip()
            lbl_col = TEXT_AMBER if idx in (0, 1) else TEXT_CREAM
            self.text.draw(sl.label, ix, cur_y, size=11, color=lbl_col)
            self.text.draw(val_txt, ix + iw, cur_y, size=11, color=TEXT_JADE, align="right")

            track_y = cur_y + 18.0
            track_h = 5.0
            sl.rect = (ix, track_y, iw, track_h)
            hovered = (ix - 6 <= mx <= ix + iw + 6) and (track_y - 8 <= my <= track_y + track_h + 8)
            dragging = self._dragging_slider == sl.key

            _fill_rect(ix, track_y, iw, track_h, (0.11, 0.14, 0.14, 0.96))
            ratio = max(0.0, min(1.0, (val - sl.vmin) / (sl.vmax - sl.vmin)))
            fill_w = iw * ratio
            bar_col = (0.86, 0.70, 0.40, 0.96) if idx in (0, 1) else (0.38, 0.78, 0.64, 0.94)
            _fill_rect(ix, track_y, fill_w, track_h, bar_col)

            knob_scale = 1.22 if dragging else (1.10 if hovered else 1.0)
            kw, kh = 10.0 * knob_scale, (track_h + 7.0) * knob_scale
            knob_x = ix + fill_w
            _fill_rect(knob_x - kw * 0.5, track_y + track_h * 0.5 - kh * 0.5, kw, kh, (0.98, 0.95, 0.88, 1.0))
            _stroke_rect(
                knob_x - kw * 0.5, track_y + track_h * 0.5 - kh * 0.5, kw, kh,
                BD_GOLD if (dragging or hovered) else BD_WARM, 1.2,
            )
            cur_y += 31.5
        return cur_y

    def _draw_control_panel(
        self,
        win_w: float,
        screen_size_cm: Tuple[float, float],
        screen_source: str,
        fps_limit: int,
        in_lobby: bool,
        *,
        recording: bool = False,
        anim_progress: float = 1.0,
        now: Optional[float] = None,
        dt: float = 1 / 60,
    ) -> None:
        global _UI_ALPHA_MUL
        if now is None:
            now = time.perf_counter()
        u = max(0.0, min(1.0, anim_progress))
        fade = _ease_out_cubic(u)
        slide_x = (1.0 - _ease_out_back(u, 1.18)) * 38.0
        pop_s = 0.95 + 0.05 * _ease_out_back(u, 1.22)
        interactive = self.settings.show_panel

        margin = 18.0
        pw = 338.0
        ph = 547.0 if in_lobby else 642.0
        px = win_w - pw - margin
        py = 14.0

        saved_alpha = _UI_ALPHA_MUL
        _UI_ALPHA_MUL = saved_alpha * fade

        with _ui_transform(px + pw * 0.5, py + ph * 0.5, pop_s, pop_s, slide_x, 0.0):
            # 右侧主面板
            _fill_rect(px + 5, py + 7, pw, ph, (0.03, 0.04, 0.04, 0.42))
            _fill_rect(px, py, pw, ph, BG_PANEL)
            _stroke_rect(px, py, pw, ph, BD_GOLD, 1.5)
            _fill_rect(px + 2, py + 2, pw - 4, 32.0, BG_HEADER)
            _fill_rect(px + 2, py + 33.0, pw - 4, 1.5, BD_GOLD)
            title = "调试菜单" if in_lobby else "调试菜单 · 比赛已暂停"
            self.text.draw(title, px + 14, py + 7, size=14, color=TEXT_AMBER, bold=True)

            # 左侧击球判定子面板
            reach_w = 216.0
            reach_x = px - reach_w - 10.0
            reach_h = 104.0 + 31.5 * len(self._hit_sliders)
            _fill_rect(reach_x + 4, py + 6, reach_w, reach_h, (0.03, 0.04, 0.04, 0.38))
            _fill_rect(reach_x, py, reach_w, reach_h, BG_PANEL)
            _stroke_rect(reach_x, py, reach_w, reach_h, BD_GOLD, 1.4)
            _fill_rect(reach_x + 2, py + 2, reach_w - 4, 32.0, BG_HEADER)
            _fill_rect(reach_x + 2, py + 33.0, reach_w - 4, 1.5, BD_GOLD)
            self.text.draw("玩家击球判定范围", reach_x + 14, py + 7, size=14, color=TEXT_AMBER, bold=True)
            reach_inner_x = reach_x + 14.0
            reach_inner_w = reach_w - 28.0
            reach_y = self._draw_sliders(self._hit_sliders, reach_inner_x, py + 38, reach_inner_w, now=now)

            highlight_rect = (reach_inner_x, reach_y, reach_inner_w, 25.0)
            enabled = self.settings.highlight_hittable_shuttle
            highlight_label = f"可击球时变黄 · {'开' if enabled else '关'}"
            self._draw_styled_button(
                "toggle_shuttle_highlight", highlight_label, highlight_rect, now, dt,
                base_bg=BG_WARM_BTN if enabled else BG_BTN,
                hover_bg=(0.54, 0.40, 0.22, 0.98) if enabled else BG_BTN_HOVER,
                border_rgba=BD_GOLD if enabled else BD_WARM,
                hover_border=BD_GOLD,
                text_color=TEXT_CREAM, font_size=12, text_y_offset=4.0,
                register=interactive,
            )

            self._draw_styled_button(
                "toggle_diagnostics", "停止日志和摄像头记录" if recording else "记录日志和摄像头",
                (reach_inner_x, reach_y + 30, reach_inner_w, 25.0), now, dt,
                base_bg=BG_WARM_BTN if recording else BG_BTN,
                text_color=TEXT_CREAM, font_size=12, text_y_offset=4.0,
                register=interactive,
            )

            cur_y = py + 38.0
            ix = px + 14.0
            iw = pw - 28.0

            if not in_lobby:
                self.text.draw("对手", ix, cur_y + 5, size=12, color=TEXT_AMBER)
                bx = ix + 40
                bw = (iw - 46) / 2
                for key, name in OPPONENT_NAMES.items():
                    rect = (bx, cur_y, bw, 24)
                    selected = key == self.settings.opponent_id
                    self._draw_styled_button(
                        "opponent_" + key, name, rect, now, dt,
                        base_bg=BG_ACCENT if selected else BG_BTN,
                        hover_bg=BG_ACCENT_HOV if selected else BG_BTN_HOVER,
                        border_rgba=BD_JADE if selected else BD_WARM,
                        hover_border=BD_GOLD,
                        text_color=TEXT_CREAM, font_size=12, text_y_offset=4.0,
                        accent=selected, register=interactive,
                    )
                    bx += bw + 6
                cur_y += 31

            # ---- 0. 摄像头选择下拉选单 ----
            cam_count = len(self.cameras)
            self.text.draw("摄像头选择:", ix, cur_y, size=12, color=TEXT_AMBER)
            self.text.draw(
                f"检测到 {cam_count} 个摄像头 (K切换)",
                ix + iw, cur_y, size=11, color=TEXT_SAND, align="right",
            )
            cur_y += 18.0

            dd_w = iw - 54.0
            dd_h = 25.0
            dd_rect = (ix, cur_y, dd_w, dd_h)
            if interactive:
                self._dropdown_btn_rect = dd_rect
            dd_hov, dd_scale, _ = self._button_motion("camera_dropdown", dd_rect, now, dt)
            with _ui_transform(ix + dd_w * 0.5, cur_y + dd_h * 0.5, dd_scale, dd_scale):
                _fill_rect(*dd_rect, BG_BTN_HOVER if (self.dropdown_open or dd_hov > 0.3) else BG_BTN)
                _stroke_rect(*dd_rect, BD_GOLD if (self.dropdown_open or dd_hov > 0.3) else BD_WARM, 1.2)
                cur_cam_txt = _ellipsize(self._current_camera_label(), 27)
                self.text.draw(cur_cam_txt, ix + 9.0, cur_y + 3.5, size=12, color=TEXT_CREAM)
                _draw_chevron(ix + dd_w - 14.0, cur_y + dd_h * 0.5, self.dropdown_open, BD_GOLD)

            ref_rect = (ix + dd_w + 6.0, cur_y, 48.0, dd_h)
            self._draw_styled_button(
                "refresh_cameras", "刷新", ref_rect, now, dt,
                text_color=TEXT_CREAM, font_size=12, text_y_offset=3.5, register=interactive,
            )
            cur_y += 31.0

            # ---- 1. 全部可调滑块 ----
            cur_y = self._draw_sliders(self._sliders, ix, cur_y, iw, now=now)

            # ---- 2. 摄像头设置按钮 ----
            if not in_lobby:
                setup_rect = (ix, cur_y, iw, 25.0)
                self._draw_styled_button(
                    "open_camera_setup", "摄像头设置 (G)", setup_rect, now, dt,
                    base_bg=BG_ACCENT, hover_bg=BG_ACCENT_HOV,
                    border_rgba=BD_JADE, hover_border=BD_GOLD,
                    text_color=TEXT_CREAM, font_size=12, text_y_offset=4.0,
                    accent=True, register=interactive,
                )
                cur_y += 31.0

            # ---- 3. 显示屏物理尺寸区域 ----
            sw_cm, sh_cm = screen_size_cm
            diag = diagonal_inch(sw_cm, sh_cm)
            self.text.draw(
                f"显示屏尺寸: {sw_cm:.1f}×{sh_cm:.1f}cm ({diag:.1f}寸 · {screen_source})",
                ix, cur_y, size=11, color=TEXT_AMBER,
            )
            cur_y += 19.0

            self.text.draw("宽W(cm):", ix, cur_y + 3.5, size=11, color=TEXT_SAND)
            w_rect = (ix + 58.0, cur_y, 64.0, 23.0)
            if interactive:
                self._w_box_rect = w_rect
            self._draw_input_box(w_rect, self.input_w_str, self.active_input == "w")

            self.text.draw("高H(cm):", ix + 130.0, cur_y + 3.5, size=11, color=TEXT_SAND)
            h_rect = (ix + 188.0, cur_y, 64.0, 23.0)
            if interactive:
                self._h_box_rect = h_rect
            self._draw_input_box(h_rect, self.input_h_str, self.active_input == "h")

            apply_rect = (ix + 258.0, cur_y, iw - 258.0, 23.0)
            self._draw_styled_button(
                "apply_wh", "应用", apply_rect, now, dt,
                base_bg=BG_ACCENT, hover_bg=BG_ACCENT_HOV,
                border_rgba=BD_JADE, hover_border=BD_GOLD,
                text_color=TEXT_CREAM, font_size=11, text_y_offset=3.5,
                accent=True, register=interactive,
            )
            cur_y += 27.0

            presets = [
                ("auto_wh", "自动/默认14寸", 98.0),
                ("preset_14", "14寸", 46.0),
                ("preset_16", "16寸", 46.0),
                ("preset_24", "24寸", 46.0),
                ("preset_27", "27寸", 48.0),
            ]
            bx_run = ix
            for bkey, blabel, bw_i in presets:
                brect = (bx_run, cur_y, bw_i, 21.0)
                self._draw_styled_button(
                    bkey, blabel, brect, now, dt,
                    text_color=TEXT_SAND, font_size=11, text_y_offset=3.0, register=interactive,
                )
                bx_run += bw_i + 6.0
            cur_y += 27.0

            # ---- 4. 站位校准与比赛控制按钮 ----
            half_btn_w = (iw - 8.0) * 0.5
            row1 = [
                ("calibrate", "站位与视线居中 (C)", (ix, cur_y, half_btn_w, 25.0), BG_WARM_BTN),
                ("reset_calib", "重置校准偏移 (R)", (ix + half_btn_w + 8.0, cur_y, half_btn_w, 25.0), BG_BTN),
            ]
            for bkey, blabel, brect, bcol in row1:
                self._draw_styled_button(
                    bkey, blabel, brect, now, dt,
                    base_bg=bcol, hover_bg=(0.54, 0.40, 0.22, 0.98) if bkey == "calibrate" else BG_BTN_HOVER,
                    border_rgba=BD_GOLD if bkey == "calibrate" else BD_WARM,
                    hover_border=BD_GOLD,
                    text_color=TEXT_CREAM, font_size=11, text_y_offset=4.5, register=interactive,
                )
            cur_y += 29.0

            if not in_lobby:
                rect = (ix, cur_y, iw, 25.0)
                self._draw_styled_button(
                    "reset_match", "重置比赛比分 (N)", rect, now, dt,
                    base_bg=BG_DANGER_BTN, hover_bg=(0.58, 0.29, 0.27, 0.98),
                    border_rgba=BD_AKANE, hover_border=BD_GOLD,
                    text_color=TEXT_CREAM, font_size=11, text_y_offset=4.5, register=interactive,
                )
                cur_y += 29.0

            fps_label = "帧率上限 · 跟随显示器" if fps_limit == 0 else f"帧率上限 · {fps_limit} FPS"
            fps_rect = (ix, cur_y, iw, 25.0)
            self._draw_styled_button(
                "toggle_fps", fps_label, fps_rect, now, dt,
                text_color=TEXT_CREAM, font_size=12, text_y_offset=4.0, register=interactive,
            )
            cur_y += 29.0

            if not in_lobby:
                self.text.draw(
                    "[G]摄像头设置 [C]居中校准 [N]重开",
                    ix + iw * 0.5, cur_y, size=10, color=TEXT_MUTED, align="center",
                )

            if self._dropdown_anim > 0.01:
                self._draw_camera_dropdown_popup(ix, iw, anim_u=self._dropdown_anim)
        _UI_ALPHA_MUL = saved_alpha

    def _draw_camera_dropdown_popup(self, ix: float, iw: float, anim_u: float = 1.0) -> None:
        global _UI_ALPHA_MUL
        _, dy, _, dh = self._dropdown_btn_rect
        items = self.cameras if self.cameras else [CameraInfo(0, "默认摄像头 (0)")]
        item_h = 29.0
        pop_y = dy + dh + 3.0
        pop_h = item_h * len(items) + 4.0

        u = max(0.05, min(1.0, anim_u))
        saved_alpha = _UI_ALPHA_MUL
        _UI_ALPHA_MUL = saved_alpha * _ease_out_cubic(u)
        sy = 0.84 + 0.16 * _ease_out_back(u, 1.20)

        with _ui_transform(ix + iw * 0.5, pop_y, 1.0, sy):
            _fill_rect(ix + 3.0, pop_y + 4.0, iw, pop_h, (0.03, 0.04, 0.04, 0.45))
            _fill_rect(ix, pop_y, iw, pop_h, BG_PANEL)
            _stroke_rect(ix, pop_y, iw, pop_h, BD_GOLD, 1.5)

            mx, my = self._mouse_pos
            for i, cam in enumerate(items):
                ry = pop_y + 2.0 + i * item_h
                irect = (ix + 2.0, ry, iw - 4.0, item_h)
                if self.dropdown_open:
                    self._dropdown_item_rects.append((cam.index, irect))

                selected = cam.index == self.settings.camera_index
                hovered = irect[0] <= mx <= irect[0] + irect[2] and irect[1] <= my <= irect[1] + irect[3]

                if hovered:
                    _fill_rect(*irect, BG_BTN_HOVER)
                elif selected:
                    _fill_rect(*irect, BG_ACCENT)

                prefix = "● " if selected else "   "
                txt = prefix + _ellipsize(cam.display_label, 33)
                tcol = TEXT_AMBER if selected else (TEXT_CREAM if hovered else TEXT_SAND)
                self.text.draw(txt, ix + 10.0, ry + 6.0, size=12, color=tcol)
        _UI_ALPHA_MUL = saved_alpha

    def _draw_input_box(
        self, rect: Tuple[float, float, float, float], val_str: str, active: bool
    ) -> None:
        rx, ry, rw, rh = rect
        bg = (0.15, 0.21, 0.20, 0.98) if active else BG_INPUT
        bd = BD_GOLD if active else BD_WARM
        _fill_rect(rx, ry, rw, rh, bg)
        _stroke_rect(rx, ry, rw, rh, bd, 1.5 if active else 1.0)
        cursor = "|" if (active and int(time.perf_counter() * 2.2) % 2 == 0) else ""
        self.text.draw(val_str + cursor, rx + 7.0, ry + 3.5, size=12, color=TEXT_CREAM)
