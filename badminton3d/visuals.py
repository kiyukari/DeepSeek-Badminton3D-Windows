"""拟真日式球馆视觉管线: 朦胧毛玻璃高窗、右侧暖阳与轻微丁达尔光束(含羽毛球穿光体积暗影)、2048动态阴影、平面反射与设计感场边牌。"""
import glob
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame
from OpenGL import GL
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import ROOT, find_cjk_font_path
from .geometry import CourtCameraPose

TEX_DIR = ROOT / "assets" / "textures"

# 主方向光: 金色夕阳从【右侧高窗】(+X) 斜射入球馆内 (-X 方向延展暖金光束与投影)
SUN_DIR = np.array([7.2, 2.95, 0.78], dtype=np.float32)
SUN_DIR /= np.linalg.norm(SUN_DIR)

# 柔和漫射补光方向 (左侧与前上方暮色天光漫反射)
SKY_DIR = np.array([-5.0, 6.6, -3.2], dtype=np.float32)
SKY_DIR /= np.linalg.norm(SKY_DIR)

# 日式球馆傍晚夕阳空气雾色 (温润暖金米灰薄霭)
ATMOS_FOG_RGB = (0.85, 0.80, 0.73)

# 右侧高窗组参数 (用于 CPU/GPU 一致判定羽毛球是否穿过丁达尔光束走廊)
RIGHT_WIN_X = 11.15
RIGHT_WIN_Y0 = 4.40
RIGHT_WIN_Y1 = 7.25
RIGHT_WIN_Z_CENTERS = (-10.2, -4.75, 0.75, 5.85)
RIGHT_WIN_HALF_W = 2.05


def sunbeam_intensity_at(point_xyz: Tuple[float, float, float]) -> float:
    """计算世界空间点 (x, y, z) 处于右侧高窗斜射丁达尔阳光走廊内的强度 [0.0 .. 1.0]。"""
    px, py, pz = point_xyz
    if py < 0.03 or px > RIGHT_WIN_X:
        return 0.0
    sx, sy, sz = float(SUN_DIR[0]), float(SUN_DIR[1]), float(SUN_DIR[2])
    t = (RIGHT_WIN_X - px) / max(sx, 1e-4)
    if t <= 0.0:
        return 0.0
    y_wall = py + t * sy
    z_wall = pz + t * sz

    # 垂直窗口边界柔和过渡
    if y_wall < RIGHT_WIN_Y0 - 0.35 or y_wall > RIGHT_WIN_Y1 + 0.45:
        return 0.0
    vy0 = max(0.0, min(1.0, (y_wall - (RIGHT_WIN_Y0 - 0.35)) / 0.55))
    vy1 = max(0.0, min(1.0, ((RIGHT_WIN_Y1 + 0.45) - y_wall) / 0.60))
    wy = vy0 * vy1

    # 水平四扇高窗走廊匹配
    wz = 0.0
    for zc in RIGHT_WIN_Z_CENTERS:
        dz = abs(z_wall - zc)
        if dz < RIGHT_WIN_HALF_W + 0.35:
            u = max(0.0, min(1.0, (RIGHT_WIN_HALF_W + 0.35 - dz) / 0.55))
            wz = max(wz, u)
    # 距离窗户过远时轻微自然衰减
    dist_atten = max(0.35, min(1.0, 1.18 - t * 0.035))
    return float(wy * wz * dist_atten)


def _look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _ortho_matrix(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def camera_view_and_inverse(pose: CourtCameraPose, mirrored_y: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """与 scene.render 中 glRotatef(pitch,X) -> glRotatef(yaw,Y) -> glTranslatef(-cam) 严格一致的视图矩阵及逆矩阵。"""
    pitch = math.radians(pose.win_pitch_deg)
    yaw = math.radians(pose.view_yaw_deg)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cp, -sp, 0.0],
        [0.0, sp, cp, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    ry = np.array([
        [cy, 0.0, sy, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-sy, 0.0, cy, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    tr = np.eye(4, dtype=np.float32)
    tr[0, 3] = -pose.cam_pos_m[0]
    tr[1, 3] = -pose.cam_pos_m[1]
    tr[2, 3] = -pose.cam_pos_m[2]

    view = rx @ ry @ tr
    if mirrored_y:
        mirror = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
        view = view @ mirror
    view_inv = np.linalg.inv(view).astype(np.float32)
    return view, view_inv


def _height_to_normal_rough_rgba(rgb: np.ndarray, bump_scale: float = 2.6, base_rough: float = 0.45) -> bytes:
    """由反照率纹理计算切线空间法线 (RGB) 与微表面粗糙度调制 (A)。"""
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    dx = (np.roll(lum, -1, axis=1) - np.roll(lum, 1, axis=1)) * bump_scale
    dy = (np.roll(lum, -1, axis=0) - np.roll(lum, 1, axis=0)) * bump_scale
    nz = np.ones_like(lum)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + nz * nz)
    nx = (-dx * inv_len) * 0.5 + 0.5
    ny = (-dy * inv_len) * 0.5 + 0.5
    nz = (nz * inv_len) * 0.5 + 0.5

    mean_lum = float(np.mean(lum))
    rough = np.clip(base_rough - (lum - mean_lum) * 0.35, 0.06, 0.96)
    out = np.stack([nx, ny, nz, rough], axis=-1)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8).tobytes()


def _upload_rgba_texture(
    rgba_bytes: bytes,
    w: int,
    h: int,
    repeat: bool = True,
    mipmap: bool = True,
) -> int:
    tex = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba_bytes)
    wrap = GL.GL_REPEAT if repeat else GL.GL_CLAMP_TO_EDGE
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, wrap)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, wrap)
    if mipmap:
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        try:
            max_aniso = GL.glGetFloatv(0x84FF)
            if max_aniso and max_aniso > 1.0:
                GL.glTexParameterf(GL.GL_TEXTURE_2D, 0x84FE, min(8.0, float(max_aniso)))
        except Exception:  # noqa: BLE001
            pass
    else:
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return tex


def _load_or_fallback_rgb(filename: str, fallback_fn) -> np.ndarray:
    path = TEX_DIR / filename
    if path.exists():
        try:
            with Image.open(path) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except Exception:  # noqa: BLE001
            pass
    return fallback_fn()


def _fallback_wood() -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:256]
    plank = (xx // 16) % 5
    tones = np.array([196, 184, 204, 189, 198], dtype=np.float32)[plank]
    seam = ((xx % 16) == 0).astype(np.float32)
    r = tones * (1.0 - 0.25 * seam)
    g = tones * 0.72 * (1.0 - 0.28 * seam)
    b = tones * 0.44 * (1.0 - 0.30 * seam)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def _fallback_pvc() -> np.ndarray:
    rng = np.random.default_rng(7)
    n = rng.normal(0.0, 5.5, (256, 256, 1)).astype(np.float32)
    base = np.array([48.0, 126.0, 99.0], dtype=np.float32)[None, None, :] + n
    return np.clip(base, 0, 255).astype(np.uint8)


def _fallback_slats() -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:256]
    in_s = ((xx % 16) >= 3) & ((xx % 16) <= 13)
    slat = np.array([182, 134, 88], dtype=np.uint8)[None, None, :]
    gap = np.array([38, 30, 26], dtype=np.uint8)[None, None, :]
    return np.where(in_s[:, :, None], slat, gap)


def _fallback_plaster() -> np.ndarray:
    return np.full((128, 128, 3), (232, 224, 210), dtype=np.uint8)


def _fallback_frosted_glass() -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:512].astype(np.float32)
    u, v = xx / 512.0, yy / 256.0
    glow = np.exp(-((u - 0.58) ** 2 / 0.16 + (v - 0.45) ** 2 / 0.18))
    mottle = 0.5 + 0.5 * np.sin(u * 9.0) * np.cos(v * 6.0)
    base = np.array([205.0, 212.0, 214.0])[None, None, :]
    warm = np.array([46.0, 34.0, 10.0])[None, None, :] * glow[:, :, None]
    shade = np.array([-22.0, -18.0, -14.0])[None, None, :] * ((1.0 - mottle) * v)[:, :, None]
    return np.clip(base + warm + shade, 0, 255).astype(np.uint8)


def _fallback_sunset_sky() -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:512].astype(np.float32)
    u, v = xx / 512.0, yy / 256.0
    top = np.array([218.0, 168.0, 102.0])[None, None, :]
    bot = np.array([252.0, 206.0, 118.0])[None, None, :]
    sky = top * (1.0 - v[:, :, None]) + bot * v[:, :, None]
    cloud = np.clip(np.sin(u * 12.5) * 0.5 + np.cos(v * 8.0 + u * 5.0) * 0.5, 0.0, 1.0)
    sky += np.array([28.0, 22.0, 16.0])[None, None, :] * (cloud[:, :, None] ** 1.6)
    return np.clip(sky, 0, 255).astype(np.uint8)


def _find_design_fonts() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """查找具有设计感的中文标题字体、艺术衬线/书法字体与几何英文字体 (带跨平台回退)。"""
    cjk_display_cands: List[str] = []
    cjk_art_cands: List[str] = []
    for pat in (
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/Lantinghei.ttc",
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/Baoli.ttc",
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/Yuanti.ttc",
    ):
        cjk_display_cands.extend(sorted(glob.glob(pat)))
    for pat in (
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/Baoli.ttc",
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/Xingkai.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ):
        cjk_art_cands.extend(sorted(glob.glob(pat)))

    base_cjk = find_cjk_font_path()
    cjk_display_cands.extend([
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ])
    if base_cjk:
        cjk_display_cands.append(base_cjk)
        cjk_art_cands.append(base_cjk)

    latin_cands = [
        "/System/Library/Fonts/Supplemental/Futura.ttc",
        "/System/Library/Fonts/Avenir Next.ttc",
        "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "C:/Windows/Fonts/bahnschrift.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    if base_cjk:
        latin_cands.append(base_cjk)

    disp = next((p for p in cjk_display_cands if p and os.path.exists(p)), base_cjk)
    art = next((p for p in cjk_art_cands if p and os.path.exists(p)), disp)
    latin = next((p for p in latin_cands if p and os.path.exists(p)), disp)
    return disp, art, latin


def _load_pil_font(path: Optional[str], size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    if path:
        for idx in (index, 0):
            try:
                return ImageFont.truetype(path, size=size, index=idx)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def _render_stylized_text_layer(
    text: str,
    font: ImageFont.FreeTypeFont,
    top_rgb: Tuple[int, int, int],
    bot_rgb: Tuple[int, int, int],
    shadow_rgb: Tuple[int, int, int],
    outline_rgb: Tuple[int, int, int],
    *,
    shear: float = 0.16,
    shadow_offset: Tuple[int, int] = (7, 8),
    stroke_w: int = 4,
    tracking: int = 6,
) -> Image.Image:
    """渲染带前倾速度感斜切、立体投影、描边与双色渐变填充的设计感文字图层。"""
    # 计算总宽度与高度
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dummy)
    char_boxes = []
    total_w = 0
    max_h = 0
    for ch in text:
        bb = dd.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
        cw = max(1, bb[2] - bb[0])
        ch_h = max(1, bb[3] - bb[1])
        char_boxes.append((ch, bb, cw, ch_h))
        total_w += cw + tracking
        max_h = max(max_h, bb[3] - min(0, bb[1]))
    total_w = max(16, total_w + 48)
    pad_y = 28
    h = max(32, max_h + pad_y * 2)

    # 1. 绘制字形蒙版与描边层
    mask_img = Image.new("L", (total_w, h), 0)
    outline_img = Image.new("RGBA", (total_w, h), (0, 0, 0, 0))
    shadow_img = Image.new("RGBA", (total_w, h), (0, 0, 0, 0))
    dm = ImageDraw.Draw(mask_img)
    do = ImageDraw.Draw(outline_img)
    ds = ImageDraw.Draw(shadow_img)

    cur_x = 24
    base_y = pad_y
    for ch, bb, cw, _ in char_boxes:
        ox = cur_x - bb[0]
        oy = base_y - min(0, bb[1])
        ds.text(
            (ox + shadow_offset[0], oy + shadow_offset[1]),
            ch, font=font, fill=(*shadow_rgb, 235),
            stroke_width=stroke_w, stroke_fill=(*shadow_rgb, 235),
        )
        if stroke_w > 0:
            do.text(
                (ox, oy), ch, font=font, fill=(*outline_rgb, 255),
                stroke_width=stroke_w, stroke_fill=(*outline_rgb, 255),
            )
        dm.text((ox, oy), ch, font=font, fill=255)
        cur_x += cw + tracking

    # 2. 生成垂直渐变填充并叠加高光斜带
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    c0 = np.array(top_rgb, dtype=np.float32)[None, None, :]
    c1 = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    grad = np.clip(c0 * (1.0 - yy) + c1 * yy, 0, 255)
    grad = np.broadcast_to(grad, (h, total_w, 3)).copy()
    # 中上部一道细腻高光切线增强字体设计感
    xx = np.arange(total_w, dtype=np.float32)[None, :]
    row = np.arange(h, dtype=np.float32)[:, None]
    slash = ((np.abs((row - h * 0.40) + (xx - total_w * 0.5) * 0.06)) < 3.2).astype(np.float32)[:, :, None]
    grad = np.clip(grad + slash * 28.0, 0, 255).astype(np.uint8)

    fill_rgba = Image.fromarray(grad, mode="RGB").convert("RGBA")
    fill_rgba.putalpha(mask_img)

    comp = Image.alpha_composite(shadow_img, outline_img)
    comp = Image.alpha_composite(comp, fill_rgba)

    if abs(shear) > 1e-3:
        extra_w = int(abs(shear) * h) + 16
        out_w = total_w + extra_w
        comp = comp.transform(
            (out_w, h),
            Image.Transform.AFFINE,
            (1.0, shear, -shear * h * 0.5, 0.0, 1.0, 0.0),
            resample=Image.Resampling.BICUBIC,
        )
    bbox = comp.getbbox()
    return comp.crop(bbox) if bbox else comp


def _round_polygon_pts(
    pts: List[Tuple[float, float]],
    round_frac: float = 0.24,
    arc_steps: int = 10,
) -> List[Tuple[float, float]]:
    """对多边形顶点做二次贝塞尔圆角细分，生成圆润的矢量图标轮廓。"""
    n = len(pts)
    if n < 3:
        return list(pts)
    out: List[Tuple[float, float]] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        ax = p_curr[0] + (p_prev[0] - p_curr[0]) * round_frac
        ay = p_curr[1] + (p_prev[1] - p_curr[1]) * round_frac
        bx = p_curr[0] + (p_next[0] - p_curr[0]) * round_frac
        by = p_curr[1] + (p_next[1] - p_curr[1]) * round_frac
        for s in range(arc_steps + 1):
            t = s / float(arc_steps)
            omt = 1.0 - t
            qx = omt * omt * ax + 2.0 * omt * t * p_curr[0] + t * t * bx
            qy = omt * omt * ay + 2.0 * omt * t * p_curr[1] + t * t * by
            out.append((qx, qy))
    return out


def _cubic_bezier_pts(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 24,
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for s in range(steps + 1):
        t = s / float(steps)
        omt = 1.0 - t
        x = (omt ** 3) * p0[0] + 3 * (omt ** 2) * t * p1[0] + 3 * omt * (t ** 2) * p2[0] + (t ** 3) * p3[0]
        y = (omt ** 3) * p0[1] + 3 * (omt ** 2) * t * p1[1] + 3 * omt * (t ** 2) * p2[1] + (t ** 3) * p3[1]
        out.append((x, y))
    return out


def _render_action_medallion(
    kind: str,
    diameter: int,
    accent_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int] = (255, 250, 242),
    ring_bg_rgba: Tuple[int, int, int, int] = (18, 26, 34, 228),
) -> Image.Image:
    """2x 超采样渲染『点赞 / 收藏 / 转发』圆环图标。"""
    ss = 2
    S = diameter * ss
    cx = cy = S * 0.5
    R = S * 0.44

    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)

    dr.ellipse((cx - R + 5 * ss, cy - R + 8 * ss, cx + R + 5 * ss, cy + R + 8 * ss), fill=(8, 12, 16, 175))
    dr.ellipse((cx - R, cy - R, cx + R, cy + R), fill=ring_bg_rgba)

    ring_r = R - 6 * ss
    bbox_ring = (cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r)
    dr.ellipse(bbox_ring, outline=(*fg_rgb, 68), width=5 * ss)
    for a0, a1 in ((-82, 28), (44, 142), (158, 262)):
        dr.arc(bbox_ring, start=a0, end=a1, fill=(*accent_rgb, 255), width=8 * ss)
    inner_r = R - 19 * ss
    dr.ellipse((cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r), outline=(*accent_rgb, 90), width=2 * ss)

    glyph = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glyph)
    u = R / 110.0

    if kind == "like":
        gd.rounded_rectangle(
            (cx - 58 * u, cy - 8 * u, cx - 35 * u, cy + 48 * u),
            radius=int(round(9 * u)),
            fill=(*accent_rgb, 255),
        )
        thumb_pts = [
            (cx - 27 * u, cy - 2 * u),
            (cx - 6 * u, cy - 52 * u),
            (cx + 12 * u, cy - 46 * u),
            (cx + 6 * u, cy - 10 * u),
        ]
        gd.polygon(_round_polygon_pts(thumb_pts, 0.28, 10), fill=(*fg_rgb, 255))
        gd.rounded_rectangle(
            (cx - 28 * u, cy - 10 * u, cx + 48 * u, cy + 48 * u),
            radius=int(round(16 * u)),
            fill=(*fg_rgb, 255),
        )
        for fy in (-1 * u, 13 * u, 27 * u, 39 * u):
            fr = 9.5 * u
            gd.ellipse((cx + 40 * u - fr, cy + fy - fr, cx + 40 * u + fr, cy + fy + fr), fill=(*fg_rgb, 255))
        for ang_deg in (-118, -86, -54):
            rad_a = math.radians(ang_deg)
            ox, oy = cx - 2 * u, cy - 42 * u
            x0, y0 = ox + 22 * u * math.cos(rad_a), oy + 22 * u * math.sin(rad_a)
            x1, y1 = ox + 36 * u * math.cos(rad_a), oy + 36 * u * math.sin(rad_a)
            gd.line((x0, y0, x1, y1), fill=(*accent_rgb, 255), width=max(3, int(round(6.5 * u))))

    elif kind == "fav":
        star_raw: List[Tuple[float, float]] = []
        for i in range(10):
            ang = math.radians(-90.0 + i * 36.0)
            rad_s = (64.0 * u) if (i % 2 == 0) else (33.5 * u)
            star_raw.append((cx + rad_s * math.cos(ang), cy + 3 * u + rad_s * math.sin(ang)))
        star_smooth = _round_polygon_pts(star_raw, round_frac=0.26, arc_steps=12)
        gd.polygon(star_smooth, fill=(*accent_rgb, 255))
        inner_raw: List[Tuple[float, float]] = []
        for i in range(10):
            ang = math.radians(-90.0 + i * 36.0)
            rad_s = (42.0 * u) if (i % 2 == 0) else (22.0 * u)
            inner_raw.append((cx + rad_s * math.cos(ang), cy + 3 * u + rad_s * math.sin(ang)))
        gd.polygon(_round_polygon_pts(inner_raw, round_frac=0.26, arc_steps=10), fill=(*fg_rgb, 235))

    elif kind == "share":
        top_curve = _cubic_bezier_pts(
            (cx - 56 * u, cy + 40 * u),
            (cx - 54 * u, cy - 20 * u),
            (cx - 16 * u, cy - 28 * u),
            (cx + 10 * u, cy - 28 * u),
            steps=24,
        )
        bot_curve = _cubic_bezier_pts(
            (cx + 10 * u, cy + 10 * u),
            (cx - 20 * u, cy + 10 * u),
            (cx - 42 * u, cy + 22 * u),
            (cx - 56 * u, cy + 40 * u),
            steps=24,
        )
        arrow_head = _round_polygon_pts(
            [
                (cx + 8 * u, cy - 52 * u),
                (cx + 62 * u, cy - 9 * u),
                (cx + 8 * u, cy + 34 * u),
            ],
            round_frac=0.18,
            arc_steps=10,
        )
        gd.polygon(top_curve + list(bot_curve), fill=(*fg_rgb, 255))
        gd.polygon(arrow_head, fill=(*fg_rgb, 255))
        accent_arc = _cubic_bezier_pts(
            (cx - 44 * u, cy + 22 * u),
            (cx - 38 * u, cy - 12 * u),
            (cx - 10 * u, cy - 18 * u),
            (cx + 16 * u, cy - 18 * u),
            steps=18,
        )
        gd.line(accent_arc, fill=(*accent_rgb, 245), width=max(3, int(round(6 * u))))

    alpha_ch = glyph.split()[3]
    sh_layer = Image.new("RGBA", (S, S), (8, 12, 18, 0))
    sh_layer.putalpha(alpha_ch.point(lambda p: int(p * 0.62)))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=3.2 * ss))
    img.alpha_composite(sh_layer, (int(4 * ss), int(5 * ss)))
    img.alpha_composite(glyph, (0, 0))

    return img.resize((diameter, diameter), resample=Image.Resampling.LANCZOS)


def _draw_side_chevrons(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    half_gap: int,
    accent_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int] = (250, 244, 232),
) -> None:
    """在纯图标场边牌两侧绘制对称动感几何双折翼装饰，增强赛场视觉张力。"""
    for side in (-1, 1):
        for idx, alpha in enumerate((230, 135, 70)):
            bx = cx + side * (half_gap + idx * 54)
            col = (*accent_rgb, alpha) if idx == 0 else (*fg_rgb, alpha)
            pts = [
                (bx, cy - 42),
                (bx + side * 24, cy),
                (bx, cy + 42),
                (bx + side * 14, cy + 42),
                (bx + side * 38, cy),
                (bx + side * 14, cy - 42),
            ]
            draw.polygon(pts, fill=col)
        x_line0 = cx + side * (half_gap + 175)
        x_line1 = cx + side * (half_gap + 330)
        draw.line((x_line0, cy, x_line1, cy), fill=(*accent_rgb, 155), width=4)
        draw.ellipse((x_line0 - 5, cy - 5, x_line0 + 5, cy + 5), fill=(*accent_rgb, 220))


_SCENE_VS = """#version 120
uniform mat4 uViewInv;
uniform mat3 uViewInv3;
uniform mat4 uLightVP;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec2 vTexCoord;
varying vec4 vColor;
varying vec4 vShadowCoord;
varying float vEyeDist;

void main() {
    vec4 eyePos = gl_ModelViewMatrix * gl_Vertex;
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
    gl_ClipVertex = eyePos;

    vec4 worldPos = uViewInv * eyePos;
    vWorldPos = worldPos.xyz;
    vec3 eyeN = normalize(gl_NormalMatrix * gl_Normal);
    vWorldNormal = normalize(uViewInv3 * eyeN);

    vTexCoord = gl_MultiTexCoord0.st;
    vColor = gl_Color;
    vShadowCoord = uLightVP * vec4(worldPos.xyz, 1.0);
    vEyeDist = length(eyePos.xyz);
}
"""

_SCENE_FS = """#version 120
uniform sampler2D uAlbedoTex;
uniform sampler2D uNormalRoughTex;
uniform sampler2D uShadowMap;
uniform sampler2D uReflTex;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSkyDir;
uniform vec2 uViewport;
uniform vec3 uFogColor;
uniform float uHasTex;
uniform float uHasNormal;
uniform float uReceiveShadow;
uniform float uUseRefl;
uniform vec4 uMaterial; // x=roughness, y=reflectivity, z=bumpStrength, w=emissive

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec2 vTexCoord;
varying vec4 vColor;
varying vec4 vShadowCoord;
varying float vEyeDist;

float sampleSoftShadow(vec4 sc, vec3 N, vec3 L) {
    vec3 proj = sc.xyz / max(sc.w, 0.0001);
    if (proj.x <= 0.002 || proj.x >= 0.998 || proj.y <= 0.002 || proj.y >= 0.998 || proj.z >= 0.999) {
        return 1.0;
    }
    float ndotl = max(dot(N, L), 0.0);
    float bias = max(0.0018 * (1.0 - ndotl), 0.00070);
    float texel = 1.0 / 2048.0;
    float lit = 0.0;
    for (int ix = -1; ix <= 1; ix++) {
        for (int iy = -1; iy <= 1; iy++) {
            vec2 off = vec2(float(ix), float(iy)) * texel * 1.40;
            float d = texture2D(uShadowMap, proj.xy + off).r;
            lit += (proj.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

void main() {
    vec4 texSample = (uHasTex > 0.5) ? texture2D(uAlbedoTex, vTexCoord) : vec4(1.0);
    vec3 albedo = texSample.rgb * vColor.rgb;
    float alpha = texSample.a * vColor.a;
    if (alpha < 0.01) {
        discard;
    }

    vec3 N = normalize(vWorldNormal);
    float rough = uMaterial.x;
    if (uHasNormal > 0.5) {
        vec4 nr = texture2D(uNormalRoughTex, vTexCoord);
        vec2 nxy = (nr.xy * 2.0 - 1.0) * uMaterial.z;
        rough = clamp(mix(uMaterial.x, nr.a, 0.55), 0.06, 0.96);
        if (abs(N.y) > 0.7) {
            N = normalize(vec3(N.x + nxy.x, N.y, N.z + nxy.y));
        } else if (abs(N.z) > 0.7) {
            N = normalize(vec3(N.x + nxy.x, N.y + nxy.y, N.z));
        } else {
            N = normalize(vec3(N.x, N.y + nxy.y, N.z + nxy.x));
        }
    }

    // 窗外远景宫崎骏手绘夕阳云海天穹 (不受室内空气雾衰减，完整保留纯净水粉云朵色彩)
    if (uMaterial.w > 1.40) {
        gl_FragColor = vec4(clamp(albedo, 0.0, 1.0), alpha);
        return;
    }

    // 自发光材质 (顶灯、记分牌灯条)
    if (uMaterial.w > 0.85) {
        vec3 emCol = albedo * (0.94 + 0.24 * (uMaterial.w - 0.85));
        float fogW = clamp(1.0 - exp(-pow(vEyeDist * 0.0085, 2.0)), 0.0, 0.34);
        gl_FragColor = vec4(mix(emCol, uFogColor, fogW), alpha);
        return;
    }

    vec3 V = normalize(uCamPos - vWorldPos);
    float shadow = (uReceiveShadow > 0.5) ? sampleSoftShadow(vShadowCoord, N, uSunDir) : 1.0;

    // 1. 右侧磨砂高窗斜射入场内的柔和朦胧窗格暖光斑
    float windowSun = 1.0;
    if (vWorldPos.y < 3.8) {
        float tRight = max(0.0, (11.15 - vWorldPos.x) / max(uSunDir.x, 0.2));
        float projZ = vWorldPos.z + tRight * uSunDir.z;
        float mullion = smoothstep(0.08, 0.26, abs(fract(projZ / 5.4) - 0.5));
        float rightBias = smoothstep(-4.5, 4.5, vWorldPos.x);
        float offCourt = smoothstep(2.7, 5.2, abs(vWorldPos.x)) + smoothstep(6.6, 9.4, abs(vWorldPos.z));
        windowSun = mix(1.0, 0.86 + 0.26 * mullion * (0.45 + 0.55 * rightBias), clamp(offCourt, 0.0, 0.82));
    }

    // 2. 半球柔和天光 + 枫木地板暖色漫反射反弹 (GI)
    float upW = N.y * 0.5 + 0.5;
    vec3 skyAmb = vec3(0.46, 0.52, 0.60);
    vec3 bounceAmb = vec3(0.50, 0.39, 0.28);
    vec3 hemi = mix(bounceAmb, skyAmb, upW);
    float wallAO = 1.0;
    if (abs(N.y) < 0.45) {
        wallAO *= mix(0.76, 1.0, smoothstep(0.0, 0.65, vWorldPos.y));
        wallAO *= mix(0.84, 1.0, smoothstep(8.3, 6.8, vWorldPos.y));
    }

    // 3. 右侧金色夕阳主漫反射
    float softNdl = smoothstep(-0.08, 0.88, dot(N, uSunDir));
    float litFactor = softNdl * shadow * windowSun;
    vec3 sunTint = vec3(1.10, 0.90, 0.68);
    vec3 coolShadowTint = vec3(0.75, 0.78, 0.86);
    float skyFill = max(dot(N, uSkyDir), 0.0) * 0.22;

    vec3 diffuseLight = hemi * wallAO * mix(coolShadowTint, vec3(1.0), 0.36 + 0.64 * shadow)
                      + sunTint * (0.68 * litFactor)
                      + vec3(0.76, 0.78, 0.86) * skyFill;

    // 4. 球场顶部排灯柔和照度池
    float courtDist = length(vec2(vWorldPos.x * 0.105, (vWorldPos.z + 1.2) * 0.068));
    float arenaPool = exp(-courtDist * courtDist * 0.85);
    diffuseLight += vec3(0.19, 0.18, 0.16) * arenaPool * max(N.y * 0.6 + 0.4, 0.2);

    vec3 color = albedo * diffuseLight;

    // 5. 物理高光: 右侧金色夕阳高光 + 顶灯高光带
    float shininess = mix(140.0, 10.0, rough * rough);
    float specScale = mix(0.55, 0.04, rough);
    vec3 H_sun = normalize(uSunDir + V);
    float specSun = pow(max(dot(N, H_sun), 0.0), shininess) * shadow * windowSun;
    color += vec3(1.0, 0.90, 0.70) * (specSun * specScale * 0.68);

    if (N.y > 0.5) {
        for (int side = -1; side <= 1; side += 2) {
            vec3 lampPos = vec3(float(side) * 4.3, 7.3, clamp(vWorldPos.z, -9.0, 5.0));
            vec3 L_lamp = normalize(lampPos - vWorldPos);
            vec3 H_lamp = normalize(L_lamp + V);
            float sLamp = pow(max(dot(N, H_lamp), 0.0), shininess * 0.65);
            color += vec3(1.0, 0.97, 0.90) * (sLamp * specScale * 0.52 * (0.55 + 0.45 * shadow));
        }
    }

    // 6. 场地平面真实菲涅尔反射
    if (uUseRefl > 0.5 && uViewport.x > 1.0 && N.y > 0.5) {
        vec2 screenUV = gl_FragCoord.xy / uViewport;
        vec2 distort = N.xz * (0.020 * (1.0 - rough * 0.45));
        vec2 ruv = clamp(screenUV + distort, vec2(0.003), vec2(0.997));
        float blurR = rough * 0.0068;
        vec3 reflCol = texture2D(uReflTex, ruv).rgb * 0.28;
        reflCol += texture2D(uReflTex, clamp(ruv + vec2(blurR, 0.0), vec2(0.002), vec2(0.998))).rgb * 0.18;
        reflCol += texture2D(uReflTex, clamp(ruv - vec2(blurR, 0.0), vec2(0.002), vec2(0.998))).rgb * 0.18;
        reflCol += texture2D(uReflTex, clamp(ruv + vec2(0.0, blurR), vec2(0.002), vec2(0.998))).rgb * 0.18;
        reflCol += texture2D(uReflTex, clamp(ruv - vec2(0.0, blurR), vec2(0.002), vec2(0.998))).rgb * 0.18;

        float ndotv = clamp(dot(N, V), 0.02, 1.0);
        float fresnel = 0.06 + 0.94 * pow(1.0 - ndotv, 3.6);
        float reflW = clamp(uMaterial.y * (0.28 + 0.88 * fresnel) * (0.62 + 0.38 * shadow), 0.0, 0.62);
        vec3 tintedRefl = mix(reflCol, reflCol * (albedo * 1.45 + vec3(0.35)), 0.22);
        color = mix(color, tintedRefl, reflW);
    }

    // 7. 3D 物件柔和轮廓边缘光
    if (abs(N.y) < 0.85) {
        float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.2);
        color += vec3(0.98, 0.92, 0.80) * (rim * 0.09 * shadow);
    }

    // 8. 远景空气透视与柔和色调映射
    float fogFactor = clamp(1.0 - exp(-pow(vEyeDist * 0.0125, 2.0)), 0.0, 0.52);
    color = mix(color, uFogColor, fogFactor);
    color = color / (1.0 + color * 0.14) * 1.08;

    gl_FragColor = vec4(clamp(color, 0.0, 1.0), alpha);
}
"""

# 轻微丁达尔体积光束 + 羽毛球穿光体积遮挡暗影着色器
_TYNDALL_VS = """#version 120
uniform mat4 uViewInv;
varying vec3 vWorldPos;
varying vec2 vUV;
varying vec4 vCol;

void main() {
    vec4 eyePos = gl_ModelViewMatrix * gl_Vertex;
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
    vWorldPos = (uViewInv * eyePos).xyz;
    vUV = gl_MultiTexCoord0.st;
    vCol = gl_Color;
}
"""

_TYNDALL_FS = """#version 120
uniform vec3 uSunDir;
uniform vec3 uShuttlePos;
uniform float uShuttleBeam; // >0 表示羽毛球当前正处于丁达尔光束走廊中
uniform float uMode;        // 0.0 = 环境轻微丁达尔光幕, 1.0 = 羽毛球穿光体积阴影尾迹片

varying vec3 vWorldPos;
varying vec2 vUV;
varying vec4 vCol;

void main() {
    vec3 rayDir = -normalize(uSunDir); // 光线从右侧窗户向场地左下传播的方向

    if (uMode < 0.5) {
        // 环境轻微丁达尔光幕: 柔和光线束纹理 + 羽毛球穿过时在光幕中切出实时遮挡暗影槽
        float edgeX = sin(clamp(vUV.x, 0.0, 1.0) * 3.14159265);
        float streak = 0.82 + 0.18 * sin(vUV.x * 18.8495 + 0.6) * sin(vUV.x * 9.4247 + 1.3);
        float fadeY = pow(1.0 - clamp(vUV.y, 0.0, 1.0), 1.28);
        float beamA = vCol.a * edgeX * streak * fadeY;

        if (uShuttleBeam > 0.02) {
            vec3 rel = vWorldPos - uShuttlePos;
            float along = dot(rel, rayDir);
            if (along > -0.02 && along < 6.5) {
                float perp = length(rel - rayDir * along);
                float coneR = 0.062 + max(0.0, along) * 0.024;
                float occ = (1.0 - smoothstep(coneR * 0.30, coneR * 1.40, perp))
                          * smoothstep(-0.02, 0.05, along)
                          * exp(-max(0.0, along) * 0.24)
                          * uShuttleBeam;
                // 在光幕上切出明显空气暗影条，营造球体遮挡阳光束的对比感
                vec3 col = mix(vCol.rgb, vec3(0.09, 0.13, 0.16), clamp(occ * 0.92, 0.0, 0.92));
                float outA = max(beamA * (1.0 - occ * 0.82), occ * 0.28);
                gl_FragColor = vec4(col, outA);
                return;
            }
        }
        gl_FragColor = vec4(vCol.rgb, beamA);
    } else {
        // 羽毛球穿光专属体积阴影束与丁达尔掠射金边 (vUV.x: 0..1 沿光线向背光侧延伸, vUV.y: -1..+1 横截面)
        float alongM = vUV.x * 3.8;
        float crossM = abs(vUV.y) * 0.30;

        // 1. 背光侧清晰柔和体积暗影锥 (球挡住右侧丁达尔光柱形成的真实空气阴影条)
        float coneHalfW = 0.052 + alongM * 0.025;
        float shadowCore = 1.0 - smoothstep(coneHalfW * 0.28, coneHalfW, crossM);
        float shadowLenFade = smoothstep(0.0, 0.05, alongM) * exp(-alongM * 0.46);
        float shadowA = 0.46 * shadowCore * shadowLenFade * uShuttleBeam;

        // 2. 暗影锥两侧紧邻的丁达尔掠射暖阳亮边 + 球体迎光微尘米氏散射光晕
        float grazeEdge = exp(-pow((crossM - coneHalfW * 1.08) / 0.046, 2.0)) * shadowLenFade;
        float distOrigin = length(vec2(alongM - 0.03, crossM));
        float scatterHalo = exp(-distOrigin * 9.5) * (1.0 - 0.65 * shadowCore);
        float haloA = (0.22 * scatterHalo + 0.16 * grazeEdge) * uShuttleBeam;

        float totalA = shadowA + haloA;
        if (totalA < 0.003) {
            discard;
        }
        vec3 shadowTint = vec3(0.08, 0.11, 0.14);
        vec3 haloTint = vec3(1.0, 0.95, 0.78);
        vec3 finalRgb = (shadowTint * shadowA + haloTint * haloA) / max(totalA, 0.0001);
        gl_FragColor = vec4(finalRgb, clamp(totalA, 0.0, 0.56));
    }
}
"""


class ArenaTextures:
    """加载并管理球馆材质、场边牌和墙面展板贴图。"""

    def __init__(self) -> None:
        self.white_tex: int = 0
        self.flat_normal_tex: int = 0
        self.wood_albedo: int = 0
        self.wood_normal: int = 0
        self.pvc_albedo: int = 0
        self.pvc_normal: int = 0
        self.slats_albedo: int = 0
        self.slats_normal: int = 0
        self.plaster_albedo: int = 0
        self.plaster_normal: int = 0
        self.frosted_glass_albedo: int = 0
        self.sunset_sky_albedo: int = 0
        self.ad_textures: Dict[str, int] = {}
        self.banner_textures: Dict[str, int] = {}
        self._all_ids: List[int] = []

    def init_gl(self) -> None:
        self.cleanup_gl()

        self.white_tex = _upload_rgba_texture(bytes([255, 255, 255, 255]), 1, 1, repeat=True, mipmap=False)
        self.flat_normal_tex = _upload_rgba_texture(bytes([128, 128, 255, 128]), 1, 1, repeat=True, mipmap=False)
        self._all_ids.extend([self.white_tex, self.flat_normal_tex])

        # 1. 枫木运动木地板
        wood_rgb = _load_or_fallback_rgb("gym_wood_floor.png", _fallback_wood)
        wh, ww = wood_rgb.shape[:2]
        wood_rgba = np.concatenate([wood_rgb, np.full((wh, ww, 1), 255, dtype=np.uint8)], axis=-1).tobytes()
        self.wood_albedo = _upload_rgba_texture(wood_rgba, ww, wh, repeat=True, mipmap=True)
        self.wood_normal = _upload_rgba_texture(
            _height_to_normal_rough_rgba(wood_rgb, bump_scale=2.4, base_rough=0.19), ww, wh, repeat=True, mipmap=True
        )
        self._all_ids.extend([self.wood_albedo, self.wood_normal])

        # 2. BWF 塑胶羽毛球地胶
        pvc_rgb = _load_or_fallback_rgb("court_pvc_mat.png", _fallback_pvc)
        ph, pw = pvc_rgb.shape[:2]
        pvc_rgba = np.concatenate([pvc_rgb, np.full((ph, pw, 1), 255, dtype=np.uint8)], axis=-1).tobytes()
        self.pvc_albedo = _upload_rgba_texture(pvc_rgba, pw, ph, repeat=True, mipmap=True)
        self.pvc_normal = _upload_rgba_texture(
            _height_to_normal_rough_rgba(pvc_rgb, bump_scale=3.4, base_rough=0.42), pw, ph, repeat=True, mipmap=True
        )
        self._all_ids.extend([self.pvc_albedo, self.pvc_normal])

        # 3. 竖向杉木吸音格栅内壁
        slats_rgb = _load_or_fallback_rgb("gym_wood_slats.png", _fallback_slats)
        sh, sw = slats_rgb.shape[:2]
        slats_rgba = np.concatenate([slats_rgb, np.full((sh, sw, 1), 255, dtype=np.uint8)], axis=-1).tobytes()
        self.slats_albedo = _upload_rgba_texture(slats_rgba, sw, sh, repeat=True, mipmap=True)
        self.slats_normal = _upload_rgba_texture(
            _height_to_normal_rough_rgba(slats_rgb, bump_scale=3.2, base_rough=0.48), sw, sh, repeat=True, mipmap=True
        )
        self._all_ids.extend([self.slats_albedo, self.slats_normal])

        # 4. 暖白肌理建筑墙面与立柱灰泥
        plaster_rgb = _load_or_fallback_rgb("gym_plaster.png", _fallback_plaster)
        plh, plw = plaster_rgb.shape[:2]
        plaster_rgba = np.concatenate([plaster_rgb, np.full((plh, plw, 1), 255, dtype=np.uint8)], axis=-1).tobytes()
        self.plaster_albedo = _upload_rgba_texture(plaster_rgba, plw, plh, repeat=True, mipmap=True)
        self.plaster_normal = _upload_rgba_texture(
            _height_to_normal_rough_rgba(plaster_rgb, bump_scale=1.6, base_rough=0.68), plw, plh, repeat=True, mipmap=True
        )
        self._all_ids.extend([self.plaster_albedo, self.plaster_normal])

        # 5. 窗外宫崎骏动画水粉质感金色夕阳云海全景贴图 (水平无缝循环, 垂直夹紧)
        sky_rgb = _load_or_fallback_rgb("ghibli_sunset_sky.png", _fallback_sunset_sky)
        sky_flip = np.flipud(sky_rgb)
        skh, skw = sky_flip.shape[:2]
        sky_rgba = np.concatenate([sky_flip, np.full((skh, skw, 1), 255, dtype=np.uint8)], axis=-1).tobytes()
        self.sunset_sky_albedo = _upload_rgba_texture(sky_rgba, skw, skh, repeat=True, mipmap=True)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.sunset_sky_albedo)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._all_ids.append(self.sunset_sky_albedo)

        glass_rgb = _load_or_fallback_rgb("gym_frosted_glass.png", _fallback_frosted_glass)
        glass_flip = np.flipud(glass_rgb)
        gh, gw = glass_flip.shape[:2]
        glass_rgba = np.concatenate([glass_flip, np.full((gh, gw, 1), 255, dtype=np.uint8)], axis=-1).tobytes()
        self.frosted_glass_albedo = _upload_rgba_texture(glass_rgba, gw, gh, repeat=True, mipmap=True)
        self._all_ids.append(self.frosted_glass_albedo)

        # 6. 场边围挡与横幅贴图
        self._build_graphic_textures()

    def _build_graphic_textures(self) -> None:
        _, _, latin_path = _find_design_fonts()
        f_latin_lg = _load_pil_font(latin_path, 144)
        f_latin_banner = _load_pil_font(latin_path, 180)

        def _make_base_board(w: int, h: int, bg_rgb: Tuple[int, int, int], accent_rgb: Tuple[int, int, int]) -> Image.Image:
            img = Image.new("RGBA", (w, h), (*bg_rgb, 255))
            dr = ImageDraw.Draw(img)
            # 斜向运动几何暗纹色带 (增加板面平面设计层次)
            stripe_c = tuple(min(255, c + 12) for c in bg_rgb) + (255,)
            for sx in (-120, 260, 680):
                dr.polygon([(sx, h), (sx + 130, 0), (sx + 215, 0), (sx + 85, h)], fill=stripe_c)
            # 双层精工金线与内切角装饰框
            dr.rectangle((14, 14, w - 15, h - 15), outline=(*accent_rgb, 235), width=4)
            dr.rectangle((24, 24, w - 25, h - 25), outline=(*accent_rgb, 95), width=2)
            for cx_c, dx_c in ((14, 26), (w - 15, -26)):
                for cy_c, dy_c in ((14, 26), (h - 15, -26)):
                    dr.line((cx_c, cy_c, cx_c + dx_c, cy_c), fill=(252, 246, 232, 245), width=5)
                    dr.line((cx_c, cy_c, cx_c, cy_c + dy_c), fill=(252, 246, 232, 245), width=5)
            return img

        def _upload_pil(img: Image.Image) -> int:
            flipped = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            return _upload_rgba_texture(flipped.tobytes(), img.width, img.height, repeat=False, mipmap=True)

        w, h = 1024, 320

        # 1) 墨青底场边主牌，居中显示 epcdiy 字标
        b_follow = _make_base_board(w, h, (26, 43, 54), (228, 188, 112))
        df = ImageDraw.Draw(b_follow)
        epc_layer = _render_stylized_text_layer(
            "epcdiy", f_latin_lg,
            top_rgb=(254, 250, 240), bot_rgb=(234, 204, 142),
            shadow_rgb=(12, 20, 26), outline_rgb=(42, 62, 74),
            shear=0.16, shadow_offset=(8, 9), stroke_w=4, tracking=6,
        )
        ex = (w - epc_layer.width) // 2
        ey = (h - epc_layer.height) // 2 - 8
        b_follow.alpha_composite(epc_layer, (ex, ey))
        df.rounded_rectangle(
            (ex + 8, ey + epc_layer.height + 6, ex + epc_layer.width - 12, ey + epc_layer.height + 15),
            radius=4,
            fill=(234, 104, 140, 240),
        )
        tex = _upload_pil(b_follow)
        self.ad_textures["follow"] = tex
        self._all_ids.append(tex)

        # 2) 点赞、收藏和转发图标场边牌
        action_specs = (
            ("like", (28, 66, 58), (242, 118, 150)),
            ("fav", (56, 42, 30), (246, 198, 90)),
            ("share", (30, 50, 70), (110, 206, 238)),
        )
        for key, bg_c, acc_c in action_specs:
            board = _make_base_board(w, h, bg_c, acc_c)
            db = ImageDraw.Draw(board)
            _draw_side_chevrons(db, w // 2, h // 2, 146, acc_c)
            medallion = _render_action_medallion(key, 248, accent_rgb=acc_c)
            board.alpha_composite(medallion, ((w - medallion.width) // 2, (h - medallion.height) // 2))
            tex = _upload_pil(board)
            self.ad_textures[key] = tex
            self._all_ids.append(tex)

        # 3) 正前方高处原窗位大型设计感展板横幅 (1280x400, 严格匹配 5.28m x 1.65m 比例, 保证圆形图标无拉伸)
        bw_w, bw_h = 1280, 400

        # 左展板使用暖白底和朱红色 epcdiy 字标
        ban_l = Image.new("RGBA", (bw_w, bw_h), (244, 238, 225, 255))
        dl = ImageDraw.Draw(ban_l)
        for sx in (60, 930):
            dl.polygon([(sx, bw_h), (sx + 130, 0), (sx + 195, 0), (sx + 65, bw_h)], fill=(235, 227, 210, 255))
        dl.rectangle((16, 16, bw_w - 17, bw_h - 17), outline=(42, 40, 38, 225), width=6)
        dl.rectangle((30, 30, bw_w - 31, bw_h - 31), outline=(196, 152, 78, 195), width=3)

        l_epc = _render_stylized_text_layer(
            "epcdiy", f_latin_banner,
            top_rgb=(192, 54, 48), bot_rgb=(140, 34, 30),
            shadow_rgb=(212, 198, 176), outline_rgb=(42, 38, 36),
            shear=0.14, shadow_offset=(8, 9), stroke_w=4, tracking=7,
        )
        epc_bx = (bw_w - l_epc.width) // 2
        epc_by = (bw_h - l_epc.height) // 2 - 8
        ban_l.alpha_composite(l_epc, (epc_bx, epc_by))
        dl.rounded_rectangle(
            (epc_bx + 8, epc_by + l_epc.height + 8, epc_bx + l_epc.width - 10, epc_by + l_epc.height + 18),
            radius=5,
            fill=(232, 98, 136, 235),
        )
        t_bl = _upload_pil(ban_l)
        self.banner_textures["follow_banner"] = t_bl
        self._all_ids.append(t_bl)

        # 右展板并排显示点赞、收藏和转发图标
        ban_r = Image.new("RGBA", (bw_w, bw_h), (26, 40, 56, 255))
        dr = ImageDraw.Draw(ban_r)
        for sx in (110, 880):
            dr.polygon([(sx, bw_h), (sx + 130, 0), (sx + 200, 0), (sx + 70, bw_h)], fill=(34, 52, 70, 255))
        dr.rectangle((16, 16, bw_w - 17, bw_h - 17), outline=(228, 188, 108, 235), width=6)
        dr.rectangle((30, 30, bw_w - 31, bw_h - 31), outline=(246, 238, 220, 115), width=3)

        triple_specs = (
            ("like", 276, (242, 118, 150)),
            ("fav", 640, (246, 198, 90)),
            ("share", 1004, (110, 206, 238)),
        )
        for kind_k, cx_pos, acc_k in triple_specs:
            med = _render_action_medallion(kind_k, 286, accent_rgb=acc_k)
            ban_r.alpha_composite(med, (cx_pos - med.width // 2, (bw_h - med.height) // 2))
        for mid_x in (458, 822):
            cy_m = bw_h // 2
            dr.polygon(
                [(mid_x, cy_m - 20), (mid_x + 20, cy_m), (mid_x, cy_m + 20), (mid_x - 20, cy_m)],
                fill=(238, 200, 120, 235),
            )
            dr.ellipse((mid_x - 6, cy_m - 6, mid_x + 6, cy_m + 6), fill=(255, 250, 240, 255))
        _draw_side_chevrons(dr, bw_w // 2, bw_h // 2, 512, (228, 188, 108))

        t_br = _upload_pil(ban_r)
        self.banner_textures["triple_banner"] = t_br
        self._all_ids.append(t_br)

    def cleanup_gl(self) -> None:
        if self._all_ids:
            GL.glDeleteTextures(self._all_ids)
            self._all_ids.clear()
        self.ad_textures.clear()
        self.banner_textures.clear()


class ArenaLightingPipeline:
    """管理实时 2048x2048 动态阴影 FBO、平面倒影 FBO、日式 PBR 着色器及丁达尔球影着色器。"""

    SHADOW_SIZE = 2048

    def __init__(self) -> None:
        self.program: int = 0
        self.uniforms: Dict[str, int] = {}
        self.tyndall_program: int = 0
        self.tyndall_uniforms: Dict[str, int] = {}
        self.shadow_fbo: int = 0
        self.shadow_tex: int = 0
        self.refl_fbo: int = 0
        self.refl_tex: int = 0
        self.refl_depth_rb: int = 0
        self.refl_size: Tuple[int, int] = (0, 0)
        self.ready: bool = False

        # 覆盖整片球场、角色与看台的右侧太阳正交阴影矩阵
        target = np.array([-0.6, 0.6, -1.2], dtype=np.float32)
        eye = target + SUN_DIR * 19.0
        self.light_view = _look_at_matrix(eye, target, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        self.light_proj = _ortho_matrix(-11.8, 11.8, -11.8, 11.8, 1.5, 36.0)
        bias = np.array([
            [0.5, 0.0, 0.0, 0.5],
            [0.0, 0.5, 0.0, 0.5],
            [0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)
        self.light_vp_biased = (bias @ self.light_proj @ self.light_view).astype(np.float32)

    def init_gl(self) -> None:
        self.cleanup_gl()
        try:
            self.program = compileProgram(
                compileShader(_SCENE_VS, GL.GL_VERTEX_SHADER),
                compileShader(_SCENE_FS, GL.GL_FRAGMENT_SHADER),
            )
            names = (
                "uViewInv", "uViewInv3", "uLightVP",
                "uAlbedoTex", "uNormalRoughTex", "uShadowMap", "uReflTex",
                "uCamPos", "uSunDir", "uSkyDir", "uViewport", "uFogColor",
                "uHasTex", "uHasNormal", "uReceiveShadow", "uUseRefl", "uMaterial",
            )
            self.uniforms = {n: GL.glGetUniformLocation(self.program, n) for n in names}

            self.tyndall_program = compileProgram(
                compileShader(_TYNDALL_VS, GL.GL_VERTEX_SHADER),
                compileShader(_TYNDALL_FS, GL.GL_FRAGMENT_SHADER),
            )
            tnames = ("uViewInv", "uSunDir", "uShuttlePos", "uShuttleBeam", "uMode")
            self.tyndall_uniforms = {n: GL.glGetUniformLocation(self.tyndall_program, n) for n in tnames}

            self.shadow_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow_tex)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24,
                self.SHADOW_SIZE, self.SHADOW_SIZE, 0,
                GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None,
            )
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            self.shadow_fbo = int(GL.glGenFramebuffers(1))
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.shadow_tex, 0
            )
            GL.glDrawBuffer(GL.GL_NONE)
            GL.glReadBuffer(GL.GL_NONE)
            ok = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

            self._ensure_refl_fbo((960, 540))
            self.ready = bool(ok and self.program and self.tyndall_program)
        except Exception as exc:  # noqa: BLE001
            print(f"[Visuals] 高级光影管线回退固定管线: {exc}")
            self.cleanup_gl()

    def _ensure_refl_fbo(self, target_wh: Tuple[int, int]) -> None:
        rw = max(320, min(1024, int(target_wh[0] * 0.65)))
        rh = max(180, min(576, int(target_wh[1] * 0.65)))
        if self.refl_fbo and self.refl_size == (rw, rh):
            return
        if self.refl_fbo:
            GL.glDeleteFramebuffers(1, [self.refl_fbo])
            self.refl_fbo = 0
        if self.refl_tex:
            GL.glDeleteTextures([self.refl_tex])
            self.refl_tex = 0
        if self.refl_depth_rb:
            GL.glDeleteRenderbuffers(1, [self.refl_depth_rb])
            self.refl_depth_rb = 0

        self.refl_tex = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.refl_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, rw, rh, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

        self.refl_depth_rb = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.refl_depth_rb)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, rw, rh)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, 0)

        self.refl_fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.refl_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.refl_tex, 0)
        GL.glFramebufferRenderbuffer(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.refl_depth_rb
        )
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            GL.glDeleteFramebuffers(1, [self.refl_fbo])
            self.refl_fbo = 0
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self.refl_size = (rw, rh)

    def begin_shadow_pass(self) -> bool:
        if not self.ready or not self.shadow_fbo:
            return False
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
        GL.glViewport(0, 0, self.SHADOW_SIZE, self.SHADOW_SIZE)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(2.2, 4.5)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_FOG)

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(self.light_proj.T)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(self.light_view.T)
        return True

    def end_shadow_pass(self, main_vp: Tuple[int, int, int, int]) -> None:
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glViewport(*main_vp)

    def begin_reflection_pass(self, pose: CourtCameraPose, main_vp: Tuple[int, int, int, int]) -> bool:
        if not self.ready:
            return False
        self._ensure_refl_fbo((main_vp[2], main_vp[3]))
        if not self.refl_fbo:
            return False
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.refl_fbo)
        GL.glViewport(0, 0, self.refl_size[0], self.refl_size[1])
        GL.glDepthMask(GL.GL_TRUE)
        GL.glClearColor(*ATMOS_FOG_RGB, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        l, r, b, t = pose.frustum
        GL.glFrustum(l, r, b, t, pose.near_m, max(pose.far_m, 95.0))

        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glRotatef(pose.win_pitch_deg, 1.0, 0.0, 0.0)
        GL.glRotatef(pose.view_yaw_deg, 0.0, 1.0, 0.0)
        cx, cy, cz = pose.cam_pos_m
        GL.glTranslatef(-cx, -cy, -cz)

        GL.glClipPlane(GL.GL_CLIP_PLANE0, [0.0, -1.0, 0.0, 0.02])
        GL.glEnable(GL.GL_CLIP_PLANE0)
        GL.glScalef(1.0, -1.0, 1.0)
        return True

    def end_reflection_pass(self, main_vp: Tuple[int, int, int, int]) -> None:
        GL.glDisable(GL.GL_CLIP_PLANE0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glViewport(*main_vp)

    def bind_scene_shader(
        self,
        pose: CourtCameraPose,
        textures: ArenaTextures,
        main_vp: Tuple[int, int, int, int],
        mirrored_y: bool = False,
    ) -> None:
        if not self.ready:
            return
        _, view_inv = camera_view_and_inverse(pose, mirrored_y=mirrored_y)
        view_inv3 = np.ascontiguousarray(view_inv[:3, :3], dtype=np.float32)

        GL.glUseProgram(self.program)
        GL.glUniformMatrix4fv(self.uniforms["uViewInv"], 1, GL.GL_TRUE, view_inv)
        GL.glUniformMatrix3fv(self.uniforms["uViewInv3"], 1, GL.GL_TRUE, view_inv3)
        GL.glUniformMatrix4fv(self.uniforms["uLightVP"], 1, GL.GL_TRUE, self.light_vp_biased)

        cx, cy, cz = pose.cam_pos_m
        GL.glUniform3f(self.uniforms["uCamPos"], cx, -cy if mirrored_y else cy, cz)
        GL.glUniform3f(self.uniforms["uSunDir"], float(SUN_DIR[0]), float(SUN_DIR[1]), float(SUN_DIR[2]))
        GL.glUniform3f(self.uniforms["uSkyDir"], float(SKY_DIR[0]), float(SKY_DIR[1]), float(SKY_DIR[2]))
        GL.glUniform2f(self.uniforms["uViewport"], float(main_vp[2]), float(main_vp[3]))
        GL.glUniform3f(self.uniforms["uFogColor"], *ATMOS_FOG_RGB)

        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow_tex)
        GL.glUniform1i(self.uniforms["uShadowMap"], 2)

        GL.glActiveTexture(GL.GL_TEXTURE3)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.refl_tex if not mirrored_y else textures.white_tex)
        GL.glUniform1i(self.uniforms["uReflTex"], 3)

        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, textures.flat_normal_tex)
        GL.glUniform1i(self.uniforms["uNormalRoughTex"], 1)

        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, textures.white_tex)
        GL.glUniform1i(self.uniforms["uAlbedoTex"], 0)

        self.set_material(textures, albedo_tex=0, normal_tex=0, roughness=0.55, reflectivity=0.0, bump=0.0)

    def set_material(
        self,
        textures: ArenaTextures,
        albedo_tex: int = 0,
        normal_tex: int = 0,
        roughness: float = 0.55,
        reflectivity: float = 0.0,
        bump: float = 0.4,
        emissive: float = 0.0,
        receive_shadow: bool = True,
        use_refl: bool = False,
    ) -> None:
        if not self.ready:
            if albedo_tex:
                GL.glEnable(GL.GL_TEXTURE_2D)
                GL.glBindTexture(GL.GL_TEXTURE_2D, albedo_tex)
            else:
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                GL.glDisable(GL.GL_TEXTURE_2D)
            return

        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, albedo_tex if albedo_tex else textures.white_tex)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, normal_tex if normal_tex else textures.flat_normal_tex)
        GL.glActiveTexture(GL.GL_TEXTURE0)

        GL.glUniform1f(self.uniforms["uHasTex"], 1.0 if albedo_tex else 0.0)
        GL.glUniform1f(self.uniforms["uHasNormal"], 1.0 if normal_tex else 0.0)
        GL.glUniform1f(self.uniforms["uReceiveShadow"], 1.0 if receive_shadow else 0.0)
        GL.glUniform1f(self.uniforms["uUseRefl"], 1.0 if use_refl else 0.0)
        GL.glUniform4f(self.uniforms["uMaterial"], roughness, reflectivity, bump, emissive)

    def unbind_scene_shader(self) -> None:
        if not self.ready:
            return
        GL.glUseProgram(0)
        for unit in (GL.GL_TEXTURE3, GL.GL_TEXTURE2, GL.GL_TEXTURE1, GL.GL_TEXTURE0):
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def bind_tyndall_shader(
        self,
        pose: CourtCameraPose,
        shuttle_pos: Tuple[float, float, float],
        shuttle_beam_w: float,
    ) -> bool:
        if not self.ready or not self.tyndall_program:
            return False
        _, view_inv = camera_view_and_inverse(pose, mirrored_y=False)
        GL.glUseProgram(self.tyndall_program)
        GL.glUniformMatrix4fv(self.tyndall_uniforms["uViewInv"], 1, GL.GL_TRUE, view_inv)
        GL.glUniform3f(self.tyndall_uniforms["uSunDir"], float(SUN_DIR[0]), float(SUN_DIR[1]), float(SUN_DIR[2]))
        GL.glUniform3f(self.tyndall_uniforms["uShuttlePos"], *shuttle_pos)
        GL.glUniform1f(self.tyndall_uniforms["uShuttleBeam"], float(shuttle_beam_w))
        GL.glUniform1f(self.tyndall_uniforms["uMode"], 0.0)
        return True

    def set_tyndall_mode(self, mode: float) -> None:
        if self.ready and self.tyndall_program:
            GL.glUniform1f(self.tyndall_uniforms["uMode"], float(mode))

    def cleanup_gl(self) -> None:
        self.ready = False
        if self.shadow_fbo:
            GL.glDeleteFramebuffers(1, [self.shadow_fbo])
            self.shadow_fbo = 0
        if self.shadow_tex:
            GL.glDeleteTextures([self.shadow_tex])
            self.shadow_tex = 0
        if self.refl_fbo:
            GL.glDeleteFramebuffers(1, [self.refl_fbo])
            self.refl_fbo = 0
        if self.refl_tex:
            GL.glDeleteTextures([self.refl_tex])
            self.refl_tex = 0
        if self.refl_depth_rb:
            GL.glDeleteRenderbuffers(1, [self.refl_depth_rb])
            self.refl_depth_rb = 0
        if self.program:
            GL.glDeleteProgram(self.program)
            self.program = 0
        if self.tyndall_program:
            GL.glDeleteProgram(self.tyndall_program)
            self.tyndall_program = 0
        self.refl_size = (0, 0)
