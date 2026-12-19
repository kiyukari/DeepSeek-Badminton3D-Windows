"""3D 日式羽毛球馆、标准羽毛球场、对方选手与羽毛球模型渲染 (含真实贴图、动态阴影与平面反射)。"""
import math
from typing import Dict, Optional, Tuple

import numpy as np
import pygame
from OpenGL import GL

from OpenGL.GL import (
    GL_ALPHA_TEST,
    GL_ALWAYS,
    GL_AMBIENT,
    GL_AMBIENT_AND_DIFFUSE,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_COMPILE,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_EXP2,
    GL_FALSE,
    GL_FOG,
    GL_FOG_COLOR,
    GL_FOG_DENSITY,
    GL_FOG_MODE,
    GL_FRONT_AND_BACK,
    GL_GREATER,
    GL_LEQUAL,
    GL_LIGHT0,
    GL_LIGHT1,
    GL_LIGHTING,
    GL_LIGHT_MODEL_AMBIENT,
    GL_LINES,
    GL_LINE_LOOP,
    GL_LINE_SMOOTH,
    GL_LINE_SMOOTH_HINT,
    GL_MODELVIEW,
    GL_NICEST,
    GL_NORMALIZE,
    GL_ONE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POSITION,
    GL_PROJECTION,
    GL_QUADS,
    GL_QUAD_STRIP,
    GL_SHININESS,
    GL_SMOOTH,
    GL_SPECULAR,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TRIANGLE_FAN,
    GL_TRIANGLES,
    GL_TRUE,
    glAlphaFunc,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glCallList,
    glClear,
    glClearColor,
    glColor3f,
    glColor4f,
    glColorMaterial,
    glDeleteLists,
    glDepthFunc,
    glDepthMask,
    glDisable,
    glEnable,
    glEnd,
    glEndList,
    glFogf,
    glFogfv,
    glFogi,
    glFrustum,
    glGenLists,
    glHint,
    glLightModelfv,
    glLightfv,
    glLineWidth,
    glLoadIdentity,
    glMaterialf,
    glMaterialfv,
    glMatrixMode,
    glNewList,
    glNormal3f,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glScalef,
    glShadeModel,
    glTexCoord2f,
    glTranslatef,
    glVertex3f,
)

from .config import ROOT, find_cjk_font_path, resolve_opponent_name
from .geometry import (
    COURT_APRON_HALF_L,
    COURT_APRON_HALF_W,
    COURT_HALF_L,
    COURT_LINE_WIDTH,
    DOUBLES_HALF_W,
    PLAYER_MAX_X_M,
    PLAYER_MAX_Z_M,
    PLAYER_MIN_Z_M,
    SHORT_SERVICE_Z,
    SINGLES_HALF_W,
    CourtCameraPose,
)
from .match import NET_BOTTOM_Y, MatchSnapshot, body_hit_motion, net_top_height
from .visuals import (
    ATMOS_FOG_RGB,
    RIGHT_WIN_HALF_W,
    RIGHT_WIN_Y0,
    RIGHT_WIN_Y1,
    RIGHT_WIN_Z_CENTERS,
    SUN_DIR,
    ArenaLightingPipeline,
    ArenaTextures,
    camera_view_and_inverse,
    sunbeam_intensity_at,
)
from .vrm_opponent import VrmOpponentRenderer


def _draw_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, uv_scale: float = 0.0) -> None:
    """绘制以 (cx, cy, cz) 为中心、尺寸为 (sx, sy, sz) 的带法线与可选世界 UV 长方体。"""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz

    glBegin(GL_QUADS)
    if uv_scale > 0.0:
        # +Y top
        glNormal3f(0.0, 1.0, 0.0)
        glTexCoord2f(x0 * uv_scale, z0 * uv_scale); glVertex3f(x0, y1, z0)
        glTexCoord2f(x0 * uv_scale, z1 * uv_scale); glVertex3f(x0, y1, z1)
        glTexCoord2f(x1 * uv_scale, z1 * uv_scale); glVertex3f(x1, y1, z1)
        glTexCoord2f(x1 * uv_scale, z0 * uv_scale); glVertex3f(x1, y1, z0)
        # -Y bottom
        glNormal3f(0.0, -1.0, 0.0)
        glTexCoord2f(x0 * uv_scale, z0 * uv_scale); glVertex3f(x0, y0, z0)
        glTexCoord2f(x1 * uv_scale, z0 * uv_scale); glVertex3f(x1, y0, z0)
        glTexCoord2f(x1 * uv_scale, z1 * uv_scale); glVertex3f(x1, y0, z1)
        glTexCoord2f(x0 * uv_scale, z1 * uv_scale); glVertex3f(x0, y0, z1)
        # +Z front
        glNormal3f(0.0, 0.0, 1.0)
        glTexCoord2f(x0 * uv_scale, y0 * uv_scale); glVertex3f(x0, y0, z1)
        glTexCoord2f(x1 * uv_scale, y0 * uv_scale); glVertex3f(x1, y0, z1)
        glTexCoord2f(x1 * uv_scale, y1 * uv_scale); glVertex3f(x1, y1, z1)
        glTexCoord2f(x0 * uv_scale, y1 * uv_scale); glVertex3f(x0, y1, z1)
        # -Z back
        glNormal3f(0.0, 0.0, -1.0)
        glTexCoord2f(x1 * uv_scale, y0 * uv_scale); glVertex3f(x1, y0, z0)
        glTexCoord2f(x0 * uv_scale, y0 * uv_scale); glVertex3f(x0, y0, z0)
        glTexCoord2f(x0 * uv_scale, y1 * uv_scale); glVertex3f(x0, y1, z0)
        glTexCoord2f(x1 * uv_scale, y1 * uv_scale); glVertex3f(x1, y1, z0)
        # +X right
        glNormal3f(1.0, 0.0, 0.0)
        glTexCoord2f(z1 * uv_scale, y0 * uv_scale); glVertex3f(x1, y0, z1)
        glTexCoord2f(z0 * uv_scale, y0 * uv_scale); glVertex3f(x1, y0, z0)
        glTexCoord2f(z0 * uv_scale, y1 * uv_scale); glVertex3f(x1, y1, z0)
        glTexCoord2f(z1 * uv_scale, y1 * uv_scale); glVertex3f(x1, y1, z1)
        # -X left
        glNormal3f(-1.0, 0.0, 0.0)
        glTexCoord2f(z0 * uv_scale, y0 * uv_scale); glVertex3f(x0, y0, z0)
        glTexCoord2f(z1 * uv_scale, y0 * uv_scale); glVertex3f(x0, y0, z1)
        glTexCoord2f(z1 * uv_scale, y1 * uv_scale); glVertex3f(x0, y1, z1)
        glTexCoord2f(z0 * uv_scale, y1 * uv_scale); glVertex3f(x0, y1, z0)
    else:
        # +Y top
        glNormal3f(0.0, 1.0, 0.0)
        glVertex3f(x0, y1, z0); glVertex3f(x0, y1, z1); glVertex3f(x1, y1, z1); glVertex3f(x1, y1, z0)
        # -Y bottom
        glNormal3f(0.0, -1.0, 0.0)
        glVertex3f(x0, y0, z0); glVertex3f(x1, y0, z0); glVertex3f(x1, y0, z1); glVertex3f(x0, y0, z1)
        # +Z front
        glNormal3f(0.0, 0.0, 1.0)
        glVertex3f(x0, y0, z1); glVertex3f(x1, y0, z1); glVertex3f(x1, y1, z1); glVertex3f(x0, y1, z1)
        # -Z back
        glNormal3f(0.0, 0.0, -1.0)
        glVertex3f(x1, y0, z0); glVertex3f(x0, y0, z0); glVertex3f(x0, y1, z0); glVertex3f(x1, y1, z0)
        # +X right
        glNormal3f(1.0, 0.0, 0.0)
        glVertex3f(x1, y0, z1); glVertex3f(x1, y0, z0); glVertex3f(x1, y1, z0); glVertex3f(x1, y1, z1)
        # -X left
        glNormal3f(-1.0, 0.0, 0.0)
        glVertex3f(x0, y0, z0); glVertex3f(x0, y0, z1); glVertex3f(x0, y1, z1); glVertex3f(x0, y1, z0)
    glEnd()


def _draw_box_outline(
    cx: float, cy: float, cz: float, sx: float, sy: float, sz: float,
    rgba: Tuple[float, float, float, float] = (0.18, 0.15, 0.14, 0.52),
    width: float = 1.2,
) -> None:
    """绘制日式建筑/道具清晰结构体块轮廓线 ('轮廓明确')。"""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    glColor4f(*rgba)
    glLineWidth(width)
    glBegin(GL_LINES)
    for y in (y0, y1):
        glVertex3f(x0, y, z0); glVertex3f(x1, y, z0)
        glVertex3f(x1, y, z0); glVertex3f(x1, y, z1)
        glVertex3f(x1, y, z1); glVertex3f(x0, y, z1)
        glVertex3f(x0, y, z1); glVertex3f(x0, y, z0)
    for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
        glVertex3f(x, y0, z); glVertex3f(x, y1, z)
    glEnd()


def _draw_cylinder_y(
    x: float, y0: float, y1: float, z: float, r0: float, r1: Optional[float] = None, segs: int = 14
) -> None:
    """绘制沿 Y 轴的圆柱/圆台。"""
    if r1 is None:
        r1 = r0
    glBegin(GL_QUAD_STRIP)
    for i in range(segs + 1):
        ang = 2.0 * math.pi * i / segs
        ca, sa = math.cos(ang), math.sin(ang)
        glNormal3f(ca, 0.0, sa)
        glVertex3f(x + r1 * ca, y1, z + r1 * sa)
        glVertex3f(x + r0 * ca, y0, z + r0 * sa)
    glEnd()


def _draw_limb(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    r0: float,
    r1: float,
    segs: int = 10,
) -> None:
    """绘制连接任意三维两点 p0 -> p1 的圆台肢体。"""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-5:
        return
    ux, uy, uz = dx / length, dy / length, dz / length
    if abs(uy) < 0.9:
        ax, ay, az = 0.0, 1.0, 0.0
    else:
        ax, ay, az = 1.0, 0.0, 0.0
    vx = uy * az - uz * ay
    vy = uz * ax - ux * az
    vz = ux * ay - uy * ax
    vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / vlen, vy / vlen, vz / vlen
    wx = uy * vz - uz * vy
    wy = uz * vx - ux * vz
    wz = ux * vy - uy * vx

    glBegin(GL_QUAD_STRIP)
    for i in range(segs + 1):
        ang = 2.0 * math.pi * i / segs
        ca, sa = math.cos(ang), math.sin(ang)
        nx = ca * vx + sa * wx
        ny = ca * vy + sa * wy
        nz = ca * vz + sa * wz
        glNormal3f(nx, ny, nz)
        glVertex3f(p1[0] + r1 * nx, p1[1] + r1 * ny, p1[2] + r1 * nz)
        glVertex3f(p0[0] + r0 * nx, p0[1] + r0 * ny, p0[2] + r0 * nz)
    glEnd()


def _draw_sphere(
    cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, stacks: int = 10, slices: int = 14
) -> None:
    """绘制椭球体 (用于头部、关节、球头)。"""
    for i in range(stacks):
        lat0 = math.pi * (-0.5 + float(i) / stacks)
        lat1 = math.pi * (-0.5 + float(i + 1) / stacks)
        y0, yr0 = math.sin(lat0), math.cos(lat0)
        y1, yr1 = math.sin(lat1), math.cos(lat1)
        glBegin(GL_QUAD_STRIP)
        for j in range(slices + 1):
            lng = 2.0 * math.pi * float(j) / slices
            xl, zl = math.cos(lng), math.sin(lng)
            glNormal3f(xl * yr1, y1, zl * yr1)
            glVertex3f(cx + rx * xl * yr1, cy + ry * y1, cz + rz * zl * yr1)
            glNormal3f(xl * yr0, y0, zl * yr0)
            glVertex3f(cx + rx * xl * yr0, cy + ry * y0, cz + rz * zl * yr0)
        glEnd()


def _draw_racket(
    frame_color: Tuple[float, float, float] = (0.86, 0.28, 0.22),
    grip_color: Tuple[float, float, float] = (0.94, 0.91, 0.85),
    shadow_only: bool = False,
) -> None:
    """在局部坐标系绘制精细日式拟真 3D 羽毛球拍: 含缠绕手胶纹理、高光碳素杆与清晰拍框轮廓线。"""
    # 1. 拍柄底盖与螺旋吸汗手胶 (0.00 -> 0.19m)
    glColor3f(0.14, 0.15, 0.17)
    _draw_cylinder_y(0.0, 0.0, 0.016, 0.0, 0.0165, 0.0152, segs=14)
    glColor3f(0.84, 0.68, 0.36)
    _draw_cylinder_y(0.0, 0.015, 0.020, 0.0, 0.0153, 0.0150, segs=14)
    glColor3f(*grip_color)
    _draw_cylinder_y(0.0, 0.020, 0.185, 0.0, 0.0148, 0.0136, segs=14)
    # 锥盖 (0.185 -> 0.222m)
    glColor3f(*frame_color)
    _draw_cylinder_y(0.0, 0.185, 0.222, 0.0, 0.0136, 0.0056, segs=14)
    # 2. 高模量碳素中杆 (0.222 -> 0.425m)
    glColor3f(0.20, 0.22, 0.26)
    _draw_cylinder_y(0.0, 0.222, 0.425, 0.0, 0.0043, 0.0040, segs=12)
    # 金色中杆装饰环
    glColor3f(0.90, 0.74, 0.42)
    _draw_cylinder_y(0.0, 0.305, 0.320, 0.0, 0.0045, 0.0044, segs=12)
    # T头接头
    glColor3f(*frame_color)
    _draw_box(0.0, 0.430, 0.0, 0.019, 0.017, 0.0105)

    # 3. 等距方头椭圆拍框 (中心 Y=0.555m, 半宽 rx=0.108m, 半高 ry=0.125m)
    cy_head = 0.555
    rx_in, ry_in = 0.1015, 0.1195
    rx_out, ry_out = 0.1115, 0.1295
    half_thick = 0.0052
    segs = 32

    def _oval_pt(a: float, rx: float, ry: float) -> Tuple[float, float]:
        ca, sa = math.cos(a), math.sin(a)
        iso = 1.0 + 0.062 * (ca * ca * sa * sa * 4.0)
        return rx * ca * iso, cy_head + ry * sa * iso

    # 拍框前后表面 (带十点/两点钟位置日式双色涂装拼色层次)
    accent_col = (0.97, 0.94, 0.88)
    for z_sign, nz in ((1.0, 1.0), (-1.0, -1.0)):
        glBegin(GL_QUAD_STRIP)
        glNormal3f(0.0, 0.0, nz)
        for i in range(segs + 1):
            a = 2.0 * math.pi * i / segs
            in_stripe = (0.35 < abs(math.sin(a * 2.0)) < 0.72) and (math.sin(a) > -0.25)
            col = accent_col if in_stripe else frame_color
            glColor3f(*col)
            xo, yo = _oval_pt(a, rx_out, ry_out)
            xi, yi = _oval_pt(a, rx_in, ry_in)
            if nz > 0:
                glVertex3f(xo, yo, z_sign * half_thick)
                glVertex3f(xi, yi, z_sign * half_thick)
            else:
                glVertex3f(xi, yi, z_sign * half_thick)
                glVertex3f(xo, yo, z_sign * half_thick)
        glEnd()

    # 拍框内外圈侧壁立体厚度带
    glColor3f(
        frame_color[0] * 0.76 + 0.08,
        frame_color[1] * 0.76 + 0.08,
        frame_color[2] * 0.76 + 0.08,
    )
    for rx_cur, ry_cur, n_sign in ((rx_out, ry_out, 1.0), (rx_in, ry_in, -1.0)):
        glBegin(GL_QUAD_STRIP)
        for i in range(segs + 1):
            a = 2.0 * math.pi * i / segs
            xp, yp = _oval_pt(a, rx_cur, ry_cur)
            glNormal3f(n_sign * math.cos(a), n_sign * math.sin(a), 0.0)
            glVertex3f(xp, yp, half_thick)
            glVertex3f(xp, yp, -half_thick)
        glEnd()

    if shadow_only:
        return

    # 4. 拍框明确深色外轮廓线 + 手胶缠绕斜纹 + 高张力羽线网格
    glDisable(GL_LIGHTING)

    # 拍框内外轮廓描边 ("轮廓明确")
    glColor4f(0.14, 0.13, 0.16, 0.82)
    glLineWidth(1.5)
    for rx_c, ry_c in ((rx_out + 0.0008, ry_out + 0.0008), (rx_in - 0.0006, ry_in - 0.0006)):
        for z_c in (half_thick + 0.0003, -half_thick - 0.0003):
            glBegin(GL_LINE_LOOP)
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                xp, yp = _oval_pt(a, rx_c, ry_c)
                glVertex3f(xp, yp, z_c)
            glEnd()

    # 握把螺旋防滑纹
    glColor4f(0.28, 0.25, 0.22, 0.42)
    glLineWidth(1.1)
    glBegin(GL_LINES)
    for step in range(42):
        t0, t1 = step / 42.0, (step + 1) / 42.0
        a0, a1 = t0 * math.pi * 12.0, t1 * math.pi * 12.0
        y0 = 0.024 + t0 * 0.156
        y1 = 0.024 + t1 * 0.156
        r0 = 0.0150 - t0 * 0.0011
        r1 = 0.0150 - t1 * 0.0011
        glVertex3f(r0 * math.cos(a0), y0, r0 * math.sin(a0))
        glVertex3f(r1 * math.cos(a1), y1, r1 * math.sin(a1))
    glEnd()

    # 羽线网格 (象牙白高弹线 + 甜区红色喷印标)
    glLineWidth(1.15)
    glBegin(GL_LINES)
    for k in range(-7, 8):
        x = k * (rx_in / 8.0)
        ratio = min(0.99, abs(x) / rx_in)
        dy = ry_in * math.sqrt(max(0.0, 1.0 - ratio * ratio))
        if abs(k) <= 2:
            glColor4f(0.96, 0.95, 0.91, 0.90)
        else:
            glColor4f(0.92, 0.94, 0.96, 0.82)
        glVertex3f(x, cy_head - dy, 0.0)
        glVertex3f(x, cy_head + dy, 0.0)
    for k in range(-8, 9):
        y = cy_head + k * (ry_in / 9.0)
        ratio = min(0.99, abs(y - cy_head) / ry_in)
        dx = rx_in * math.sqrt(max(0.0, 1.0 - ratio * ratio))
        in_logo = abs(k) <= 2
        if in_logo:
            glColor4f(0.88, 0.34, 0.28, 0.82)
        else:
            glColor4f(0.92, 0.94, 0.96, 0.82)
        glVertex3f(-dx, y, 0.0)
        glVertex3f(dx, y, 0.0)
    glEnd()
    glEnable(GL_LIGHTING)


def draw_shuttlecock(logo_feathers: bool = False, *, highlighted: bool = False, shadow_only: bool = False) -> None:
    """绘制标准 16 羽片 3D 鹅毛羽毛球: 软木球头朝 +Z, 羽裙朝 -Z (保持前三次 glColor3f 顺序兼容单测)。"""
    head_color = (1.0, 0.84, 0.16) if highlighted else (0.97, 0.95, 0.89)
    band_color = (0.88, 0.54, 0.06) if highlighted else (0.18, 0.44, 0.68)
    feather_color = (1.0, 0.89, 0.16) if highlighted else (0.99, 0.98, 0.95)
    quill_rgba = (0.94, 0.70, 0.12, 0.95) if highlighted else (0.76, 0.74, 0.70, 0.90)

    # 软木球头 (#0 glColor3f)
    glColor3f(*head_color)
    _draw_sphere(0.0, 0.0, 0.015, 0.0135, 0.0135, 0.015, stacks=8, slices=14)
    # 球头腰带 (#1 glColor3f)
    glColor3f(*band_color)
    glPushMatrix()
    glRotatef(90.0, 1.0, 0.0, 0.0)
    _draw_cylinder_y(0.0, -0.008, -0.003, 0.0, 0.0138, 0.0142, segs=16)
    glPopMatrix()

    # 16 根羽毛锥裙 (#2 glColor3f)
    r_base = 0.0135
    r_tip = 0.0338
    z_base = 0.005
    z_tip = -0.062
    feathers = 16

    glColor3f(*feather_color)
    glBegin(GL_TRIANGLES)
    for i in range(feathers):
        if logo_feathers:
            if i in (0, 1):
                glColor3f(0.28, 0.74, 0.66)
            else:
                glColor3f(*feather_color)
        a0 = 2.0 * math.pi * i / feathers
        a1 = 2.0 * math.pi * (i + 0.80) / feathers
        am = 0.5 * (a0 + a1)
        glNormal3f(math.cos(am), math.sin(am), 0.28)
        glVertex3f(r_base * math.cos(a0), r_base * math.sin(a0), z_base)
        glVertex3f(r_tip * math.cos(a0), r_tip * math.sin(a0), z_tip)
        glVertex3f(r_tip * math.cos(a1), r_tip * math.sin(a1), z_tip)
    glEnd()

    if shadow_only:
        return

    # 羽杆与双道编织线圈 + 清晰羽尖轮廓
    glDisable(GL_LIGHTING)
    glColor4f(*quill_rgba)
    glLineWidth(1.35)
    glBegin(GL_LINES)
    for i in range(feathers):
        a = 2.0 * math.pi * i / feathers
        glVertex3f(r_base * math.cos(a), r_base * math.sin(a), z_base)
        glVertex3f(r_tip * math.cos(a), r_tip * math.sin(a), z_tip)
    glEnd()
    for t in (0.34, 0.66):
        rt = r_base + (r_tip - r_base) * t
        zt = z_base + (z_tip - z_base) * t
        glBegin(GL_LINE_LOOP)
        for i in range(feathers):
            a = 2.0 * math.pi * i / feathers
            glVertex3f(rt * math.cos(a), rt * math.sin(a), zt)
        glEnd()
    glColor4f(0.32, 0.28, 0.26, 0.55)
    glLineWidth(1.1)
    glBegin(GL_LINE_LOOP)
    for i in range(feathers):
        a = 2.0 * math.pi * i / feathers
        glVertex3f(r_tip * math.cos(a), r_tip * math.sin(a), z_tip)
    glEnd()
    glEnable(GL_LIGHTING)


class BadmintonScene:
    """负责构建和渲染拟真日式 3D 羽毛球馆、实时动态阴影、平面地面反射及角色模型。"""

    SB_CENTER_Y = 3.26
    UMPIRE_ORIGIN = (3.58, 1.6352, 0.0)
    UMPIRE_SCALE = 0.62
    UMPIRE_NECK = (0.0024, 0.53, -0.08)
    UMPIRE_EYE_Y = 0.6396

    def __init__(self, opponent_name: Optional[str] = None) -> None:
        self.opponent_name = opponent_name or resolve_opponent_name()
        self._static_list: Optional[int] = None
        self._batch_lists: list = []
        self._floor_batches: list = []
        self._upper_batches: list = []
        self._shadow_static_list: Optional[int] = None
        self._contour_list: Optional[int] = None
        self._net_mesh_list: Optional[int] = None
        self._umpire_lists: Optional[int] = None
        self._sb_label_tex = None
        self._textures = ArenaTextures()
        self._lighting = ArenaLightingPipeline()
        self._initialized = False

    def set_opponent_name(self, name: str):
        if self.opponent_name != name:
            self.opponent_name = name
            if self._initialized:
                self._build_scoreboard_label_tex()

    def _build_scoreboard_label_tex(self):
        """构建与日式球馆木质/深青灰风格一致的场内记分牌顶栏贴图。"""
        pygame.font.init()
        tw, th = 2048, 256
        panel = pygame.Surface((tw, th), pygame.SRCALPHA)
        panel.fill((30, 39, 43, 250))
        # 暖木金顶线与柔和分隔线
        pygame.draw.rect(panel, (214, 172, 102), (0, 0, tw, 8))
        pygame.draw.rect(panel, (168, 146, 108), (0, th - 4, tw, 4))
        pygame.draw.rect(panel, (92, 112, 108), (650, 46, 3, 164))
        pygame.draw.rect(panel, (92, 112, 108), (1395, 46, 3, 164))
        path = find_cjk_font_path()
        for label, cx, px, max_w, color in (
            ("我方 PLAYER", 320, 84, 560, (132, 232, 184)),
            ("羽毛球对决 · 21分制", 1024, 54, 640, (242, 214, 152)),
            (f"对手 {self.opponent_name}", 1728, 84, 600, (245, 148, 136)),
        ):
            font = pygame.font.Font(path, px) if path else pygame.font.SysFont(None, px)
            width = font.size(label)[0]
            if width > max_w:
                scaled_px = max(1, int(px * max_w / width))
                font = pygame.font.Font(path, scaled_px) if path else pygame.font.SysFont(None, scaled_px)
            surface = font.render(label, True, color)
            panel.blit(surface, surface.get_rect(center=(cx, th // 2 + 2)))
        if self._sb_label_tex is None:
            self._sb_label_tex = int(GL.glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, self._sb_label_tex)
        GL.glTexImage2D(
            GL_TEXTURE_2D, 0, GL.GL_RGBA, tw, th, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
            pygame.image.tostring(panel, "RGBA", True),
        )
        GL.glGenerateMipmap(GL_TEXTURE_2D)
        GL.glTexParameteri(GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)

    def cleanup_gl(self) -> None:
        if self._sb_label_tex is not None:
            GL.glDeleteTextures([self._sb_label_tex])
            self._sb_label_tex = None
        if self._static_list is not None:
            glDeleteLists(self._static_list, 1)
            self._static_list = None
        for lid in self._batch_lists:
            glDeleteLists(lid, 1)
        self._batch_lists.clear()
        self._floor_batches.clear()
        self._upper_batches.clear()
        self._shadow_static_list = None
        self._contour_list = None
        self._net_mesh_list = None
        if self._umpire_lists is not None:
            glDeleteLists(self._umpire_lists, 2)
            self._umpire_lists = None
        self._lighting.cleanup_gl()
        self._textures.cleanup_gl()
        self._initialized = False

    def init_gl(self) -> None:
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glShadeModel(GL_SMOOTH)
        glEnable(GL_NORMALIZE)
        glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_LINE_SMOOTH)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)

        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [0.35, 0.33, 0.28, 1.0])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 42.0)

        # 固定管线光照同步为暖阳 + 晴空漫射柔和配色 (供对手球拍与回退管线使用)
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT, [0.54, 0.52, 0.50, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.92, 0.85, 0.74, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [0.46, 0.43, 0.36, 1.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.30, 0.36, 0.45, 1.0])
        glLightfv(GL_LIGHT1, GL_AMBIENT, [0.08, 0.09, 0.11, 1.0])

        glEnable(GL_FOG)
        glFogi(GL_FOG_MODE, GL_EXP2)
        glFogfv(GL_FOG_COLOR, [*ATMOS_FOG_RGB, 1.0])
        glFogf(GL_FOG_DENSITY, 0.011)

        glClearColor(*ATMOS_FOG_RGB, 1.0)

        self._textures.init_gl()
        self._lighting.init_gl()
        self._build_umpire_lists()
        self._build_scoreboard_label_tex()
        self._compile_static_batches()
        self._initialized = True

    def _new_list(self) -> int:
        lid = int(glGenLists(1))
        self._batch_lists.append(lid)
        return lid

    def _compile_static_batches(self) -> None:
        """将静态球馆几何按材质批次预编译进 GPU Display Lists, 消除每帧 Python 顶点提交开销。"""
        for lid in self._batch_lists:
            glDeleteLists(lid, 1)
        self._batch_lists.clear()
        self._floor_batches.clear()
        self._upper_batches.clear()

        def _capture_batches(target_list: list, builder_fn) -> None:
            orig_set = self._lighting.set_material
            active_lid: list = []

            def _rec_set(_tex, **kwargs):
                if active_lid:
                    glEndList()
                    active_lid.clear()
                lid = self._new_list()
                target_list.append((kwargs, lid))
                glNewList(lid, GL_COMPILE)
                active_lid.append(lid)

            self._lighting.set_material = _rec_set  # type: ignore[method-assign]
            try:
                builder_fn()
            finally:
                if active_lid:
                    glEndList()
                self._lighting.set_material = orig_set  # type: ignore[method-assign]

        _capture_batches(self._floor_batches, self._build_floors_and_court_geom)
        _capture_batches(self._upper_batches, self._build_arena_upper_geom)

        self._shadow_static_list = self._new_list()
        glNewList(self._shadow_static_list, GL_COMPILE)
        self._draw_net_and_posts(shadow_only=True)
        self._draw_umpire_chair()
        self._draw_perimeter_boards_geometry_only()
        glEndList()

        self._contour_list = self._new_list()
        glNewList(self._contour_list, GL_COMPILE)
        self._build_architectural_contours_geom()
        glEndList()

        self._net_mesh_list = self._new_list()
        glNewList(self._net_mesh_list, GL_COMPILE)
        self._build_net_mesh_geom()
        glEndList()

    def _compute_sun_eye_dir(self, pose: CourtCameraPose, mirrored_y: bool = False) -> Tuple[float, float, float]:
        view, _ = camera_view_and_inverse(pose, mirrored_y=mirrored_y)
        d = view[:3, :3] @ SUN_DIR
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            d = d / n
        return float(d[0]), float(d[1]), float(d[2])

    def render(
        self,
        pose: CourtCameraPose,
        match_snap: MatchSnapshot,
        live2d_tex: Optional[int],
        t_sec: float,
        vrm: Optional[VrmOpponentRenderer] = None,
        lobby_players: Optional[Dict[str, MatchSnapshot]] = None,
        show_umpire: bool = True,
        highlight_hittable_shuttle: bool = True,
    ) -> None:
        if not self._initialized:
            self.init_gl()

        eff_t = match_snap.replay_scene_time if (lobby_players is None and match_snap.replay_scene_time is not None) else t_sec
        main_vp = tuple(int(v) for v in GL.glGetIntegerv(GL.GL_VIEWPORT))
        if main_vp[2] <= 0 or main_vp[3] <= 0:
            main_vp = (0, 0, 1280, 720)

        # =====================================================================
        # Pass 1: 2048x2048 实时方向光阴影深度渲染 (角色骨骼动画/球拍/球网/裁判椅/羽毛球实时投影)
        # =====================================================================
        if self._lighting.begin_shadow_pass():
            self._render_shadow_casters(
                pose=pose,
                match_snap=match_snap,
                live2d_tex=live2d_tex,
                t_sec=eff_t,
                vrm=vrm,
                lobby_players=lobby_players,
                show_umpire=show_umpire and lobby_players is None,
            )
            self._lighting.end_shadow_pass(main_vp)

        # =====================================================================
        # Pass 2: 球馆地面平面镜面/漫反射 FBO 渲染 (高窗晴空、顶灯、球网、移动角色真实倒影)
        # =====================================================================
        if match_snap.closeup_blend < 0.85 and self._lighting.begin_reflection_pass(pose, main_vp):
            sun_eye_refl = self._compute_sun_eye_dir(pose, mirrored_y=True)
            self._lighting.bind_scene_shader(pose, self._textures, main_vp, mirrored_y=True)
            self._draw_exterior_sunset_sky(eff_t)
            self._draw_arena_upper_world(include_outlines=False)
            self._lighting.unbind_scene_shader()
            self._draw_transparent_window_glass()

            self._draw_front_scoreboard(match_snap)
            if lobby_players is not None:
                for key, actor in lobby_players.items():
                    self._draw_opponent(
                        pose, actor, live2d_tex if key == "rana" else None,
                        eff_t, vrm if key == "deepseek-chan" else None,
                        sun_eye_dir=sun_eye_refl, reflection_pass=True,
                    )
            else:
                if show_umpire:
                    self._lighting.bind_scene_shader(pose, self._textures, main_vp, mirrored_y=True)
                    self._lighting.set_material(self._textures, roughness=0.52, receive_shadow=False)
                    self._draw_umpire(match_snap.shuttle_pos)
                    self._lighting.unbind_scene_shader()
                self._draw_opponent(
                    pose, match_snap, live2d_tex, eff_t, vrm,
                    sun_eye_dir=sun_eye_refl, reflection_pass=True,
                )
                if match_snap.shuttle_visible:
                    self._draw_shuttle_body_only(match_snap, highlight_hittable_shuttle, shadow_only=False)
            self._draw_net_mesh()
            self._lighting.end_reflection_pass(main_vp)

        # =====================================================================
        # Pass 3: 主视口离轴透视渲染 (真实贴图 + 法线粗糙度 + 动态软阴影 + 菲涅尔地面反射)
        # =====================================================================
        glClearColor(*ATMOS_FOG_RGB, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        l, r, b, t = pose.frustum
        glFrustum(l, r, b, t, pose.near_m, max(pose.far_m, 95.0))

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glRotatef(pose.win_pitch_deg, 1.0, 0.0, 0.0)
        glRotatef(pose.view_yaw_deg, 0.0, 1.0, 0.0)
        cx, cy, cz = pose.cam_pos_m
        glTranslatef(-cx, -cy, -cz)
        glEnable(GL_LIGHTING)
        glEnable(GL_FOG)

        # 右侧高窗主暖阳 + 左侧漫射天光补光
        glLightfv(GL_LIGHT0, GL_POSITION, [6.8, 10.5, 3.5, 1.0])
        glLightfv(GL_LIGHT1, GL_POSITION, [-6.0, 7.5, -5.0, 1.0])

        sun_eye_main = self._compute_sun_eye_dir(pose, mirrored_y=False)

        # 3A. 使用 PBR 日式着色器绘制枫木地板、荔枝纹球场地胶、窗外宫崎骏夕阳云海与镂空高窗球馆建筑
        self._lighting.bind_scene_shader(pose, self._textures, main_vp, mirrored_y=False)
        self._draw_floors_and_court()
        self._draw_exterior_sunset_sky(eff_t)
        self._draw_arena_upper_world(include_outlines=True)
        if lobby_players is None and show_umpire:
            self._lighting.set_material(self._textures, roughness=0.46, receive_shadow=True)
            self._draw_umpire(match_snap.shuttle_pos)
        self._lighting.unbind_scene_shader()

        # 3B. 绘制精细结构轮廓线、真实半透明反光窗玻璃与场内记分牌
        self._draw_architectural_contours()
        self._draw_transparent_window_glass()
        self._draw_front_scoreboard(match_snap)

        if lobby_players is not None:
            self._draw_movement_bounds(pose)
            for key, actor in lobby_players.items():
                self._draw_opponent(
                    pose, actor, live2d_tex if key == "rana" else None,
                    eff_t, vrm if key == "deepseek-chan" else None,
                    sun_eye_dir=sun_eye_main,
                )
            self._draw_net_mesh()
            self._draw_volumetric_sunbeams(pose, match_snap, eff_t, shuttle_active=False)
            return

        # 5. 动态击球区 + 移动边界反馈 + 落点光圈
        replay = match_snap.phase == "POINT_REPLAY"
        if not replay and match_snap.phase != "POINT_AFTERMATH" and match_snap.closeup_blend < 0.35:
            self._draw_hit_zone(pose, match_snap, eff_t)
            self._draw_movement_bounds(pose)
        self._draw_landing_mark(match_snap, eff_t)

        # 6. 虚拟视窗平面边线标杆
        if not replay and match_snap.closeup_blend < 0.25:
            self._draw_portal_anchor(pose)

        # 7. 对手角色、球网网眼、右侧高窗轻微丁达尔光束(特写与慢放回放镜头中自动关闭，避免近景穿帮失真)
        self._draw_opponent(pose, match_snap, live2d_tex, eff_t, vrm, sun_eye_dir=sun_eye_main)
        self._draw_net_mesh()
        is_closeup_shot = (
            match_snap.phase in ("POINT_REPLAY", "POINT_ZOOM", "GAME_RESULT")
            or match_snap.closeup_blend > 0.02
        )
        if not is_closeup_shot:
            self._draw_volumetric_sunbeams(
                pose, match_snap, eff_t, shuttle_active=bool(match_snap.shuttle_visible)
            )

        # 8. 比赛羽毛球与三维飞行尾迹流光
        self._draw_shuttle_and_trail(match_snap, highlight_hittable_shuttle)

    def _render_shadow_casters(
        self,
        pose: CourtCameraPose,
        match_snap: MatchSnapshot,
        live2d_tex: Optional[int],
        t_sec: float,
        vrm: Optional[VrmOpponentRenderer],
        lobby_players: Optional[Dict[str, MatchSnapshot]],
        show_umpire: bool,
    ) -> None:
        """将球网、立柱、裁判椅、马里奥、围挡、对手骨骼网格与飞行羽毛球写入 2048 实时阴影贴图。"""
        if self._shadow_static_list is not None:
            glCallList(self._shadow_static_list)
        else:
            self._draw_net_and_posts(shadow_only=True)
            self._draw_umpire_chair()
            self._draw_perimeter_boards_geometry_only()
        if show_umpire:
            self._draw_umpire(match_snap.shuttle_pos)

        if lobby_players is not None:
            for key, actor in lobby_players.items():
                self._draw_opponent(
                    pose, actor, live2d_tex if key == "rana" else None,
                    t_sec, vrm if key == "deepseek-chan" else None,
                    shadow_pass=True,
                )
            return

        self._draw_opponent(pose, match_snap, live2d_tex, t_sec, vrm, shadow_pass=True)
        if match_snap.shuttle_visible:
            self._draw_shuttle_body_only(match_snap, False, shadow_only=True)

    # =========================================================================
    # 日式球馆地面、塑胶球场与建筑材质几何体
    # =========================================================================
    def _draw_floors_and_court(self) -> None:
        glDepthFunc(GL_ALWAYS)
        for mat_kw, lid in self._floor_batches:
            self._lighting.set_material(self._textures, **mat_kw)
            glCallList(lid)
        glDepthFunc(GL_LEQUAL)

    def _draw_arena_upper_world(self, include_outlines: bool = True) -> None:
        for mat_kw, lid in self._upper_batches:
            self._lighting.set_material(self._textures, **mat_kw)
            glCallList(lid)

    def _build_floors_and_court_geom(self) -> None:
        tex = self._textures
        pipe = self._lighting

        # ---- A. 球馆外围日式榉木/枫木清漆运动地板 (带真实法线、高光与菲涅尔倒影) ----
        glDepthFunc(GL_ALWAYS)
        pipe.set_material(
            tex,
            albedo_tex=tex.wood_albedo,
            normal_tex=tex.wood_normal,
            roughness=0.18,
            reflectivity=0.46,
            bump=0.46,
            receive_shadow=True,
            use_refl=True,
        )
        glColor4f(1.0, 0.97, 0.92, 1.0)
        glNormal3f(0.0, 1.0, 0.0)
        # 细分为多块网格以提升远近透视插值精度
        tile_u, tile_v = 0.34, 0.28
        for ix in range(-12, 12, 2):
            for iz in range(-16, 12, 2):
                x0, x1 = float(ix), float(ix + 2)
                z0, z1 = float(iz), float(iz + 2)
                glBegin(GL_QUADS)
                glTexCoord2f(x0 * tile_u, z0 * tile_v); glVertex3f(x0, -0.002, z0)
                glTexCoord2f(x0 * tile_u, z1 * tile_v); glVertex3f(x0, -0.002, z1)
                glTexCoord2f(x1 * tile_u, z1 * tile_v); glVertex3f(x1, -0.002, z1)
                glTexCoord2f(x1 * tile_u, z0 * tile_v); glVertex3f(x1, -0.002, z0)
                glEnd()

        # 外围综合体育馆副场浅奶油/淡朱红辅助线 (增强木地板真实日式体育馆细节与头动视差)
        pipe.set_material(tex, roughness=0.32, reflectivity=0.16, receive_shadow=True, use_refl=False)
        glDepthMask(GL_FALSE)
        glColor4f(0.94, 0.87, 0.72, 0.45)
        lw_aux = 0.05
        glBegin(GL_QUADS)
        for z_aux in (-9.8, 8.2):
            glVertex3f(-8.6, 0.0002, z_aux - lw_aux); glVertex3f(-8.6, 0.0002, z_aux + lw_aux)
            glVertex3f(8.6, 0.0002, z_aux + lw_aux); glVertex3f(8.6, 0.0002, z_aux - lw_aux)
        for x_aux in (-8.6, 8.6):
            glVertex3f(x_aux - lw_aux, 0.0002, -9.8); glVertex3f(x_aux - lw_aux, 0.0002, 8.2)
            glVertex3f(x_aux + lw_aux, 0.0002, 8.2); glVertex3f(x_aux + lw_aux, 0.0002, -9.8)
        glEnd()
        glDepthMask(GL_TRUE)

        # ---- B. 标准 BWF 荔枝纹塑胶地胶 (外圈深青竹色缓冲区 + 内场温润翡翠青分带) ----
        apron_x, apron_z = COURT_APRON_HALF_W, COURT_APRON_HALF_L
        pvc_scale = 0.85
        pipe.set_material(
            tex,
            albedo_tex=tex.pvc_albedo,
            normal_tex=tex.pvc_normal,
            roughness=0.41,
            reflectivity=0.28,
            bump=0.62,
            receive_shadow=True,
            use_refl=True,
        )
        glNormal3f(0.0, 1.0, 0.0)
        # 地胶压边深色斜角包边条 (明确区分木地板与塑胶地胶边缘厚度轮廓)
        glColor4f(0.16, 0.24, 0.22, 1.0)
        bevel_w = 0.045
        glBegin(GL_QUADS)
        glVertex3f(-apron_x - bevel_w, 0.0006, -apron_z - bevel_w)
        glVertex3f(-apron_x - bevel_w, 0.0006, apron_z + bevel_w)
        glVertex3f(apron_x + bevel_w, 0.0006, apron_z + bevel_w)
        glVertex3f(apron_x + bevel_w, 0.0006, -apron_z - bevel_w)
        glEnd()

        # 缓冲区地胶
        glColor4f(0.80, 0.86, 0.83, 1.0)
        glBegin(GL_QUADS)
        glTexCoord2f(-apron_x * pvc_scale, -apron_z * pvc_scale); glVertex3f(-apron_x, 0.0012, -apron_z)
        glTexCoord2f(-apron_x * pvc_scale, apron_z * pvc_scale); glVertex3f(-apron_x, 0.0012, apron_z)
        glTexCoord2f(apron_x * pvc_scale, apron_z * pvc_scale); glVertex3f(apron_x, 0.0012, apron_z)
        glTexCoord2f(apron_x * pvc_scale, -apron_z * pvc_scale); glVertex3f(apron_x, 0.0012, -apron_z)
        glEnd()

        # 正式比赛内场 (13.40m x 6.10m, 4 幅横向卷材微调拼缝质感)
        z_start, z_end = -COURT_HALF_L, COURT_HALF_L
        bands = 16
        dz = (z_end - z_start) / bands
        for i in range(bands):
            zb0 = z_start + i * dz
            zb1 = zb0 + dz
            if i % 2 == 0:
                glColor4f(0.98, 1.01, 0.97, 1.0)
            else:
                glColor4f(1.03, 1.05, 1.01, 1.0)
            glBegin(GL_QUADS)
            glTexCoord2f(-DOUBLES_HALF_W * pvc_scale, zb0 * pvc_scale); glVertex3f(-DOUBLES_HALF_W, 0.0025, zb0)
            glTexCoord2f(-DOUBLES_HALF_W * pvc_scale, zb1 * pvc_scale); glVertex3f(-DOUBLES_HALF_W, 0.0025, zb1)
            glTexCoord2f(DOUBLES_HALF_W * pvc_scale, zb1 * pvc_scale); glVertex3f(DOUBLES_HALF_W, 0.0025, zb1)
            glTexCoord2f(DOUBLES_HALF_W * pvc_scale, zb0 * pvc_scale); glVertex3f(DOUBLES_HALF_W, 0.0025, zb0)
            glEnd()

        # ---- C. 标准羽毛球场 40mm 哑光白漆界线 (同样接收动态角色/球网阴影!) ----
        pipe.set_material(
            tex,
            albedo_tex=0,
            normal_tex=tex.pvc_normal,
            roughness=0.52,
            reflectivity=0.12,
            bump=0.25,
            receive_shadow=True,
            use_refl=True,
        )
        glDepthMask(GL_FALSE)
        self._draw_court_lines()
        glDepthMask(GL_TRUE)
        glDepthFunc(GL_LEQUAL)

    def _build_arena_upper_geom(self, include_outlines: bool = True) -> None:
        tex = self._textures
        pipe = self._lighting

        # D. 球网立柱与顶白带
        pipe.set_material(tex, roughness=0.34, reflectivity=0.0, receive_shadow=True)
        self._draw_net_and_posts(shadow_only=False)

        # E. 右侧主裁判高椅 (日式木座板 + 深青铁艺支架)
        pipe.set_material(tex, roughness=0.38, reflectivity=0.0, receive_shadow=True)
        self._draw_umpire_chair()

        # F. 带日式赛事纹理的场边围挡 A 字板
        self._draw_perimeter_boards()

        # G. 日式综合体育馆四周木格栅吸音墙、高窗晴空树景、阶梯木看台、横断幕与拱形钢屋架
        self._draw_stadium_structure(include_outlines=include_outlines)

    def _draw_court_lines(self) -> None:
        """按照 BWF 国际羽联标准尺寸绘制 40mm 宽柔和象牙白界线 (接收真实动态阴影)。"""
        lw = COURT_LINE_WIDTH
        y_line = 0.0045
        glNormal3f(0.0, 1.0, 0.0)
        glColor4f(0.97, 0.96, 0.93, 1.0)
        centerlines = []

        def hline(z: float, x0: float, x1: float) -> None:
            centerlines.extend(((x0, y_line, z), (x1, y_line, z)))
            glBegin(GL_QUADS)
            glTexCoord2f(x0, z - lw * 0.5); glVertex3f(x0, y_line, z - lw * 0.5)
            glTexCoord2f(x0, z + lw * 0.5); glVertex3f(x0, y_line, z + lw * 0.5)
            glTexCoord2f(x1, z + lw * 0.5); glVertex3f(x1, y_line, z + lw * 0.5)
            glTexCoord2f(x1, z - lw * 0.5); glVertex3f(x1, y_line, z - lw * 0.5)
            glEnd()

        def vline(x: float, z0: float, z1: float) -> None:
            centerlines.extend(((x, y_line, z0), (x, y_line, z1)))
            glBegin(GL_QUADS)
            glTexCoord2f(x - lw * 0.5, z0); glVertex3f(x - lw * 0.5, y_line, z0)
            glTexCoord2f(x - lw * 0.5, z1); glVertex3f(x - lw * 0.5, y_line, z1)
            glTexCoord2f(x + lw * 0.5, z1); glVertex3f(x + lw * 0.5, y_line, z1)
            glTexCoord2f(x + lw * 0.5, z0); glVertex3f(x + lw * 0.5, y_line, z0)
            glEnd()

        for side in (-1, 1):
            for half_width in (DOUBLES_HALF_W, SINGLES_HALF_W):
                vline(side * (half_width - lw / 2), -COURT_HALF_L, COURT_HALF_L)
            baseline = COURT_HALF_L - lw / 2
            short_line = SHORT_SERVICE_Z + lw / 2
            for z in (baseline, baseline - 0.76, short_line):
                hline(side * z, -DOUBLES_HALF_W, DOUBLES_HALF_W)
            vline(0.0, side * short_line, side * baseline)

        glLineWidth(1.5)
        glBegin(GL_LINES)
        for vertex in centerlines:
            glTexCoord2f(vertex[0], vertex[2])
            glVertex3f(*vertex)
        glEnd()

    def _draw_net_and_posts(self, shadow_only: bool = False) -> None:
        # 两侧球网立柱 (±3.05m, 高 1.55m, 沉稳蓝铁烤漆配黄铜滑轮顶珠)
        for sx in (-DOUBLES_HALF_W, DOUBLES_HALF_W):
            glColor3f(0.18, 0.25, 0.32)
            _draw_box(sx, 0.022, 0.0, 0.28, 0.044, 0.44)
            glColor3f(0.22, 0.33, 0.44)
            _draw_cylinder_y(sx, 0.044, 1.525, 0.0, 0.033, 0.030, segs=16)
            glColor3f(0.86, 0.72, 0.36)
            _draw_sphere(sx, 1.532, 0.0, 0.037, 0.026, 0.037, stacks=6, slices=12)

        # 球网顶帆布白带: 两端高 1.55m, 中央微垂至 1.524m
        cols = 48
        x0, x1 = -DOUBLES_HALF_W, DOUBLES_HALF_W
        dx = (x1 - x0) / cols

        tape_h = 0.075
        glColor3f(0.97, 0.96, 0.93)
        for z_off, nz in ((0.009, 1.0), (-0.009, -1.0)):
            glBegin(GL_QUAD_STRIP)
            glNormal3f(0.0, 0.0, nz)
            for i in range(cols + 1):
                x = x0 + i * dx
                yt = net_top_height(x)
                glVertex3f(x, yt, z_off)
                glVertex3f(x, yt - tape_h, z_off)
            glEnd()
        glBegin(GL_QUAD_STRIP)
        glNormal3f(0.0, 1.0, 0.0)
        for i in range(cols + 1):
            x = x0 + i * dx
            yt = net_top_height(x)
            glVertex3f(x, yt, -0.009)
            glVertex3f(x, yt, 0.009)
        glEnd()

        # 球网底边与侧边深茜褐包边带
        y_bot = NET_BOTTOM_Y
        glColor3f(0.34, 0.16, 0.16)
        _draw_box(0.0, y_bot, 0.0, 6.10, 0.026, 0.014)
        _draw_box(-3.03, 1.15, 0.0, 0.032, 0.78, 0.014)
        _draw_box(3.03, 1.15, 0.0, 0.032, 0.78, 0.014)

        if shadow_only:
            # 在阴影贴图中投射轻巧的球网经纬线阴影，使阳光在地面映出细腻网影
            for k in range(-14, 15, 2):
                xk = k * 0.21
                _draw_box(xk, 1.12, 0.0, 0.016, 0.72, 0.008)
            for yh in (0.94, 1.14, 1.33):
                _draw_box(0.0, yh, 0.0, 6.06, 0.014, 0.008)

    def _draw_net_mesh(self) -> None:
        if self._net_mesh_list is not None:
            glCallList(self._net_mesh_list)
        else:
            self._build_net_mesh_geom()

    def _build_net_mesh_geom(self) -> None:
        """半透明日式深褐编织球网网格与白帆布包边缝线轮廓。"""
        cols = 48
        x0, x1 = -DOUBLES_HALF_W, DOUBLES_HALF_W
        dx = (x1 - x0) / cols
        tape_h = 0.075
        y_bot = NET_BOTTOM_Y

        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)
        glColor4f(0.16, 0.11, 0.10, 0.14)
        glBegin(GL_QUAD_STRIP)
        for i in range(cols + 1):
            x = x0 + i * dx
            glVertex3f(x, net_top_height(x) - tape_h, 0.0)
            glVertex3f(x, y_bot, 0.0)
        glEnd()

        glColor4f(0.32, 0.21, 0.19, 0.66)
        glLineWidth(1.05)
        glBegin(GL_LINES)
        v_steps = 80
        for i in range(v_steps + 1):
            x = x0 + (x1 - x0) * i / v_steps
            glVertex3f(x, y_bot, 0.0)
            glVertex3f(x, net_top_height(x) - tape_h, 0.0)
        h_steps = 16
        for j in range(1, h_steps):
            frac = j / float(h_steps)
            for i in range(cols):
                xa = x0 + i * dx
                xb = xa + dx
                ya = y_bot + (net_top_height(xa) - tape_h - y_bot) * frac
                yb = y_bot + (net_top_height(xb) - tape_h - y_bot) * frac
                glVertex3f(xa, ya, 0.0)
                glVertex3f(xb, yb, 0.0)
        glEnd()

        # 顶白带边缘清晰墨褐轮廓线
        glColor4f(0.24, 0.21, 0.19, 0.72)
        glLineWidth(1.3)
        for dy in (0.0, -tape_h):
            glBegin(GL_LINES)
            for i in range(cols):
                xa = x0 + i * dx
                xb = xa + dx
                glVertex3f(xa, net_top_height(xa) + dy, 0.010)
                glVertex3f(xb, net_top_height(xb) + dy, 0.010)
            glEnd()

        glDepthMask(GL_TRUE)
        glEnable(GL_LIGHTING)

    def _draw_umpire_chair(self) -> None:
        """右侧球网柱外侧的日式木座板主裁判高椅。"""
        glPushMatrix()
        glTranslatef(3.72, 0.0, 0.0)
        glRotatef(180.0, 0.0, 1.0, 0.0)
        # 深墨绿青钢架
        glColor3f(0.20, 0.27, 0.29)
        for lx, lz in ((-0.26, -0.30), (0.26, -0.30), (-0.26, 0.30), (0.26, 0.30)):
            _draw_limb((lx, 0.0, lz), (lx * 0.75, 1.55, lz * 0.75), 0.023, 0.020, segs=8)
        # 温润木质踏步横档
        glColor3f(0.76, 0.56, 0.36)
        for h in (0.38, 0.76, 1.14):
            _draw_box(-0.22, h, 0.0, 0.065, 0.028, 0.48)
        # 榉木座椅与靠背
        glColor3f(0.72, 0.50, 0.30)
        _draw_box(0.0, 1.56, 0.0, 0.44, 0.06, 0.46)
        _draw_box(-0.20, 1.74, 0.0, 0.06, 0.32, 0.44)
        # 扶手记分写字板
        glColor3f(0.82, 0.64, 0.42)
        _draw_box(0.07, 1.76, -0.43, 0.27, 0.03, 0.16)
        glColor3f(0.22, 0.28, 0.30)
        _draw_limb((-0.12, 1.54, -0.20), (0.05, 1.745, -0.42), 0.015, 0.015, segs=8)
        glPopMatrix()

    def _build_umpire_lists(self) -> None:
        with np.load(ROOT / "assets" / "mario-umpire" / "seated.npz", allow_pickle=False) as model:
            faces, normals, colors = model["vertices"], model["normals"], model["colors"] / 255.0
            head = model["head"]
        if self._umpire_lists is not None:
            glDeleteLists(self._umpire_lists, 2)
        self._umpire_lists = glGenLists(2)
        for index, mask in enumerate((~head, head)):
            glNewList(self._umpire_lists + index, GL_COMPILE)
            glBegin(GL_QUADS)
            for vertices, normal, color in zip(faces[mask], normals[mask], colors[mask]):
                glColor3f(*color)
                glNormal3f(*normal)
                for vertex in vertices:
                    glVertex3f(*vertex)
            glEnd()
            glEndList()

    @classmethod
    def _umpire_look_angles(cls, shuttle_pos) -> Tuple[float, float]:
        x, y, z = cls.UMPIRE_ORIGIN
        nx, ny, nz = cls.UMPIRE_NECK
        scale = cls.UMPIRE_SCALE
        dx = shuttle_pos[0] - (x + nz * scale)
        dy = shuttle_pos[1] - (y + ny * scale)
        dz = shuttle_pos[2] - (z - nx * scale)
        horizontal = math.hypot(dx, dz)
        eye_height = (cls.UMPIRE_EYE_Y - ny) * scale
        pitch = math.atan2(dy, horizontal) - math.asin(eye_height / max(eye_height, math.hypot(horizontal, dy)))
        return math.degrees(math.atan2(dz, -dx)), math.degrees(pitch)

    def _draw_umpire(self, shuttle_pos) -> None:
        yaw, pitch = self._umpire_look_angles(shuttle_pos)
        nx, ny, nz = self.UMPIRE_NECK
        glPushMatrix()
        glTranslatef(*self.UMPIRE_ORIGIN)
        glRotatef(90.0, 0.0, 1.0, 0.0)
        glScalef(self.UMPIRE_SCALE, self.UMPIRE_SCALE, self.UMPIRE_SCALE)
        glCallList(self._umpire_lists)
        glTranslatef(nx, ny, nz)
        glRotatef(yaw, 0.0, 1.0, 0.0)
        glRotatef(pitch, 1.0, 0.0, 0.0)
        glTranslatef(-nx, -ny, -nz)
        glCallList(self._umpire_lists + 1)
        glPopMatrix()

    def _draw_perimeter_boards_geometry_only(self) -> None:
        """阴影通道专用的轻量围挡几何体。"""
        bh = 0.72
        for x0, x1 in ((-5.0, -2.55), (-2.45, -0.05), (0.05, 2.45), (2.55, 5.0)):
            _draw_box(0.5 * (x0 + x1), bh * 0.5, -8.9, x1 - x0, bh, 0.16)
        for z0, z1 in ((-7.8, -4.4), (-4.1, -0.8), (0.8, 4.1), (4.4, 7.6)):
            for sx in (-5.15, 5.15):
                _draw_box(sx, bh * 0.5, 0.5 * (z0 + z1), 0.16, bh, z1 - z0)

    def _draw_perimeter_boards(self) -> None:
        """球场四周 72cm 高的 epcdiy 字标牌和点赞、收藏、转发图标牌。"""
        tex = self._textures
        pipe = self._lighting
        bh = 0.72

        back_segs = [
            (-5.0, -2.55, "follow"),
            (-2.45, -0.05, "like"),
            (0.05, 2.45, "fav"),
            (2.55, 5.0, "share"),
        ]
        for x0, x1, key in back_segs:
            cx = 0.5 * (x0 + x1)
            w = x1 - x0
            pipe.set_material(tex, roughness=0.45, receive_shadow=True)
            glColor3f(0.24, 0.26, 0.28)
            _draw_box(cx, bh * 0.5, -8.94, w, bh, 0.12)
            ad_id = tex.ad_textures.get(key, 0)
            pipe.set_material(tex, albedo_tex=ad_id, roughness=0.38, receive_shadow=True)
            glColor3f(1.0, 1.0, 1.0)
            glBegin(GL_QUADS)
            glNormal3f(0.0, 0.0, 1.0)
            glTexCoord2f(0.0, 0.0); glVertex3f(x0, 0.02, -8.87)
            glTexCoord2f(1.0, 0.0); glVertex3f(x1, 0.02, -8.87)
            glTexCoord2f(1.0, 1.0); glVertex3f(x1, bh, -8.87)
            glTexCoord2f(0.0, 1.0); glVertex3f(x0, bh, -8.87)
            glEnd()
            pipe.set_material(tex, roughness=0.35, receive_shadow=True)
            glColor3f(0.86, 0.72, 0.50)
            _draw_box(cx, bh + 0.022, -8.92, w + 0.03, 0.044, 0.17)

        z_spans = [(-7.8, -4.4, "follow"), (-4.1, -0.8, "like"), (0.8, 4.1, "fav"), (4.4, 7.6, "share")]
        for z0, z1, key in z_spans:
            cz = 0.5 * (z0 + z1)
            ln = z1 - z0
            ad_id = tex.ad_textures.get(key, 0)
            for sx, nx_face, face_x in ((-5.15, 1.0, -5.07), (5.15, -1.0, 5.07)):
                pipe.set_material(tex, roughness=0.45, receive_shadow=True)
                glColor3f(0.24, 0.26, 0.28)
                _draw_box(sx, bh * 0.5, cz, 0.14, bh, ln)

                pipe.set_material(tex, albedo_tex=ad_id, roughness=0.38, receive_shadow=True)
                glColor3f(1.0, 1.0, 1.0)
                glBegin(GL_QUADS)
                glNormal3f(nx_face, 0.0, 0.0)
                if nx_face > 0:
                    glTexCoord2f(0.0, 0.0); glVertex3f(face_x, 0.02, z1)
                    glTexCoord2f(1.0, 0.0); glVertex3f(face_x, 0.02, z0)
                    glTexCoord2f(1.0, 1.0); glVertex3f(face_x, bh, z0)
                    glTexCoord2f(0.0, 1.0); glVertex3f(face_x, bh, z1)
                else:
                    glTexCoord2f(0.0, 0.0); glVertex3f(face_x, 0.02, z0)
                    glTexCoord2f(1.0, 0.0); glVertex3f(face_x, 0.02, z1)
                    glTexCoord2f(1.0, 1.0); glVertex3f(face_x, bh, z1)
                    glTexCoord2f(0.0, 1.0); glVertex3f(face_x, bh, z0)
                glEnd()

                pipe.set_material(tex, roughness=0.35, receive_shadow=True)
                glColor3f(0.86, 0.72, 0.50)
                _draw_box(sx, bh + 0.022, cz, 0.18, 0.044, ln + 0.03)

    def _draw_stadium_structure(self, include_outlines: bool = True) -> None:
        """拟真日式综合体育馆: 竖向杉木格栅内壁、暖米灰混凝土墙面、午后晴空高窗、木质阶梯看台、横断幕与拱顶钢桁架。"""
        tex = self._textures
        pipe = self._lighting

        # ---- 1. 下层竖向杉木吸音格栅墙 (Y = 0 .. 3.7m) ----
        pipe.set_material(
            tex,
            albedo_tex=tex.slats_albedo,
            normal_tex=tex.slats_normal,
            roughness=0.46,
            bump=0.52,
            receive_shadow=True,
        )
        glColor3f(1.0, 0.98, 0.94)
        def _draw_side_wall_span(cx: float, cy: float, sx_w: float, sy_h: float, uv_s: float = 0.0) -> None:
            z_edges = (-15.8, -11.5, -7.5, -3.5, 0.5, 4.5, 8.2, 11.8)
            for za, zb in zip(z_edges[:-1], z_edges[1:]):
                _draw_box(cx, cy, 0.5 * (za + zb), sx_w, sy_h, zb - za, uv_scale=uv_s)

        # 远端后墙下层木格栅 (Z = -15.25m)
        _draw_box(0.0, 1.85, -15.30, 22.8, 3.70, 0.24, uv_scale=0.38)
        # 左右两侧墙下层木格栅 (X = +-11.30m, 沿 Z 分段避免近裁面超长四边形退化)
        _draw_side_wall_span(-11.30, 1.85, 0.24, 3.70, 0.38)
        _draw_side_wall_span(11.30, 1.85, 0.24, 3.70, 0.38)
        # 身后远墙封闭 (平面反射与慢放回放视角亦完整真实!)
        _draw_box(0.0, 1.85, 11.55, 22.8, 3.70, 0.24, uv_scale=0.38)

        # 木格栅顶部桧木压顶腰线与底部深褐踢脚线
        pipe.set_material(tex, roughness=0.36, receive_shadow=True)
        glColor3f(0.76, 0.55, 0.35)
        _draw_box(0.0, 3.74, -15.16, 22.6, 0.11, 0.12)
        _draw_side_wall_span(-11.16, 3.74, 0.12, 0.11)
        _draw_side_wall_span(11.16, 3.74, 0.12, 0.11)
        glColor3f(0.24, 0.18, 0.15)
        _draw_box(0.0, 0.09, -15.16, 22.6, 0.18, 0.08)
        _draw_side_wall_span(-11.16, 0.09, 0.08, 0.18)
        _draw_side_wall_span(11.16, 0.09, 0.08, 0.18)

        # ---- 2. 上层暖象牙白肌理灰泥墙面 (Y = 3.75 .. 8.65m, 左右两侧真实镂空开出四扇大高窗洞口!) ----
        win_y0, win_y1 = RIGHT_WIN_Y0, RIGHT_WIN_Y1
        win_cy, win_h = 0.5 * (win_y0 + win_y1), win_y1 - win_y0
        zw = RIGHT_WIN_HALF_W * 2.0

        pipe.set_material(
            tex,
            albedo_tex=tex.plaster_albedo,
            normal_tex=tex.plaster_normal,
            roughness=0.68,
            bump=0.32,
            receive_shadow=True,
        )
        glColor3f(0.98, 0.95, 0.90)
        # 远端正前墙与身后后墙 (完整封闭)
        _draw_box(0.0, 6.20, -15.32, 22.8, 4.90, 0.28, uv_scale=0.22)
        _draw_box(0.0, 6.20, 11.58, 22.8, 4.90, 0.28, uv_scale=0.22)

        # 左右两侧上层墙体: 窗下矮墙段(与下层木格栅严密咬合无漏光) + 窗上过梁段 + 五段窗间实心墙垛
        spandrel_y0 = 3.68
        spandrel_h = win_y0 - spandrel_y0
        header_h = 8.70 - win_y1
        pier_spans = [
            (-15.60, RIGHT_WIN_Z_CENTERS[0] - RIGHT_WIN_HALF_W),
            (RIGHT_WIN_Z_CENTERS[0] + RIGHT_WIN_HALF_W, RIGHT_WIN_Z_CENTERS[1] - RIGHT_WIN_HALF_W),
            (RIGHT_WIN_Z_CENTERS[1] + RIGHT_WIN_HALF_W, RIGHT_WIN_Z_CENTERS[2] - RIGHT_WIN_HALF_W),
            (RIGHT_WIN_Z_CENTERS[2] + RIGHT_WIN_HALF_W, RIGHT_WIN_Z_CENTERS[3] - RIGHT_WIN_HALF_W),
            (RIGHT_WIN_Z_CENTERS[3] + RIGHT_WIN_HALF_W, 11.60),
        ]
        for sx in (-11.32, 11.32):
            _draw_side_wall_span(sx, spandrel_y0 + spandrel_h * 0.5, 0.28, spandrel_h, 0.22)
            _draw_side_wall_span(sx, win_y1 + header_h * 0.5, 0.28, header_h, 0.22)
            for pz0, pz1 in pier_spans:
                _draw_box(sx, win_cy, 0.5 * (pz0 + pz1), 0.28, win_h + 0.04, pz1 - pz0 + 0.02, uv_scale=0.22)

        # ---- 3. 镂空高窗立体桧木窗套/窗台与双层深古铜金属窗框 (中间留空由透明反光玻璃层覆盖) ----
        # 3A. 34cm 深立体窗套与迎光暖木窗台 (右侧窗台承接夕阳暖金高光, 强烈体块纵深感)
        pipe.set_material(tex, roughness=0.34, receive_shadow=False)
        for sx in (-11.30, 11.30):
            is_sun_side = sx > 0.0
            for z_mid in RIGHT_WIN_Z_CENTERS:
                z0, z1 = z_mid - RIGHT_WIN_HALF_W, z_mid + RIGHT_WIN_HALF_W
                if is_sun_side:
                    glColor3f(0.92, 0.72, 0.46)
                else:
                    glColor3f(0.74, 0.56, 0.38)
                _draw_box(sx, win_y0 + 0.03, z_mid, 0.36, 0.065, zw + 0.08)
                glColor3f(0.68, 0.52, 0.36)
                _draw_box(sx, win_y1 - 0.025, z_mid, 0.34, 0.055, zw + 0.08)
                _draw_box(sx, win_cy, z0 + 0.025, 0.34, win_h, 0.055)
                _draw_box(sx, win_cy, z1 - 0.025, 0.34, win_h, 0.055)

        # 3B. 日式体育馆双层推拉铝合金窗框、四分竖向窗梃与下部横梁金属框
        transom_y = win_y0 + 0.68
        for x_frame in (-11.20, 11.20):
            inward = 0.022 if x_frame < 0.0 else -0.022
            for z_mid in RIGHT_WIN_Z_CENTERS:
                pipe.set_material(tex, roughness=0.30, receive_shadow=False)
                glColor3f(0.20, 0.19, 0.19)
                _draw_box(x_frame, win_y0 + 0.075, z_mid, 0.09, 0.055, zw)
                _draw_box(x_frame, win_y1 - 0.065, z_mid, 0.09, 0.055, zw)
                _draw_box(x_frame, transom_y, z_mid, 0.075, 0.050, zw)
                for dm in (-2.01, -1.005, 0.0, 1.005, 2.01):
                    _draw_box(x_frame, win_cy, z_mid + dm, 0.085, win_h - 0.08, 0.052)

                pipe.set_material(tex, roughness=0.22, emissive=0.90, receive_shadow=False)
                if x_frame > 0.0:
                    glColor3f(0.66, 0.54, 0.38)
                else:
                    glColor3f(0.46, 0.42, 0.38)
                _draw_box(x_frame + inward, transom_y + 0.015, z_mid, 0.025, 0.018, zw - 0.06)
                for dm in (-1.005, 0.0, 1.005):
                    _draw_box(x_frame + inward, win_cy, z_mid + dm, 0.025, win_h - 0.14, 0.018)

        # ---- 4. 远端日式木质阶梯看台、二层栏杆与社团横断幕 (Z = -11.4 .. -14.8m) ----
        pipe.set_material(
            tex,
            albedo_tex=tex.plaster_albedo,
            normal_tex=tex.plaster_normal,
            roughness=0.62,
            bump=0.25,
            receive_shadow=True,
        )
        for step in range(5):
            y_s = 0.44 * (step + 1)
            z_s = -11.4 - step * 0.78
            glColor3f(0.84 - 0.02 * step, 0.81 - 0.02 * step, 0.76 - 0.02 * step)
            _draw_box(0.0, y_s * 0.5, z_s, 18.2, y_s, 0.76, uv_scale=0.3)

        # 看台实木长椅座面
        pipe.set_material(
            tex,
            albedo_tex=tex.wood_albedo,
            normal_tex=tex.wood_normal,
            roughness=0.34,
            bump=0.35,
            receive_shadow=True,
        )
        for step in range(5):
            y_s = 0.44 * (step + 1)
            z_s = -11.4 - step * 0.78
            glColor3f(0.95, 0.86, 0.74)
            for bx in (-6.4, -2.15, 2.15, 6.4):
                _draw_box(bx, y_s + 0.055, z_s + 0.04, 3.55, 0.09, 0.46, uv_scale=0.45)

        # 看台前缘深铁灰护栏
        pipe.set_material(tex, roughness=0.40, receive_shadow=True)
        glColor3f(0.24, 0.27, 0.30)
        _draw_box(0.0, 0.96, -11.02, 18.2, 0.05, 0.05)
        for rx in range(-9, 10, 3):
            _draw_box(float(rx), 0.48, -11.02, 0.045, 0.96, 0.045)

        # 正前方上层墙面悬挂 epcdiy 字标展板（左）和图标展板（右）
        ban_y0, ban_y1 = 5.45, 7.10
        ban_cy, ban_h = 0.5 * (ban_y0 + ban_y1), ban_y1 - ban_y0
        ban_half_w = 2.64
        for bx, bkey in ((-6.8, "follow_banner"), (6.8, "triple_banner")):
            pipe.set_material(tex, roughness=0.38, receive_shadow=True)
            glColor3f(0.74, 0.54, 0.34)
            _draw_box(bx, ban_cy, -15.14, ban_half_w * 2.0 + 0.16, ban_h + 0.14, 0.09)
            bt = tex.banner_textures.get(bkey, 0)
            pipe.set_material(tex, albedo_tex=bt, roughness=0.58, receive_shadow=True)
            glColor3f(1.0, 1.0, 1.0)
            glBegin(GL_QUADS)
            glNormal3f(0.0, 0.0, 1.0)
            glTexCoord2f(0.0, 0.0); glVertex3f(bx - ban_half_w, ban_y0, -15.08)
            glTexCoord2f(1.0, 0.0); glVertex3f(bx + ban_half_w, ban_y0, -15.08)
            glTexCoord2f(1.0, 1.0); glVertex3f(bx + ban_half_w, ban_y1, -15.08)
            glTexCoord2f(0.0, 1.0); glVertex3f(bx - ban_half_w, ban_y1, -15.08)
            glEnd()

        # ---- 5. 两侧建筑承重混凝土立柱 (X = +-10.75m, 与高窗分跨严格对齐) ----
        pipe.set_material(
            tex,
            albedo_tex=tex.plaster_albedo,
            normal_tex=tex.plaster_normal,
            roughness=0.58,
            bump=0.30,
            receive_shadow=True,
        )
        glColor3f(0.90, 0.87, 0.81)
        for pz in (-13.0, -7.5, -2.0, 3.5, 8.5):
            for sx in (-10.75, 10.75):
                _draw_box(sx, 4.30, pz, 0.56, 8.60, 0.56, uv_scale=0.30)

        # ---- 6. 正前方日式木框主记分牌底座与外壳 ----
        sb_y, sb_z = self.SB_CENTER_Y, -13.65
        pipe.set_material(tex, roughness=0.40, receive_shadow=True)
        glColor3f(0.24, 0.27, 0.29)
        for x in (-2.15, 2.15):
            _draw_box(x, 1.92, sb_z - 0.16, 0.18, 3.84, 0.18)
        # 桧木外框 + 深墨青面板
        glColor3f(0.76, 0.56, 0.35)
        _draw_box(0.0, sb_y, sb_z - 0.02, 5.96, 2.26, 0.22)
        glColor3f(0.11, 0.15, 0.17)
        _draw_box(0.0, sb_y, sb_z + 0.01, 5.76, 2.08, 0.20)

        pipe.set_material(tex, roughness=0.8, emissive=0.92, receive_shadow=False)
        glColor3f(0.84, 0.68, 0.40)
        glLineWidth(2.2)
        glBegin(GL_LINE_LOOP)
        for x, y in ((-2.82, -0.98), (2.82, -0.98), (2.82, 0.98), (-2.82, 0.98)):
            glVertex3f(x, sb_y + y, sb_z + 0.12)
        glEnd()
        glColor3f(0.08, 0.15, 0.15)
        _draw_box(-1.38, sb_y - 0.34, sb_z + 0.12, 2.10, 1.14, 0.02)
        glColor3f(0.17, 0.10, 0.11)
        _draw_box(1.38, sb_y - 0.34, sb_z + 0.12, 2.10, 1.14, 0.02)
        glColor3f(0.95, 0.80, 0.42)
        for dy in (-0.12, -0.50):
            _draw_box(0.0, sb_y + dy, sb_z + 0.13, 0.13, 0.13, 0.02)

        # ---- 7. 顶部暖白钢结构屋架、木纹吸音顶棚与球馆矩阵高天棚灯 (Y = 7.6 .. 8.5m) ----
        y_roof = 7.62
        pipe.set_material(
            tex,
            albedo_tex=tex.wood_albedo,
            normal_tex=tex.wood_normal,
            roughness=0.55,
            bump=0.25,
            receive_shadow=False,
        )
        glColor3f(0.92, 0.86, 0.78)
        _draw_box(0.0, y_roof + 0.92, -2.0, 22.8, 0.16, 27.2, uv_scale=0.22)

        pipe.set_material(tex, roughness=0.44, receive_shadow=False)
        for rz in (-13.0, -7.5, -2.0, 3.5, 8.5):
            glColor3f(0.84, 0.82, 0.78)
            _draw_box(0.0, y_roof, rz, 21.2, 0.20, 0.22)
            _draw_box(0.0, y_roof + 0.56, rz, 21.2, 0.15, 0.18)
            glColor3f(0.76, 0.74, 0.70)
            for tx in range(-10, 10, 2):
                _draw_limb((float(tx), y_roof, rz), (float(tx + 1), y_roof + 0.56, rz), 0.042, 0.042, 6)
                _draw_limb((float(tx + 1), y_roof + 0.56, rz), (float(tx + 2), y_roof, rz), 0.042, 0.042, 6)

        # 纵向灯桥与日式高天棚暖白球场灯具 (X = +-4.3m)
        glColor3f(0.68, 0.67, 0.64)
        for lx in (-4.3, 4.3):
            _draw_box(lx, y_roof - 0.16, -2.0, 0.22, 0.14, 21.5)
            for lz in (-9.0, -5.5, -2.0, 1.5, 5.0):
                glColor3f(0.32, 0.34, 0.36)
                _draw_box(lx, y_roof - 0.25, lz, 0.82, 0.08, 1.34)

        pipe.set_material(tex, roughness=0.9, emissive=1.15, receive_shadow=False)
        for lx in (-4.3, 4.3):
            for lz in (-9.0, -5.5, -2.0, 1.5, 5.0):
                glColor3f(1.0, 0.97, 0.90)
                _draw_box(lx, y_roof - 0.30, lz, 0.74, 0.04, 1.24)

    def _draw_architectural_contours(self) -> None:
        if self._contour_list is not None:
            glCallList(self._contour_list)
        else:
            self._build_architectural_contours_geom()

    def _build_architectural_contours_geom(self) -> None:
        """绘制日式动画背景级清晰建筑转角与道具墨褐轮廓线 ('轮廓明确')。"""
        glDisable(GL_LIGHTING)
        line_c = (0.20, 0.17, 0.15, 0.44)
        # 立柱轮廓
        for pz in (-13.0, -7.5, -2.0, 3.5, 8.5):
            for sx in (-10.75, 10.75):
                _draw_box_outline(sx, 4.30, pz, 0.562, 8.60, 0.562, line_c, 1.15)
        # 记分牌与正前方上层两幅巨幅展板外框轮廓
        _draw_box_outline(0.0, self.SB_CENTER_Y, -13.67, 5.97, 2.27, 0.23, (0.16, 0.14, 0.13, 0.68), 1.4)
        for bx in (-6.8, 6.8):
            _draw_box_outline(bx, 6.275, -15.13, 5.45, 1.80, 0.10, (0.18, 0.15, 0.13, 0.56), 1.25)
        # 场边围挡顶盖轮廓
        bh = 0.72
        for x0, x1 in ((-5.0, -2.55), (-2.45, -0.05), (0.05, 2.45), (2.55, 5.0)):
            _draw_box_outline(0.5 * (x0 + x1), bh * 0.5, -8.92, x1 - x0 + 0.02, bh + 0.04, 0.17, line_c, 1.1)
        for z0, z1 in ((-7.8, -4.4), (-4.1, -0.8), (0.8, 4.1), (4.4, 7.6)):
            for sx in (-5.15, 5.15):
                _draw_box_outline(sx, bh * 0.5, 0.5 * (z0 + z1), 0.18, bh + 0.04, z1 - z0 + 0.02, line_c, 1.1)
        # 左右两侧八扇镂空高窗立体窗套轮廓线
        win_cy = 0.5 * (RIGHT_WIN_Y0 + RIGHT_WIN_Y1)
        win_h = RIGHT_WIN_Y1 - RIGHT_WIN_Y0
        for sx in (-11.30, 11.30):
            for z_mid in RIGHT_WIN_Z_CENTERS:
                _draw_box_outline(sx, win_cy, z_mid, 0.35, win_h, RIGHT_WIN_HALF_W * 2.0, (0.18, 0.15, 0.13, 0.52), 1.15)
        glEnable(GL_LIGHTING)

    def _draw_exterior_sunset_sky(self, t_sec: float) -> None:
        """在球馆墙外 23.5m 处绘制 3D 弧形宫崎骏动画水粉夕阳云海天穹，透过镂空透明窗户产生真实头动视差与云流动态。"""
        tex = self._textures
        pipe = self._lighting
        if not tex.sunset_sky_albedo:
            return

        pipe.set_material(
            tex,
            albedo_tex=tex.sunset_sky_albedo,
            roughness=1.0,
            emissive=1.60,
            receive_shadow=False,
        )
        drift = (t_sec * 0.0016) % 1.0  # 极轻柔舒缓的高空云层飘移

        # 高度分段映射: 将宫崎骏饱满积云主峰与金色夕阳 (v = 0.22..0.96) 精准对准透过高窗的平视/仰视视线高度 (Y = 3.2m..11.4m)
        y_bands = (
            (-2.0, 3.2, 0.08, 0.22),
            (3.2, 11.4, 0.22, 0.96),
            (11.4, 25.0, 0.96, 0.99),
        )
        segs = 10
        z_min, z_max = -32.0, 26.0

        # 右侧窗外 (+X): 金色夕阳与巍峨积云主光区 (u: 0.14 .. 0.90)
        glColor4f(1.0, 0.99, 0.95, 1.0)
        for i in range(segs):
            f0, f1 = i / float(segs), (i + 1) / float(segs)
            za = z_min + (z_max - z_min) * f0
            zb = z_min + (z_max - z_min) * f1
            xa = 23.5 - 5.5 * ((2.0 * f0 - 1.0) ** 4)
            xb = 23.5 - 5.5 * ((2.0 * f1 - 1.0) ** 4)
            ua = 0.14 + 0.76 * f0 + drift
            ub = 0.14 + 0.76 * f1 + drift
            for ya, yb, va, vb in y_bands:
                glBegin(GL_QUADS)
                glNormal3f(-1.0, 0.0, 0.0)
                glTexCoord2f(ua, va); glVertex3f(xa, ya, za)
                glTexCoord2f(ub, va); glVertex3f(xb, ya, zb)
                glTexCoord2f(ub, vb); glVertex3f(xb, yb, zb)
                glTexCoord2f(ua, vb); glVertex3f(xa, yb, za)
                glEnd()

        # 左侧窗外 (-X): 被夕阳余晖染成暖杏金色的宫崎骏层叠积云 (u: 0.02 .. 0.56, 避免左右出现双太阳)
        glColor4f(0.97, 0.92, 0.86, 1.0)
        for i in range(segs):
            f0, f1 = i / float(segs), (i + 1) / float(segs)
            za = z_max - (z_max - z_min) * f0
            zb = z_max - (z_max - z_min) * f1
            xa = -23.5 + 5.5 * ((2.0 * f0 - 1.0) ** 4)
            xb = -23.5 + 5.5 * ((2.0 * f1 - 1.0) ** 4)
            ua = 0.02 + 0.54 * f0 - drift * 0.7
            ub = 0.02 + 0.54 * f1 - drift * 0.7
            for ya, yb, va, vb in y_bands:
                glBegin(GL_QUADS)
                glNormal3f(1.0, 0.0, 0.0)
                glTexCoord2f(ua, va); glVertex3f(xa, ya, za)
                glTexCoord2f(ub, va); glVertex3f(xb, ya, zb)
                glTexCoord2f(ub, vb); glVertex3f(xb, yb, zb)
                glTexCoord2f(ua, vb); glVertex3f(xa, yb, za)
                glEnd()

    def _draw_transparent_window_glass(self) -> None:
        """在镂空窗框内绘制高通透真实建筑清玻璃: 保留 ~88% 纯净通透度直视窗外夕阳云朵，叠加玻璃斜向反光亮带与内切折光边。"""
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glDepthMask(GL_FALSE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        win_y0, win_y1 = RIGHT_WIN_Y0 + 0.10, RIGHT_WIN_Y1 - 0.09
        transom_y = RIGHT_WIN_Y0 + 0.68
        pane_offsets = ((-1.97, -1.04), (-0.97, -0.035), (0.035, 0.97), (1.04, 1.97))
        row_spans = ((win_y0, transom_y - 0.03), (transom_y + 0.03, win_y1))

        for side_sign in (-1.0, 1.0):
            xg = side_sign * 11.195
            sun_side = side_sign > 0.0
            base_col = (1.0, 0.93, 0.76, 0.085) if sun_side else (0.94, 0.91, 0.88, 0.105)
            glint_col = (1.0, 0.97, 0.86, 0.165) if sun_side else (0.98, 0.95, 0.90, 0.130)
            glint_sub = (1.0, 0.96, 0.84, 0.095) if sun_side else (0.96, 0.94, 0.90, 0.075)
            rim_col = (1.0, 0.95, 0.82, 0.24) if sun_side else (0.92, 0.90, 0.88, 0.19)

            for z_mid in RIGHT_WIN_Z_CENTERS:
                for p_idx, (dz0, dz1) in enumerate(pane_offsets):
                    za, zb = z_mid + dz0, z_mid + dz1
                    pw = zb - za
                    for ya, yb in row_spans:
                        glColor4f(*base_col)
                        glBegin(GL_QUADS)
                        glVertex3f(xg, ya, za)
                        glVertex3f(xg, ya, zb)
                        glVertex3f(xg, yb, zb)
                        glVertex3f(xg, yb, za)
                        glEnd()

                        shift = (p_idx % 2) * 0.09
                        s0 = za + pw * (0.14 + shift)
                        s1 = za + pw * (0.31 + shift)
                        t0 = za + pw * (0.48 + shift)
                        t1 = za + pw * (0.65 + shift)
                        glColor4f(*glint_col)
                        glBegin(GL_QUADS)
                        glVertex3f(xg, ya, s0)
                        glVertex3f(xg, ya, s1)
                        glVertex3f(xg, yb, t1)
                        glVertex3f(xg, yb, t0)
                        glEnd()

                        u0 = za + pw * (0.36 + shift)
                        u1 = za + pw * (0.43 + shift)
                        v0 = za + pw * (0.70 + shift)
                        v1 = za + pw * (0.77 + shift)
                        if v1 <= zb:
                            glColor4f(*glint_sub)
                            glBegin(GL_QUADS)
                            glVertex3f(xg, ya, u0)
                            glVertex3f(xg, ya, u1)
                            glVertex3f(xg, yb, v1)
                            glVertex3f(xg, yb, v0)
                            glEnd()

                        glColor4f(*rim_col)
                        glLineWidth(1.1)
                        glBegin(GL_LINE_LOOP)
                        glVertex3f(xg, ya + 0.015, za + 0.015)
                        glVertex3f(xg, ya + 0.015, zb - 0.015)
                        glVertex3f(xg, yb - 0.015, zb - 0.015)
                        glVertex3f(xg, yb - 0.015, za + 0.015)
                        glEnd()

        glDepthMask(GL_TRUE)
        glEnable(GL_FOG)
        glEnable(GL_LIGHTING)

    def _draw_volumetric_sunbeams(
        self,
        pose: CourtCameraPose,
        snap: MatchSnapshot,
        t_sec: float,
        *,
        shuttle_active: bool = False,
    ) -> None:
        """太阳从右侧磨砂高窗射入场内的轻微丁达尔效应，以及羽毛球穿过丁达尔光束时的实时空气暗影效果。"""
        s_pos = snap.shuttle_pos if shuttle_active else (0.0, -10.0, 0.0)
        beam_w = sunbeam_intensity_at(s_pos) if shuttle_active else 0.0

        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glDepthMask(GL_FALSE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        has_shader = self._lighting.bind_tyndall_shader(pose, s_pos, beam_w)
        rx, ry, rz = -float(SUN_DIR[0]), -float(SUN_DIR[1]), -float(SUN_DIR[2])

        # 1. 从右侧四扇高窗 (+X=10.98) 向左下方斜射入球馆的轻微朦胧丁达尔暖阳光幕
        for idx, z_mid in enumerate(RIGHT_WIN_Z_CENTERS):
            breathe = 0.94 + 0.06 * math.sin(t_sec * 0.65 + idx * 1.2)
            base_alpha = 0.042 * breathe  # 柔和克制又清晰可见的轻微丁达尔薄雾感
            zw = 3.70

            for y_orig, layer_w in ((7.02, 1.0), (6.05, 0.86), (5.05, 0.72)):
                x_top = 10.98
                y_bot = 0.14
                travel = (y_orig - y_bot) / max(-ry, 0.15)
                x_bot = x_top + rx * travel
                z_bot_shift = rz * travel

                glColor4f(1.0, 0.90, 0.66, base_alpha * layer_w)
                glBegin(GL_QUADS)
                glTexCoord2f(0.0, 0.0); glVertex3f(x_top, y_orig, z_mid - zw * 0.46)
                glTexCoord2f(1.0, 0.0); glVertex3f(x_top, y_orig, z_mid + zw * 0.46)
                glTexCoord2f(1.0, 1.0); glVertex3f(x_bot, y_bot, z_mid + zw * 0.52 + z_bot_shift)
                glTexCoord2f(0.0, 1.0); glVertex3f(x_bot, y_bot, z_mid - zw * 0.52 + z_bot_shift)
                glEnd()

        # 2. 当羽毛球飞过右侧丁达尔光束走廊时: 沿光线背光侧 (-SUN_DIR) 实时拉出体积遮挡暗影束与丁达尔掠射金边
        if has_shader and shuttle_active and beam_w > 0.02:
            self._lighting.set_tyndall_mode(1.0)
            sx, sy, sz = s_pos
            ray = np.array([rx, ry, rz], dtype=np.float32)
            cam_vec = np.array(pose.cam_pos_m, dtype=np.float32) - np.array([sx, sy, sz], dtype=np.float32)
            cross_axis = np.cross(ray, cam_vec)
            c_norm = float(np.linalg.norm(cross_axis))
            if c_norm < 1e-5:
                cross_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            else:
                cross_axis = cross_axis / c_norm

            # 阴影束长度精确延伸至地面落影处或最大 3.74m
            max_ground_len = (sy - 0.02) / max(-ry, 0.12)
            reach_m = max(0.12, min(3.74, max_ground_len))
            u_end = min(1.0, (reach_m + 0.06) / 3.80)
            half_w = 0.30

            p0 = np.array([sx, sy, sz], dtype=np.float32) - ray * 0.06
            p1 = np.array([sx, sy, sz], dtype=np.float32) + ray * reach_m
            off = cross_axis * half_w

            glColor4f(1.0, 1.0, 1.0, 1.0)
            glBegin(GL_QUADS)
            glTexCoord2f(0.0, -1.0); glVertex3f(*(p0 - off))
            glTexCoord2f(0.0, 1.0);  glVertex3f(*(p0 + off))
            glTexCoord2f(u_end, 1.0);  glVertex3f(*(p1 + off))
            glTexCoord2f(u_end, -1.0); glVertex3f(*(p1 - off))
            glEnd()

        if has_shader:
            GL.glUseProgram(0)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_TRUE)
        glEnable(GL_FOG)
        glEnable(GL_LIGHTING)

    def _draw_front_scoreboard(self, snap):
        self.set_opponent_name(snap.opponent_name)
        y, z = self.SB_CENTER_Y, -13.50
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self._sb_label_tex)
        glColor4f(1, 1, 1, 1)
        glBegin(GL_QUADS)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            glTexCoord2f(u, v)
            glVertex3f((u - 0.5) * 5.44, y + 0.28 + v * 0.68, z)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, 0)

        segments = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
        bars = (
            ("a", 0, 0.39), ("b", 0.24, 0.195), ("c", 0.24, -0.195),
            ("d", 0, -0.39), ("e", -0.24, -0.195), ("f", -0.24, 0.195), ("g", 0, 0),
        )
        for score, x, games, color in (
            (snap.player_score, -1.72, snap.player_games, (0.44, 0.92, 0.68)),
            (snap.opponent_score, 0.98, snap.opponent_games, (0.96, 0.48, 0.44)),
        ):
            glColor3f(*color)
            for column, digit in enumerate(f"{score:02d}"):
                for segment, dx, dy in bars:
                    if segment in segments[int(digit)]:
                        width, height = (0.48, 0.09) if dx == 0 else (0.09, 0.34)
                        _draw_box(x + column * 0.74 + dx, y - 0.28 + dy, z, width, height, 0.02)
            for index in range(2):
                glColor3f(*(color if index < games else (0.18, 0.24, 0.25)))
                _draw_box(x + 0.10 + index * 0.34, y - 0.80, z, 0.24, 0.09, 0.02)
        glColor3f(0.96, 0.80, 0.36)
        _draw_box(-2.32 if snap.server == "player" else 2.32, y - 0.28, z, 0.18, 0.24, 0.03)
        glEnable(GL_FOG)
        glEnable(GL_LIGHTING)

    def _draw_portal_anchor(self, pose: CourtCameraPose) -> None:
        """在虚拟视窗平面两侧立一对日式木金配色边线距离标杆。"""
        _, _, wz = pose.win_center_m
        for sx in (-3.45, 3.45):
            glColor3f(0.24, 0.38, 0.36)
            _draw_cylinder_y(sx, 0.0, 0.52, wz, 0.025, 0.022, segs=10)
            glColor3f(0.88, 0.72, 0.38)
            _draw_sphere(sx, 0.54, wz, 0.035, 0.035, 0.035, stacks=6, slices=10)

    def _draw_hit_zone(self, pose: CourtCameraPose, snap: MatchSnapshot, t_sec: float) -> None:
        """在玩家半场地面绘制与日式球场柔和协调的动态有效击球区 (暖玉青/琥珀金)。"""
        z0, z1 = snap.hit_zone_range
        zone_edge = SINGLES_HALF_W - 0.03
        x0 = max(-zone_edge, snap.hit_x_range[0])
        x1 = min(zone_edge, snap.hit_x_range[1])
        px, pz = snap.player_pos_m
        y_z = 0.0042
        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)

        glColor4f(0.95, 0.90, 0.72, 0.032)
        glBegin(GL_QUADS)
        glVertex3f(-zone_edge, y_z, z0)
        glVertex3f(-zone_edge, y_z, z1)
        glVertex3f(zone_edge, y_z, z1)
        glVertex3f(zone_edge, y_z, z0)
        glEnd()

        glColor4f(0.96, 0.88, 0.66, 0.30)
        glLineWidth(1.2)
        glBegin(GL_LINES)
        for sz in (z0, z1):
            for seg in range(-5, 5):
                xa = seg * 0.50 + 0.06
                xb = xa + 0.30
                glVertex3f(xa, y_z + 0.0005, sz)
                glVertex3f(xb, y_z + 0.0005, sz)
        glEnd()

        if snap.in_hit_zone:
            pulse = 0.5 + 0.5 * math.sin(t_sec * 15.0)
            fill_a = 0.12 + 0.09 * pulse
            glColor4f(0.98, 0.88, 0.52, fill_a)
            glBegin(GL_QUADS)
            glVertex3f(x0, y_z + 0.001, z0)
            glVertex3f(x0, y_z + 0.001, z1)
            glVertex3f(x1, y_z + 0.001, z1)
            glVertex3f(x1, y_z + 0.001, z0)
            glEnd()

            glColor4f(1.0, 0.92, 0.58, 0.76 + 0.20 * pulse)
            glLineWidth(2.6)
            glBegin(GL_LINE_LOOP)
            glVertex3f(x0, y_z + 0.0015, z0)
            glVertex3f(x0, y_z + 0.0015, z1)
            glVertex3f(x1, y_z + 0.0015, z1)
            glVertex3f(x1, y_z + 0.0015, z0)
            glEnd()
        else:
            glColor4f(0.88, 0.95, 0.86, 0.055)
            glBegin(GL_QUADS)
            glVertex3f(x0, y_z + 0.001, z0)
            glVertex3f(x0, y_z + 0.001, z1)
            glVertex3f(x1, y_z + 0.001, z1)
            glVertex3f(x1, y_z + 0.001, z0)
            glEnd()

            glColor4f(0.95, 0.92, 0.76, 0.58)
            glLineWidth(1.9)
            c_len = min(0.46, (x1 - x0) * 0.25, (z1 - z0) * 0.25)
            glBegin(GL_LINES)
            for sx, dx in ((x0, c_len), (x1, -c_len)):
                for sz, dz in ((z0, c_len), (z1, -c_len)):
                    glVertex3f(sx, y_z + 0.0015, sz)
                    glVertex3f(sx + dx, y_z + 0.0015, sz)
                    glVertex3f(sx, y_z + 0.0015, sz)
                    glVertex3f(sx, y_z + 0.0015, sz + dz)
            glEnd()

        glColor4f(0.96, 0.88, 0.64, 0.64)
        glLineWidth(1.8)
        glBegin(GL_LINE_LOOP)
        for i in range(24):
            ang = 2.0 * math.pi * i / 24
            glVertex3f(px + 0.26 * math.cos(ang), y_z + 0.002, pz + 0.26 * math.sin(ang))
        glEnd()

        glDepthMask(GL_TRUE)
        glEnable(GL_LIGHTING)

    @staticmethod
    def _draw_movement_bounds(pose: CourtCameraPose) -> None:
        at_x, at_z = pose.at_bound_xy
        if not (at_x or at_z):
            return

        px, pz = pose.player_pos_m
        y = 0.0067
        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)
        glColor4f(0.96, 0.68, 0.28, 0.86)
        glLineWidth(3.0)
        glBegin(GL_LINES)
        if at_x:
            bx = -PLAYER_MAX_X_M if px < 0 else PLAYER_MAX_X_M
            glVertex3f(bx, y, PLAYER_MIN_Z_M)
            glVertex3f(bx, y, PLAYER_MAX_Z_M)
        if at_z:
            bz = PLAYER_MIN_Z_M if pz <= (PLAYER_MIN_Z_M + 0.05) else PLAYER_MAX_Z_M
            glVertex3f(-PLAYER_MAX_X_M, y, bz)
            glVertex3f(PLAYER_MAX_X_M, y, bz)
        glEnd()
        glDepthMask(GL_TRUE)
        glEnable(GL_LIGHTING)

    def _draw_landing_mark(self, snap: MatchSnapshot, t_sec: float) -> None:
        """绘制羽毛球落点 IN (若草翠绿) / OUT (茜朱红) 柔和双环标记。"""
        mark = snap.landing_mark
        if mark is None:
            return
        lx, lz = mark.pos
        pulse = 0.5 + 0.5 * math.sin(t_sec * 12.0)
        r_in = 0.14 + 0.04 * pulse
        r_out = 0.24 + 0.06 * pulse

        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)
        if mark.is_in:
            col_fill = (0.36, 0.92, 0.62, 0.44)
            col_ring = (0.72, 0.98, 0.80, 0.92)
        else:
            col_fill = (0.94, 0.34, 0.30, 0.48)
            col_ring = (0.99, 0.62, 0.52, 0.95)

        glColor4f(*col_fill)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(lx, 0.008, lz)
        for i in range(25):
            a = 2.0 * math.pi * i / 24
            glVertex3f(lx + r_in * math.cos(a), 0.008, lz + r_in * math.sin(a))
        glEnd()

        glColor4f(*col_ring)
        glLineWidth(2.4)
        glBegin(GL_LINE_LOOP)
        for i in range(28):
            a = 2.0 * math.pi * i / 28
            glVertex3f(lx + r_out * math.cos(a), 0.009, lz + r_out * math.sin(a))
        glEnd()
        glDepthMask(GL_TRUE)
        glEnable(GL_LIGHTING)

    @staticmethod
    def _eval_opp_racket_kinematics(
        u_swing: Optional[float],
        style: str,
        run_blend: float,
        run_phase: float,
        t_sec: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """计算对手右手持拍点在角色局部空间的 (hx, hy, hz) 与球拍欧拉角 (pitch_x, yaw_y, roll_z)。"""
        s1 = math.sin(run_phase)
        bob = 0.016 * math.sin(t_sec * 3.4) * (1.0 - run_blend)
        base_hx = -0.28 - 0.03 * s1 * run_blend
        base_hy = 1.02 + bob + 0.075 * s1 * run_blend
        base_hz = 0.16 + 0.11 * s1 * run_blend
        base_pitch = 30.0 - 26.0 * s1 * run_blend
        base_yaw = 24.0
        base_roll = -20.0 + 8.0 * s1 * run_blend

        if u_swing is None:
            if style == "serve_ready":
                hold_w = max(0.0, 1.0 - run_blend)
                hx = base_hx * run_blend + (-0.28) * hold_w
                hy = base_hy * run_blend + (1.04 + bob) * hold_w
                hz = base_hz * run_blend + 0.18 * hold_w
                pitch = base_pitch * run_blend + 28.0 * hold_w
                yaw = base_yaw * run_blend + 22.0 * hold_w
                roll = base_roll * run_blend + (-18.0) * hold_w
                return (hx, hy, hz), (pitch, yaw, roll)
            return (base_hx, base_hy, base_hz), (base_pitch, base_yaw, base_roll)

        u = max(0.0, min(1.0, u_swing))
        if style == "serve":
            if u < 0.22:
                k = math.sin((u / 0.22) * (math.pi * 0.5))
                hx = -0.28 + (-0.35 + 0.28) * k
                hy = 1.04 + (1.16 - 1.04) * k
                hz = 0.18 + (0.02 - 0.18) * k
                pitch = 28.0 + (-18.0 - 28.0) * k
                yaw = 22.0 + (12.0 - 22.0) * k
                roll = -18.0 + (12.0 + 18.0) * k
            elif u < 0.54:
                k = math.sin(((u - 0.22) / 0.32) * (math.pi * 0.5))
                hx = -0.35 + (-0.34 + 0.35) * k
                hy = 1.16 + (1.48 - 1.16) * k
                hz = 0.02 + (-0.14 - 0.02) * k
                pitch = -18.0 + (-76.0 + 18.0) * k
                yaw = 12.0 + (8.0 - 12.0) * k
                roll = 12.0 + (30.0 - 12.0) * k
            elif u < 0.66:
                k = (u - 0.54) / 0.12
                ease = k * k * (3.0 - 2.0 * k)
                hx = -0.34 + (-0.20 + 0.34) * ease
                hy = 1.48 + (1.44 - 1.48) * ease
                hz = -0.14 + (0.22 + 0.14) * ease
                pitch = -76.0 + (22.0 + 76.0) * ease
                yaw = 8.0 + (22.0 - 8.0) * ease
                roll = 30.0 + (-14.0 - 30.0) * ease
            elif u < 0.74:
                k = (u - 0.66) / 0.08
                ease = 1.0 - (1.0 - k) ** 2
                hx = -0.20 + (-0.14 + 0.20) * ease
                hy = 1.44 + (1.08 - 1.44) * ease
                hz = 0.22 + (0.34 - 0.22) * ease
                pitch = 22.0 + (86.0 - 22.0) * ease
                yaw = 22.0 + (36.0 - 22.0) * ease
                roll = -14.0 + (-44.0 + 14.0) * ease
            else:
                k = (u - 0.74) / 0.26
                rem = 1.0 - k
                hx = -0.14 * rem + base_hx * k
                hy = 1.08 * rem + base_hy * k
                hz = 0.34 * rem + base_hz * k
                pitch = 86.0 * rem + base_pitch * k
                yaw = 36.0 * rem + base_yaw * k
                roll = -44.0 * rem + base_roll * k
            return (hx, hy, hz), (pitch, yaw, roll)

        top_y = 1.58 if style == "smash" else 1.18
        cock_pitch = -82.0 if style == "smash" else -64.0
        whip_pitch = 122.0 if style == "smash" else 108.0
        cock_roll = 36.0
        whip_roll = -46.0

        if u < 0.30:
            k = math.sin((u / 0.30) * (math.pi * 0.5))
            hx = base_hx + (-0.37 - base_hx) * k
            hy = base_hy + (top_y - base_hy) * k
            hz = base_hz + (-0.06 - base_hz) * k
            pitch = base_pitch + (cock_pitch - base_pitch) * k
            yaw = base_yaw - 18.0 * k
            roll = base_roll + (cock_roll - base_roll) * k
        elif u < 0.66:
            k = (u - 0.30) / 0.36
            ease = 1.0 - (1.0 - k) ** 2
            hx = -0.37 + 0.21 * ease
            hy = top_y + (0.94 - top_y) * ease
            hz = -0.06 + 0.36 * ease
            pitch = cock_pitch + (whip_pitch - cock_pitch) * ease
            yaw = 6.0 + 32.0 * ease
            roll = cock_roll + (whip_roll - cock_roll) * ease
        else:
            k = (u - 0.66) / 0.34
            rem = 1.0 - k
            hx = -0.16 * rem + base_hx * k
            hy = 0.94 * rem + base_hy * k
            hz = 0.30 * rem + base_hz * k
            pitch = whip_pitch * rem + base_pitch * k
            yaw = 38.0 * rem + base_yaw * k
            roll = whip_roll * rem + base_roll * k

        return (hx, hy, hz), (pitch, yaw, roll)

    @staticmethod
    def _local_racket_point(
        hand_xyz: Tuple[float, float, float],
        rot_pyr: Tuple[float, float, float],
        racket_y: float,
    ) -> Tuple[float, float, float]:
        pitch, yaw, roll = [math.radians(a) for a in rot_pyr]
        y1 = racket_y * math.cos(pitch)
        z1 = racket_y * math.sin(pitch)
        x2 = -y1 * math.sin(roll)
        y2 = y1 * math.cos(roll)
        return (hand_xyz[0] + x2, hand_xyz[1] + y2, hand_xyz[2] + z1)

    def _draw_opponent(
        self,
        pose: CourtCameraPose,
        snap: MatchSnapshot,
        live2d_tex: Optional[int],
        t_sec: float,
        vrm: Optional[VrmOpponentRenderer] = None,
        *,
        shadow_pass: bool = False,
        reflection_pass: bool = False,
        sun_eye_dir: Tuple[float, float, float] = (0.45, 0.78, 0.42),
    ) -> None:
        """渲染对手角色、实时动态投影与挥拍流光。"""
        ox, oz = snap.opponent_pos
        s_close = max(0.0, min(1.0, snap.closeup_blend))
        rb = snap.opponent_run_blend * (1.0 - s_close)
        rp = snap.opponent_run_phase
        vx, vz = snap.opponent_vel
        jump_y = snap.opponent_jump_y * (1.0 - s_close)
        stride_bounce_y = 0.058 * rb * abs(math.sin(rp))
        lift_y = stride_bounce_y + jump_y

        if vrm is None and not live2d_tex:
            self._draw_opponent_player_fallback(
                ox, oz, lift_y, rb, rp, snap.opponent_swing_phase,
                snap.opponent_swing_style, t_sec,
                snap.point_anim_time if snap.opponent_mood == "furious" else None,
                shadow_pass=shadow_pass,
            )
            return

        # 1. 足底柔和接触环境光遮蔽 (Contact AO) + 跑动蹬地涟漪 (方向长影由 2048 实时阴影贴图精确随动投射!)
        if not shadow_pass and not reflection_pass:
            contact_ao = max(0.0, 1.0 - lift_y * 2.2)
            glDisable(GL_LIGHTING)
            glDepthMask(GL_FALSE)
            if contact_ao > 0.02:
                for ring_r, ring_a in ((0.20, 0.22 * contact_ao), (0.34, 0.09 * contact_ao)):
                    glColor4f(0.05, 0.13, 0.11, ring_a)
                    glBegin(GL_TRIANGLE_FAN)
                    glVertex3f(ox, 0.0055, oz)
                    for i in range(21):
                        a = 2.0 * math.pi * i / 20
                        glVertex3f(ox + ring_r * math.cos(a), 0.0055, oz + ring_r * 0.65 * math.sin(a))
                    glEnd()

            if rb > 0.22:
                step_pulse = 1.0 - abs(math.sin(rp))
                foot_side = -0.12 if math.sin(rp) >= 0.0 else 0.12
                r_step = 0.12 + 0.16 * step_pulse
                glColor4f(0.96, 0.88, 0.64, 0.34 * rb * (1.0 - step_pulse * 0.6))
                glLineWidth(1.6)
                glBegin(GL_LINE_LOOP)
                for i in range(18):
                    a = 2.0 * math.pi * i / 18
                    glVertex3f(ox + foot_side + r_step * math.cos(a), 0.008, oz + r_step * 0.65 * math.sin(a))
                glEnd()
            glDepthMask(GL_TRUE)

        cam_x, _, cam_z = pose.cam_pos_m
        yaw_to_cam = math.degrees(math.atan2(cam_x - ox, max(0.35, cam_z - oz)))
        yaw_clamped = max(-20.0, min(20.0, yaw_to_cam)) * (1.0 - s_close)

        bank_roll = max(-7.5, min(7.5, -vx * 1.9)) * rb
        fwd_pitch = (6.0 * rb) + max(-4.5, min(4.5, vz * 1.3)) * rb

        glPushMatrix()
        glTranslatef(ox, lift_y, oz)
        glRotatef(yaw_clamped, 0.0, 1.0, 0.0)
        glRotatef(bank_roll, 0.0, 0.0, 1.0)
        glRotatef(fwd_pitch, 1.0, 0.0, 0.0)
        sw = snap.opponent_swing_phase
        u_sw = (1.0 - sw) if sw > 0.005 else None
        hand, rotation = self._eval_opp_racket_kinematics(u_sw, snap.opponent_swing_style, rb, rp, t_sec)

        if vrm is not None:
            grip = self._local_racket_point(hand, rotation, 0.085)
            sx, sy, sz = snap.shuttle_pos
            toss = (sx - ox, sy - lift_y - 0.035, sz - oz)
            vrm.draw(
                snap, t_sec, grip, toss, (yaw_clamped, bank_roll, fwd_pitch),
                shadow_pass=shadow_pass,
                sun_eye_dir=sun_eye_dir,
                draw_outline=(not shadow_pass and not reflection_pass),
            )
        else:
            if shadow_pass:
                # Live2D 立绘阴影通道沿阳光水平方位旋转，在地面投下清晰的人物与迈步双腿剪影
                sun_yaw = math.degrees(math.atan2(float(SUN_DIR[0]), float(SUN_DIR[2]))) - yaw_clamped
                glPushMatrix()
                glRotatef(sun_yaw, 0.0, 1.0, 0.0)
                self._draw_live2d_billboard(live2d_tex, rb, rp, vx, shadow_pass=True)
                glPopMatrix()
            else:
                self._draw_live2d_billboard(live2d_tex, rb, rp, vx, shadow_pass=False)

        vrm_result = vrm is not None and snap.phase in ("POINT_ZOOM", "GAME_RESULT")
        if s_close < 0.26 and snap.phase != "LOBBY" and snap.opponent_mood != "furious" and not vrm_result:
            hx, hy, hz = hand
            r_pitch, r_yaw, r_roll = rotation

            is_srv = snap.opponent_swing_style == "serve"
            arc_lo, arc_hi, arc_mid, arc_span = (0.50, 0.78, 0.65, 0.16) if is_srv else (0.14, 0.76, 0.45, 0.38)
            if not shadow_pass and u_sw is not None and arc_lo <= u_sw <= arc_hi:
                glDisable(GL_LIGHTING)
                glDepthMask(GL_FALSE)
                u_start = max(arc_lo - 0.04, u_sw - (0.16 if is_srv else 0.25))
                steps_arc = 10
                glBegin(GL_QUAD_STRIP)
                for k_i in range(steps_arc + 1):
                    frac = k_i / float(steps_arc)
                    uk = u_start + (u_sw - u_start) * frac
                    h_k, rot_k = self._eval_opp_racket_kinematics(
                        uk, snap.opponent_swing_style, rb, rp, t_sec
                    )
                    p_inner = self._local_racket_point(h_k, rot_k, 0.34)
                    p_outer = self._local_racket_point(h_k, rot_k, 0.62)
                    a_arc = 0.56 * (frac * frac) * max(0.0, 1.0 - abs(u_sw - arc_mid) / arc_span)
                    glColor4f(1.0, 0.86, 0.42, max(0.0, a_arc))
                    glVertex3f(*p_outer)
                    glColor4f(0.98, 0.96, 0.84, max(0.0, a_arc * 0.45))
                    glVertex3f(*p_inner)
                glEnd()
                glDepthMask(GL_TRUE)

            if not shadow_pass:
                glEnable(GL_FOG)
                glEnable(GL_LIGHTING)
            glPushMatrix()
            glTranslatef(hx, hy - 0.30 * s_close, hz)
            glRotatef(r_roll, 0.0, 0.0, 1.0)
            glRotatef(r_pitch, 1.0, 0.0, 0.0)
            glRotatef(r_yaw, 0.0, 1.0, 0.0)
            glScalef(0.94, 0.94, 0.94)
            _draw_racket(
                frame_color=(0.88, 0.42, 0.22),
                grip_color=(0.95, 0.93, 0.88),
                shadow_only=shadow_pass,
            )
            glPopMatrix()
        elif not shadow_pass:
            glEnable(GL_FOG)
            glEnable(GL_LIGHTING)

        glPopMatrix()

    @staticmethod
    def _draw_live2d_billboard(
        live2d_tex: int, rb: float, rp: float, vx: float, *, shadow_pass: bool = False
    ) -> None:
        char_h = 1.94
        y_foot = -0.04
        half_w = char_h * (1024.0 / 1280.0) * 0.5
        v_hip = 0.348
        u_split = 0.50
        y_hip = y_foot + char_h * v_hip
        x_split = -half_w + (2.0 * half_w) * u_split

        glDisable(GL_FOG)
        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, live2d_tex)
        if not shadow_pass:
            glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_ALPHA_TEST)
        glAlphaFunc(GL_GREATER, 0.22 if shadow_pass else 0.012)

        def _emit_body(tint_rgba: Tuple[float, float, float, float], z_bias: float = 0.0) -> None:
            glColor4f(*tint_rgba)
            if rb > 0.01:
                tuck_v = min(1.0, v_hip + 0.022)
                tuck_y = char_h * 0.022
                leg_len = y_hip - y_foot
                s_r = math.sin(rp)
                s_l = -s_r

                glPushMatrix()
                glTranslatef(0.0, y_hip + 0.055 * max(0.0, s_r) * rb, -0.01 + z_bias)
                glRotatef(35.0 * s_r * rb, 1.0, 0.0, 0.0)
                glRotatef(max(-9.0, min(9.0, -vx * 2.1)) * max(0.0, s_r) * rb, 0.0, 0.0, 1.0)
                glBegin(GL_QUADS)
                glNormal3f(0.0, 0.0, 1.0)
                glTexCoord2f(0.0, 0.0); glVertex3f(-half_w, -leg_len, 0.0)
                glTexCoord2f(u_split, 0.0); glVertex3f(x_split, -leg_len, 0.0)
                glTexCoord2f(u_split, tuck_v); glVertex3f(x_split, tuck_y, 0.0)
                glTexCoord2f(0.0, tuck_v); glVertex3f(-half_w, tuck_y, 0.0)
                glEnd()
                glPopMatrix()

                glPushMatrix()
                glTranslatef(0.0, y_hip + 0.055 * max(0.0, s_l) * rb, -0.01 + z_bias)
                glRotatef(35.0 * s_l * rb, 1.0, 0.0, 0.0)
                glRotatef(max(-9.0, min(9.0, -vx * 2.1)) * max(0.0, s_l) * rb, 0.0, 0.0, 1.0)
                glBegin(GL_QUADS)
                glNormal3f(0.0, 0.0, 1.0)
                glTexCoord2f(u_split, 0.0); glVertex3f(x_split, -leg_len, 0.0)
                glTexCoord2f(1.0, 0.0); glVertex3f(half_w, -leg_len, 0.0)
                glTexCoord2f(1.0, tuck_v); glVertex3f(half_w, tuck_y, 0.0)
                glTexCoord2f(u_split, tuck_v); glVertex3f(x_split, tuck_y, 0.0)
                glEnd()
                glPopMatrix()

                glBegin(GL_QUADS)
                glNormal3f(0.0, 0.0, 1.0)
                glTexCoord2f(0.0, v_hip); glVertex3f(-half_w, y_hip, 0.008 + z_bias)
                glTexCoord2f(1.0, v_hip); glVertex3f(half_w, y_hip, 0.008 + z_bias)
                glTexCoord2f(1.0, 1.0); glVertex3f(half_w, y_foot + char_h, 0.008 + z_bias)
                glTexCoord2f(0.0, 1.0); glVertex3f(-half_w, y_foot + char_h, 0.008 + z_bias)
                glEnd()
            else:
                glBegin(GL_QUADS)
                glNormal3f(0.0, 0.0, 1.0)
                glTexCoord2f(0.0, 0.0); glVertex3f(-half_w, y_foot, z_bias)
                glTexCoord2f(1.0, 0.0); glVertex3f(half_w, y_foot, z_bias)
                glTexCoord2f(1.0, 1.0); glVertex3f(half_w, y_foot + char_h, z_bias)
                glTexCoord2f(0.0, 1.0); glVertex3f(-half_w, y_foot + char_h, z_bias)
                glEnd()

        if shadow_pass:
            _emit_body((1.0, 1.0, 1.0, 1.0))
        else:
            # 融合日式球馆午后暖阳色调 (微暖奶油光感, 自然融入背景)
            _emit_body((1.0, 0.985, 0.955, 1.0), 0.0)

        glDisable(GL_ALPHA_TEST)
        if not shadow_pass:
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glEnable(GL_LIGHTING)
        glBindTexture(GL_TEXTURE_2D, 0)
        glDisable(GL_TEXTURE_2D)

    def _draw_opponent_player_fallback(
        self,
        ox: float,
        oz: float,
        lift_y: float,
        run_blend: float,
        run_phase: float,
        swing_phase: float,
        swing_style: str,
        t_sec: float,
        body_hit_time: Optional[float] = None,
        *,
        shadow_pass: bool = False,
    ) -> None:
        if not shadow_pass:
            glEnable(GL_LIGHTING)

        skin = (0.95, 0.80, 0.68)
        chest_y = 1.36 + lift_y
        glColor3f(0.18, 0.22, 0.30)
        _draw_box(ox, 0.88 + lift_y, oz, 0.34, 0.18, 0.20)
        glColor3f(0.82, 0.24, 0.22)
        _draw_cylinder_y(ox, 0.95 + lift_y, chest_y + 0.06, oz + 0.02, 0.16, 0.19, segs=14)
        glColor3f(*skin)
        _draw_sphere(ox, chest_y + 0.26, oz + 0.06, 0.105, 0.125, 0.112, stacks=10, slices=16)

        for sx, ph_sign in ((-0.16, 1.0), (0.16, -1.0)):
            glColor3f(*skin)
            stride_z = 0.24 * math.sin(run_phase) * ph_sign * run_blend
            foot_y = 0.06 + 0.08 * max(0.0, math.sin(run_phase) * ph_sign) * run_blend
            _draw_limb((ox + sx, 0.82 + lift_y, oz), (ox + sx * 1.15, foot_y, oz + stride_z), 0.062, 0.045)

        if body_hit_time is not None:
            recoil, beat = body_hit_motion(body_hit_time)
            for side in (-1, 1):
                elbow = (ox + side * 0.32, chest_y - 0.14, oz + 0.04)
                fist = (ox + side * 0.21, chest_y + 0.17 + 0.12 * recoil + side * 0.17 * beat, oz + 0.22)
                _draw_limb((ox + side * 0.15, chest_y, oz), elbow, 0.06, 0.05)
                _draw_limb(elbow, fist, 0.05, 0.04)
                _draw_sphere(*fist, 0.065, 0.07, 0.06)
            return

        u_sw = (1.0 - swing_phase) if swing_phase > 0.005 else None
        (hx, hy, hz), (r_pitch, r_yaw, r_roll) = self._eval_opp_racket_kinematics(
            u_sw, swing_style, run_blend, run_phase, t_sec
        )
        glPushMatrix()
        glTranslatef(ox + hx, hy + lift_y, oz + hz)
        glRotatef(r_roll, 0.0, 0.0, 1.0)
        glRotatef(r_pitch, 1.0, 0.0, 0.0)
        glRotatef(r_yaw, 0.0, 1.0, 0.0)
        _draw_racket(frame_color=(0.88, 0.44, 0.22), grip_color=(0.95, 0.94, 0.90), shadow_only=shadow_pass)
        glPopMatrix()

    def _draw_shuttle_body_only(
        self, snap: MatchSnapshot, highlight_hittable_shuttle: bool, *, shadow_only: bool = False
    ) -> None:
        sx, sy, sz = snap.shuttle_pos
        vx, vy, vz = snap.shuttle_vel
        horiz = math.hypot(vx, vz)
        if horiz > 1e-3 or abs(vy) > 1e-3:
            yaw = math.degrees(math.atan2(vx, vz))
            pitch = -math.degrees(math.atan2(vy, max(1e-4, horiz)))
        else:
            yaw, pitch = 0.0, -12.0

        glPushMatrix()
        glTranslatef(sx, sy, sz)
        glRotatef(yaw, 0.0, 1.0, 0.0)
        glRotatef(pitch, 1.0, 0.0, 0.0)
        glScalef(1.05, 1.05, 1.05)
        highlighted = (
            highlight_hittable_shuttle and snap.in_hit_zone
            and snap.phase in ("PLAYER_SERVE", "RALLY_TO_PLAYER")
        )
        draw_shuttlecock(highlighted=highlighted, shadow_only=shadow_only)
        glPopMatrix()

    def _draw_shuttle_and_trail(self, snap: MatchSnapshot, highlight_hittable_shuttle: bool) -> None:
        """渲染比赛中的 3D 羽毛球、地面垂直落点微环以及柔和暖白风切轨迹。"""
        if not snap.shuttle_visible:
            return

        sx, sy, sz = snap.shuttle_pos
        vx, vy, vz = snap.shuttle_vel

        # 1. 三维羽毛球柔和暖白-玉青飞行风切轨迹 (仅使用 glColor4f 保持单测 glColor3f 顺序不变)
        trail = snap.shuttle_trail
        if len(trail) >= 2:
            glDisable(GL_LIGHTING)
            glDepthMask(GL_FALSE)
            n = len(trail)
            for i in range(1, n):
                frac = i / float(n)
                alpha = 0.62 * (frac * frac)
                glColor4f(0.88 + 0.12 * frac, 0.94, 0.88, alpha)
                glLineWidth(max(1.2, 4.0 * frac))
                glBegin(GL_LINES)
                glVertex3f(*trail[i - 1])
                glVertex3f(*trail[i])
                glEnd()
            glDepthMask(GL_TRUE)
            glEnable(GL_LIGHTING)

        # 2. 正下方深度定位辅助轻影 (真实斜向光影已由 2048 实时阴影贴图随球飞行投射)
        shadow_scale = max(0.45, min(1.15, 1.15 - sy * 0.16))
        shadow_r = 0.088 * shadow_scale
        shadow_a = max(0.10, min(0.32, 0.32 - sy * 0.05))
        glDisable(GL_LIGHTING)
        glDepthMask(GL_FALSE)
        glColor4f(0.04, 0.12, 0.09, shadow_a)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(sx, 0.007, sz)
        for i in range(17):
            a = 2.0 * math.pi * i / 16
            glVertex3f(sx + shadow_r * math.cos(a), 0.007, sz + shadow_r * math.sin(a))
        glEnd()
        glDepthMask(GL_TRUE)
        glEnable(GL_LIGHTING)

        # 3. 羽毛球本体朝瞬时飞行方向旋转
        horiz = math.hypot(vx, vz)
        if horiz > 1e-3 or abs(vy) > 1e-3:
            yaw = math.degrees(math.atan2(vx, vz))
            pitch = -math.degrees(math.atan2(vy, max(1e-4, horiz)))
        else:
            yaw, pitch = 0.0, -12.0

        glPushMatrix()
        glTranslatef(sx, sy, sz)
        glRotatef(yaw, 0.0, 1.0, 0.0)
        glRotatef(pitch, 1.0, 0.0, 0.0)
        glScalef(1.05, 1.05, 1.05)
        highlighted = (
            highlight_hittable_shuttle and snap.in_hit_zone
            and snap.phase in ("PLAYER_SERVE", "RALLY_TO_PLAYER")
        )
        draw_shuttlecock(highlighted=highlighted)
        glPopMatrix()
