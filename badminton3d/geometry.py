"""裸眼3D (头部耦合离轴透视) 空间几何计算与玩家球场内移动边界映射。"""
from dataclasses import dataclass, replace
import math
from typing import Optional, Tuple

COURT_HALF_L = 6.70
SINGLES_HALF_W = 2.59
DOUBLES_HALF_W = 3.05
COURT_APRON_HALF_W = DOUBLES_HALF_W + 0.50
COURT_APRON_HALF_L = COURT_HALF_L + 0.80
COURT_LINE_WIDTH = 0.04
SHORT_SERVICE_Z = 1.98  # Distance from the net to the near edge of the line.
PLAYER_MAX_X_M = (SINGLES_HALF_W - 0.20) * 1.25
PLAYER_MIN_Z_M = 1.35
PLAYER_MAX_Z_M = 6.15
PLAYER_BASE_Z_M = 4.15
# 第一人称摄像机位于玩家站位点后上方的观察偏移, 确保视野同时覆盖球网与脚下击球区
CAM_BEHIND_PLAYER_M = 1.45
PLAYER_EYE_HEIGHT_M = 1.70 - 0.10  # Standing height minus the assumed crown-to-eye distance.


@dataclass
class CourtCameraPose:
    """由人眼空间位置与玩家球场坐标推算出的 3D 球场摄像机状态。"""
    cam_pos_m: Tuple[float, float, float]       # 摄像机世界坐标 (x, y, z) 单位 m
    player_pos_m: Tuple[float, float]           # 玩家在球场中的受限站位坐标 (x, z) 单位 m
    at_bound_xy: Tuple[bool, bool]              # 是否已触及左右边线 / 前后界限 (x_clamped, z_clamped)
    eye_win_m: Tuple[float, float, float]       # 相对虚拟视窗中心的偏移 (m)
    win_center_m: Tuple[float, float, float]    # 虚拟视窗中心在球场中的位置 (m)
    win_pitch_deg: float                        # 虚拟视窗俯仰角 (度, 正值表示向下俯视)
    yaw_deg: float                              # 视线相对球场中轴水平偏航角 (度)
    pitch_deg: float                            # 视线俯仰角 (度)
    frustum: Tuple[float, float, float, float]  # glFrustum(left, right, bottom, top)
    near_m: float
    far_m: float
    view_yaw_deg: float = 0.0

    def _screen_vector(self, point, width, height):
        """Pixel offset from screen centre before the perspective divide, and forward depth."""
        x, y, z = (v - c for v, c in zip(point, self.cam_pos_m))
        yaw, pitch = map(math.radians, (self.view_yaw_deg, self.win_pitch_deg))
        x, z = math.cos(yaw) * x + math.sin(yaw) * z, -math.sin(yaw) * x + math.cos(yaw) * z
        y, z = math.cos(pitch) * y - math.sin(pitch) * z, math.sin(pitch) * y + math.cos(pitch) * z
        depth = -z
        l, r, b, t = self.frustum
        dx = width * (self.near_m * x - 0.5 * (l + r) * depth) / (r - l)
        dy = height * (0.5 * (b + t) * depth - self.near_m * y) / (t - b)
        return dx, dy, depth

    def project(self, point, width, height):
        """Project world coordinates into the same top-left UI space used for picking."""
        dx, dy, depth = self._screen_vector(point, width, height)
        if depth <= self.near_m:
            return None
        return width * 0.5 + dx / depth, height * 0.5 + dy / depth

    def offscreen_direction(self, point, width, height):
        """Screen-space unit direction, or None when the point is inside the rendered frustum."""
        dx, dy, depth = self._screen_vector(point, width, height)
        if (self.near_m <= depth <= self.far_m and
                abs(dx) <= width * depth * 0.5 and abs(dy) <= height * depth * 0.5):
            return None
        if depth < 0:
            # A ball passing the eye keeps its left/right bearing. Straight behind points down.
            bottom, top = self.frustum[2:]
            dy += -depth * height * self.near_m / (top - bottom)
        length = math.hypot(dx, dy)
        if length < 1e-8:
            return (0.0, 1.0) if depth <= self.near_m else (0.0, -1.0)
        return dx / length, dy / length


def framed_camera(base, position, target, vertical_fov, aspect):
    x, y, z = (t - p for p, t in zip(position, target))
    yaw = math.degrees(math.atan2(x, -z))
    pitch = math.degrees(math.atan2(-y, math.hypot(x, z)))
    h = base.near_m * math.tan(math.radians(vertical_fov * 0.5))
    return replace(base, cam_pos_m=position, win_center_m=target,
                   win_pitch_deg=pitch, pitch_deg=-pitch, yaw_deg=yaw, view_yaw_deg=yaw,
                   eye_win_m=(0.0, 0.0, 0.0), frustum=(-aspect*h, aspect*h, -h, h))


def blend_camera(start, end, progress):
    u = min(1.0, max(0.0, progress))
    u = u * u * (3.0 - 2.0 * u)
    def mix(a, b):
        return tuple(x + (y - x) * u for x, y in zip(a, b))
    yaw = start.view_yaw_deg + ((end.view_yaw_deg - start.view_yaw_deg + 180) % 360 - 180) * u
    pitch = start.win_pitch_deg + (end.win_pitch_deg - start.win_pitch_deg) * u
    return replace(end, cam_pos_m=mix(start.cam_pos_m, end.cam_pos_m), view_yaw_deg=yaw,
                   win_pitch_deg=pitch, yaw_deg=yaw, pitch_deg=-pitch, frustum=mix(start.frustum, end.frustum))


def clamp_player_court_pos(x_m: float, z_m: float) -> Tuple[float, float]:
    """将玩家站位限制在己方半场的移动范围内。"""
    cx = max(-PLAYER_MAX_X_M, min(PLAYER_MAX_X_M, x_m))
    cz = max(PLAYER_MIN_Z_M, min(PLAYER_MAX_Z_M, z_m))
    return cx, cz


def tracked_court_position(eye_x_cm, cur_dist_cm, calib_dist_cm, move_sensitivity):
    """Player position before adding the in-game stance offset or court limits."""
    sens = max(0.4, min(2.2, move_sensitivity))
    ref_z = max(28.0, calib_dist_cm)
    z_ratio = (cur_dist_cm - ref_z) / ref_z
    return eye_x_cm * (0.165 * sens), PLAYER_BASE_Z_M + z_ratio * (7.20 * sens)


def eye_to_player_court_pos(
    eye_x_cm: float,
    cur_dist_cm: float,
    calib_dist_cm: float,
    move_sensitivity: float = 1.0,
    extra_offset_m: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[Tuple[float, float], Tuple[bool, bool]]:
    """将摄像头捕捉到的人体左右移动与前后移动映射为受边界保护的球场坐标 (player_x, player_z)。

    - 人往左移动 (eye_x_cm < 0) -> 球场中往左移动 (-X)
    - 人往右移动 (eye_x_cm > 0) -> 球场中往右移动 (+X)
    - 人往前靠近摄像头 (cur_dist_cm < calib_dist_cm) -> 球场中往前靠近球网 (Z 减小)
    - 人往后远离摄像头 (cur_dist_cm > calib_dist_cm) -> 球场中往后退向底线 (Z 增大)
    - 自动钳制在 [-PLAYER_MAX_X_M, +PLAYER_MAX_X_M] x [PLAYER_MIN_Z_M, PLAYER_MAX_Z_M] 界限内。
    """
    base_x, base_z = tracked_court_position(eye_x_cm, cur_dist_cm, calib_dist_cm, move_sensitivity)
    raw_x, raw_z = base_x + extra_offset_m[0], base_z + extra_offset_m[1]

    cx, cz = clamp_player_court_pos(raw_x, raw_z)
    clamped_x = abs(raw_x - cx) > 1e-4
    clamped_z = abs(raw_z - cz) > 1e-4
    return (cx, cz), (clamped_x, clamped_z)


def camera_focal_px(frame_w: int, hfov_deg: float) -> float:
    return (frame_w / 2.0) / math.tan(math.radians(max(hfov_deg, 10.0)) / 2.0)


def pixel_to_camera_cm(
    u: float, v: float, frame_w: int, frame_h: int, hfov_deg: float, dist_cm: float
) -> Tuple[float, float]:
    f = camera_focal_px(frame_w, hfov_deg)
    x = (u - frame_w / 2.0) / f * dist_cm
    y = -(v - frame_h / 2.0) / f * dist_cm
    return x, y


def camera_to_screen_cm(
    xc: float,
    yc: float,
    screen_h_cm: float,
    camera_offset_cm: float,
    calib_x_cm: float = 0.0,
    calib_y_cm: float = 0.0,
) -> Tuple[float, float]:
    cam_above_center = screen_h_cm * 0.25 + camera_offset_cm
    return xc + calib_x_cm, yc + cam_above_center + calib_y_cm


def estimate_distance_cm(
    ipd_px: float, frame_w: int, hfov_deg: float, ipd_cm: float = 6.3
) -> Optional[float]:
    if ipd_px <= 1e-6:
        return None
    return camera_focal_px(frame_w, hfov_deg) * ipd_cm / ipd_px


def off_axis_frustum(
    ex_cm: float,
    ey_cm: float,
    ez_cm: float,
    half_w_cm: float,
    half_h_cm: float,
    near_m: float,
) -> Tuple[float, float, float, float]:
    ez = max(ez_cm, 5.0)
    s = near_m / ez
    left = (-half_w_cm - ex_cm) * s
    right = (half_w_cm - ex_cm) * s
    bottom = (-half_h_cm - ey_cm) * s
    top = (half_h_cm - ey_cm) * s
    return left, right, bottom, top


def compute_court_camera(
    eye_x_cm: float,
    eye_y_cm: float,
    eye_z_cm: float,
    screen_w_cm: float,
    screen_h_cm: float,
    player_pos_m: Tuple[float, float] = (0.0, PLAYER_BASE_Z_M),
    at_bound_xy: Tuple[bool, bool] = (False, False),
    view_scale: float = 1.75,
    parallax_scale: float = 3.2,
    win_pitch_deg: float = 1.0,
    closeup_blend: float = 0.0,
    closeup_opponent_m: Tuple[float, float, float] = (0.0, 1.38, -2.45),
    near_m: float = 0.08,
    far_m: float = 45.0,
    shuttle_pos: Optional[Tuple[float, float, float]] = None,
    view_origin_x_m: float = 0.0,
) -> CourtCameraPose:
    """根据玩家球场坐标 (player_x, player_z)、人眼微视差以及胜负分屏特写系数计算 3D 摄像机姿态。

    当进入胜负结算特写 (closeup_blend -> 1.0) 时:
    - 自动将对面角色表情特写精确框定在屏幕【左半侧】(约 26% 宽度处),
    - 将屏幕【右半侧】完整留给框显大字比分变化动画与胜负原因面板!
    """
    ez_cm = max(eye_z_cm, 15.0)
    px_m, pz_m = clamp_player_court_pos(player_pos_m[0], player_pos_m[1])
    camera_x = px_m - view_origin_x_m

    b = max(0.0, min(1.0, closeup_blend))
    s_curve = b * b * (3.0 - 2.0 * b)

    # 1. 计算正常游玩视窗尺寸 vs 胜负分屏特写肖像视窗尺寸
    vs = max(view_scale, 0.5)
    half_w_play = (screen_w_cm * 0.5) * vs
    half_h_play = (screen_h_cm * 0.5) * vs

    closeup_ez_m = 1.38
    portrait_half_h_m = 0.36  # 特写平面垂直半高 0.36m -> 覆盖角色上半身、面部表情与帽饰 [1.02m..1.74m]
    aspect = max(1.15, screen_w_cm / max(1.0, screen_h_cm))
    half_h_close = ez_cm * (portrait_half_h_m / closeup_ez_m)
    half_w_close = half_h_close * aspect

    half_w_eff = half_w_play * (1.0 - s_curve) + half_w_close * s_curve
    half_h_eff = half_h_play * (1.0 - s_curve) + half_h_close * s_curve

    base_ez_m = ez_cm * (0.01 * parallax_scale)
    ez_m = base_ez_m * (1.0 - s_curve) + closeup_ez_m * s_curve
    cm_to_world_m = ez_m / ez_cm

    # 2. 头部微视差保留裸眼3D纵深感, 特写满帧时归零以确保左侧人物立绘稳定不偏移
    ex_para_cm = max(-5.5, min(5.5, eye_x_cm * 0.22)) * (1.0 - s_curve)
    ey_para_cm = max(-5.0, min(5.0, eye_y_cm * 0.42)) * (1.0 - s_curve)
    frustum = off_axis_frustum(ex_para_cm, ey_para_cm, ez_cm, half_w_eff, half_h_eff, near_m)

    ex_m = ex_para_cm * cm_to_world_m
    ey_m = ey_para_cm * cm_to_world_m

    # 接近平视观察网带，前场略微低头，近网时仍能看见低球。
    net_prox = max(0.0, min(1.0, (PLAYER_BASE_Z_M - pz_m) / 2.8))
    dynamic_pitch = win_pitch_deg + net_prox
    pitch_cur = dynamic_pitch * (1.0 - s_curve)
    target_cam_z = pz_m + CAM_BEHIND_PLAYER_M
    if shuttle_pos is not None and b == 0.0:
        sx, sy, sz = shuttle_pos
        height = sy - PLAYER_EYE_HEIGHT_M
        forward = target_cam_z - sz
        left, right, bottom, top = frustum
        # Start following 15% below the top of the player's actual off-axis view.
        safe_top = top - 0.15 * (top - bottom)
        elevation = math.degrees(math.atan2(height, forward))
        follow_pitch = math.degrees(math.atan2(safe_top, near_m)) - elevation
        if height > 0.0:
            # When a shuttle passes beside or behind the player, keep the camera upright
            # and ease back to level once the shuttle leaves even the overhead view.
            scale = height / near_m
            lateral = sx - camera_x
            outside_x = max(0.0, left * scale - lateral, lateral - right * scale)
            outside_z = max(0.0, -forward - top * scale)
            max_tilt = math.degrees(math.atan2(height, math.hypot(outside_x, outside_z)))
            follow_pitch = max(follow_pitch, -max_tilt)
        if forward > 0.0 or height > 0.0:
            pitch_cur = min(pitch_cur, follow_pitch)

    rad = math.radians(pitch_cur)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    # 4. 正常比赛时相机跟随玩家球场站位 (cam_x = px_m, cam_z = pz_m + CAM_BEHIND_PLAYER_M)
    base_wx = camera_x - ex_m
    base_wy = PLAYER_EYE_HEIGHT_M - ey_m * cos_t - ez_m * sin_t
    base_wz = target_cam_z + ey_m * sin_t - ez_m * cos_t

    # 5. 特写目标向右偏移 +0.48 * world_half_w_m, 使对手立绘精准落在屏幕左侧 26% 中心!
    ox, oy, oz = closeup_opponent_m
    world_half_w_m = portrait_half_h_m * aspect
    tx = ox + 0.48 * world_half_w_m
    ty = oy
    tz = oz

    wx = base_wx + (tx - base_wx) * s_curve
    wy = base_wy + (ty - base_wy) * s_curve
    wz = base_wz + (tz - base_wz) * s_curve

    cam_x = wx + ex_m
    cam_y = wy + ey_m * cos_t + ez_m * sin_t
    cam_z = wz - ey_m * sin_t + ez_m * cos_t

    yaw_deg = math.degrees(math.atan2(-ex_para_cm, ez_cm))
    pitch_deg = -pitch_cur + math.degrees(
        math.atan2(-ey_para_cm, math.hypot(ex_para_cm, ez_cm))
    )

    return CourtCameraPose(
        cam_pos_m=(cam_x, cam_y, cam_z),
        player_pos_m=(px_m, pz_m),
        at_bound_xy=at_bound_xy,
        eye_win_m=(ex_m, ey_m, ez_m),
        win_center_m=(wx, wy, wz),
        win_pitch_deg=pitch_cur,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        frustum=frustum,
        near_m=near_m,
        far_m=far_m,
    )


def diagonal_inch(w_cm: float, h_cm: float) -> float:
    return math.hypot(w_cm, h_cm) / 2.54


def size_from_diagonal(diag_inch: float, aspect_w: float, aspect_h: float) -> Tuple[float, float]:
    d_cm = diag_inch * 2.54
    k = d_cm / math.hypot(aspect_w, aspect_h)
    return aspect_w * k, aspect_h * k
