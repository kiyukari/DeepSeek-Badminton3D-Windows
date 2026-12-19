"""羽毛球赛事规则、比分系统、基于玩家Z坐标的动态击球判定、对手AI策略与胜负特写状态机。"""
from collections import deque
from dataclasses import InitVar, dataclass, field, replace
import math
import random
from typing import Callable, Deque, List, Optional, Tuple

from .config import OPPONENT_NAMES, Settings
from .eye_tracker import (MAX_RACKET_SAMPLE_AGE, MIN_SWING_LENGTH_PX,
                          PLAYER_FOLLOW_THROUGH_SEC, RacketState)
from .geometry import (COURT_APRON_HALF_L, COURT_APRON_HALF_W, COURT_HALF_L,
                       COURT_LINE_WIDTH, DOUBLES_HALF_W, PLAYER_BASE_Z_M, SHORT_SERVICE_Z, SINGLES_HALF_W,
                       clamp_player_court_pos)


SHUTTLE_FLOOR_Y = 0.02
NET_BOTTOM_Y = 0.76

HORIZONTAL_EXPONENT = 1.22
LOB_SPEED_M_S = 6.0
SMASH_HORIZONTAL_SPEED_M_S = 16.0
PLAYER_MIN_OVER_NET_POWER = 0.30
PLAYER_SMASH_POWER = 1.80
PLAYER_MAX_YAW_DEG = 50.0


def player_smash_speed(power: float) -> float:
    return SMASH_HORIZONTAL_SPEED_M_S + min(4.0, 4.0 * (power - PLAYER_SMASH_POWER))


def return_yaw_deg(velocity: Tuple[float, float, float], player_yaw: float, swing_yaw: float) -> float:
    """Reflect the source bearing across the player's view direction, then steer with the swing."""
    vx, _, vz = velocity
    yaw = player_yaw + swing_yaw
    if math.hypot(vx, vz) >= 1e-8:
        source_yaw = math.degrees(math.atan2(-vx, vz))
        yaw += (player_yaw - source_yaw + 180.0) % 360.0 - 180.0
    return max(-PLAYER_MAX_YAW_DEG, min(PLAYER_MAX_YAW_DEG, yaw))


# Body volumes in metres relative to the opponent's feet. Radii include the
# shuttle's cork. Separate legs leave room for a shot to pass between them.
_BODY_ELLIPSOIDS = (
    ((0.0, 1.65, 0.0), (0.15, 0.20, 0.14)),       # head
    ((0.0, 1.16, 0.0), (0.22, 0.39, 0.15)),       # torso and hips
    ((-0.22, 1.22, 0.03), (0.085, 0.28, 0.09)),   # arms
    ((0.22, 1.22, 0.03), (0.085, 0.28, 0.09)),
    ((-0.105, 0.52, 0.0), (0.09, 0.51, 0.10)),    # legs
    ((0.105, 0.52, 0.0), (0.09, 0.51, 0.10)),
)


def _body_contact(start, end, feet_before, feet_after):
    """Earliest contact fraction and outward surface normal on the moving body."""
    start_local = tuple(s - f for s, f in zip(start, feet_before))
    end_local = tuple(s - f for s, f in zip(end, feet_after))
    if min(start_local[2], end_local[2]) > 0.16 or max(start_local[2], end_local[2]) < -0.16:
        return None
    first = None
    for center, radii in _BODY_ELLIPSOIDS:
        origin = tuple((s - c) / r for s, c, r in zip(start_local, center, radii))
        delta = tuple((e - s) / r for s, e, r in zip(start_local, end_local, radii))
        c = sum(v * v for v in origin) - 1.0
        a = sum(v * v for v in delta)
        b = sum(o * d for o, d in zip(origin, delta))
        disc = b * b - a * c
        if c <= 0.0:
            entry = 0.0
        elif a > 0.0 and b < 0.0 and disc >= 0.0:
            entry = c / (-b + math.sqrt(disc))
        else:
            continue
        if entry <= 1.0 and (first is None or entry < first[0]):
            gradient = tuple((o + entry * d) / r for o, d, r in zip(origin, delta, radii))
            length = math.hypot(*gradient)
            normal = tuple(v / length for v in gradient) if length else (0.0, 0.0, 1.0)
            first = entry, normal
    return first


def net_top_height(x_m: float) -> float:
    """BWF 球网顶白带高度: 两端网柱 1.55m, 球网中央 1.524m。"""
    u = min(1.0, abs(x_m) / DOUBLES_HALF_W)
    return 1.524 + 0.026 * (u * u)


def _net_rebound(velocity):
    vx, vy, vz = velocity
    return vx * 0.42, vy * 0.38, -vz * 0.24


def _floor_rebound(velocity):
    vx, vy, vz = velocity
    lift = -vy * 0.36
    return (vx * 0.47, lift, vz * 0.47) if lift > 0.22 else (0.0, 0.0, 0.0)


def _advance_loose_shuttle(position, velocity, dt):
    """Ballistic motion between impacts, including multiple bounces in a render tick."""
    x, y, z = position
    vx, vy, vz = velocity
    gravity = 9.81
    while dt > 0.0:
        if y <= SHUTTLE_FLOOR_Y and vy == 0.0:
            break
        height = max(0.0, y - SHUTTLE_FLOOR_Y)
        ground_time = (vy + math.sqrt(vy * vy + 2.0 * gravity * height)) / gravity
        step = min(dt, ground_time)
        net_time = -z / vz if z * vz < 0.0 else math.inf
        if net_time <= step:
            nx = x + vx * net_time
            ny = y + vy * net_time - 0.5 * gravity * net_time ** 2
            if abs(nx) <= DOUBLES_HALF_W and NET_BOTTOM_Y <= ny <= net_top_height(nx):
                x, y, z = nx, ny, 0.0
                vx, vy, vz = _net_rebound((vx, vy - gravity * net_time, vz))
                dt -= net_time
                continue
        x, y, z = x + vx * step, y + vy * step - 0.5 * gravity * step ** 2, z + vz * step
        vy -= gravity * step
        dt -= step
        if step == ground_time:
            y = SHUTTLE_FLOOR_Y
            vx, vy, vz = _floor_rebound((vx, vy, vz))
    return (x, y, z), (vx, vy, vz)


def body_hit_motion(elapsed: float) -> Tuple[float, float]:
    """Recoil first, then alternate the fists and feet in the angry close-up."""
    recoil = max(0.0, 1.0 - elapsed / 0.36)
    beat = math.sin(max(0.0, elapsed - 0.36) * math.tau * 2.1)
    return recoil, beat


def compute_player_hit_bounds(
    player_x: float, player_z: float, settings: Optional[Settings] = None
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """根据玩家当前球场坐标 (player_x, player_z) 计算动态有效击球 Z 区间与 X 区间。"""
    settings = settings or Settings()
    px, pz = clamp_player_court_pos(player_x, player_z)
    z_min = max(0.30, pz - settings.hit_reach_front_m)
    z_max = min(COURT_HALF_L - 0.05, pz + settings.hit_reach_back_m)
    x_min = max(-SINGLES_HALF_W - 0.10, px - settings.hit_reach_x_m)
    x_max = min(SINGLES_HALF_W + 0.10, px + settings.hit_reach_x_m)
    return (z_min, z_max), (x_min, x_max)


def _in_hit_zone(point, z_range, x_range, settings):
    x, y, z = point
    return z_range[0] <= z <= z_range[1] and x_range[0] <= x <= x_range[1] and settings.hit_min_y_m <= y <= settings.hit_max_y_m


@dataclass
class ShuttleFlight:
    """A parabolic shuttle flight, optionally traversed at constant speed."""
    start_pos: Tuple[float, float, float]
    end_pos: Tuple[float, float, float]
    peak_y: float
    duration: float
    hitter: str                       # 'opponent' | 'player'
    is_serve: bool = False
    shot_label: str = ""
    elapsed: float = 0.0
    _a: float = 0.0
    _b: float = 0.0
    launch_vy: InitVar[Optional[float]] = None
    constant_speed_m_s: Optional[float] = None
    clear_net: InitVar[bool] = False
    _horizontal_distance: float = field(init=False, default=0.0)
    _arc_start: float = field(init=False, default=0.0)

    @classmethod
    def lob(cls, start_pos, end_pos, peak_y, hitter, *, is_serve=False, shot_label="", launch_vy=None,
            clear_net=False, speed_m_s=LOB_SPEED_M_S):
        distance = math.hypot(end_pos[0] - start_pos[0], end_pos[2] - start_pos[2])
        return cls(start_pos, end_pos, peak_y, distance / speed_m_s, hitter,
                   is_serve=is_serve, shot_label=shot_label, launch_vy=launch_vy,
                   constant_speed_m_s=speed_m_s, clear_net=clear_net)

    def lands_in_bounds(self) -> bool:
        x, _, z = self.end_pos
        depth = -z if self.hitter == "player" else z
        if self.is_serve:
            return (SHORT_SERVICE_Z <= depth <= COURT_HALF_L and abs(x) <= SINGLES_HALF_W
                    and (abs(x) <= COURT_LINE_WIDTH / 2 or x * self.start_pos[0] <= 0.0))
        return 0.0 < depth <= COURT_HALF_L and abs(x) <= SINGLES_HALF_W

    def __post_init__(self, launch_vy, clear_net) -> None:
        y0 = self.start_pos[1]
        ye = self.end_pos[1]
        h0 = y0 - ye
        if launch_vy is not None:
            self._b = launch_vy * self.duration
            self._a = h0 + self._b
            self.peak_y = y0 + (self._b ** 2 / (4 * self._a) if self._b > 0 else 0.0)
        elif self.peak_y <= y0 and h0 > 0.0:
            # 从最高点击出的扣球立即向下，仍精确落在 end_pos。
            self._b = -0.16 * h0
            self._a = h0 + self._b
        else:
            top_h = max(self.peak_y - ye, max(h0, 0.0) + 0.04)
            self._a = (2.0 * top_h - h0) + 2.0 * math.sqrt(max(0.0, top_h * (top_h - h0)))
            self._b = self._a - h0

        x0, _, z0 = self.start_pos
        x1, _, z1 = self.end_pos
        if clear_net and z0 * z1 < 0.0:
            fraction = z0 / (z0 - z1)
            net_x = x0 + (x1 - x0) * fraction
            u = fraction
            if self.constant_speed_m_s is None:
                u = 1.0 - (1.0 - fraction) ** (1.0 / HORIZONTAL_EXPONENT)
            # Raise the arc only as needed, keeping the start and landing positions fixed.
            min_b = (net_top_height(net_x) + 0.01 - (y0 - h0 * u)) / (u * (1.0 - u))
            if min_b > self._b:
                self._b = min_b
                self._a = h0 + self._b
                self.peak_y = y0 + (self._b ** 2 / (4 * self._a) if self._b > 0 else 0.0)

        if self.constant_speed_m_s is not None:
            self._horizontal_distance = math.hypot(x1 - x0, z1 - z0)
            self._arc_start = self._arc_primitive(self._b)
            self.duration = self._arc_length(1.0) / self.constant_speed_m_s

    def _arc_primitive(self, slope: float) -> float:
        # Integral of hypot(horizontal_distance, slope) with respect to slope.
        span = self._horizontal_distance
        if span == 0.0:
            return 0.5 * slope * abs(slope)
        return 0.5 * (slope * math.hypot(span, slope) + span * span * math.asinh(slope / span))

    def _arc_length(self, u: float) -> float:
        if abs(self._a) < 1e-9:
            return u * math.hypot(self._horizontal_distance, self._b)
        return (self._arc_start - self._arc_primitive(self._b - 2.0 * self._a * u)) / (2.0 * self._a)

    def _arc_progress(self, time_fraction: float, speed: float) -> float:
        if time_fraction in (0.0, 1.0):
            return time_fraction
        distance = time_fraction * self.duration * speed
        low, high = 0.0, 1.0
        u = time_fraction
        for _ in range(16):
            error = self._arc_length(u) - distance
            if abs(error) < 1e-9:
                break
            if error < 0.0:
                low = u
            else:
                high = u
            derivative = math.hypot(self._horizontal_distance, self._b - 2.0 * self._a * u)
            step = u - error / max(derivative, 1e-9)
            u = step if low < step < high else (low + high) * 0.5
        return u

    def descent_time(self, height: float) -> Optional[float]:
        """球下降到指定高度的时刻（秒）。"""
        disc = self._b ** 2 + 4.0 * self._a * (self.start_pos[1] - height)
        if disc < 0.0:
            return None
        u = (self._b + math.sqrt(disc)) / (2.0 * self._a)
        if not 0.0 <= u <= 1.0:
            return None
        if self.constant_speed_m_s is not None:
            return self._arc_length(u) / self.constant_speed_m_s
        return u * self.duration

    def sample(self, s: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """s ∈ [0, 1] -> 返回当前三维位置 (x, y, z) 与瞬时速度向量 (vx, vy, vz) [m/s]。"""
        u = max(0.0, min(1.0, s))
        x0, _, z0 = self.start_pos
        x1, ye, z1 = self.end_pos
        h0 = self.start_pos[1] - ye

        speed = self.constant_speed_m_s
        if speed is None:
            u_horiz = 1.0 - (1.0 - u) ** HORIZONTAL_EXPONENT
            du_dt = 1.0 / max(self.duration, 0.15)
            du_horiz_dt = HORIZONTAL_EXPONENT * (1.0 - u) ** (HORIZONTAL_EXPONENT - 1.0) * du_dt
        else:
            u = self._arc_progress(u, speed)
            u_horiz = u
            tangent_length = math.hypot(self._horizontal_distance, self._b - 2.0 * self._a * u)
            du_dt = speed / max(tangent_length, 1e-9)
            du_horiz_dt = du_dt

        x = x0 + (x1 - x0) * u_horiz
        z = z0 + (z1 - z0) * u_horiz
        y = ye + h0 + self._b * u - self._a * (u * u)

        vx = (x1 - x0) * du_horiz_dt
        vz = (z1 - z0) * du_horiz_dt
        vy = (self._b - 2.0 * self._a * u) * du_dt
        return (self.end_pos if u == 1.0 else (x, y, z)), (vx, vy, vz)

    def time_at_z(self, z: float) -> Optional[float]:
        z0, z1 = self.start_pos[2], self.end_pos[2]
        if z0 == z1 or not min(z0, z1) <= z <= max(z0, z1):
            return None
        fraction = (z - z0) / (z1 - z0)
        if self.constant_speed_m_s is not None:
            return self._arc_length(fraction) / self.constant_speed_m_s
        return self.duration * (1.0 - (1.0 - fraction) ** (1.0 / HORIZONTAL_EXPONENT))

    def net_fault(self, previous_z, current_z):
        if not (previous_z < 0 <= current_z or previous_z > 0 >= current_z):
            return None
        # Invert the horizontal flight curve to sample velocity and height at the net.
        when = self.time_at_z(0.0)
        if when is None:
            return None
        (x, y, _), velocity = self.sample(when / self.duration)
        if y < net_top_height(x):
            return (x, y, 0.0), velocity
        return None


@dataclass
class LandingMark:
    pos: Tuple[float, float]
    is_in: bool
    until_ts: float


@dataclass(frozen=True)
class PlayerHitReading:
    angle_deg: float
    raw_speed_px_s: float
    effective_speed_px_s: float
    source: str
    power: float
    yaw_deg: float
    pitch_deg: Optional[float]
    trail_length_px: float = 0.0

    @property
    def shot_style(self):
        if self.power < PLAYER_MIN_OVER_NET_POWER:
            return "轻击"
        return "扣球" if self.pitch_deg is None else "抛球"

    @classmethod
    def from_swing(cls, racket, sensitivity):
        vx, vy = racket.vel_px_s
        if (vy >= 0.0 or not racket.detected or not racket.shape_confirmed or racket.swing_start_xy is None
                or racket.trail_length_px < MIN_SWING_LENGTH_PX or racket.speed_px_s <= 0):
            return None
        speed = racket.speed_px_s * (640.0 / racket.frame_width) * max(0.4, min(2.5, sensitivity))
        raw = max(0.0, (speed - 130.0) / 1480.0)
        if raw <= 1:
            power = 0.18 + 0.78 * raw ** 0.78
        else:
            power = 0.96 + 0.34 * (speed - 1610.0) / 1480.0
        measured_yaw = math.degrees(math.atan2(vx, -vy))
        angle = 90.0 - measured_yaw
        yaw_deg = max(-PLAYER_MAX_YAW_DEG, min(PLAYER_MAX_YAW_DEG, measured_yaw))
        # At 3/8 of the frame width, reach halfway through the 18–41 degree range.
        length = racket.trail_length_px
        pitch_deg = None
        if power <= PLAYER_SMASH_POWER:
            pitch_deg = 18.0 + 23.0 * length / (length + 0.375 * racket.frame_width)
        return cls(angle, racket.speed_px_s, speed, "相机", power, yaw_deg, pitch_deg, length)


@dataclass(frozen=True)
class _ReturnContact:
    time: float
    position: Tuple[float, float, float]
    velocity: Tuple[float, float, float]
    player_yaw_deg: float


@dataclass
class MatchSnapshot:
    """提供给 3D 场景渲染器与 2D 比分/胜负动画 UI 的只读每帧快照。"""
    phase: str
    player_score: int
    opponent_score: int
    prev_player_score: int
    prev_opponent_score: int
    player_games: int
    opponent_games: int
    server: str                                      # 'opponent' | 'player'
    banner_title: str
    banner_sub: str
    in_hit_zone: bool
    hit_zone_range: Tuple[float, float]              # 基于玩家 Z 坐标的动态 [z_min, z_max]
    hit_x_range: Tuple[float, float]                 # 基于玩家 X 坐标的动态 [x_min, x_max]
    player_pos_m: Tuple[float, float]                # 玩家当前球场坐标 (player_x, player_z)
    shuttle_pos: Tuple[float, float, float]
    shuttle_vel: Tuple[float, float, float]
    shuttle_visible: bool
    shuttle_trail: List[Tuple[float, float, float]]
    opponent_pos: Tuple[float, float]                # (opp_x, opp_z)
    opponent_vel: Tuple[float, float]                # (opp_vx, opp_vz) m/s
    opponent_run_blend: float                        # 0..1 跑步动作混合权重
    opponent_run_phase: float                        # 跑步交替迈腿相位 (rad)
    opponent_swing_phase: float                      # 1..0 挥拍动作进度 (1=引拍起点, 0=收拍结束)
    opponent_swing_style: str                        # 'serve_ready' | 'serve' | 'smash' | 'clear'
    opponent_jump_y: float                           # 击球起跳高度 (m)
    opponent_mood: str                               # 'idle' | 'positive' | 'negative' | 'serious'
    opponent_look: Tuple[float, float]               # 角色视线参数 [-1, 1]
    opponent_name: str                               # 对手角色名称 (取自模型角色名)
    closeup_blend: float                             # 0..1 镜头拉近特写插值系数
    closeup_opponent_m: Tuple[float, float, float]   # 对手面部三维基准点 (用于分屏特写左置构图)
    point_winner: Optional[str]                      # 'player' | 'opponent' | None
    point_reason: str                                # 本球胜负原因大字文案
    point_extra: str                                 # 局分胜利或下一球发球权说明
    point_anim_time: float                           # 当前结算特写已播放秒数
    point_anim_total: float                          # 结算特写总时长秒数
    landing_mark: Optional[LandingMark] = None
    match_finished: bool = False
    replay_scene_time: Optional[float] = None
    replay_frozen: bool = False


class BadmintonMatch:
    """管理完整羽毛球赛事流程、基于玩家Z坐标的击球判定以及胜负分屏比分动画。"""

    ZOOM_IN_SEC = 0.44
    ZOOM_HOLD_SEC = 2.26
    ZOOM_OUT_SEC = 0.45
    TOTAL_ZOOM_SEC = ZOOM_IN_SEC + ZOOM_HOLD_SEC + ZOOM_OUT_SEC
    POST_POINT_LIVE_SEC = 1.0
    REPLAY_SLOW_SEC = 3.0
    REPLAY_SOURCE_SEC = 0.50
    REPLAY_HOLD_SEC = 1.0
    BODY_HIT_REACTION_SEC = 1.8

    # 对手高抛发球全流程节拍 (与角色骨骼及3D球拍轨迹严格对齐)
    SERVE_PREP_SEC = 0.52       # 持球站位预备时长 (s)
    SERVE_ANIM_DUR = 1.42       # 完整抛球+起跳挥拍+收拍总时长 (s)
    SERVE_RELEASE_U = 0.22      # 左手向上抛球离手相位
    SERVE_IMPACT_U = 0.66       # 右手过顶击中空中下落球的精确相位
    SERVE_TOSS_G = 11.4         # 抛球空中重力加速度 (m/s^2)
    SMASH_CONTACT_HEIGHT = 2.05
    SMASH_MIN_PEAK_HEIGHT = 2.45
    NET_SMASH_DISTANCE = 1.65
    NET_SMASH_HEIGHT_RANGE = (1.80, 2.25)
    SMASH_IMPACT_U = 0.42
    RETURN_SWING_RATE = 1.85
    OPPONENT_RUN_SPEED = 2.60
    OPPONENT_RACKET_REACH = 0.86
    DEEPSEEK_ERROR_RATE = 0.10
    DEEPSEEK_SMASH_MIN_PLAYER_LEAD = 5
    RETURN_MIN_HEIGHT = 0.52
    RETURN_MAX_HEIGHT = 1.92
    # The camera can confirm a swing several frames after the last playable frame.
    RETURN_GRACE_SEC = 0.150

    def __init__(self, opponent_name: Optional[str] = None, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.opponent_name = (opponent_name or "").strip() or OPPONENT_NAMES[self.settings.opponent_id]
        self._trail: Deque[Tuple[float, float, float]] = deque(maxlen=26)
        self.record_hit_checks = False
        self.last_hit_check = None
        self.reset_match()

    def set_opponent_name(self, name: str) -> None:
        old = self.opponent_name
        if name == old:
            return
        self.opponent_name = name
        self.banner_title = self.banner_title.replace(old, name)
        self.banner_sub = self.banner_sub.replace(old, name)
        self.point_reason = self.point_reason.replace(old, name)
        self.point_extra = self.point_extra.replace(old, name)
        if self.flight is not None:
            self.flight.shot_label = self.flight.shot_label.replace(old, name)
        if self._last_snapshot is not None:
            self._last_snapshot = replace(
                self._last_snapshot, opponent_name=name, banner_title=self.banner_title,
                banner_sub=self.banner_sub, point_reason=self.point_reason, point_extra=self.point_extra,
            )

    def reset_match(self) -> None:
        self.last_player_hit: Optional[PlayerHitReading] = None
        self._last_snapshot: Optional[MatchSnapshot] = None
        self._replay_frames: Deque[Tuple[float, MatchSnapshot]] = deque()
        self.player_score: int = 0
        self.opponent_score: int = 0
        self.prev_player_score: int = 0
        self.prev_opponent_score: int = 0
        self.player_games: int = 0
        self.opponent_games: int = 0
        self.server: str = "opponent"
        self.match_finished: bool = False
        self._pending_game_reset: bool = False
        self._body_hit_point = False
        self._smash_contact_time: Optional[float] = None

        self.opp_swing_timer: float = 0.0
        self.opp_swing_style: str = "serve_ready"
        self._opp_jump_peak: float = 0.0
        self._serve_windup_started: bool = False
        self.opp_mood: str = "idle"
        self.opp_reaction_cd: float = 0.0

        self.phase: str = "OPPONENT_SERVE"
        self.phase_timer: float = 0.0
        self.flight: Optional[ShuttleFlight] = None
        self.shuttle_vel: Tuple[float, float, float] = (0.0, 0.35, 0.85)
        self.shuttle_visible: bool = True
        self._trail.clear()

        self.point_winner: Optional[str] = None
        self.point_reason: str = ""
        self.point_extra: str = ""
        self.landing_mark: Optional[LandingMark] = None

        self._last_racket_input: Optional[RacketState] = None
        self._stroke_seen_at = -math.inf
        self._last_return_contact: Optional[_ReturnContact] = None
        self._player_contact_stroke: Optional[RacketState] = None
        self._follow_through_until = -math.inf
        self._place_for_serve()

    @property
    def serving(self) -> bool:
        return self.phase in ("PLAYER_SERVE", "OPPONENT_SERVE")

    def _place_for_serve(self) -> None:
        # Across the net the receiver's own right is diagonally opposite the server's right.
        player_serves = self.server == "player"
        score = self.player_score if player_serves else self.opponent_score
        near_x = 1.20 if score % 2 == 0 else -1.20
        side = "右" if score % 2 == 0 else "左"
        self.player_pos_m = (near_x, 2.75 if player_serves else PLAYER_BASE_Z_M)
        self.opp_x, self.opp_z = -near_x, -PLAYER_BASE_Z_M if player_serves else -2.75
        self.opp_vx = self.opp_vz = self.opp_run_blend = self.opp_run_phase = 0.0
        self._serve_origin_xz = (self.opp_x, self.opp_z)
        if player_serves:
            self.shuttle_pos = (near_x + 0.26, 1.24, self.player_pos_m[1] + 0.10)
            self.banner_title = f"我方 {score} 分 · {side}区发球"
            self.banner_sub = "挥拍发向对角接发区"
        else:
            self.shuttle_pos = (self.opp_x + 0.22, 1.04, self.opp_z + 0.20)
            self.banner_title = f"对手 {score} 分 · {side}区发球"
            self.banner_sub = f"在{side}区准备接发"

    @property
    def _point_zoom_duration(self) -> float:
        return self.TOTAL_ZOOM_SEC + (self.BODY_HIT_REACTION_SEC if self._body_hit_point else 0.0)

    def can_follow_through(self, now: float) -> bool:
        return self.phase == "RALLY_TO_OPPONENT" and now <= self._follow_through_until

    def end_player_follow_through(self) -> None:
        self._follow_through_until = -math.inf
        self._player_contact_stroke = None

    def clear_player_input(self) -> None:
        self.end_player_follow_through()
        self._last_return_contact = None
        self._stroke_seen_at = -math.inf

    def update(
        self,
        dt: float,
        now: float,
        player_pos_m: Tuple[float, float],
        racket: RacketState,
        swing_sensitivity: float = 1.0,
        paused: bool = False,
        tracked_swing: Optional[RacketState] = None,
        skip_replay: bool = False,
        shuttle_in_view: Optional[Callable[[Tuple[float, float, float], Tuple[float, float]], bool]] = None,
        skip_point_result: bool = False,
        player_yaw_deg: float = 0.0,
        input_time: Optional[float] = None,
    ) -> MatchSnapshot:
        self.last_hit_check = None
        if paused:
            self.clear_player_input()
            return self.paused_snapshot()
        dt = max(0.0, dt)
        stroke = tracked_swing or racket
        # Camera timestamps use perf_counter, while now excludes paused time.
        # Re-reading the same stroke must never extend its lifetime.
        if stroke is not self._last_racket_input:
            self._last_racket_input = stroke
            self._stroke_seen_at = now
            if input_time is not None and stroke.swing_sample_at is not None:
                self._stroke_seen_at -= input_time - stroke.swing_sample_at
        if self.phase == "POINT_ZOOM" and skip_point_result:
            self.phase_timer = self._point_zoom_duration
            dt = 0.0
        if self.phase == "POINT_AFTERMATH":
            remaining = self.POST_POINT_LIVE_SEC - self.phase_timer
            step = min(dt, remaining)
            snap = self._advance(step, now - (dt - step), player_pos_m, stroke, swing_sensitivity,
                                 shuttle_in_view=shuttle_in_view, player_yaw_deg=player_yaw_deg)
            if dt < remaining:
                return snap
            dt -= step
            self.phase = "POINT_REPLAY"
            self.phase_timer = 0.0
        if self.phase == "POINT_REPLAY":
            duration = self.REPLAY_SLOW_SEC + self.REPLAY_HOLD_SEC
            self.phase_timer += dt
            if skip_replay:
                dt = 0.0
            elif self.phase_timer < duration:
                self._last_snapshot = self._replay_snapshot()
                return self._last_snapshot
            else:
                dt = self.phase_timer - duration
            self.phase = "POINT_ZOOM"
            self.phase_timer = 0.0
            self.shuttle_visible = False
            self._replay_frames.clear()

        if self.phase not in ("POINT_ZOOM", "GAME_RESULT"):
            dt = min(0.08, dt)
        snap = self._advance(dt, now, player_pos_m, stroke, swing_sensitivity,
                             shuttle_in_view=shuttle_in_view, player_yaw_deg=player_yaw_deg)
        if self.phase in ("RALLY_TO_PLAYER", "RALLY_TO_OPPONENT", "POINT_AFTERMATH"):
            self._replay_frames.append((now, snap))
            cutoff = now - self.REPLAY_SOURCE_SEC
            while len(self._replay_frames) > 2 and self._replay_frames[1][0] <= cutoff:
                self._replay_frames.popleft()
            if self.phase == "POINT_AFTERMATH":
                # The recorded contact shows the incoming shuttle. Only the live ball rebounds.
                self.shuttle_vel = self._post_impact_velocity
        return snap

    def _replay_snapshot(self) -> MatchSnapshot:
        end, terminal = self._replay_frames[-1]
        if self.phase_timer >= self.REPLAY_SLOW_SEC:
            if self._last_snapshot.replay_frozen:
                return self._last_snapshot
            return replace(terminal, phase="POINT_REPLAY", replay_scene_time=end, replay_frozen=True)
        start = max(self._replay_frames[0][0], end - self.REPLAY_SOURCE_SEC)
        u = self.phase_timer / self.REPLAY_SLOW_SEC
        when = start + (end - start) * u
        t0, a = self._replay_frames[0]
        t1, b = t0, a
        for t1, b in self._replay_frames:
            if t1 >= when:
                break
            t0, a = t1, b
        k = min(1.0, max(0.0, (when - t0) / max(1e-8, t1 - t0)))
        def mix(left, right):
            return tuple(x + (y - x) * k for x, y in zip(left, right))
        pos = mix(a.shuttle_pos, b.shuttle_pos)
        return replace(terminal, phase="POINT_REPLAY", replay_scene_time=when,
                       shuttle_pos=pos, shuttle_vel=mix(a.shuttle_vel, b.shuttle_vel),
                       shuttle_trail=a.shuttle_trail[-6:] + [pos], shuttle_visible=True,
                       opponent_pos=mix(a.opponent_pos, b.opponent_pos), opponent_vel=mix(a.opponent_vel, b.opponent_vel),
                       opponent_run_phase=a.opponent_run_phase + (b.opponent_run_phase - a.opponent_run_phase) * k,
                       opponent_run_blend=a.opponent_run_blend, opponent_swing_phase=a.opponent_swing_phase,
                       opponent_swing_style=a.opponent_swing_style,
                       opponent_jump_y=a.opponent_jump_y + (b.opponent_jump_y - a.opponent_jump_y) * k,
                       opponent_look=a.opponent_look, opponent_mood=a.opponent_mood,
                       landing_mark=None)

    def _advance(self, dt, now, player_pos_m, stroke, swing_sensitivity, *, shuttle_in_view,
                 player_yaw_deg) -> MatchSnapshot:
        px, pz = self.player_pos_m if self.serving else clamp_player_court_pos(*player_pos_m)
        self.player_pos_m = (px, pz)
        hit_z_range, hit_x_range = compute_player_hit_bounds(px, pz, self.settings)

        if self.phase == "GAME_RESULT":
            self.phase_timer += dt
            return self._make_snapshot(False, hit_z_range, hit_x_range, 1.0)

        swing_active = stroke.swing_start_xy is not None and 0 <= now - self._stroke_seen_at <= MAX_RACKET_SAMPLE_AGE

        self.phase_timer += dt
        prev_ox, prev_oz = self.opp_x, self.opp_z
        prev_jump = self._compute_opponent_jump_y()
        if self.opp_swing_timer > 0.0:
            sw_rate = (1.0 / self.SERVE_ANIM_DUR) if self.opp_swing_style == "serve" else self.RETURN_SWING_RATE
            self.opp_swing_timer = max(0.0, self.opp_swing_timer - dt * sw_rate)
            if self.opp_swing_timer <= 0.0:
                self._opp_jump_peak = 0.0
        if self.landing_mark is not None and now > self.landing_mark.until_ts:
            self.landing_mark = None

        in_hit_zone = False
        closeup_blend = 0.0

        # ---------------- 状态机分支 ----------------
        if self.phase in ("RALLY_TO_PLAYER", "RALLY_TO_OPPONENT"):
            assert self.flight is not None
            incoming = self.phase == "RALLY_TO_PLAYER"
            if incoming:
                self.opp_mood = "idle"
                if self.opp_swing_style != "smash" or self.opp_swing_timer <= 0.0:
                    home_z = -1.35 if self.opp_z >= -self.NET_SMASH_DISTANCE else -3.75
                    self._move_opponent_toward(0.0, home_z, dt)
            prev_pos = self.shuttle_pos
            prev_elapsed = self.flight.elapsed
            self.flight.elapsed += dt
            s = self.flight.elapsed / self.flight.duration
            pos, vel = self.flight.sample(s)
            self.shuttle_pos, self.shuttle_vel = pos, vel
            self._trail.append(pos)
            fault = self.flight.net_fault(prev_pos[2], pos[2])
            if fault is not None:
                self.shuttle_pos, self.shuttle_vel = fault
                self._trail[-1] = self.shuttle_pos
                x, y, _ = self.shuttle_pos
                rebound = (_net_rebound(self.shuttle_vel) if abs(x) <= DOUBLES_HALF_W and y >= NET_BOTTOM_Y
                           else self.shuttle_vel)
                winner, reason = ("player", "对手击球触网 NET") if incoming else ("opponent", "我方击球下网 NET")
                self._award_point(winner, reason, rebound=rebound)
                self._step_opponent_run_kinematics(prev_ox, prev_oz, dt)
                return self._make_snapshot(False, hit_z_range, hit_x_range, 0.0)

        if self.phase == "OPPONENT_SERVE":
            self.shuttle_visible = True

            if not self._serve_windup_started:
                # 阶段0: 站定，左手托球，右手持拍。
                self.opp_mood = "idle" if self.phase_timer < 0.35 else "serious"
                self.opp_swing_style = "serve_ready"
                self.opp_swing_timer = 0.0
                bob = 0.014 * math.sin(now * 3.8) + 0.04 * self.opp_run_blend * abs(math.sin(self.opp_run_phase))
                self.shuttle_pos = (self.opp_x + 0.22, 1.04 + bob, self.opp_z + 0.20)
                self.shuttle_vel = (0.0, 0.35, 0.85)
                self._trail.clear()
                if self.phase_timer >= self.SERVE_PREP_SEC:
                    self._serve_windup_started = True
                    self.opp_swing_style = "serve"
                    self.opp_swing_timer = 1.0
                    self._opp_jump_peak = 0.18
                    self._trail.clear()
            else:
                # 阶段1~3: 左手向上抛球 -> 球沿真实重力抛物线飞至头顶高空再下落 -> 跃起过顶挥拍击球!
                self.opp_mood = "serious"
                u = max(0.0, min(1.0, 1.0 - self.opp_swing_timer))
                ox0, oz0 = self._serve_origin_xz
                p_rel = (ox0 + 0.17, 1.50, oz0 + 0.25)
                p_hit = (ox0 - 0.09, 2.04, oz0 + 0.38)

                if u < self.SERVE_RELEASE_U:
                    # 屈膝蓄力 + 左手托球向上托举抛出
                    k = u / self.SERVE_RELEASE_U
                    rise = math.sin(k * math.pi * 0.5)
                    dip = math.sin(k * math.pi)
                    sx = (ox0 + 0.22) + (p_rel[0] - (ox0 + 0.22)) * rise
                    sy = 1.04 - 0.08 * dip + (p_rel[1] - 1.04) * rise
                    sz = (oz0 + 0.20) + (p_rel[2] - (oz0 + 0.20)) * rise
                    self.shuttle_pos = (sx, sy, sz)
                    self.shuttle_vel = (-0.20, 3.0 * max(0.25, rise), 0.18)
                elif u < self.SERVE_IMPACT_U:
                    # 离手自由抛物线上升至 ~2.35m 高点再自然下坠至过顶击球点 (2.04m)
                    u_span = self.SERVE_IMPACT_U - self.SERVE_RELEASE_U
                    t_air_total = u_span * self.SERVE_ANIM_DUR
                    tau = (u - self.SERVE_RELEASE_U) / u_span
                    t_air = tau * t_air_total
                    g = self.SERVE_TOSS_G
                    vy0 = (p_hit[1] - p_rel[1] + 0.5 * g * t_air_total * t_air_total) / t_air_total
                    sx = p_rel[0] + (p_hit[0] - p_rel[0]) * tau
                    sy = p_rel[1] + vy0 * t_air - 0.5 * g * t_air * t_air
                    sz = p_rel[2] + (p_hit[2] - p_rel[2]) * tau
                    vx = (p_hit[0] - p_rel[0]) / t_air_total
                    vy = vy0 - g * t_air
                    vz = (p_hit[2] - p_rel[2]) / t_air_total
                    self.shuttle_pos = (sx, sy, sz)
                    self.shuttle_vel = (vx, vy, vz)
                    self._trail.append(self.shuttle_pos)
                else:
                    # 精确在过顶击球点 (u=0.66) 挥拍击出, 随挥动画在 RALLY_TO_PLAYER 中自然衔接完成
                    self._serve_windup_started = False
                    self._launch_opponent_serve(pz, impact_pos=p_hit)

        elif self.phase == "PLAYER_SERVE":
            self.opp_mood = "idle"
            bob = 0.04 * math.sin(now * 3.8)
            srv_x = px + 0.26
            srv_z = max(SHORT_SERVICE_Z + 0.12, min(COURT_HALF_L - 0.30, pz + 0.10))
            self.shuttle_pos = (srv_x, 1.24 + bob, srv_z)
            self.shuttle_vel = (0.0, 0.0, -1.0)
            self.shuttle_visible = True
            self._trail.clear()
            in_hit_zone = shuttle_in_view is None or shuttle_in_view(self.shuttle_pos, self.player_pos_m)
            if self.record_hit_checks:
                self._record_hit_check(now, stroke, in_hit_zone, in_hit_zone, swing_active, is_serve=True)
            if not in_hit_zone:
                self._stroke_seen_at = -math.inf
            elif swing_active:
                self._try_player_swing_hit(stroke, swing_sensitivity, is_serve=True, now=now)

        elif self.phase == "RALLY_TO_PLAYER":
            # 2. 基于玩家当前 Z 坐标与横向范围判定是否进入可击球区!
            visible = shuttle_in_view is None or shuttle_in_view(pos, self.player_pos_m)
            in_range = _in_hit_zone(pos, hit_z_range, hit_x_range, self.settings)
            in_hit_zone = visible and in_range and s < 1.0
            contact = None
            if in_hit_zone:
                contact = _ReturnContact(now, pos, vel, player_yaw_deg)
                self._last_return_contact = contact
                self.banner_title = "进入你的击球区 · 立即挥拍!"
                self.banner_sub = (
                    f"球 Z={pos[2]:.2f}m ∈ 你的击球区 [{hit_z_range[0]:.1f}~{hit_z_range[1]:.1f}m]"
                )
            else:
                if swing_active and s < 1.0:
                    contact = self._delayed_contact(now, stroke, in_range)
                if not visible and contact is None:
                    self._stroke_seen_at = -math.inf
                    swing_active = False
                self.banner_title = self.flight.shot_label or "来球飞行中..."
                end_x, _, end_z = self.flight.end_pos
                if end_z < hit_z_range[0]:
                    move_tip = f"落点偏前(Z={end_z:.1f}m) · 请靠近镜头向前移!"
                elif end_z > hit_z_range[1]:
                    move_tip = f"落点偏深(Z={end_z:.1f}m) · 请远离镜头向后退!"
                elif end_x < hit_x_range[0]:
                    move_tip = f"落点偏左(X={end_x:+.1f}m) · 请向左移动!"
                elif end_x > hit_x_range[1]:
                    move_tip = f"落点偏右(X={end_x:+.1f}m) · 请向右移动!"
                else:
                    move_tip = f"你的击球区 Z=[{hit_z_range[0]:.1f}~{hit_z_range[1]:.1f}m] · 准备挥拍"
                self.banner_sub = move_tip

            if self.record_hit_checks:
                self._record_hit_check(now, stroke, visible, in_range, swing_active, is_serve=False)
                if contact is not None:
                    self.last_hit_check["contact_delay_s"] = now - contact.time
                    self.last_hit_check["contact_pos"] = contact.position
            if contact is not None and swing_active and self._try_player_swing_hit(
                stroke, swing_sensitivity, is_serve=False, now=now, contact=contact,
            ):
                self._step_opponent_run_kinematics(prev_ox, prev_oz, dt)
                return self._make_snapshot(False, hit_z_range, hit_x_range, 0.0)

            # 3. 检查落地判定 (界内 / 出界)
            if s >= 1.0:
                lx, lz = pos[0], pos[2]
                in_bounds = self.flight.lands_in_bounds()
                self.landing_mark = LandingMark((lx, lz), in_bounds, now + 2.8)
                if in_bounds:
                    if lz < hit_z_range[0]:
                        rsn = "网前球未上前救起"
                    elif lz > hit_z_range[1]:
                        rsn = "后场深球未退防接起"
                    elif lx < hit_x_range[0] or lx > hit_x_range[1]:
                        rsn = "边线球未跑位接起"
                    else:
                        rsn = "球落界内未及时挥拍"
                    self._award_point("opponent", rsn)
                else:
                    reason = f"{self.opponent_name}击球出界 OUT"
                    if self.flight.is_serve:
                        outside = abs(lx) > SINGLES_HALF_W or lz > COURT_HALF_L
                        reason = "对手发球出界 OUT" if outside else "对手发球未落入对角接发区"
                    self._award_point("player", reason)

        elif self.phase == "RALLY_TO_OPPONENT":
            # A paused match can resume with a different opponent mid-flight.
            if self._smash_contact_time is not None and not self._opponent_can_smash:
                self._smash_contact_time = None
                if self.opp_swing_style == "smash":
                    self.opp_swing_style = "clear"
                    self.opp_swing_timer = self._opp_jump_peak = 0.0
            # Track the airborne shuttle, including shots headed beyond the lines.
            contact_time = self._smash_contact_time
            if contact_time is not None:
                target, _ = self.flight.sample(contact_time / self.flight.duration)
                chase_dt = min(dt, max(0.0, contact_time - prev_elapsed))
            else:
                target = self._return_intercept(self.flight, prev_elapsed)
                chase_dt = dt
            move_dt = max(0.0, chase_dt - self.opp_reaction_cd)
            self.opp_reaction_cd = max(0.0, self.opp_reaction_cd - dt)
            if move_dt:
                x_offset = 0.20 if contact_time is not None else 0.34
                tx = max(-COURT_APRON_HALF_W, min(COURT_APRON_HALF_W, target[0] + x_offset))
                tz = max(-COURT_APRON_HALF_L, min(-0.65, target[2] - 0.30))
                self._move_opponent_toward(tx, tz, move_dt)
            dist_opp = math.hypot(pos[0] - self.opp_x, pos[2] - self.opp_z)
            smash_fraction = None
            if contact_time is not None:
                remaining = contact_time - self.flight.elapsed
                swing_u = self.SMASH_IMPACT_U - remaining * self.RETURN_SWING_RATE
                if swing_u >= 0.0:
                    self.opp_swing_style = "smash"
                    self.opp_swing_timer = 1.0 - min(swing_u, self.SMASH_IMPACT_U)
                    self._opp_jump_peak = 0.32
                if remaining <= 0.0:
                    self._smash_contact_time = None
                    if math.hypot(target[0] - self.opp_x, target[2] - self.opp_z) <= self.OPPONENT_RACKET_REACH:
                        smash_fraction = max(0.0, (contact_time - prev_elapsed) / max(dt, 1e-8))

            # A shuttle can cross the entire body between two rendered frames.
            # Compare the first body contact with any scheduled overhead racket contact.
            jump_y = self._compute_opponent_jump_y()
            contact = _body_contact(prev_pos, pos, (prev_ox, prev_jump, prev_oz),
                                    (self.opp_x, jump_y, self.opp_z))
            if contact is not None and (smash_fraction is None or contact[0] < smash_fraction):
                hit, normal = contact
                self.shuttle_pos = tuple(a + (b - a) * hit for a, b in zip(prev_pos, pos))
                self.flight.elapsed = prev_elapsed + (min(self.flight.elapsed, self.flight.duration) - prev_elapsed) * hit
                _, self.shuttle_vel = self.flight.sample(self.flight.elapsed / self.flight.duration)
                self._trail[-1] = self.shuttle_pos
                self.opp_x = prev_ox + (self.opp_x - prev_ox) * hit
                self.opp_z = prev_oz + (self.opp_z - prev_oz) * hit
                self.landing_mark = None
                inward = min(0.0, sum(v * n for v, n in zip(self.shuttle_vel, normal)))
                rebound = tuple(0.38 * (v - 2.0 * inward * n) for v, n in zip(self.shuttle_vel, normal))
                self._award_point("player", "球击中对手身体", rebound=rebound, body_hit=True)
                self._step_opponent_run_kinematics(prev_ox, prev_oz, dt * hit)
                return self._make_snapshot(False, hit_z_range, hit_x_range, 0.0,
                                           opponent_jump_y=prev_jump + (jump_y - prev_jump) * hit)
            if smash_fraction is not None:
                self._launch_opponent_return(px, pz, target, smash=True)
                self._step_opponent_run_kinematics(prev_ox, prev_oz, dt)
                return self._make_snapshot(False, hit_z_range, hit_x_range, 0.0)
            if (
                self.opp_reaction_cd <= 0.0
                and self._smash_contact_time is None
                and pos[2] < 0.0
                and vel[1] < 1.2
                and self.RETURN_MIN_HEIGHT <= pos[1] <= self.RETURN_MAX_HEIGHT
                and dist_opp <= self.OPPONENT_RACKET_REACH
            ):
                self._launch_opponent_return(px, pz, pos)
                self._step_opponent_run_kinematics(prev_ox, prev_oz, dt); return self._make_snapshot(False, hit_z_range, hit_x_range, 0.0)

            # 3. 落地界内/出界判定
            if s >= 1.0:
                lx, lz = pos[0], pos[2]
                in_bounds = self.flight.lands_in_bounds()
                self.landing_mark = LandingMark((lx, lz), in_bounds, now + 2.8)
                if in_bounds:
                    self._award_point("player", "好球落界制胜分 IN!")
                else:
                    reason = "我方发球未落入对角接发区" if self.flight.is_serve else "我方击球出界 OUT"
                    if lz >= 0:
                        reason = "我方发球未过网" if self.flight.is_serve else "我方回球未过网"
                    self._award_point("opponent", reason)
            elif self.can_follow_through(now):
                self._apply_player_follow_through(stroke, swing_sensitivity)

        elif self.phase == "POINT_AFTERMATH":
            self.shuttle_pos, self.shuttle_vel = _advance_loose_shuttle(self.shuttle_pos, self.shuttle_vel, dt)
            self._trail.append(self.shuttle_pos)

        elif self.phase == "POINT_ZOOM":
            if self.opp_z > -2.05:
                self._move_opponent_toward(self.opp_x, -2.15, dt)
            t_z = self.phase_timer
            if self._body_hit_point and t_z < self.BODY_HIT_REACTION_SEC:
                self.opp_mood = "furious"
            elif self._pending_game_reset:
                self.opp_mood = "angry" if self.point_winner == "player" else "taunt"
            else:
                self.opp_mood = "negative" if self.point_winner == "player" else "positive"
            total = self._point_zoom_duration
            if t_z < self.ZOOM_IN_SEC:
                closeup_blend = t_z / self.ZOOM_IN_SEC
            elif self._pending_game_reset:
                closeup_blend = 1.0
                if t_z >= total:
                    self.phase = "GAME_RESULT"
                    self.phase_timer = 0.0
            elif t_z < total - self.ZOOM_OUT_SEC:
                closeup_blend = 1.0
            elif t_z < total:
                closeup_blend = (total - t_z) / self.ZOOM_OUT_SEC
            else:
                self._begin_next_rally()
                return self.paused_snapshot()

        self._step_opponent_run_kinematics(prev_ox, prev_oz, dt)
        return self._make_snapshot(
            in_hit_zone=in_hit_zone,
            hit_z_range=hit_z_range,
            hit_x_range=hit_x_range,
            closeup_blend=closeup_blend,
        )

    def _step_opponent_run_kinematics(self, prev_ox: float, prev_oz: float, dt: float) -> None:
        self.opp_vx = (self.opp_x - prev_ox) / max(1e-4, dt)
        self.opp_vz = (self.opp_z - prev_oz) / max(1e-4, dt)
        inst_spd = math.hypot(self.opp_vx, self.opp_vz)
        target_blend = min(1.0, inst_spd / 2.25) if inst_spd > 0.10 else 0.0
        rate = 13.0 if target_blend > self.opp_run_blend else 8.5
        self.opp_run_blend += (target_blend - self.opp_run_blend) * min(1.0, dt * rate)
        if self.opp_run_blend < 0.005:
            self.opp_run_blend = 0.0
        else:
            stride_omega = 9.0 + 3.4 * min(1.5, inst_spd / 2.4)
            self.opp_run_phase = (self.opp_run_phase + dt * stride_omega) % (2.0 * math.pi)

    def _move_opponent_toward(self, tx: float, tz: float, dt: float) -> None:
        dx = tx - self.opp_x
        dz = tz - self.opp_z
        dist = math.hypot(dx, dz)
        if dist <= 1e-4:
            return
        step = min(dist, self.OPPONENT_RUN_SPEED * dt)
        self.opp_x += (dx / dist) * step
        self.opp_z += (dz / dist) * step

    def _start_flight_recording(self) -> None:
        """Start the replay and its visible trail on the outgoing side of contact."""
        self._last_return_contact = None
        self.shuttle_pos, self.shuttle_vel = self.flight.sample(0.0)
        self._replay_frames.clear()
        self._trail.clear()
        self._trail.append(self.shuttle_pos)

    @property
    def _opponent_can_smash(self) -> bool:
        return (self.settings.opponent_id != "deepseek-chan"
                or self.player_score - self.opponent_score >= self.DEEPSEEK_SMASH_MIN_PLAYER_LEAD)

    def _opponent_flight(self, start, target_x, target_z, peak_y, style, *, is_serve=False, smash=False):
        """Choose the trajectory once at contact. The normal net and landing checks decide the point."""
        label = f"{self.opponent_name}{style}"
        deepseek = self.settings.opponent_id == "deepseek-chan"
        speed = SMASH_HORIZONTAL_SPEED_M_S if smash else LOB_SPEED_M_S
        if deepseek:
            deficit = self.opponent_score - self.player_score
            if deficit > 0:
                # Give the player more time to react, from 5.0 down to 4.2 m/s.
                speed = max(4.2, 5.0 - 0.2 * (deficit - 1))
            roll = random.random()
            if roll < self.DEEPSEEK_ERROR_RATE / 2:
                # Aim at the mesh along the intended shot line. Keep forward speed
                # at impact so the existing net rebound works even on a smash.
                fraction = -start[2] / (target_z - start[2])
                net_x = start[0] + (target_x - start[0]) * fraction
                net_x = max(-SINGLES_HALF_W, min(SINGLES_HALF_W, net_x))
                net_y = net_top_height(net_x) - random.uniform(0.08, 0.42)
                peak = start[1] if smash else max(start[1], net_y) + 0.10
                return ShuttleFlight.lob(
                    start, (net_x, net_y, 0.0), peak, "opponent", is_serve=is_serve, shot_label=label,
                    speed_m_s=speed,
                )
            if roll < self.DEEPSEEK_ERROR_RATE:
                target_x = math.copysign(SINGLES_HALF_W + random.uniform(0.15, 0.40), target_x)
            # A smash from beyond the baseline can otherwise produce an extra out.
            target_z = min(target_z, COURT_HALF_L)

        target = (target_x, SHUTTLE_FLOOR_Y, target_z)
        if smash:
            distance = math.hypot(target_x - start[0], target_z - start[2])
            flight = ShuttleFlight(start, target, peak_y, distance / speed, "opponent", shot_label=label)
        else:
            flight = ShuttleFlight.lob(start, target, peak_y, "opponent", is_serve=is_serve,
                                       shot_label=label, speed_m_s=speed)
        # Avoid unplanned net faults without lifting an already playable smash.
        if deepseek and flight.net_fault(start[2], target_z) is not None:
            return replace(flight, clear_net=True)
        return flight

    def _launch_opponent_serve(
        self,
        player_z: float,
        impact_pos: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        """对手高抛过顶发球策略: 从精确空中击球点出发, 混合网前平快发球与后场高远发球。"""
        start = impact_pos if impact_pos is not None else (self.opp_x - 0.09, 2.04, self.opp_z + 0.38)
        target_x = -math.copysign(random.uniform(0.65, 2.20), start[0])
        dir_desc = "右区对角发球" if self.opponent_score % 2 == 0 else "左区对角发球"
        power_rand = random.uniform(0.0, 1.0)
        # 若玩家站位偏后, 提高平快/短发球概率; 若偏前则提高后场高远发球概率
        high_prob = 0.72 if player_z < 3.4 else (0.38 if player_z > 4.9 else 0.55)
        if random.random() < high_prob:
            peak_y = max(start[1] + 0.48, random.uniform(2.75, 3.45))
            target_z = 4.15 + 1.70 * power_rand
            style = "后场高远发球"
        else:
            peak_y = max(start[1] + 0.12, random.uniform(2.16, 2.48))
            target_z = 2.45 + 1.40 * power_rand
            style = "前场平快发球"

        self.flight = self._opponent_flight(start, target_x, target_z, peak_y,
                                            f"{dir_desc} · {style}", is_serve=True)
        self._start_flight_recording()
        self.opp_swing_style = "serve"
        if self.opp_swing_timer <= 0.05:
            self.opp_swing_timer = 1.0 - self.SERVE_IMPACT_U
        self.phase = "RALLY_TO_PLAYER"
        self.phase_timer = 0.0

    def _launch_opponent_return(
        self, player_x: float, player_z: float, hit_pos: Tuple[float, float, float],
        smash: bool = False,
    ) -> None:
        """对手多拍回球策略: 结合玩家 (player_x, player_z) 前后左右调动跑位!"""
        smash = smash and self._opponent_can_smash
        if player_x < 0.0:
            target_x = random.uniform(0.50, 2.35)
        else:
            target_x = random.uniform(-2.35, -0.50)

        if smash:
            target_z = max(abs(hit_pos[2]), random.uniform(3.65, 5.65))
            peak_y = hit_pos[1]
            style = "起跳扣杀!"
        elif player_z > 4.65 and random.random() < 0.45:
            peak_y = max(hit_pos[1] + 0.18, random.uniform(1.72, 2.08))
            target_z = random.uniform(1.68, 2.65)
            style = "网前吊球!"
        elif hit_pos[1] > 1.55 and random.random() < 0.32:
            peak_y = max(hit_pos[1] + 0.12, random.uniform(1.78, 2.18))
            target_z = random.uniform(2.90, 4.85)
            style = "平抽回球!"
        else:
            peak_y = max(hit_pos[1] + 0.35, random.uniform(2.40, 3.45))
            target_z = random.uniform(3.55, 5.90)
            style = "高远回球"
        self.flight = self._opponent_flight(hit_pos, target_x, target_z, peak_y, style, smash=smash)
        self._start_flight_recording()
        self.opp_swing_timer = 1.0 - self.SMASH_IMPACT_U if smash else 1.0
        self.opp_swing_style = "smash" if smash else "clear"
        self._opp_jump_peak = 0.32 if smash else 0.05
        self.opp_mood = "serious"
        self.banner_title = self.flight.shot_label
        self.phase = "RALLY_TO_PLAYER"
        self.phase_timer = 0.0

    def _delayed_contact(self, now, stroke, in_range):
        contact = self._last_return_contact
        if contact is None or not 0 <= now - contact.time <= self.RETURN_GRACE_SEC:
            return None
        if in_range:
            return contact
        # Once the shuttle has also left reach, the measured motion must have
        # started while it was still reachable.
        if stroke.swing_started_at is not None and stroke.swing_sample_at is not None:
            duration = stroke.swing_sample_at - stroke.swing_started_at
            if self._stroke_seen_at - duration <= contact.time:
                return contact
        return None

    def _record_hit_check(self, now, stroke, visible, in_range, swing_active, *, is_serve):
        self.last_hit_check = {
            "serve": is_serve,
            "in_view": visible,
            "in_range": in_range if not is_serve else None,
            "shuttle_pos": self.shuttle_pos,
            "shuttle_vel": self.shuttle_vel,
            "stroke_age_s": now - self._stroke_seen_at,
            "stroke_active": swing_active,
            "stroke_gates": {
                "upward": stroke.vel_px_s[1] < 0,
                "detected": stroke.detected,
                "shape_confirmed": stroke.shape_confirmed,
                "has_swing_start": stroke.swing_start_xy is not None,
                "long_enough": stroke.trail_length_px >= MIN_SWING_LENGTH_PX,
                "positive_speed": stroke.speed_px_s > 0,
            },
        }

    def _try_player_swing_hit(
        self,
        racket: RacketState,
        swing_sensitivity: float,
        *,
        is_serve: bool,
        now: Optional[float] = None,
        contact: Optional[_ReturnContact] = None,
    ) -> bool:
        """Use the measured racket motion at contact to launch the shuttle."""
        reading = PlayerHitReading.from_swing(racket, swing_sensitivity)
        if reading is None:
            return False
        sx, sy, sz = self.shuttle_pos
        if contact is not None:
            sx, sy, sz = contact.position
            yaw = return_yaw_deg(contact.velocity, contact.player_yaw_deg, reading.yaw_deg)
            reading = replace(reading, yaw_deg=yaw)
        speed, power = reading.effective_speed_px_s, reading.power
        target_x = SINGLES_HALF_W * (reading.yaw_deg / PLAYER_MAX_YAW_DEG)
        target_z = -COURT_HALF_L * min(1.0, power / PLAYER_SMASH_POWER)
        clears_net = power >= PLAYER_MIN_OVER_NET_POWER
        if not clears_net:
            target_z = sz * (1.0 - power / PLAYER_MIN_OVER_NET_POWER)

        style = reading.shot_style
        if is_serve:
            style = f"玩家发球 · {style}"
        shot_name = f"{style} (拍速 {speed:.0f}px/s)"
        start_y = max(0.45, sy)
        start = (sx, start_y, sz)
        target = (target_x, SHUTTLE_FLOOR_Y, target_z)
        if reading.pitch_deg is None:
            distance = math.hypot(target_x - sx, target_z - sz)
            self.flight = ShuttleFlight(start, target, max(start_y, 1.90),
                                        distance / player_smash_speed(power), "player", is_serve=is_serve,
                                        shot_label=shot_name, clear_net=True)
        else:
            launch_vy = LOB_SPEED_M_S * math.tan(math.radians(reading.pitch_deg))
            self.flight = ShuttleFlight.lob(start, target, start_y, "player", is_serve=is_serve,
                                            shot_label=shot_name, launch_vy=launch_vy, clear_net=clears_net)
        self._start_flight_recording()
        if reading.pitch_deg is not None:
            vx, vy, vz = self.shuttle_vel
            reading = replace(reading, pitch_deg=math.degrees(math.atan2(vy, math.hypot(vx, vz))))
        self.last_player_hit = reading
        self._stroke_seen_at = -math.inf
        self._player_contact_stroke = racket
        self._follow_through_until = now + PLAYER_FOLLOW_THROUGH_SEC if now is not None else -math.inf
        self.opp_reaction_cd = 0.16
        self._smash_contact_time = self._plan_smash(self.flight)
        self.opp_mood = "idle"
        self.banner_title = shot_name
        self.banner_sub = f"击球点 Z={sz:.2f}m -> 落点 X={target_x:+.2f}m, Z={target_z:.2f}m"
        self.phase = "RALLY_TO_OPPONENT"
        self.phase_timer = 0.0
        return True

    def _apply_player_follow_through(self, racket: RacketState, swing_sensitivity: float) -> None:
        flight = self.flight
        hit = self.last_player_hit
        contact = self._player_contact_stroke
        if flight is None or flight.hitter != "player" or hit is None or hit.power < PLAYER_MIN_OVER_NET_POWER:
            return
        if contact is None or not racket.continues(contact):
            return
        if racket.swing_sample_at is not None and contact.swing_sample_at is not None:
            duration = racket.swing_sample_at - contact.swing_sample_at
            if duration <= 0.0:
                return
            speed = (racket.trail_length_px - contact.trail_length_px) / duration
            racket = replace(racket, speed_px_s=max(racket.speed_px_s, speed))
        reading = PlayerHitReading.from_swing(racket, swing_sensitivity)
        if reading is None or reading.power <= PLAYER_SMASH_POWER or reading.power <= hit.power:
            return

        old_speed = flight.constant_speed_m_s if flight.constant_speed_m_s is not None else player_smash_speed(hit.power)
        speed = player_smash_speed(reading.power)
        if speed <= old_speed:
            return

        # Keep the same progress along the path while shortening the remaining flight.
        ratio = old_speed / speed
        flight.duration *= ratio
        flight.elapsed *= ratio
        if flight.constant_speed_m_s is not None:
            flight.constant_speed_m_s = speed
        if self._smash_contact_time is not None:
            self._smash_contact_time *= ratio
        self.shuttle_vel = tuple(v / ratio for v in self.shuttle_vel)
        self.last_player_hit = replace(reading, yaw_deg=hit.yaw_deg)
        style = "玩家发球 · 扣球" if flight.is_serve else "扣球"
        flight.shot_label = self.banner_title = f"{style} (拍速 {reading.effective_speed_px_s:.0f}px/s)"

    def _return_intercept(self, flight: ShuttleFlight, elapsed: float) -> Tuple[float, float, float]:
        """Aim for a reachable descending shot, moving on to a lower interception if needed."""
        target = self.shuttle_pos
        for height in (self.RETURN_MAX_HEIGHT, 1.22, self.RETURN_MIN_HEIGHT):
            when = flight.descent_time(height)
            if when is None or when <= elapsed:
                continue
            point, _ = flight.sample(when / flight.duration)
            if point[2] >= 0.0:
                continue
            target = point
            run_time = max(0.0, when - elapsed - self.opp_reaction_cd)
            if math.hypot(point[0] - self.opp_x, point[2] - self.opp_z) <= (
                    self.OPPONENT_RUN_SPEED * run_time + self.OPPONENT_RACKET_REACH):
                break
        return target

    def _plan_smash(self, flight: ShuttleFlight) -> Optional[float]:
        """Plan a jump smash against a reachable high shot or a ball crossing near the net."""
        if not self._opponent_can_smash:
            return None
        candidates = []
        if -self.NET_SMASH_DISTANCE <= self.opp_z < 0.0:
            candidates.extend(flight.time_at_z(-z) for z in (0.65, 1.15, self.NET_SMASH_DISTANCE))
        if flight.peak_y >= self.SMASH_MIN_PEAK_HEIGHT:
            candidates.append(flight.descent_time(self.SMASH_CONTACT_HEIGHT))

        windup = self.SMASH_IMPACT_U / self.RETURN_SWING_RATE
        min_height, max_height = self.NET_SMASH_HEIGHT_RANGE
        for when in candidates:
            if when is None or when < windup:
                continue
            (x, y, z), _ = flight.sample(when / flight.duration)
            reach = max(0.0, when - self.opp_reaction_cd) * self.OPPONENT_RUN_SPEED + 0.60
            if z < -0.60 and min_height <= y <= max_height and math.hypot(x - self.opp_x, z - self.opp_z) <= reach:
                return when
        return None

    def _award_point(
        self,
        winner: str,
        reason: str,
        *, rebound: Optional[Tuple[float, float, float]] = None, body_hit: bool = False,
    ) -> None:
        """记录判分与碰撞后的速度，从当前视角继续播放。"""
        if rebound is None:
            # Use the final 20 ms of travel for the small forward hop of a landing shuttle.
            interval = min(0.02, self.flight.duration)
            before, _ = self.flight.sample(1.0 - interval / self.flight.duration)
            vx = (self.shuttle_pos[0] - before[0]) / interval
            vz = (self.shuttle_pos[2] - before[2]) / interval
            rebound = _floor_rebound((vx, self.shuttle_vel[1], vz))
        self._post_impact_velocity = rebound

        self.prev_player_score = self.player_score
        self.prev_opponent_score = self.opponent_score
        self.point_winner = winner
        self.point_reason = reason
        self._body_hit_point = body_hit

        if winner == "player":
            self.player_score += 1
            self.server = "player"
        else:
            self.opponent_score += 1
            self.server = "opponent"

        ps, os_ = self.player_score, self.opponent_score
        extra_note = (
            f"局分 {self.player_games} : {self.opponent_games}  ·  "
            f"下一球由【{'我方 PLAYER' if self.server == 'player' else self.opponent_name}】发球"
        )
        if ((ps >= 21 or os_ >= 21) and abs(ps - os_) >= 2) or ps >= 30 or os_ >= 30:
            self._pending_game_reset = True
            if ps > os_:
                self.player_games += 1
                extra_note = f"★ 我方拿下本局! 当前局分 {self.player_games} : {self.opponent_games} ★"
            else:
                self.opponent_games += 1
                extra_note = f"★ {self.opponent_name}拿下本局! 当前局分 {self.player_games} : {self.opponent_games} ★"
            if self.player_games >= 2 or self.opponent_games >= 2:
                champ = (
                    "我方赢得整场比赛冠军!"
                    if self.player_games > self.opponent_games
                    else f"{self.opponent_name}赢得整场比赛!"
                )
                extra_note = champ
                self.match_finished = True

        self.point_extra = extra_note
        self.banner_title = f"{'我方得分!' if winner == 'player' else '本球失分!'} · {reason}"
        self.banner_sub = f"比分 {self.prev_player_score:02d}:{self.prev_opponent_score:02d} → {ps:02d}:{os_:02d}"
        self.shuttle_visible = True
        self.phase = "POINT_AFTERMATH"
        self.phase_timer = 0.0

    def continue_after_game(self) -> None:
        if self.phase != "GAME_RESULT":
            return
        if self.match_finished:
            self.reset_match()
            return
        self.player_score = self.opponent_score = 0
        self.prev_player_score = self.prev_opponent_score = 0
        self._pending_game_reset = False
        self._begin_next_rally()

    def _begin_next_rally(self) -> None:
        self._replay_frames.clear()
        self._smash_contact_time = None
        self._body_hit_point = False
        self._last_snapshot = None
        self.opp_mood = "idle"
        self.opp_swing_timer = 0.0
        self._opp_jump_peak = 0.0
        self._serve_windup_started = False
        self.shuttle_visible = True
        self._trail.clear()
        self.phase_timer = 0.0
        if self.server == "opponent":
            self.opp_swing_style = "serve_ready"
            self.phase = "OPPONENT_SERVE"
        else:
            self.opp_swing_style = "clear"
            self.phase = "PLAYER_SERVE"
        self._place_for_serve()

    def _compute_opponent_jump_y(self) -> float:
        """发球时在抛球上升段保持双脚蓄力, 仅在击球瞬间 (u ∈ [0.46, 0.86], 峰值 u=0.66) 起跳。"""
        if self.opp_swing_timer <= 0.0 or self._opp_jump_peak <= 0.0:
            return 0.0
        u = max(0.0, min(1.0, 1.0 - self.opp_swing_timer))
        if self.opp_swing_style == "serve":
            if 0.46 <= u <= 0.86:
                return self._opp_jump_peak * math.sin(((u - 0.46) / 0.40) * math.pi)
            return 0.0
        return self._opp_jump_peak * math.sin(u * math.pi)

    def paused_snapshot(self) -> MatchSnapshot:
        if self._last_snapshot is None:
            z_range, x_range = compute_player_hit_bounds(*self.player_pos_m, self.settings)
            return self._make_snapshot(False, z_range, x_range, 0.0)
        return self._last_snapshot

    def _make_snapshot(
        self,
        in_hit_zone: bool,
        hit_z_range: Tuple[float, float],
        hit_x_range: Tuple[float, float],
        closeup_blend: float,
        *, opponent_jump_y: Optional[float] = None,
    ) -> MatchSnapshot:
        if closeup_blend > 0.15:
            look = (0.0, 0.04)
        else:
            lx = max(-1.0, min(1.0, (self.shuttle_pos[0] - self.opp_x) * 0.35))
            ly = max(-1.0, min(1.0, (self.shuttle_pos[1] - 1.35) * 0.45))
            look = (lx, ly)

        closeup_opp = (self.opp_x, 1.38, self.opp_z)

        self._last_snapshot = MatchSnapshot(
            phase=self.phase,
            player_score=self.player_score,
            opponent_score=self.opponent_score,
            prev_player_score=self.prev_player_score,
            prev_opponent_score=self.prev_opponent_score,
            player_games=self.player_games,
            opponent_games=self.opponent_games,
            match_finished=self.match_finished,
            server=self.server,
            banner_title=self.banner_title,
            banner_sub=self.banner_sub,
            in_hit_zone=in_hit_zone,
            hit_zone_range=hit_z_range,
            hit_x_range=hit_x_range,
            player_pos_m=self.player_pos_m,
            shuttle_pos=self.shuttle_pos,
            shuttle_vel=self.shuttle_vel,
            shuttle_visible=self.shuttle_visible,
            shuttle_trail=list(self._trail),
            opponent_pos=(self.opp_x, self.opp_z),
            opponent_vel=(self.opp_vx, self.opp_vz),
            opponent_run_blend=self.opp_run_blend,
            opponent_run_phase=self.opp_run_phase,
            opponent_swing_phase=self.opp_swing_timer,
            opponent_swing_style=self.opp_swing_style,
            opponent_jump_y=self._compute_opponent_jump_y() if opponent_jump_y is None else opponent_jump_y,
            opponent_mood=self.opp_mood,
            opponent_look=look,
            opponent_name=self.opponent_name,
            closeup_blend=closeup_blend,
            closeup_opponent_m=closeup_opp,
            point_winner=self.point_winner,
            point_reason=self.point_reason,
            point_extra=self.point_extra,
            point_anim_time=(self.phase_timer + self._point_zoom_duration if self.phase == "GAME_RESULT"
                             else self.phase_timer if self.phase == "POINT_ZOOM" else 0.0),
            point_anim_total=self._point_zoom_duration,
            landing_mark=self.landing_mark,
        )
        return self._last_snapshot
