"""实时人眼/身体空间追踪 (YOLO11-Pose) + 毫秒级羽毛球拍目标检测与轨迹追踪器。"""
from collections import deque
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Deque, List, Optional, Tuple

from .camera_devices import COMMON_CAPTURE_SIZES, DEFAULT_CAPTURE_SIZE
from .config import DEFAULT_POSE_MODEL, YOLO_CFG_DIR

YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CFG_DIR))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .racket_color import ColorRacketDetector, RacketColorProfile, preview_scale
from .filters import OneEuroFilter
from .geometry import (
    camera_focal_px,
    camera_to_screen_cm,
    estimate_distance_cm,
    pixel_to_camera_cm,
)


# A confirmed swing can straddle several render frames, but only briefly.
MAX_RACKET_SAMPLE_AGE = 0.17
PLAYER_FOLLOW_THROUGH_SEC = 0.300
MAX_MISSED_RACKET_FRAMES = 2
MIN_SWING_LENGTH_PX = 50.0
CORNER_COSINE = math.cos(math.radians(45))
DEFAULT_PREVIEW_SIZE = DEFAULT_CAPTURE_SIZE


@dataclass
class RacketState:
    """羽毛球拍目标检测网部位置与运动轨迹状态。"""
    detected: bool = False
    shape_confirmed: bool = False                                       # 来自摄像头的目标检测结果
    net_center_px: Tuple[float, float] = (420.0, 300.0)             # 球拍网部中心像素 (u, v)
    net_box_px: Optional[Tuple[int, int, int, int]] = None          # 球拍网部矩形框 (x1, y1, x2, y2)
    norm_xy: Tuple[float, float] = (0.35, -0.20)                    # 归一化位置 [-1,1], +X右 +Y上
    vel_px_s: Tuple[float, float] = (0.0, 0.0)                      # 像素速度 (vx, vy), +vx右 +vy下
    speed_px_s: float = 0.0                                         # 球拍网部移动速率 (px/s)
    trail_px: List[Tuple[float, float]] = field(default_factory=list)
    frame_width: int = 640
    swing_start_xy: Optional[Tuple[float, float]] = None  # beginning of latest moving segment, normalized
    trail_length_px: float = 0.0
    swing_started_at: Optional[float] = None
    swing_sample_at: Optional[float] = None

    @property
    def last_step_px(self) -> Optional[Tuple[float, float]]:
        if len(self.trail_px) < 2:
            return None
        (x0, y0), (x1, y1) = self.trail_px[-2:]
        return x1 - x0, y1 - y0

    def continues(self, earlier: "RacketState") -> bool:
        """Check that the same swing advanced in its original direction."""
        if (self.swing_start_xy is None or self.swing_start_xy != earlier.swing_start_xy
                or self.swing_started_at != earlier.swing_started_at
                or self.frame_width != earlier.frame_width or self.trail_length_px <= earlier.trail_length_px):
            return False
        vx, vy = self.vel_px_s
        ux, uy = earlier.vel_px_s
        return vx * ux + vy * uy >= CORNER_COSINE * math.hypot(vx, vy) * math.hypot(ux, uy)

    @property
    def swing_angle_deg(self) -> Optional[float]:
        vx, vy = self.vel_px_s
        if vx == 0 and vy == 0:
            return None
        if vy == 0:
            return 0.0 if vx > 0 else 180.0
        return math.degrees(math.atan2(-vy, vx))

    @classmethod
    def from_track(cls, history, fw: int, fh: int, **appearance):
        track = SwingTrack()
        state = cls()
        for x, y, t in history:
            state = track.observe(x, y, t, fw, fh, **appearance)
        return state


class SwingTrack:
    """Accumulate continuous racket motion and confirm upward strokes."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.last_return: Optional[RacketState] = None
        self.missed_frames = 0
        self.points = []
        self.distance = 0.0
        self.last_state = None
        self.changed_direction = False

    def _finish(self):
        self.points.clear()
        self.distance = 0.0
        self.last_state = None

    def missing(self):
        self.missed_frames += 1
        if self.missed_frames > MAX_MISSED_RACKET_FRAMES:
            # Keep an already confirmed stroke for the independent contact window.
            self._finish()
        return RacketState()

    @staticmethod
    def _two_frame_rise(rise, distance, box, fw, fh):
        # Reject mostly sideways jumps and jumps to small background patches.
        # At a frame edge the camera may only see a fraction of the racket.
        if rise < 0.45 * distance:
            return False
        if rise >= 0.25 * fh and box is not None:
            left, top, right, bottom = box
            clipped = left <= 0 or top <= 0 or right >= fw - 1 or bottom >= fh - 1
            if not clipped and max(right - left, bottom - top) < 0.20 * fh:
                return False
        return True

    def observe(self, x, y, now, fw, fh, **appearance):
        continued_motion = False
        self.changed_direction = False
        self.missed_frames = 0
        if self.points:
            px, py, pt = self.points[-1]
            dt = now - pt
            if dt == 0 and self.last_state is not None:
                return self.last_state
            if dt <= 0:
                self._finish()
            else:
                dx, dy = x - px, y - py
                length = math.hypot(dx, dy)
                if length <= 0.5 * fw / 640:
                    self._finish()
                elif len(self.points) >= 2:
                    ax, ay, _ = self.points[-2]
                    ux, uy = px - ax, py - ay
                    previous_length = math.hypot(ux, uy)
                    dot = dx * ux + dy * uy
                    if dot <= CORNER_COSINE * length * previous_length:
                        continued_motion = dot > 0 and previous_length >= 0.02 * fw
                        self.changed_direction = True
                        self._finish()
                        # The corner is also the start of the new two-frame stroke.
                        self.points.append((px, py, pt))
                if self.points:
                    self.distance += length

        self.points.append((x, y, now))
        state = RacketState(detected=True, frame_width=fw, net_center_px=(x, y),
                            norm_xy=(2 * x / fw - 1, 1 - 2 * y / fh),
                            trail_px=[(u, v) for u, v, _ in self.points],
                            trail_length_px=self.distance, **appearance)
        if self.distance >= MIN_SWING_LENGTH_PX and len(self.points) >= 2:
            ax, ay, start = self.points[0]
            dx, dy = x - ax, y - ay
            chord = math.hypot(dx, dy)
            if chord >= 0.010 * fw:
                state.speed_px_s = self.distance / (now - start)
                state.vel_px_s = (state.speed_px_s * dx / chord, state.speed_px_s * dy / chord)
                confirmed = (len(self.points) >= 3 or continued_motion
                             or self._two_frame_rise(-dy, chord, state.net_box_px, fw, fh))
                if confirmed and dy < 0.0 and y < self.points[-2][1]:
                    state.swing_start_xy = (2 * ax / fw - 1, 1 - 2 * ay / fh)
                    state.swing_started_at = start
                    state.swing_sample_at = now
        # The turn ends the measured segment, but a confirmed return can still
        # meet the incoming shuttle. Retain the original camera timestamp.
        if state.swing_start_xy is not None:
            self.last_return = state
        self.last_state = state
        return state


@dataclass
class EyeSample:
    """单帧人眼/身体空间位置与球拍追踪快照。"""
    detected: bool = False
    both_eyes: bool = False
    mid_px: Tuple[float, float] = (320.0, 240.0)          # 两眼中间像素坐标 (u, v)
    left_eye_px: Optional[Tuple[float, float]] = None
    right_eye_px: Optional[Tuple[float, float]] = None
    ipd_px: float = 0.0
    frame_size: Tuple[int, int] = DEFAULT_PREVIEW_SIZE
    capture_size: Optional[Tuple[int, int]] = None  # Delivered size before tracking downsampling.
    requested_size: Tuple[int, int] = DEFAULT_CAPTURE_SIZE
    raw_cam_cm: Tuple[float, float] = (0.0, 0.0)          # 相对摄像头中心水平/垂直偏移 (cm)
    est_dist_cm: Optional[float] = None                   # 融合瞳距与肩宽估算的人距 (cm, 用于前后移动)
    racket: RacketState = field(default_factory=RacketState)
    infer_ms: float = 0.0                                 # 球拍目标检测耗时 (ms)
    pose_ms: float = 0.0                                  # 异步人眼Pose耗时 (ms)
    cam_fps: float = 0.0
    device_label: str = "初始化中..."
    camera_index: int = 0
    camera_name: str = ""
    camera_ok: bool = False
    error_msg: str = ""
    timestamp: float = 0.0
    enrollment_profile: Optional[RacketColorProfile] = None
    manual_roi: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False, compare=False)
    enrollment_seq: int = 0
    enrollment_status: str = "请将球拍举到画面中"
    eye_pairs: Optional[int] = None  # No count until the current camera has a pose result.


def _probe_device(models: List[YOLO], preferred: Optional[str] = None) -> Tuple[str, bool, str]:
    """自动选择并实测可用的硬件加速后端 (CUDA FP16 -> Apple Metal MPS -> CPU)。"""
    dummy = np.zeros((128, 128, 3), dtype=np.uint8)
    candidates = []
    if preferred:
        candidates.append((preferred, preferred.startswith("cuda"), f"指定 ({preferred})"))
    else:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            candidates.append(("cuda:0", True, f"CUDA ({gpu_name})"))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            candidates.append(("mps", False, "Apple MPS (GPU)"))
        candidates.append(("cpu", False, "CPU (YOLO)"))

    for dev, use_half, label in candidates:
        try:
            for m in models:
                m.predict(
                    dummy,
                    device=dev,
                    half=use_half,
                    imgsz=128,
                    conf=0.5,
                    verbose=False,
                )
            return dev, use_half, label
        except Exception as exc:  # noqa: BLE001
            print(f"[YOLO] 设备 {dev} 预热回退 ({exc})")
    return "cpu", False, "CPU"


def _probe_camera_size(cap, requested):
    if requested is not None:
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested[1])
        except cv2.error:
            return None
    try:
        cap.set(cv2.CAP_PROP_FPS, 30)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass  # These latency hints are optional on fixed-rate cameras.
    # Drivers may acknowledge an unsupported mode or return a buffered frame at the old size.
    previous = None
    for _ in range(8):
        try:
            ok, frame = cap.read()
        except cv2.error:
            return None
        if ok and frame is not None and frame.size:
            height, width = frame.shape[:2]
            size = width, height
            if size == previous:
                return size
            previous = size
        else:
            time.sleep(0.03)
    return None


def _open_camera(cam_index: int, preferred=DEFAULT_CAPTURE_SIZE, previous=None) -> Optional[cv2.VideoCapture]:
    backends = []
    if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
        backends.append(cv2.CAP_AVFOUNDATION)
    elif sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)
    backends.append(cv2.CAP_ANY)

    fallbacks = []
    same_aspect = [s for s in COMMON_CAPTURE_SIZES if s[0] * preferred[1] == s[1] * preferred[0]]
    requests = dict.fromkeys((None, preferred, previous, *same_aspect))
    for backend in backends:
        cap = cv2.VideoCapture(cam_index, backend)
        if cap is None:
            continue
        seen = set()
        if cap.isOpened():
            for requested in dict.fromkeys((*requests, *COMMON_CAPTURE_SIZES)):
                if seen and requested not in requests:
                    break  # Try other aspect ratios only if the camera has no working fallback yet.
                size = _probe_camera_size(cap, requested)
                if size is None or size in seen:
                    continue
                seen.add(size)
                w, h = size
                if size == preferred:
                    print(f"[Camera] 实际采集 {w} × {h}")
                    return cap
                rank = (size != previous, abs(w / h - preferred[0] / preferred[1]), abs(w - preferred[0]))
                fallbacks.append((rank, backend, requested))
        cap.release()

    # Restore a known readable mode, including the untouched device default.
    for _, backend, requested in sorted(fallbacks, key=lambda item: item[0]):
        cap = cv2.VideoCapture(cam_index, backend)
        if cap is None:
            continue
        size = _probe_camera_size(cap, requested) if cap.isOpened() else None
        if size is not None:
            print(f"[Camera] 实际采集 {size[0]} × {size[1]}")
            return cap
        cap.release()
    return None


class EyeTracker:
    def __init__(
        self,
        model_path: Path = DEFAULT_POSE_MODEL,
        cam_index: int = 0,
        cam_name: str = "",
        device: Optional[str] = None,
        imgsz: int = 256,
        rim_color=None,
        capture_size=DEFAULT_CAPTURE_SIZE,
        racket_color_data=None,
    ):
        self.model_path = Path(model_path)
        self.preferred_device = device
        self.imgsz = max(192, min(320, int(imgsz)))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cam_req_seq: int = 1
        self._target_cam_index: int = cam_index
        self._target_size = capture_size
        self._target_cam_name: str = cam_name or f"摄像头 {cam_index}"

        self._sample = EyeSample(
            camera_index=cam_index,
            camera_name=self._target_cam_name,
        )
        self._debug_rgb: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self.diagnostic_recording = None

        # 异步 Pose 共享槽位
        self._pose_lock = threading.Lock()
        self._pose_event = threading.Event()
        self._pending_pose_frame: Optional[Tuple[int, np.ndarray]] = None
        self._latest_eye_det: Optional[Tuple] = None
        self._eye_pairs = 0
        self._pose_camera_seq = self._cam_req_seq
        self._latest_wrists: List[Tuple] = []
        self._latest_sh_px: float = 0.0
        self._latest_pose_ms: float = 0.0
        self._latest_pose_ts: float = 0.0
        self._dev_label: str = "初始化中..."
        self._sh_to_eye_ratio: float = 5.5

        # 球拍历史轨迹队列: (u_px, v_px, timestamp)
        self._racket_track = SwingTrack()
        profile = RacketColorProfile.from_dict(racket_color_data)
        if profile is None and rim_color is not None:
            profile = ColorRacketDetector.from_swatch(rim_color)
        self._color_detector = ColorRacketDetector(profile)
        self._enrolling = profile is None
        self._enrollment_seq = 1
        self._recent_swings: Deque[Tuple[float, RacketState]] = deque()

        self.eye_distance_cm: float = 50.0
        self.camera_hfov_deg: float = 65.0
        self._serve_center_cm: Optional[float] = None

        self._filter_x = OneEuroFilter(min_cutoff=1.2, beta=0.06)
        self._filter_y = OneEuroFilter(min_cutoff=1.2, beta=0.06)
        self._filter_z = OneEuroFilter(min_cutoff=0.95, beta=0.045)
        self._last_valid_xy: Tuple[float, float] = (0.0, 0.0)
        self._last_valid_z: float = 50.0
        self._last_detect_time: float = 0.0

        self._pose_thread = threading.Thread(target=self._pose_worker, name="YOLOPoseWorker", daemon=True)
        self._thread = threading.Thread(target=self._worker, name="CameraTracker", daemon=True)

    def start(self) -> None:
        self._pose_thread.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._pose_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.6)
        if self._pose_thread.is_alive():
            self._pose_thread.join(timeout=1.2)

    def switch_camera(self, cam_index: int, cam_name: str = "", resolution=DEFAULT_CAPTURE_SIZE) -> None:
        with self._lock:
            self._target_cam_index = int(cam_index)
            self._target_size = resolution
            self._target_cam_name = cam_name or f"摄像头 {cam_index}"
            self._color_detector = ColorRacketDetector(self._color_detector.profile)
            self._cam_req_seq += 1
            self._enrollment_seq += 1
            self._debug_rgb = None
            self._recent_swings.clear()
            self._racket_track.clear()
            self._sample = EyeSample(camera_index=cam_index, camera_name=self._target_cam_name,
                                     requested_size=resolution)
        with self._pose_lock:
            self._pose_camera_seq = self._cam_req_seq
            self._pending_pose_frame = None
            self._eye_pairs = 0
            self._latest_pose_ts = 0.0
            self._latest_eye_det = None
            self._latest_wrists = []
            self._latest_sh_px = 0.0
        self.reset_filters()

    def update_filter_params(self, smoothing: float) -> None:
        s = max(0.0, min(1.0, smoothing))
        min_cutoff = 3.2 * ((1.0 - s) ** 1.6) + 0.35
        beta = 0.14 * (1.0 - 0.75 * s) + 0.01
        self._filter_x.min_cutoff = min_cutoff
        self._filter_y.min_cutoff = min_cutoff
        self._filter_x.beta = beta
        self._filter_y.beta = beta
        self._filter_z.min_cutoff = max(0.30, min_cutoff * 0.75)
        self._filter_z.beta = max(0.01, beta * 0.75)

    def reset_filters(self) -> None:
        self._serve_center_cm = None
        self._filter_x.reset()
        self._filter_y.reset()
        self._filter_z.reset()

    def center_on_serve(self, sample: EyeSample) -> None:
        self._serve_center_cm = sample.raw_cam_cm[0]
        self._filter_x.reset()
        self._last_valid_xy = (0.0, self._last_valid_xy[1])

    def get_snapshot(self) -> Tuple[EyeSample, Optional[np.ndarray], int]:
        with self._lock:
            return self._sample, self._debug_rgb, self._frame_seq

    def _publish_camera_frame(self, sample, preview_rgb, frame_bgr=None, **tracking):
        """Called with the tracker lock held, alongside the snapshot update."""
        self._sample = sample
        self._debug_rgb = preview_rgb
        self._frame_seq += 1
        recording = self.diagnostic_recording
        if recording is not None:
            # The enrollment ROI contains image arrays. Keep the sample metadata here.
            data = {key: value for key, value in vars(sample).items() if key != "manual_roi"}
            recording.record("camera", {"seq": self._frame_seq, "sample": data, **tracking}, frame_bgr)

    def recent_swing(self, now: float, since: float, sample: Optional[EyeSample] = None,
                     *, max_age: float = MAX_RACKET_SAMPLE_AGE, for_return: bool = False) -> Optional[RacketState]:
        """Use the confirmed stroke in the displayed sample, or one buffered between frames."""
        cutoff = max(since, now - max_age)
        if sample is not None and cutoff <= sample.timestamp <= now and sample.racket.swing_start_xy is not None:
            return sample.racket
        with self._lock:
            if for_return:
                stroke = self._racket_track.last_return
                if stroke is not None and cutoff <= stroke.swing_sample_at <= now:
                    return stroke
            return next((r for t, r in reversed(self._recent_swings) if cutoff <= t <= now), None)

    def get_filtered_pose_cm(
        self,
        sample: EyeSample,
        screen_h_cm: float,
        camera_offset_cm: float,
        calib_x_cm: float,
        calib_y_cm: float,
        fallback_z_cm: float,
        now: float,
    ) -> Tuple[float, float, float, Tuple[float, float, float]]:
        """返回平滑后的 (ex_cm, ey_cm, est_z_cm, (uncalib_x, uncalib_y, raw_z))。"""
        xc, yc = sample.raw_cam_cm
        uncalib_x, uncalib_y = camera_to_screen_cm(
            xc, yc, screen_h_cm, camera_offset_cm, 0.0, 0.0
        )
        raw_z = sample.est_dist_cm if (sample.est_dist_cm is not None and sample.est_dist_cm > 12.0) else fallback_z_cm

        if sample.detected:
            rx = uncalib_x + calib_x_cm if self._serve_center_cm is None else xc - self._serve_center_cm
            ry = uncalib_y + calib_y_cm
            fx = self._filter_x(rx, now)
            fy = self._filter_y(ry, now)
            fz = self._filter_z(raw_z, now) if sample.est_dist_cm is not None else self._last_valid_z
            self._last_valid_xy = (fx, fy)
            if sample.est_dist_cm is not None:
                self._last_valid_z = fz
            self._last_detect_time = now
            return fx, fy, self._last_valid_z, (uncalib_x, uncalib_y, raw_z)

        dt_lost = now - self._last_detect_time if self._last_detect_time > 0 else 99.0
        if dt_lost < 0.65:
            return self._last_valid_xy[0], self._last_valid_xy[1], self._last_valid_z, (0.0, 0.0, fallback_z_cm)
        decay = math.exp(-1.8 * (dt_lost - 0.65))
        z_blend = fallback_z_cm + (self._last_valid_z - fallback_z_cm) * decay
        return self._last_valid_xy[0] * decay, self._last_valid_xy[1] * decay, z_blend, (0.0, 0.0, fallback_z_cm)

    # ---------------- 异步 YOLO Pose 人眼/身体追踪线程 ----------------
    def _pose_worker(self) -> None:
        try:
            pose_arg = str(self.model_path) if self.model_path.exists() else "yolo11n-pose.pt"
            pose_model = YOLO(pose_arg)
            device, use_half, dev_label = _probe_device([pose_model], self.preferred_device)
            with self._pose_lock:
                self._dev_label = dev_label
            print(f"[Tracker] 已启用YOLO11-Pose 人体追踪 | 后端: {dev_label}")
        except Exception as exc:  # noqa: BLE001
            with self._pose_lock:
                self._dev_label = "Pose加载失败"
            with self._lock:
                self._sample.error_msg = str(exc)
            return

        while not self._stop_event.is_set():
            self._pose_event.wait(timeout=0.05)
            if self._stop_event.is_set():
                break
            with self._pose_lock:
                pending = self._pending_pose_frame
                self._pending_pose_frame = None
                self._pose_event.clear()
            if pending is None:
                continue
            camera_seq, frame = pending

            fh, fw = frame.shape[:2]
            t0 = time.perf_counter()
            try:
                pose_res = pose_model.predict(
                    frame,
                    device=device,
                    half=use_half,
                    imgsz=self.imgsz,
                    conf=0.25,
                    classes=[0],
                    verbose=False,
                )[0]
                pose_ms = (time.perf_counter() - t0) * 1000.0
                eye_det, wrists, sh_px, pairs = self._extract_eyes_wrists_shoulders(pose_res, fw, fh)
                with self._pose_lock:
                    if camera_seq != self._pose_camera_seq:
                        continue
                    self._eye_pairs = pairs
                    self._latest_eye_det = eye_det
                    self._latest_wrists = wrists
                    self._latest_sh_px = sh_px
                    self._latest_pose_ms = pose_ms
                    self._latest_pose_ts = time.perf_counter()
            except Exception:  # noqa: BLE001
                pass

    # ---------------- 主采集 + 实时球拍预览线程 ----------------
    def _worker(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        active_req_seq = -1
        active_cam_idx = 0
        active_cam_name = ""
        capture_size = None
        fps_ema = 0.0
        t_prev_loop = time.perf_counter()
        fail_ticks = 0

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    req_seq = self._cam_req_seq
                    req_idx = self._target_cam_index
                    req_name = self._target_cam_name
                    req_size = self._target_size
                with self._pose_lock:
                    dev_label = self._dev_label

                if req_seq != active_req_seq:
                    previous = capture_size if req_idx == active_cam_idx else None
                    capture_size = None
                    if cap is not None:
                        cap.release()
                        cap = None
                    active_req_seq = req_seq
                    active_cam_idx = req_idx
                    active_cam_name = req_name
                    fps_ema = 0.0
                    fail_ticks = 0

                    switching_rgb = self._make_placeholder_rgb(
                        *DEFAULT_PREVIEW_SIZE, f"OPENING CAM [{active_cam_idx}]...", dev_label
                    )
                    with self._lock:
                        if active_req_seq != self._cam_req_seq:
                            continue
                        sample = EyeSample(
                            camera_ok=False,
                            device_label=dev_label,
                            camera_index=active_cam_idx,
                            camera_name=active_cam_name,
                            requested_size=req_size,
                            timestamp=time.perf_counter(),
                        )
                        self._publish_camera_frame(sample, switching_rgb)

                    cap = _open_camera(active_cam_idx, req_size, previous)
                    if active_req_seq != self._cam_req_seq:
                        continue
                    t_prev_loop = time.perf_counter()
                    if cap is None:
                        msg = f"无法打开摄像头 [{active_cam_idx}] {active_cam_name}"
                        print(f"[Camera] {msg}")
                        err_rgb = self._make_placeholder_rgb(
                            *DEFAULT_PREVIEW_SIZE, f"CAM [{active_cam_idx}] UNAVAILABLE", dev_label
                        )
                        with self._lock:
                            if active_req_seq != self._cam_req_seq:
                                continue
                            sample = EyeSample(
                                camera_ok=False,
                                device_label=dev_label,
                                camera_index=active_cam_idx,
                                camera_name=active_cam_name,
                                error_msg=msg,
                                requested_size=req_size,
                                timestamp=time.perf_counter(),
                            )
                            self._publish_camera_frame(sample, err_rgb)
                    else:
                        print(f"[Camera] 已启用摄像头 [{active_cam_idx}]: {active_cam_name}")

                if cap is None:
                    time.sleep(0.06)
                    continue

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    with self._lock:
                        if active_req_seq == self._cam_req_seq:
                            self._racket_track.missing()
                    fail_ticks += 1
                    if fail_ticks > 45:
                        with self._pose_lock:
                            if self._pose_camera_seq == active_req_seq:
                                self._eye_pairs = 0
                                self._pose_camera_seq = -1
                        cap.release()
                        cap = None
                        err_rgb = self._make_placeholder_rgb(
                            *DEFAULT_PREVIEW_SIZE, f"CAM [{active_cam_idx}] DISCONNECTED", dev_label
                        )
                        with self._lock:
                            if active_req_seq != self._cam_req_seq:
                                continue
                            sample = EyeSample(
                                camera_ok=False,
                                device_label=dev_label,
                                camera_index=active_cam_idx,
                                camera_name=active_cam_name,
                                error_msg="摄像头信号中断",
                                requested_size=req_size,
                                timestamp=time.perf_counter(),
                            )
                            self._publish_camera_frame(sample, err_rgb)
                    else:
                        time.sleep(0.012)
                    continue
                read_failures = fail_ticks
                fail_ticks = 0

                t_now = time.perf_counter()
                dt_loop = max(t_now - t_prev_loop, 1e-4)
                t_prev_loop = t_now
                inst_fps = 1.0 / dt_loop
                fps_ema = inst_fps if fps_ema <= 0 else (0.88 * fps_ema + 0.12 * inst_fps)

                h0, w0 = frame_bgr.shape[:2]
                capture_size = (w0, h0)
                preview_w = DEFAULT_PREVIEW_SIZE[0]
                if w0 > preview_w:
                    new_h = int(round(h0 * preview_w / w0))
                    frame_bgr = cv2.resize(frame_bgr, (preview_w, new_h), interpolation=cv2.INTER_LINEAR)
                frame_bgr = cv2.flip(frame_bgr, 1)
                fh, fw = frame_bgr.shape[:2]

                # 非阻塞投递给异步 Pose 线程更新人眼/双肩坐标
                with self._pose_lock:
                    self._pending_pose_frame = (active_req_seq, frame_bgr)
                    self._pose_event.set()
                    pose_age = t_now - self._latest_pose_ts if self._latest_pose_ts > 0 else 99.0
                    eye_det = self._latest_eye_det if pose_age < 0.45 else None
                    eye_pairs = self._eye_pairs if pose_age < 0.45 else (0 if self._latest_pose_ts else None)
                    wrists = self._latest_wrists if pose_age < 0.45 else []
                    sh_px = self._latest_sh_px if pose_age < 0.45 else 0.0
                    pose_ms = self._latest_pose_ms
                    dev_label = self._dev_label

                vis_bgr = frame_bgr.copy()
                dist_ref_cm = self.eye_distance_cm
                hfov_deg = self.camera_hfov_deg
                center_cm = self._serve_center_cm or 0.0
                with self._lock:
                    if active_req_seq != self._cam_req_seq:
                        continue
                    enrolling = self._enrolling
                    enrollment_seq = self._enrollment_seq
                    detector = self._color_detector
                    last = self._racket_track.last_state
                    previous = last.net_center_px if last is not None else None
                start = time.perf_counter()
                profile = manual_roi = head = None
                enrollment_status = ""
                if enrolling:
                    profile, manual_roi, enrollment_status = detector.enrollment_frame(
                        frame_bgr, vis_bgr, eye_det, wrists)
                else:
                    detection = detector.detect(frame_bgr, eye_det, wrists, previous,
                                                last.last_step_px if last is not None else None)
                    if detection is not None:
                        head = detection[:2]
                racket_ms = (time.perf_counter() - start) * 1000
                with self._lock:
                    if active_req_seq != self._cam_req_seq or enrollment_seq != self._enrollment_seq:
                        continue
                    racket_state = self._track_racket(head, fw, fh, t_now)
                # Draw guides and eye circles only on the preview, after tracking.
                cx_i = round(fw / 2 + center_cm * camera_focal_px(fw, hfov_deg) / dist_ref_cm)
                cy_i = fh // 2
                for yy in range(8, fh - 8, 18):
                    cv2.line(vis_bgr, (cx_i, yy), (cx_i, min(fh - 8, yy + 9)), (80, 96, 118), 1, cv2.LINE_AA)
                cv2.line(vis_bgr, (cx_i - 10, cy_i), (cx_i + 10, cy_i), (105, 125, 145), 1, cv2.LINE_AA)

                self._draw_racket_annotations(vis_bgr, racket_state)

                if eye_det is not None:
                    mid_u, mid_v, eye_l, eye_r, ipd_px, both_ok = eye_det
                    xc_cm, yc_cm = pixel_to_camera_cm(mid_u, mid_v, fw, fh, hfov_deg, dist_ref_cm)
                    est_d = self._fuse_distance_cm(ipd_px, both_ok, sh_px, fw, hfov_deg)
                    self._draw_eye_annotations(vis_bgr, mid_u, mid_v, eye_l, eye_r, ipd_px, xc_cm - center_cm, yc_cm, est_d)
                    sample = EyeSample(
                        detected=True,
                        eye_pairs=eye_pairs,
                        both_eyes=both_ok,
                        mid_px=(mid_u, mid_v),
                        left_eye_px=eye_l,
                        right_eye_px=eye_r,
                        ipd_px=ipd_px,
                        frame_size=(fw, fh),
                        raw_cam_cm=(xc_cm, yc_cm),
                        est_dist_cm=est_d,
                        racket=racket_state,
                        infer_ms=racket_ms,
                        pose_ms=pose_ms,
                        cam_fps=fps_ema,
                        device_label=dev_label,
                        camera_index=active_cam_idx,
                        camera_name=active_cam_name,
                        camera_ok=True,
                        timestamp=t_now,
                    )
                else:
                    sample = EyeSample(
                        detected=False,
                        eye_pairs=eye_pairs,
                        both_eyes=False,
                        frame_size=(fw, fh),
                        racket=racket_state,
                        infer_ms=racket_ms,
                        pose_ms=pose_ms,
                        cam_fps=fps_ema,
                        device_label=dev_label,
                        camera_index=active_cam_idx,
                        camera_name=active_cam_name,
                        camera_ok=True,
                        timestamp=t_now,
                    )

                sample.enrollment_seq = enrollment_seq
                sample.enrollment_status = enrollment_status
                sample.enrollment_profile = profile
                sample.manual_roi = manual_roi
                sample.capture_size = capture_size
                sample.requested_size = req_size
                vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
                with self._lock:
                    if active_req_seq != self._cam_req_seq or enrollment_seq != self._enrollment_seq:
                        continue
                    self._publish_camera_frame(
                        sample, vis_rgb, frame_bgr, pose_age_s=pose_age, wrists_px=wrists,
                        shoulders_px=sh_px, raw_racket_head=head, camera_read_failures=read_failures,
                        serve_center_cm=center_cm, enrolling=enrolling,
                    )
        finally:
            if cap is not None:
                cap.release()

    def _fuse_distance_cm(
        self, ipd_px: float, both_ok: bool, sh_px: float, fw: int, hfov_deg: float
    ) -> Optional[float]:
        """融合双目瞳距与双肩像素跨度估算人体离摄像头距离, 兼顾近景与持拍远景前后移动稳定性。"""
        d_eye = estimate_distance_cm(ipd_px, fw, hfov_deg, ipd_cm=6.3) if (both_ok and ipd_px >= 8.0) else None
        d_sh = (camera_focal_px(fw, hfov_deg) * 35.0 / sh_px) if sh_px >= 24.0 else None

        if d_eye is not None and d_sh is not None:
            ratio = sh_px / max(1.0, ipd_px)
            if 3.2 <= ratio <= 8.2:
                self._sh_to_eye_ratio = 0.90 * self._sh_to_eye_ratio + 0.10 * ratio
            d_sh_cal = camera_focal_px(fw, hfov_deg) * (6.3 * self._sh_to_eye_ratio) / sh_px
            est = 0.45 * d_eye + 0.55 * d_sh_cal
        elif d_sh is not None:
            est = camera_focal_px(fw, hfov_deg) * (6.3 * self._sh_to_eye_ratio) / sh_px
        elif d_eye is not None:
            est = d_eye
        else:
            return None
        return max(18.0, min(260.0, est))

    def set_enrolling(self, enabled):
        with self._lock:
            if enabled:
                self._color_detector = ColorRacketDetector(self._color_detector.profile)
            self._enrolling = enabled
            self._enrollment_seq += 1

    def confirm_enrollment(self, sample, save):
        with self._lock:
            # A newer capture may already be available when the click arrives.
            # Commit the candidate shown on screen, from the active camera setup.
            if (not self._enrolling or sample is None or not self._sample.camera_ok
                    or sample.enrollment_seq != self._enrollment_seq or not sample.camera_ok):
                return False
            profile = sample.enrollment_profile
            if profile is None and sample.manual_roi is not None:
                profile = self._color_detector.manual_profile(sample.manual_roi)
            if profile is None:
                return False
            save(sample, profile)
            self._color_detector.profile = profile
            self._racket_track.clear()
            self._recent_swings.clear()
            self._enrolling = False
            self._enrollment_seq += 1
            return True

    def _track_racket(self, head, fw, fh, now):
        if head is not None:
            center, box = head
            racket = self._racket_track.observe(*center, now, fw, fh, shape_confirmed=True,
                                                net_box_px=box)
            if self._racket_track.changed_direction or len(racket.trail_px) == 2:
                self._recent_swings.clear()
            if racket.swing_start_xy is not None:
                while self._recent_swings and now - self._recent_swings[0][0] > PLAYER_FOLLOW_THROUGH_SEC:
                    self._recent_swings.popleft()
                if not self._recent_swings or self._recent_swings[-1][1] is not racket:
                    self._recent_swings.append((now, racket))
            return racket

        return self._racket_track.missing()

    @staticmethod
    def _extract_eyes_wrists_shoulders(
        pose_res, fw: int, fh: int
    ) -> Tuple[Optional[Tuple], List[Tuple], float, int]:
        """从 YOLO11-Pose 提取最佳观众的双眼、持拍手腕及双肩跨度 (用于前后移动距离解算)。"""
        kpts = getattr(pose_res, "keypoints", None)
        boxes = getattr(pose_res, "boxes", None)
        if kpts is None or kpts.xy is None or len(kpts.xy) == 0:
            return None, [], 0.0, 0

        xy_all = kpts.xy.detach().cpu().numpy()
        conf_all = (
            kpts.conf.detach().cpu().numpy()
            if kpts.conf is not None
            else np.ones(xy_all.shape[:2], dtype=np.float32)
        )
        box_xyxy = (
            boxes.xyxy.detach().cpu().numpy()
            if (boxes is not None and boxes.xyxy is not None and len(boxes.xyxy) == len(xy_all))
            else None
        )

        best_score = -1.0
        best_eye = None
        best_idx = -1
        pairs = 0

        for i in range(len(xy_all)):
            pts = xy_all[i]
            cfs = conf_all[i]
            if len(pts) < 3:
                continue
            p1, c1 = pts[1], float(cfs[1])
            p2, c2 = pts[2], float(cfs[2])
            p0, c0 = pts[0], float(cfs[0])

            valid1 = c1 >= 0.28 and 1.0 < p1[0] < fw - 1.0 and 1.0 < p1[1] < fh - 1.0
            valid2 = c2 >= 0.28 and 1.0 < p2[0] < fw - 1.0 and 1.0 < p2[1] < fh - 1.0

            if valid1 and valid2:
                pairs += 1
                if p1[0] <= p2[0]:
                    el, er = (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))
                else:
                    el, er = (float(p2[0]), float(p2[1])), (float(p1[0]), float(p1[1]))
                mid_u = 0.5 * (el[0] + er[0])
                mid_v = 0.5 * (el[1] + er[1])
                ipd = math.hypot(er[0] - el[0], er[1] - el[1])
                center_bias = 1.0 - 0.35 * abs(mid_u - fw * 0.5) / (fw * 0.5)
                score = max(ipd, 10.0) * (0.5 * (c1 + c2)) * max(center_bias, 0.3)
                cand = (mid_u, mid_v, el, er, ipd, True)
            elif valid1 or valid2:
                pe = p1 if valid1 else p2
                ce = c1 if valid1 else c2
                el = (float(pe[0]), float(pe[1]))
                mid_u = float(p0[0]) if (c0 >= 0.35 and 1.0 < p0[0] < fw - 1.0) else float(pe[0])
                mid_v = float(pe[1])
                est_ipd = 38.0
                if box_xyxy is not None:
                    est_ipd = max(24.0, 0.22 * float(box_xyxy[i][2] - box_xyxy[i][0]))
                score = est_ipd * ce * 0.45
                cand = (mid_u, mid_v, el, None, est_ipd, False)
            else:
                continue

            if score > best_score:
                best_score = score
                best_eye = cand
                best_idx = i

        wrists = []
        shoulder_px = 0.0
        if best_idx >= 0:
            pts = xy_all[best_idx]
            cfs = conf_all[best_idx]
            if len(pts) >= 7:
                s1, sc1 = pts[5], float(cfs[5])
                s2, sc2 = pts[6], float(cfs[6])
                if (
                    sc1 >= 0.35
                    and sc2 >= 0.35
                    and 1.0 < s1[0] < fw - 1.0
                    and 1.0 < s2[0] < fw - 1.0
                ):
                    shoulder_px = float(math.hypot(s2[0] - s1[0], s2[1] - s1[1]))
            if len(pts) >= 11:
                for w_i, e_i in ((9, 7), (10, 8)):
                    wc = float(cfs[w_i])
                    wx, wy = float(pts[w_i][0]), float(pts[w_i][1])
                    if wc >= 0.20 and 1.0 < wx < fw - 1.0 and 1.0 < wy < fh - 1.0:
                        ec = float(cfs[e_i])
                        ex, ey = float(pts[e_i][0]), float(pts[e_i][1])
                        elbow = (ex, ey) if (ec >= 0.20 and 1.0 < ex < fw - 1.0) else None
                        wrists.append((w_i, (wx, wy), elbow))

        return best_eye, wrists, shoulder_px, pairs

    @staticmethod
    def _draw_racket_annotations(img: np.ndarray, racket: RacketState, is_rgb: bool = False) -> None:
        """在摄像头预览中绘制球拍检测框、弦网示意和拍速读数。"""
        def _c(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
            return (bgr[2], bgr[1], bgr[0]) if is_rgb else bgr

        if racket.detected and racket.net_box_px is not None:
            x1, y1, x2, y2 = racket.net_box_px
            cx, cy = int(round(racket.net_center_px[0])), int(round(racket.net_center_px[1]))
            rx = max(8, (x2 - x1) // 2)
            ry = max(8, (y2 - y1) // 2)

            box_col = _c((35, 225, 145))
            cv2.rectangle(img, (x1, y1), (x2, y2), _c((15, 25, 40)), 4, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), box_col, 2, cv2.LINE_AA)
            cv2.ellipse(img, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, _c((80, 240, 255)), 1, cv2.LINE_AA)
            for off in (-0.42, 0.0, 0.42):
                dx_i = int(round(rx * off))
                vh = int(round(ry * math.sqrt(max(0.0, 1.0 - off * off))))
                cv2.line(img, (cx + dx_i, cy - vh), (cx + dx_i, cy + vh), _c((90, 210, 235)), 1, cv2.LINE_AA)
                dy_i = int(round(ry * off))
                hw = int(round(rx * math.sqrt(max(0.0, 1.0 - off * off))))
                cv2.line(img, (cx - hw, cy + dy_i), (cx + hw, cy + dy_i), _c((90, 210, 235)), 1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), 4, _c((45, 245, 255)), -1, cv2.LINE_AA)

            tag = f"ColorRacket {racket.speed_px_s:.0f}px/s"
            scale = preview_scale(img)
            tx = max(6, min(img.shape[1] - round(195 * scale), x1))
            ty = max(round(18 * scale), y1 - 7)
            cv2.putText(img, tag, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 0, 0), max(1, round(3 * scale)), cv2.LINE_AA)
            cv2.putText(img, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, _c((55, 245, 165)), max(1, round(scale)), cv2.LINE_AA)

    @staticmethod
    def _draw_single_eye_box(img: np.ndarray, pt: Tuple[float, float], bw: int, bh: int) -> None:
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        x1, y1 = cx - bw, cy - bh
        x2, y2 = cx + bw, cy + bh
        cv2.rectangle(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (15, 35, 20), 3, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), (110, 255, 80), 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 2, (110, 255, 80), -1, cv2.LINE_AA)

    @classmethod
    def _draw_eye_annotations(
        cls,
        img: np.ndarray,
        mid_u: float,
        mid_v: float,
        eye_l: Optional[Tuple[float, float]],
        eye_r: Optional[Tuple[float, float]],
        ipd_px: float,
        xc_cm: float,
        yc_cm: float,
        est_d: Optional[float] = None,
    ) -> None:
        ref = max(ipd_px, 28.0)
        bw = max(13, min(72, int(round(ref * 0.27))))
        bh = max(9, min(48, int(round(ref * 0.19))))

        if eye_l is not None and eye_r is not None:
            p_l = (int(round(eye_l[0])), int(round(eye_l[1])))
            p_r = (int(round(eye_r[0])), int(round(eye_r[1])))
            cv2.line(img, p_l, p_r, (255, 220, 70), 1, cv2.LINE_AA)
            ox1 = min(p_l[0], p_r[0]) - bw - 5
            oy1 = min(p_l[1], p_r[1]) - bh - 5
            ox2 = max(p_l[0], p_r[0]) + bw + 5
            oy2 = max(p_l[1], p_r[1]) + bh + 5
            cv2.rectangle(img, (ox1, oy1), (ox2, oy2), (235, 190, 50), 1, cv2.LINE_AA)
            cls._draw_single_eye_box(img, eye_l, bw, bh)
            cls._draw_single_eye_box(img, eye_r, bw, bh)
        elif eye_l is not None:
            cls._draw_single_eye_box(img, eye_l, bw, bh)

        mx, my = int(round(mid_u)), int(round(mid_v))
        cv2.circle(img, (mx, my), 5, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.line(img, (mx - 9, my), (mx + 9, my), (0, 220, 255), 2, cv2.LINE_AA)
        cv2.line(img, (mx, my - 9), (mx, my + 9), (0, 220, 255), 2, cv2.LINE_AA)

        z_str = f" D={est_d:.0f}cm" if est_d is not None else ""
        label = f"Pos[{xc_cm:+.1f}cm]{z_str}"
        scale = preview_scale(img)
        tx = max(8, min(img.shape[1] - round(210 * scale), mx - round(75 * scale)))
        ty = max(round(22 * scale), my - bh - 12)
        cv2.putText(
            img, label, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.46 * scale, (0, 0, 0), max(1, round(3 * scale)), cv2.LINE_AA
        )
        cv2.putText(
            img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46 * scale, (80, 245, 255), max(1, round(scale)), cv2.LINE_AA
        )

    @staticmethod
    def _make_placeholder_rgb(w: int, h: int, title: str, dev_label: str) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = (24, 30, 42)
        scale = preview_scale(img)
        for x in range(0, w, 40):
            cv2.line(img, (x, 0), (x, h), (34, 42, 58), 1)
        for y in range(0, h, 40):
            cv2.line(img, (0, y), (w, y), (34, 42, 58), 1)
        cv2.putText(
            img, title, (max(1, w // 2 - round(145 * scale)), h // 2 - round(12 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72 * scale, (255, 165, 110), max(1, round(2 * scale)), cv2.LINE_AA
        )
        cv2.putText(
            img, f"Status: {dev_label}", (max(1, w // 2 - round(115 * scale)), h // 2 + round(24 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (160, 195, 230), max(1, round(scale)), cv2.LINE_AA
        )
        return img
