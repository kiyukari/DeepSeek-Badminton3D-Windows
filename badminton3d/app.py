"""主程序入口: 全屏裸眼3D 羽毛球赛 (摄像头设置 + 球拍颜色识别 + 体感前后左右球场移动 + 分屏胜负大字动画)。"""
import argparse
from dataclasses import asdict
from functools import partial
import math
import os
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import pygame
from pygame._sdl2.video import WINDOWPOS_CENTERED, Window
from OpenGL.GL import GL_MULTISAMPLE, glEnable, glViewport

from .audio import CourtAudio
from .camera_devices import CameraInfo, list_cameras
from .config import DEFAULT_MODEL, ROOT, OPPONENT_NAMES, Settings
from .diagnostics import DiagnosticRecording
from .eye_tracker import (MAX_RACKET_SAMPLE_AGE, MIN_SWING_LENGTH_PX, PLAYER_FOLLOW_THROUGH_SEC,
                          EyeTracker, RacketState)
from .geometry import (
    compute_court_camera,
    blend_camera,
    framed_camera,
    diagonal_inch,
    eye_to_player_court_pos,
    tracked_court_position,
    size_from_diagonal,
)
from .live2d_opponent import Live2DOpponentRenderer
from .lobby import lobby_camera, lobby_players
from .match import BadmintonMatch
from .scene import BadmintonScene
from .screen_info import builtin_display_index, configure_frame_limit, detect_physical_size_cm, drawable_metrics
from .ui import GameUI
from .vrm_opponent import VrmOpponentRenderer


class Badminton3DApp:
    def __init__(
        self,
        cam_index: Optional[int] = None,
        device: Optional[str] = None,
        model_path: Path = DEFAULT_MODEL,
        imgsz: int = 256,
        max_fps: Optional[int] = None,
        test_frames: int = 0,
    ) -> None:
        self._window: Optional[Window] = None
        self._display_index = 0
        self.cli_cam_index = cam_index
        self.device = device
        self.model_path = model_path
        self.imgsz = imgsz
        self.test_frames = test_frames

        self.settings = Settings.load()
        self.diagnostic_recording = None
        self.max_fps = self.settings.fps_limit if max_fps is None else max(0, max_fps)
        self._software_fps = self.max_fps
        if cam_index is not None:
            self.settings.camera_uid = ""
            self.settings.camera_index = int(cam_index)

        self.cameras: List[CameraInfo] = []
        self.desktop_size: Tuple[int, int] = (1440, 900)
        self.win_size: Tuple[int, int] = (1440, 900)
        self.fb_size: Tuple[int, int] = (1440, 900)
        self.dpi_scale: float = 1.0
        self.safe_top = 0.0

        self._auto_screen_cm: Optional[Tuple[float, float, str]] = None
        self.screen_size_cm: Tuple[int, int] = (30.16, 18.85)  # type: ignore[assignment]
        self.screen_source: str = "默认14寸"

        self._pending_resolution: Optional[Tuple[int, int]] = None

        self._last_uncalib_xyz: Tuple[float, float, float] = (0.0, 0.0, 50.0)
        self._auto_z_calibrated: bool = False
        self._stance_offset_xz: Tuple[float, float] = (0.0, 0.0)
        self._pending_serve_x: Optional[float] = None
        self._view_origin_x_m = 0.0

        self.live2d = Live2DOpponentRenderer()
        self.vrm = VrmOpponentRenderer()
        self.opponent_name = OPPONENT_NAMES[self.settings.opponent_id]
        self.scene = BadmintonScene(opponent_name=self.opponent_name)
        self.match = BadmintonMatch(opponent_name=self.opponent_name, settings=self.settings)
        self.audio = CourtAudio()
        self.ui: Optional[GameUI] = None
        self.tracker: Optional[EyeTracker] = None
        self.screen = "camera_setup" if self.settings.rim_color_bgr is None else "lobby"
        self._setup_camera = None
        self._setup_origin = "lobby"
        self.lobby_time = 0.0
        self._last_camera = None
        self._replay_exit = None

    def _load_opponent(self, key: str) -> str:
        if key == "deepseek-chan":
            if not self.vrm.program:
                self.vrm.init_gl()
            return self.vrm.character_name
        if not self.live2d.available:
            self.live2d.init_gl()
        return self.live2d.character_name

    def _sync_opponent_name(self, name: str) -> None:
        self.opponent_name = name
        self.match.set_opponent_name(name)
        if self.ui is not None:
            self.ui.opponent_name = name
        pygame.display.set_caption(f"FoldStage - 裸眼3D 羽毛球赛 · 对手: {name}")

    def _init_display(self) -> None:
        os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
        if sys.platform == "darwin":
            # macOS 原生全屏 Space 只覆盖刘海下方。让 SDL 用整屏无边框窗口。
            os.environ["SDL_VIDEO_MAC_FULLSCREEN_SPACES"] = "0"
            # 从外屏切回游戏时，激活窗口的第一次点击也交给按钮。
            os.environ["SDL_MOUSE_FOCUS_CLICKTHROUGH"] = "1"
        pygame.display.init()
        pygame.font.init()
        self._create_gl_window()

    def _create_gl_window(self) -> None:
        self.scene.cleanup_gl()
        self.vrm.cleanup_gl()
        self.live2d.cleanup_gl()
        if self.ui is not None:
            self.ui.cleanup()

        # 先在目标屏幕创建隐藏的绘图表面，进入全屏后再显示，避免闪出标题栏。
        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.HIDDEN | pygame.NOFRAME
        self._display_index = builtin_display_index() or 0
        target_size = pygame.display.get_desktop_sizes()[self._display_index]
        mode_options = dict(display=self._display_index, vsync=int(self.max_fps == 0))

        try:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
            pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
            pygame.display.set_mode(target_size, flags, **mode_options)
            glEnable(GL_MULTISAMPLE)
        except pygame.error:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
            pygame.display.set_mode(target_size, flags, **mode_options)

        # SDL attaches this wrapper to window events through a borrowed pointer.
        # Keep the same Python object alive for the lifetime of the window.
        self._window = Window.from_display_module()
        self._window.set_fullscreen(desktop=True)
        self._window.show()
        self._software_fps = configure_frame_limit(self.max_fps, self._window.display_index)
        self._sync_viewport()
        for key in OPPONENT_NAMES:
            try:
                self._load_opponent(key)
            except Exception as exc:
                print(f"[Character] {OPPONENT_NAMES[key]} 加载失败: {exc}")
        name = OPPONENT_NAMES[self.settings.opponent_id]
        self.scene.init_gl()
        self._sync_opponent_name(name)

    def _sync_viewport(self) -> None:
        surf = pygame.display.get_surface()
        self.desktop_size = pygame.display.get_desktop_sizes()[self._window.display_index]
        self.win_size = pygame.display.get_window_size()
        drawable, self.safe_top = drawable_metrics(self.win_size)
        self.fb_size = drawable or (surf.get_size() if surf is not None else self.win_size)
        glViewport(0, 0, self.fb_size[0], self.fb_size[1])
        self.dpi_scale = max(1.0, self.fb_size[0] / max(1.0, float(self.win_size[0])))

    def _refresh_camera_list(self, notify: bool = False) -> None:
        first_scan = not self.cameras
        self.cameras = list_cameras()
        if self.cli_cam_index is None and self.cameras:
            # 合盖时内置相机可能仍在列表中。仅启动时优先内置，刷新时保留玩家的选择。
            available = [c for c in self.cameras if not c.suspended] or self.cameras
            preferred = next((c for c in available if c.is_builtin), None) if first_scan else None
            if preferred is None and self.settings.camera_uid:
                preferred = next((c for c in available if c.uid == self.settings.camera_uid), None)
            if preferred is None:
                preferred = next((c for c in available if c.index == self.settings.camera_index), available[0])
            self.settings.camera_index = preferred.index
            self.settings.camera_uid = preferred.uid
        if self.ui is not None:
            self.ui.set_cameras(self.cameras)
            if notify:
                self.ui.show_toast(f"已刷新摄像头列表: 共检测到 {len(self.cameras)} 个设备")

    def _get_camera_name(self, index: int) -> str:
        for c in self.cameras:
            if c.index == index:
                return c.name
        return f"摄像头 {index}"

    def _select_camera(self, new_index: int) -> None:
        cam_name = self._get_camera_name(new_index)
        if new_index == self.settings.camera_index:
            if self.ui is not None:
                self.ui.show_toast(f"当前已在使用 [{new_index}] {cam_name}")
            return
        self._pending_resolution = None
        if self.ui is not None:
            self.ui.resolution_menu_open = False
        self.settings.camera_index = int(new_index)
        picked = next((c for c in self.cameras if c.index == new_index), None)
        self.settings.camera_uid = picked.uid if picked else ""
        if self.screen != "camera_setup":
            self.settings.save()
        if self.tracker is not None:
            self.tracker.switch_camera(new_index, cam_name)
            self._auto_z_calibrated = False
        if self.ui is not None:
            self.ui.show_toast(f"正在切换至摄像头: [{new_index}] {cam_name}")

    def _cycle_camera(self) -> None:
        if len(self.cameras) <= 1:
            if self.ui is not None:
                self.ui.show_toast("当前仅检测到 1 个摄像头")
            return
        indices = [c.index for c in self.cameras]
        if self.settings.camera_index in indices:
            nxt = indices[(indices.index(self.settings.camera_index) + 1) % len(indices)]
        else:
            nxt = indices[0]
        self._select_camera(nxt)

    def _resolve_screen_physical_size(self) -> None:
        """优先级: 用户手动输入长宽 > 系统 EDID 自动获取 > 默认 14 寸显示屏。"""
        if (
            self.settings.manual_screen_w_cm is not None
            and self.settings.manual_screen_h_cm is not None
            and self.settings.manual_screen_w_cm > 5.0
            and self.settings.manual_screen_h_cm > 5.0
        ):
            self.screen_size_cm = (
                float(self.settings.manual_screen_w_cm),
                float(self.settings.manual_screen_h_cm),
            )
            self.screen_source = "手动输入"
        else:
            if self._auto_screen_cm is None:
                self._auto_screen_cm = detect_physical_size_cm(self._window.display_index)
            if self._auto_screen_cm is not None:
                w_cm, h_cm, _ = self._auto_screen_cm
                self.screen_size_cm = (w_cm, h_cm)
                self.screen_source = "自动获取"
            else:
                aw, ah = self.desktop_size
                w_cm, h_cm = size_from_diagonal(14.0, float(aw), float(ah))
                self.screen_size_cm = (w_cm, h_cm)
                self.screen_source = "默认14寸"

        if self.ui is not None:
            self.ui.sync_screen_inputs(*self.screen_size_cm)

    def _calibrate_current_stance(self, notify: bool = True) -> None:
        self._pending_serve_x = None
        self._view_origin_x_m = 0.0
        ux, uy, uz = self._last_uncalib_xyz
        self.settings.calib_x_cm = round(-ux, 3)
        self.settings.calib_y_cm = round(-uy, 3)
        if uz > 15.0:
            self.settings.calib_z_cm = round(uz, 2)
        self._stance_offset_xz = (0.0, 0.0)
        self._auto_z_calibrated = True
        self.settings.save()
        if self.tracker is not None:
            self.tracker.reset_filters()
        if notify and self.ui is not None:
            self.ui.show_toast("已将当前站位与视线设为球场中心!")

    def _update_serve_view(self, previous_flight, sample, now, eye_xy):
        if self.match.phase not in ("RALLY_TO_PLAYER", "RALLY_TO_OPPONENT"):
            self._pending_serve_x = None
            return eye_xy
        flight = self.match.flight
        if flight is not previous_flight and flight.is_serve:
            self._view_origin_x_m = self.match.player_pos_m[0]
            self._pending_serve_x = self._view_origin_x_m
        if self._pending_serve_x is None:
            return eye_xy
        if (sample.camera_ok and sample.detected and sample.eye_pairs == 1
                and sample.camera_index == self.settings.camera_index
                and 0 <= now - sample.timestamp <= MAX_RACKET_SAMPLE_AGE):
            self.tracker.center_on_serve(sample)
            self._stance_offset_xz = (self._pending_serve_x, self._stance_offset_xz[1])
            self._pending_serve_x = None
        return (0.0, eye_xy[1])

    def _court_camera(self, eye_xy, **kwargs):
        origin = self._view_origin_x_m if self.screen == "match" and not self.match.serving else 0.0
        return compute_court_camera(*eye_xy, view_origin_x_m=origin, **kwargs)

    def _start_diagnostics(self):
        try:
            recording = DiagnosticRecording(ROOT / "diagnostics", {
                **asdict(self.settings),
                "max_racket_sample_age_s": MAX_RACKET_SAMPLE_AGE,
                "min_swing_length_px": MIN_SWING_LENGTH_PX,
                "return_grace_s": self.match.RETURN_GRACE_SEC,
                "follow_through_s": PLAYER_FOLLOW_THROUGH_SEC,
            })
        except OSError as exc:
            self.ui.show_toast(f"无法启动诊断记录 · {exc}", duration=5)
            return
        self.diagnostic_recording = recording
        self.tracker.diagnostic_recording = recording
        self.match.record_hit_checks = True
        self.ui.show_toast(f"诊断记录已开启 · diagnostics/{recording.path.name}", duration=5)

    def _stop_diagnostics(self, *, notify=True):
        recording = self.diagnostic_recording
        if recording is None:
            return
        self.tracker.diagnostic_recording = None
        self.match.record_hit_checks = False
        self.diagnostic_recording = None
        recording.close()
        if notify:
            prefix = f"记录停止 · {recording.error}" if recording.error else "记录已保存"
            self.ui.show_toast(f"{prefix} · diagnostics/{recording.path.name}", duration=6)

    def _on_ui_action(self, action: str) -> None:
        assert self.ui is not None
        if action.startswith("challenge_"):
            key = action[len("challenge_"):]
            if self.screen != "lobby" or self.settings.show_panel or key not in OPPONENT_NAMES or self.tracker is None:
                return
            self.settings.opponent_id = key
            self._sync_opponent_name(OPPONENT_NAMES[key])
            self.settings.save()
            self.match.reset_match()
            self.screen = "match"
        elif action == "cancel_camera_setup":
            if self.screen == "camera_setup" and self._setup_camera is not None:
                index, uid, size = self._setup_camera
                self.settings.camera_index, self.settings.camera_uid = index, uid
                self.tracker.set_enrolling(False)
                self.tracker.switch_camera(index, self._get_camera_name(index), size)
                self._pending_resolution = None
                self._setup_camera = None
                self.screen = self._setup_origin
                self.ui.dropdown_open = False
                self.ui.resolution_menu_open = False
        elif action == "refresh_screen_size":
            self._resolve_screen_physical_size()
        elif action == "toggle_panel":
            self.ui.toggle_panel()
        elif action == "toggle_diagnostics":
            if self.diagnostic_recording is None:
                self._start_diagnostics()
            else:
                self._stop_diagnostics()
        elif action == "toggle_debug_cam":
            self.settings.show_debug = not self.settings.show_debug
            self.ui.resolution_menu_open = False
        elif action.startswith("resolution_") and self.tracker is not None:
            width, height = map(int, action[len("resolution_"):].split("x"))
            self.ui.resolution_menu_open = False
            index = self.settings.camera_index
            self._pending_resolution = (width, height)
            self.tracker.switch_camera(index, self._get_camera_name(index), (width, height))
            self._auto_z_calibrated = False
            self.ui.show_toast(f"正在切换采集分辨率至 {width}×{height}")
        elif action == "refresh_cameras":
            self._refresh_camera_list(notify=True)
        elif action == "cycle_camera":
            self._cycle_camera()
        elif action == "update_smoothing":
            if self.tracker is not None:
                self.tracker.update_filter_params(self.settings.smoothing)
        elif action == "calibrate":
            self._calibrate_current_stance(notify=True)
        elif action == "reset_calib":
            self._pending_serve_x = None
            self._view_origin_x_m = 0.0
            self.settings.calib_x_cm = 0.0
            self.settings.calib_y_cm = 0.0
            self.settings.calib_z_cm = self.settings.eye_distance_cm
            self._stance_offset_xz = (0.0, 0.0)
            self.settings.save()
            if self.tracker is not None:
                self.tracker.reset_filters()
            self.ui.show_toast("已重置站位与视线校准偏移")
        elif action == "reset_match":
            self._pending_serve_x = None
            self.audio.stop_court()
            self.match.reset_match()
            self._stance_offset_xz = (0.0, 0.0)
            if self.settings.opponent_id == "rana":
                self.live2d.set_mood("idle", force_restart=True)
            self.ui.show_toast(f"已重置赛事比分 · {self.opponent_name}先发球")
        elif action == "continue_game":
            if self.match.match_finished:
                self.screen = "lobby"
                self._pending_serve_x = None
                self.tracker.reset_filters()
                self.lobby_time = 0.0
                self._stance_offset_xz = (0.0, 0.0)
            self.match.continue_after_game()
        elif action.startswith("opponent_"):
            key = action[len("opponent_"):]
            if key not in OPPONENT_NAMES or key == self.settings.opponent_id:
                return
            try:
                name = self._load_opponent(key)
                if key == "rana":
                    if not self.live2d.available:
                        raise RuntimeError("Live2D 模型未就绪")
                    self.live2d.set_mood(self.match.opp_mood, force_restart=True)
            except Exception as exc:
                self.ui.show_toast(f"角色加载失败 · {OPPONENT_NAMES[key]}")
                print(f"[Character] {exc}")
                return
            self.settings.opponent_id = key
            self._sync_opponent_name(name)
            self.settings.save()
        elif action == "toggle_fps":
            self.max_fps = 60 if self.max_fps == 0 else 0
            self.settings.fps_limit = self.max_fps
            self.settings.save()
            self._software_fps = configure_frame_limit(self.max_fps, self._window.display_index)
        elif action == "toggle_shuttle_highlight":
            self.settings.highlight_hittable_shuttle = not self.settings.highlight_hittable_shuttle
            self.settings.save()
        elif action == "open_camera_setup":
            if self.tracker is not None and self.screen in ("match", "lobby"):
                self.settings.show_panel = False
                self._open_camera_setup()
        elif action == "confirm_camera_setup":
            if self.tracker is not None and self.screen == "camera_setup":
                cur_sample, _, _ = self.tracker.get_snapshot()
                if cur_sample.camera_index != self.settings.camera_index:
                    return
                if cur_sample.camera_ok:
                    try:
                        confirmed = self.tracker.confirm_enrollment(
                            self.ui.displayed_enrollment, self._save_enrollment)
                    except OSError:
                        self.ui.show_toast("配置保存失败，请检查 settings.json 的写入权限后重试")
                        return
                    if not confirmed:
                        self.ui.show_toast("请先将拍面举到镜头前，等待球拍识别")
                        return
                    if cur_sample.detected and self._last_uncalib_xyz[2] > 15:
                        self._calibrate_current_stance(notify=False)
                    self._setup_camera = None
                    self.screen = self._setup_origin
                    self.ui.dropdown_open = False
                    self.ui.resolution_menu_open = False
                elif not cur_sample.error_msg:
                    self.ui.show_toast("正在连接摄像头，请稍候")
                else:
                    self.ui.show_toast("摄像头不可用，请连接或切换摄像头")

    def _save_enrollment(self, sample, profile):
        old_profile = self.settings.racket_color_data
        self.settings.racket_color_data = profile.to_dict()
        old_color, old_size = self.settings.rim_color_bgr, self.settings.capture_size
        self.settings.rim_color_bgr = profile.rgb_swatch[::-1]
        self.settings.capture_size = sample.capture_size or sample.requested_size
        if not self.settings.save():
            self.settings.racket_color_data = old_profile
            self.settings.rim_color_bgr, self.settings.capture_size = old_color, old_size
            raise OSError("Could not save camera and racket settings")

    def _open_camera_setup(self) -> None:
        self._setup_origin = self.screen
        sample, _, _ = self.tracker.get_snapshot()
        self._setup_camera = (self.settings.camera_index, self.settings.camera_uid,
                              sample.capture_size or self.settings.capture_size)
        self.tracker.set_enrolling(True)
        self.ui.dropdown_open = False
        self.ui.resolution_menu_open = False
        self.screen = "camera_setup"

    def _on_display_change(self) -> None:
        display = builtin_display_index()
        if display is not None and self._window.display_index != display:
            # SDL2 只能在解除全屏绑定时移动到另一块屏幕。整个换屏过程保持隐藏。
            self._window.hide()
            self._window.set_windowed()
            center = WINDOWPOS_CENTERED | display  # SDL_WINDOWPOS_CENTERED_DISPLAY
            self._window.position = (center, center)
            self._window.set_fullscreen(desktop=True)
            self._window.show()
        self._display_index = self._window.display_index
        self._sync_viewport()
        self._auto_screen_cm = None
        self._resolve_screen_physical_size()
        self._software_fps = configure_frame_limit(self.max_fps, self._display_index)

    def _direct_camera(self, base, snap, aspect):
        if snap.phase == "POINT_REPLAY":
            # Cut directly to a side view that keeps the shuttle in close-up.
            flight = self.match.flight
            end_x, _, end_z = flight.end_pos
            start = flight.start_pos
            dx, dz = end_x - start[0], end_z - start[2]
            length = max(0.01, math.hypot(dx, dz))
            dx, dz = dx / length, dz / length
            x, y, z = snap.shuttle_pos
            # Stay on the incoming side so the opponent or net cannot hide contact.
            position = (x - 0.65 * dx + 1.1 * dz, y + 0.63, z - 0.65 * dz - 1.1 * dx)
            self._replay_exit = framed_camera(base, position, snap.shuttle_pos, 32.0, aspect)
            return self._replay_exit
        if snap.phase == "POINT_ZOOM" and self._replay_exit and snap.point_anim_time < self.match.ZOOM_IN_SEC:
            return blend_camera(self._replay_exit, base, snap.point_anim_time / self.match.ZOOM_IN_SEC)
        self._replay_exit = None
        return base

    def run(self) -> None:
        self._init_display()
        self.audio.load()
        self.ui = GameUI(self.settings, self._on_ui_action, self._select_camera,
                         opponent_name=self.opponent_name, on_click=self.audio.click)
        self._refresh_camera_list(notify=False)
        self._resolve_screen_physical_size()

        init_cam_idx = self.settings.camera_index
        init_cam_name = self._get_camera_name(init_cam_idx)

        self.tracker = EyeTracker(
            model_path=self.model_path,
            cam_index=init_cam_idx,
            cam_name=init_cam_name,
            rim_color=self.settings.rim_color_bgr,
            racket_color_data=self.settings.racket_color_data,
            capture_size=self.settings.capture_size,
            device=self.device,
            imgsz=self.imgsz,
        )
        self.tracker.eye_distance_cm = self.settings.eye_distance_cm
        self.tracker.camera_hfov_deg = self.settings.camera_hfov_deg
        self.tracker.update_filter_params(self.settings.smoothing)
        self.tracker.start()

        clock = pygame.time.Clock()
        t_start = time.perf_counter()
        t_prev = t_start
        next_frame = t_start
        game_time = 0.0
        view_eye_xy = (0.0, 0.0)
        view_at_bounds = (False, False)
        running = True
        playing = False
        swing_since = t_start
        frames_done = 0

        try:
            while running:
                now = time.perf_counter()
                dt = now - t_prev
                t_prev = now
                skip_phase = None
                panel_was_open = self.settings.show_panel
                exit_modal_this_frame = self.ui.exit_dialog_open

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        break
                    if event.type in (pygame.WINDOWDISPLAYCHANGED, pygame.WINDOWRESTORED):
                        self._on_display_change()
                        continue
                    if event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
                        self._sync_viewport()
                        continue

                    # 确认框独占输入，关闭当帧的剩余按键和点击也不能传给底层菜单。
                    if exit_modal_this_frame:
                        if self.ui.exit_dialog_open and self.ui.handle_exit_event(event, self.win_size):
                            running = False
                            break
                        continue

                    if event.type == pygame.KEYDOWN and self.screen in ("lobby", "match"):
                        if event.key == pygame.K_TAB:
                            self.ui.activate_button("toggle_panel", self.desktop_size)
                            continue
                        if event.key == pygame.K_v:
                            self.ui.activate_button("toggle_debug_cam", self.desktop_size)
                            continue

                    if self.ui.handle_event(event, self.win_size, self.desktop_size):
                        continue

                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE and self.screen == "camera_setup" and self._setup_camera is not None:
                            self.ui.activate_button("cancel_camera_setup", self.desktop_size)
                        elif event.key == pygame.K_ESCAPE:
                            self.ui.open_exit_dialog()
                            exit_modal_this_frame = True
                            continue
                        elif self.screen == "camera_setup":
                            # 开局选单支持直接按 Enter 回车确认设备并进入游戏
                            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                                self.ui.activate_button("confirm_camera_setup", self.desktop_size)
                            elif event.key == pygame.K_b:
                                self.tracker.set_enrolling(True)
                            elif event.key == pygame.K_k:
                                self.ui.activate_button("cycle_camera", self.desktop_size)
                        elif self.screen == "match" or (self.screen == "lobby" and self.settings.show_panel):
                            if event.key == pygame.K_h:
                                self.ui.activate_button("toggle_panel", self.desktop_size)
                            elif event.key == pygame.K_g:
                                self.ui.activate_button("open_camera_setup", self.desktop_size)
                            elif event.key == pygame.K_n and self.screen == "match":
                                self.ui.activate_button("reset_match", self.desktop_size)
                            elif event.key == pygame.K_SPACE and not self.settings.show_panel:
                                if self.match.phase in ("POINT_REPLAY", "POINT_ZOOM"):
                                    skip_phase = self.match.phase
                            elif event.key == pygame.K_c:
                                self.ui.activate_button("calibrate", self.desktop_size)
                            elif event.key == pygame.K_r:
                                self.ui.activate_button("reset_calib", self.desktop_size)
                            elif event.key == pygame.K_k:
                                self.ui.activate_button("cycle_camera", self.desktop_size)

                if not running:
                    break

                # Cocoa 移动窗口时有时不发送 WINDOWDISPLAYCHANGED。
                if sys.platform == "darwin" and self._window and self._window.display_index != self._display_index:
                    self._on_display_change()

                self.tracker.eye_distance_cm = self.settings.eye_distance_cm
                self.tracker.camera_hfov_deg = self.settings.camera_hfov_deg

                sample, debug_rgb, seq = self.tracker.get_snapshot()
                if self._pending_resolution is not None and sample.requested_size == self._pending_resolution:
                    if sample.capture_size is not None:
                        w, h = sample.capture_size
                        prefix = "已切换至" if sample.capture_size == self._pending_resolution else "所选分辨率不可用，当前使用"
                        self.ui.show_toast(f"{prefix} {w}×{h}")
                        self._pending_resolution = None
                    elif sample.error_msg:
                        self.ui.show_toast(sample.error_msg)
                        self._pending_resolution = None
                sw_cm, sh_cm = self.screen_size_cm
                ez_ref_cm = self.settings.eye_distance_cm

                ex_cm, ey_cm, est_z_cm, uncalib_xyz = self.tracker.get_filtered_pose_cm(
                    sample=sample,
                    screen_h_cm=sh_cm,
                    camera_offset_cm=self.settings.camera_offset_cm,
                    calib_x_cm=self.settings.calib_x_cm,
                    calib_y_cm=self.settings.calib_y_cm,
                    fallback_z_cm=self.settings.calib_z_cm,
                    now=now,
                )
                if sample.detected and sample.eye_pairs == 1:
                    self._last_uncalib_xyz = uncalib_xyz
                    if not self._auto_z_calibrated and sample.est_dist_cm is not None:
                        self.settings.calib_z_cm = round(sample.est_dist_cm, 2)
                        self._auto_z_calibrated = True

                # 关闭菜单的这一帧也丢弃暂停期间积累的时间和挥拍输入。
                paused = self.settings.show_panel or panel_was_open or exit_modal_this_frame
                was_playing = playing
                playing = self.screen == "match" and not paused
                receiving = self.match.phase in ("PLAYER_SERVE", "RALLY_TO_PLAYER")
                following_through = playing and self.match.can_follow_through(game_time + dt)
                if not was_playing or not playing or not (receiving or following_through):
                    swing_since = now
                if was_playing and not playing:
                    self.audio.stop_court()
                    self.match.clear_player_input()
                tracking_args = (ex_cm, est_z_cm, self.settings.calib_z_cm, self.settings.move_sensitivity)
                if playing and self.match.serving:
                    # Keep the latest tracking sample anchored to the planted feet.
                    # Motion made before contact must not become a jump on release.
                    base_x, base_z = tracked_court_position(*tracking_args)
                    px, pz = self.match.player_pos_m
                    self._stance_offset_xz = (px - base_x, pz - base_z)
                (px_m, pz_m), at_bound_xy = eye_to_player_court_pos(
                    *tracking_args,
                    extra_offset_m=self._stance_offset_xz,
                )
                if self._pending_serve_x is not None:
                    px_m = self._pending_serve_x
                    at_bound_xy = (False, at_bound_xy[1])

                input_time = time.perf_counter()
                current_camera = sample.camera_ok and sample.camera_index == self.settings.camera_index
                fresh_camera = current_camera and input_time - sample.timestamp <= MAX_RACKET_SAMPLE_AGE
                active_racket = sample.racket if fresh_camera else RacketState()
                if playing:
                    view_eye_xy = (0.0 if self._pending_serve_x is not None else ex_cm, ey_cm)
                    view_at_bounds = at_bound_xy
                # 保持物理对角线尺寸不变的同时使 3D 视锥纵横比与实际渲染视口 1:1 一致, 防止场景与文字被拉宽或压瘪
                eff_sw_cm, eff_sh_cm = size_from_diagonal(
                    diagonal_inch(sw_cm, sh_cm),
                    float(max(1, self.fb_size[0])),
                    float(max(1, self.fb_size[1])),
                )
                court_camera = partial(
                    self._court_camera,
                    eye_z_cm=ez_ref_cm,
                    screen_w_cm=eff_sw_cm,
                    screen_h_cm=eff_sh_cm,
                    at_bound_xy=view_at_bounds,
                    view_scale=self.settings.view_scale,
                    parallax_scale=self.settings.parallax_scale,
                )

                def shuttle_in_view(position, stance):
                    camera = court_camera(view_eye_xy, player_pos_m=stance, shuttle_pos=position)
                    return camera.offscreen_direction(position, *self.fb_size) is None

                hit_before_update = self.match.last_player_hit
                before = match_snap = self.match.paused_snapshot()
                stroke = None
                player_yaw_deg = None
                if playing:
                    previous_flight = self.match.flight
                    if following_through and current_camera:
                        stroke = self.tracker.recent_swing(input_time, swing_since, sample,
                                                           max_age=PLAYER_FOLLOW_THROUGH_SEC)
                    elif fresh_camera:
                        stroke = self.tracker.recent_swing(
                            input_time, swing_since, sample, for_return=before.phase == "RALLY_TO_PLAYER",
                        )
                    player_yaw_deg = (court_camera(view_eye_xy, player_pos_m=(px_m, pz_m)).yaw_deg
                                      if before.phase == "RALLY_TO_PLAYER" else 0.0)
                    game_time += dt
                    match_snap = self.match.update(
                        dt=dt,
                        now=game_time,
                        input_time=input_time,
                        player_pos_m=(px_m, pz_m),
                        racket=active_racket,
                        swing_sensitivity=self.settings.swing_sensitivity,
                        tracked_swing=stroke or RacketState(),
                        shuttle_in_view=shuttle_in_view,
                        skip_replay=skip_phase == "POINT_REPLAY",
                        skip_point_result=skip_phase == "POINT_ZOOM",
                        player_yaw_deg=player_yaw_deg,
                    )
                    if self.match.flight is not previous_flight and match_snap.phase == "RALLY_TO_PLAYER":
                        swing_since = input_time
                    view_eye_xy = self._update_serve_view(previous_flight, sample, input_time, view_eye_xy)
                    self.audio.update(before, match_snap)

                in_lobby = self.screen == "lobby"
                if in_lobby and not paused:
                    self.lobby_time += dt
                lobby_backdrop = in_lobby or (self.screen == "camera_setup" and self._setup_origin == "lobby")
                lobby_cast = lobby_players(match_snap, self.lobby_time) if lobby_backdrop else None
                vrm = self.vrm if self.vrm.program and (lobby_backdrop or self.settings.opponent_id == "deepseek-chan") else None
                live2d_tex = None
                actor = lobby_cast.get("rana") if lobby_backdrop else match_snap if self.settings.opponent_id == "rana" else None
                if actor is not None:
                    self.live2d.set_mood(actor.opponent_mood)
                    self.live2d.look_at(*actor.opponent_look)
                    self.live2d.set_action_state(
                        run_blend=actor.opponent_run_blend,
                        run_phase=actor.opponent_run_phase,
                        run_vx=actor.opponent_vel[0],
                        swing_phase=actor.opponent_swing_phase,
                        swing_style=actor.opponent_swing_style,
                        closeup_blend=actor.closeup_blend,
                        point_anim_time=actor.point_anim_time,
                    )
                    # Render the contact pose once, then reuse that texture throughout the hold.
                    held = not lobby_backdrop and before.replay_frozen and actor.replay_frozen
                    live2d_tex = self.live2d.update_fbo((0, 0, *self.fb_size), paused=paused or held)

                pose = court_camera(
                    view_eye_xy,
                    player_pos_m=match_snap.player_pos_m,
                    closeup_blend=match_snap.closeup_blend,
                    closeup_opponent_m=(vrm.closeup_focus(match_snap.closeup_opponent_m)
                                        if vrm else match_snap.closeup_opponent_m),
                    shuttle_pos=(match_snap.shuttle_pos if playing and match_snap.shuttle_visible
                                 and match_snap.phase not in ("POINT_REPLAY", "POINT_ZOOM", "GAME_RESULT") else None),
                )

                aspect = self.fb_size[0] / max(1, self.fb_size[1])
                if (paused or self.screen == "camera_setup") and self._last_camera is not None:
                    pose = self._last_camera
                elif in_lobby:
                    (lobby_x, _), (lobby_at_bound, _) = eye_to_player_court_pos(*tracking_args)
                    pose = lobby_camera(pose, lobby_x, ey_cm, aspect, at_bound_x=lobby_at_bound)
                else:
                    pose = self._direct_camera(pose, match_snap, aspect)
                self._last_camera = pose

                self.scene.render(
                    pose=pose,
                    match_snap=match_snap,
                    live2d_tex=live2d_tex,
                    vrm=vrm,
                    t_sec=self.lobby_time if lobby_backdrop else game_time,
                    lobby_players=lobby_cast,
                    show_umpire=self.screen == "match" and not self.settings.show_panel,
                    highlight_hittable_shuttle=self.settings.highlight_hittable_shuttle,
                )

                self.ui.render(
                    win_size=self.win_size,
                    dpi_scale=self.dpi_scale,
                    safe_top=self.safe_top,
                    sample=sample,
                    active_racket=active_racket,
                    selected_swing=stroke,
                    last_player_hit=self.match.last_player_hit,
                    debug_rgb=debug_rgb,
                    frame_seq=seq,
                    pose=pose,
                    match_snap=match_snap,
                    screen_size_cm=self.screen_size_cm,
                    screen_source=self.screen_source,
                    render_fps=clock.get_fps(),
                    recording=self.diagnostic_recording is not None,
                    camera_setup=self.screen == "camera_setup",
                    startup_setup=self._setup_camera is None,
                    lobby_players=lobby_cast if in_lobby else None,
                    lobby_time=self.lobby_time,
                    fps_limit=self.max_fps,
                )

                hit = self.match.last_player_hit
                recording = self.diagnostic_recording
                if recording is not None:
                    if recording.error:
                        self._stop_diagnostics()
                    else:
                        recording.record("game", {
                            "frame": frames_done, "camera_seq": seq, "input_t": input_time,
                            "screen": self.screen, "playing": playing, "dt": dt, "game_t": game_time,
                            "camera_age_s": input_time - sample.timestamp, "current_camera": current_camera,
                            "fresh_camera": fresh_camera, "swing_since": swing_since,
                            "selected_swing": stroke, "follow_through": following_through,
                            "eye_cm": (ex_cm, ey_cm, est_z_cm), "uncalibrated_eye_cm": uncalib_xyz,
                            "view_eye_xy_cm": view_eye_xy, "view_at_bounds": view_at_bounds,
                            "player_target_m": (px_m, pz_m), "player_yaw_deg": player_yaw_deg,
                            "phase_before": before.phase, "phase": match_snap.phase,
                            "player_pos_m": match_snap.player_pos_m, "shuttle_pos": match_snap.shuttle_pos,
                            "shuttle_vel": match_snap.shuttle_vel, "shuttle_visible": match_snap.shuttle_visible,
                            "hit_x_m": match_snap.hit_x_range, "hit_z_m": match_snap.hit_zone_range,
                            "hit_y_m": (self.settings.hit_min_y_m, self.settings.hit_max_y_m),
                            "hit_check": self.match.last_hit_check if playing else None,
                            "swing_sensitivity": self.settings.swing_sensitivity,
                            "move_sensitivity": self.settings.move_sensitivity,
                            "calib_cm": (self.settings.calib_x_cm, self.settings.calib_y_cm, self.settings.calib_z_cm),
                            "stance_offset_m": self._stance_offset_xz,
                            "view_scale": self.settings.view_scale, "parallax_scale": self.settings.parallax_scale,
                            "viewport_px": self.fb_size, "view_screen_cm": (eff_sw_cm, eff_sh_cm),
                            "new_hit": hit if hit is not hit_before_update else None,
                            "score": (match_snap.player_score, match_snap.opponent_score),
                            "point_reason": match_snap.point_reason,
                        })
                if self.settings.show_debug and hit is not None and hit is not hit_before_update:
                    print(f"[击球] 轨迹长度 {hit.trail_length_px:.1f} px")
                pygame.display.flip()
                if self._software_fps > 0:
                    finished = time.perf_counter()
                    next_frame = max(finished, next_frame + 1.0 / self._software_fps)
                    if next_frame > finished:
                        time.sleep(next_frame - finished)
                else:
                    next_frame = time.perf_counter()
                clock.tick()

                frames_done += 1
                if self.test_frames > 0 and frames_done >= self.test_frames:
                    running = False
        finally:
            # 先收起画面，避免摄像头线程退出期间仍显示可点击的确认框。
            if self._window is not None:
                self._window.hide()
            if self.tracker is not None:
                self.tracker.stop()
            self._stop_diagnostics(notify=False)
            if self.ui is not None:
                self.ui.cleanup()
            self.scene.cleanup_gl()
            self.vrm.cleanup_gl()
            self.live2d.shutdown()
            pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="裸眼3D 第一人称羽毛球赛 (球拍颜色识别 + 体感前后左右移动 + 分屏比分动画)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="指定初始系统摄像头索引",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="手动指定 YOLO Pose 推理设备, 如 mps / cuda:0 / cpu",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="YOLO Pose 权重文件路径 (默认 models/yolo11n-pose.pt)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=256,
        help="YOLO Pose 输入推理尺寸 (默认 256)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="覆盖渲染帧率设置，0 跟随显示器刷新率（默认），正整数指定帧率上限",
    )
    parser.add_argument(
        "--test-frames",
        type=int,
        default=0,
        help="自检渲染指定帧数后自动退出 (0 表示正常运行)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = Badminton3DApp(
        cam_index=args.camera,
        device=args.device,
        model_path=args.model,
        imgsz=args.imgsz,
        max_fps=args.fps,
        test_frames=args.test_frames,
    )
    app.run()


if __name__ == "__main__":
    main()
