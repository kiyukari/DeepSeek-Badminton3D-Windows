import json
import math
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

from badminton3d.eye_tracker import RacketState, _open_camera
from badminton3d.geometry import PLAYER_MAX_X_M, compute_court_camera, eye_to_player_court_pos, framed_camera
from badminton3d.match import BadmintonMatch, ShuttleFlight, net_top_height
from badminton3d.eye_tracker import EyeSample, EyeTracker
from badminton3d.lobby import lobby_camera
from badminton3d.racket_color import ColorRacketDetector


class Capture:
    """A driver that acknowledges every request but only delivers supported formats."""

    def __init__(self, native, modes=()):
        self.native = native
        self.modes = modes
        self.request = list(native)
        self.open = True

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.request[0] = value
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.request[1] = value
        return True

    def read(self):
        requested = tuple(self.request)
        w, h = requested if requested in self.modes else self.native
        return True, np.broadcast_to(np.uint8(0), (h, w, 3))

    def isOpened(self):
        return self.open

    def release(self):
        self.open = False


class CameraModeTests(unittest.TestCase):
    def test_debug_preview_holds_the_aim_arrow_until_the_next_confirmed_swing(self):
        from badminton3d.config import Settings
        from badminton3d.ui import GameUI

        ui = GameUI(Settings(show_debug=True), Mock(), Mock())
        ui.text = Mock()
        ui.text.fitted_size.return_value = 12
        preview = np.zeros((480, 640, 3), dtype=np.uint8)
        sample = EyeSample(frame_size=(640, 480))
        snap = replace(BadmintonMatch().paused_snapshot(), phase="RALLY_TO_PLAYER")
        first = RacketState(detected=True, shape_confirmed=True, swing_started_at=1.0,
                            swing_start_xy=(0, 0), speed_px_s=500, vel_px_s=(-300, -400),
                            trail_length_px=60)
        newer = replace(first, swing_started_at=2.0, vel_px_s=(300, -400))
        draw_calls = {name: Mock() for name in (
            "glIsEnabled", "glDisable", "glEnable", "glBlendFunc", "glMatrixMode", "glPushMatrix",
            "glLoadIdentity", "glOrtho", "glPopMatrix", "glBindTexture", "glColor4f", "glLineWidth",
            "glBegin", "glEnd", "glTexCoord2f", "glVertex2f", "_fill_rect", "_stroke_rect",
        )}
        vertex = draw_calls["glVertex2f"]

        def render(racket, frame=preview):
            vertex.reset_mock()
            ui.render((1280, 720), 1.0, sample, racket, frame, 1, None, snap, (48, 27), "", 60)
            return [call.args for call in vertex.call_args_list]

        def check_arrow(vertices, yaw):
            start, tip, wing_a, tip_a, wing_b, tip_b = vertices
            self.assertEqual(tip, tip_a)
            self.assertEqual(tip, tip_b)
            direction = np.subtract(tip, start)
            self.assertAlmostEqual(math.atan2(direction[0], -direction[1]), yaw)
            head_center = (np.array(wing_a) + wing_b) / 2
            self.assertGreater(np.dot(np.subtract(tip, head_center), direction), 0)
            self.assertAlmostEqual(np.dot(np.subtract(wing_a, wing_b), direction), 0)
            self.assertNotEqual(wing_a, wing_b)

        with patch.multiple("badminton3d.ui", **draw_calls), patch.multiple(
            ui, _upload_camera_frame=Mock(), _draw_resolution_menu=Mock(),
        ):
            self.assertEqual(len(render(RacketState())), 4)
            left = render(first)[-6:]
            check_arrow(left, math.atan2(-300, 400))
            self.assertEqual(render(replace(first, vel_px_s=(-100, -500), trail_length_px=90))[-6:], left)
            self.assertEqual(render(RacketState(), frame=None)[-6:], left)
            self.assertEqual(render(replace(newer, trail_length_px=20))[-6:], left)
            self.assertEqual(render(replace(newer, vel_px_s=(300, 400)))[-6:], left)
            self.assertEqual(render(replace(newer, vel_px_s=(500, 0)))[-6:], left)
            right = render(newer)[-6:]
            self.assertEqual(left[0], right[0])
            check_arrow(right, math.atan2(300, 400))

    def test_frame_limit_defaults_to_display_refresh(self):
        from badminton3d.app import Badminton3DApp

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            with patch("badminton3d.config.SETTINGS_PATH", path):
                self.assertEqual(Badminton3DApp().max_fps, 0)
                path.write_text('{"fps_limit": 60}', encoding="utf-8")
                self.assertEqual(Badminton3DApp().max_fps, 60)
                self.assertEqual(Badminton3DApp(max_fps=0).max_fps, 0)

    def test_diagnostic_recording_is_manual_and_never_saved_in_settings(self):
        from badminton3d.app import Badminton3DApp
        from badminton3d.ui import GameUI

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            legacy = '{"record_diagnostics": true, "fps_limit": 60}'
            path.write_text(legacy, encoding="utf-8")
            with patch("badminton3d.config.SETTINGS_PATH", path), patch("badminton3d.app.ROOT", Path(tmp)):
                app = Badminton3DApp()
                app.tracker = EyeTracker()
                app.ui = GameUI(app.settings, app._on_ui_action, Mock())
                self.assertIsNone(app.diagnostic_recording)
                self.assertFalse(hasattr(app.settings, "record_diagnostics"))
                app.ui.activate_button("toggle_diagnostics", (1280, 720))
                try:
                    self.assertIsNotNone(app.diagnostic_recording)
                    self.assertIs(app.tracker.diagnostic_recording, app.diagnostic_recording)
                    self.assertEqual(path.read_text("utf-8"), legacy)
                    self.assertTrue(app.settings.save())
                    saved = path.read_text("utf-8")
                    self.assertNotIn("record_diagnostics", json.loads(saved))
                    self.assertIsNone(Badminton3DApp().diagnostic_recording)
                finally:
                    app.ui.activate_button("toggle_diagnostics", (1280, 720))
                self.assertIsNone(app.tracker.diagnostic_recording)
                self.assertEqual(path.read_text("utf-8"), saved)

    def test_tab_shuttle_highlight_defaults_on_and_persists(self):
        import pygame
        from badminton3d.app import Badminton3DApp
        from badminton3d.config import Settings
        from badminton3d.ui import GameUI

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"fps_limit": 60}', encoding="utf-8")
            with patch("badminton3d.config.SETTINGS_PATH", path), patch.multiple(
                "badminton3d.ui", _fill_rect=Mock(), _stroke_rect=Mock(), _draw_chevron=Mock(),
            ):
                app = Badminton3DApp()
                app.ui = GameUI(app.settings, app._on_ui_action, Mock())
                app.ui.text = Mock()
                app.ui.toggle_panel()
                for expected in (True, False):
                    app.ui._buttons.clear()
                    app.ui._draw_control_panel(1280, (48, 27), "测试", 60, in_lobby=False)
                    button = next(btn for btn in app.ui._buttons if btn.key == "toggle_shuttle_highlight")
                    self.assertEqual(button.label, "可击球时变黄 · " + ("开" if expected else "关"))
                    x, y, w, h = button.rect
                    event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x + w / 2, y + h / 2))
                    self.assertTrue(app.ui.handle_event(event, (1280, 720), (1280, 720)))
                    self.assertIs(app.settings.highlight_hittable_shuttle, not expected)
                    self.assertIs(Settings.load().highlight_hittable_shuttle, not expected)

    def test_tracked_racket_reaches_debug_ui_without_a_player_overlay(self):
        from badminton3d.app import Badminton3DApp
        from badminton3d.config import Settings

        racket = RacketState(detected=True, shape_confirmed=True)
        sample = EyeSample(camera_ok=True, timestamp=1.0, racket=racket)
        preview = np.zeros((480, 640, 3), dtype=np.uint8)
        tracker = Mock()
        tracker.get_snapshot.return_value = (sample, preview, 1)
        tracker.get_filtered_pose_cm.return_value = (0, 0, 50, (0, 0, 50))
        tracker.recent_swing.return_value = None
        pygame = Mock()
        pygame.event.get.return_value = []
        for screen in ("lobby", "match"):
            with self.subTest(screen=screen), patch.multiple(
                "badminton3d.app", pygame=pygame, GameUI=Mock(), EyeTracker=Mock(return_value=tracker),
            ), patch("badminton3d.app.time.perf_counter", return_value=1.0), patch.object(
                Settings, "load", return_value=Settings(show_debug=True),
            ):
                app = Badminton3DApp(test_frames=1, max_fps=0)
                app.screen = screen
                app.scene = Mock()
                app.audio = Mock()
                app.live2d = Mock()
                app.vrm = Mock(program=None)
                with patch.multiple(app, _init_display=Mock(), _refresh_camera_list=Mock(),
                                    _resolve_screen_physical_size=Mock()):
                    app.run()
                app.scene.render.assert_called_once()
                app.scene.render_player_racket.assert_not_called()
                self.assertIs(app.ui.render.call_args.kwargs["active_racket"], racket)
                self.assertIs(app.ui.render.call_args.kwargs["debug_rgb"], preview)

    def test_opponent_keeps_racket_in_match_and_replay(self):
        from badminton3d.scene import BadmintonScene

        scene = BadmintonScene()
        snap = BadmintonMatch().paused_snapshot()
        camera = compute_court_camera(0, 0, 50, 32, 18, snap.player_pos_m)
        gl = {name: Mock() for name in (
            "glPushMatrix", "glPopMatrix", "glTranslatef", "glRotatef", "glScalef", "glEnable",
            "glDisable", "glDepthMask", "glColor4f", "glBegin", "glVertex3f", "glEnd",
        )}
        for phase in ("OPPONENT_SERVE", "RALLY_TO_PLAYER", "POINT_REPLAY"):
            with self.subTest(phase=phase), patch.multiple("badminton3d.scene", **gl), patch(
                "badminton3d.scene._draw_racket"
            ) as draw:
                scene._draw_opponent(camera, replace(snap, phase=phase), None, 0, vrm=Mock())
                draw.assert_called_once()

    def test_tab_hit_ranges_persist_and_control_rally_contact(self):
        import pygame
        from badminton3d.config import Settings
        from badminton3d.ui import GameUI

        with TemporaryDirectory() as tmp, patch("badminton3d.config.SETTINGS_PATH", Path(tmp) / "settings.json"):
            settings = Settings.load()
            ui = GameUI(settings, Mock(), Mock())
            ui.toggle_panel()
            values = (0.67, 1.34, 0.52, 1.20, 1.80)
            for i, (slider, value) in enumerate(zip(ui._hit_sliders, values)):
                slider.rect = (100, 50 + i * 40, 670, 5)
                pos = (round(100 + 670 * (value - slider.vmin) / (slider.vmax - slider.vmin)), 52 + i * 40)
                for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                    self.assertTrue(ui.handle_event(pygame.event.Event(kind, button=1, pos=pos),
                                                    (1280, 720), (1280, 720)))
            restored = Settings.load()
            self.assertEqual(tuple(getattr(restored, sl.key) for sl in ui._hit_sliders), values)
            for x, y, z, expected in ((0, 1.5, 4, True), (0.54, 1.5, 4, False),
                                       (0, 1.5, 3.3, False), (0, 1.5, 5.4, False),
                                       (0, 1.1, 4, False), (0, 1.9, 4, False)):
                match = BadmintonMatch(settings=restored)
                match.phase = "RALLY_TO_PLAYER"
                match.shuttle_pos = (x, y, z)
                match.flight = ShuttleFlight(match.shuttle_pos, (x, 0.02, z + 0.1), y + 0.1, 1, "opponent")
                snap = match.update(0, 1, (0, 4), RacketState())
                self.assertEqual(snap.in_hit_zone, expected)
                self.assertEqual(snap.hit_x_range, (-0.52, 0.52))
                np.testing.assert_allclose(snap.hit_zone_range, (3.33, 5.34))

    def test_actual_serves_recenter_rendered_court_on_release_and_resume_tracking(self):
        from badminton3d.app import Badminton3DApp

        app = Badminton3DApp()
        app.screen = "match"
        app.tracker = EyeTracker()
        for server in ("player", "opponent"):
            for score, fresh in ((0, True), (1, False)):
                with self.subTest(server=server, score=score):
                    match = app.match
                    match.reset_match()
                    match.server = server
                    match.player_score = match.opponent_score = score
                    match._begin_next_rally()
                    stance = match.player_pos_m
                    sample = EyeSample(camera_ok=True, detected=True, eye_pairs=1, raw_cam_cm=(-8.0, 0),
                                       camera_index=app.settings.camera_index)
                    racket = RacketState(detected=True, shape_confirmed=True, trail_length_px=75,
                                         vel_px_s=(0, -600), speed_px_s=600, swing_start_xy=(0, 0))
                    args = dict(eye_z_cm=50, screen_w_cm=34, screen_h_cm=22)
                    for i in range(240):
                        now = i / 60
                        previous = match.flight
                        snap = match.update(1 / 60, now, stance, racket)
                        sample.timestamp = now if fresh else now - 1
                        eye = app._update_serve_view(previous, sample, now, (-8, 0))
                        pose = app._court_camera(eye, player_pos_m=snap.player_pos_m, **args)
                        if match.flight is not None:
                            break
                        self.assertAlmostEqual(pose.cam_pos_m[0], stance[0])
                    self.assertTrue(match.flight.is_serve)
                    self.assertEqual(snap.player_pos_m, stance)
                    self.assertAlmostEqual(pose.cam_pos_m[0], 0)
                    x, _ = pose.project((0, 1.5, 0), 1280, 800)
                    self.assertAlmostEqual(x, 640)
                    sample.timestamp = now
                    app._update_serve_view(match.flight, sample, now, eye)
                    self.assertIsNone(app._pending_serve_x)
                    self.assertEqual(app._stance_offset_xz[0], stance[0])
                    moved = replace(sample, raw_cam_cm=(-5.0, 0))
                    dx = app.tracker.get_filtered_pose_cm(moved, 22, 0.8, 3, -4, 50, now + 0.1)[0]
                    eye = app._update_serve_view(match.flight, moved, now + 0.1, (dx, 0))
                    pose = app._court_camera(eye, player_pos_m=(stance[0] + 0.3, stance[1]), **args)
                    self.assertAlmostEqual(pose.cam_pos_m[0], 0.3)
                    self.assertGreater(pose.eye_win_m[0], 0)

    def test_lobby_uses_match_movement_limits_at_fixed_depth_and_zoom(self):
        near = compute_court_camera(0, 0, 30, 32, 18, player_pos_m=(0, 1.35))
        far = compute_court_camera(0, 0, 80, 32, 18, player_pos_m=(0, 6.15))
        for aspect in (4/3, 16/9, 21/9):
            width, height = 1280, round(1280 / aspect)
            overview = lobby_camera(near, 0, 4, aspect)
            for lean_x, expected_x, at_bound in ((-40, -PLAYER_MAX_X_M, True), (-16, -2.64, False),
                                                   (0, 0, False), (16, 2.64, False), (40, PLAYER_MAX_X_M, True)):
                with self.subTest(aspect=aspect, lean_x=lean_x):
                    (x, _), (at_x, _) = eye_to_player_court_pos(lean_x, 50, 50)
                    pose = lobby_camera(near, x, 4, aspect, at_bound_x=at_x)
                    other = lobby_camera(far, x, 4, aspect, at_bound_x=at_x)
                    self.assertEqual(pose.cam_pos_m, other.cam_pos_m)
                    self.assertEqual(pose.frustum, other.frustum)
                    self.assertEqual(pose.frustum, overview.frustum)
                    self.assertEqual(pose.win_pitch_deg, overview.win_pitch_deg)
                    self.assertEqual(pose.cam_pos_m[1:], (2.32, 6.9))
                    self.assertAlmostEqual(pose.cam_pos_m[0], expected_x)
                    self.assertEqual(pose.cam_pos_m[0], pose.win_center_m[0])
                    self.assertEqual(pose.player_pos_m[0], pose.cam_pos_m[0])
                    self.assertEqual(pose.at_bound_xy, (at_bound, False))
                    for actor_x in (-1.52, 1.52):
                        sx, sy = pose.project((actor_x, 0, 1.05), width, height)
                        self.assertTrue(90 < sx < width - 90)
                        self.assertLess(sy, height - 54)

    def test_eye_circles_only_on_preview_after_tracking(self):
        tracker = EyeTracker()
        tracker.set_enrolling(False)
        cap = Mock()

        def read_once():
            tracker._stop_event.set()
            tracker._latest_pose_ts = time.perf_counter()
            tracker._latest_eye_det = (320, 200, (290, 200), (350, 200), 60, True)
            return True, np.zeros((480, 640, 3), np.uint8)

        cap.read.side_effect = read_once
        with patch("badminton3d.eye_tracker._open_camera", return_value=cap), \
                patch.object(tracker._color_detector, "detect", return_value=None) as detect, \
                patch.object(tracker, "_track_racket", wraps=tracker._track_racket) as track, \
                patch.object(tracker, "_draw_eye_annotations", wraps=tracker._draw_eye_annotations) as draw:
            calls = Mock()
            calls.attach_mock(detect, "detect")
            calls.attach_mock(track, "track")
            calls.attach_mock(draw, "draw")
            tracker._worker()
        self.assertEqual([call[0] for call in calls.mock_calls], ["detect", "track", "draw"])
        raw = detect.call_args.args[0]
        preview = draw.call_args.args[0]
        self.assertFalse(np.shares_memory(raw, preview))
        self.assertFalse(raw.any())
        self.assertTrue(preview.any())

    def test_color_detector_rejects_small_spots_and_tracks_racket_in_front_of_face(self):
        swatch = (183, 158, 205)
        detector = ColorRacketDetector(ColorRacketDetector.from_swatch(swatch))
        eyes = (282, 295, (246, 295), (318, 295), 72, True)
        spot, racket = (80, 150), (282, 295)
        wrist = (290, 405)
        for scale in (1.0, 0.75):
            with self.subTest(scale=scale):
                def detect(frame):
                    scaled = cv2.resize(frame, (round(640 * scale), round(480 * scale)))
                    scaled_eyes = (tuple(v * scale for v in eyes[:2])
                                   + tuple(tuple(v * scale for v in eye) for eye in eyes[2:4])
                                   + (eyes[4] * scale, True))
                    scaled_wrists = [(10, tuple(v * scale for v in wrist), None)]
                    return detector.detect(scaled, scaled_eyes, scaled_wrists,
                                           tuple(v * scale for v in spot))

                frame = np.full((480, 640, 3), 60, np.uint8)
                cv2.ellipse(frame, spot, (14, 15), 0, 0, 360, swatch, 5)
                self.assertIsNone(detect(frame))
                cv2.ellipse(frame, (330, 211), (25, 20), 0, 0, 360, swatch, 3)
                self.assertIsNone(detect(frame))
                cv2.ellipse(frame, (130, 240), (9, 28), 0, 0, 360, swatch, 5)
                self.assertIsNone(detect(frame))
                cv2.ellipse(frame, (515, 290), (45, 56), 0, 0, 360, swatch, -1)
                self.assertIsNone(detect(frame))

                cv2.ellipse(frame, racket, (65, 85), 0, 0, 360, (95, 135, 179), -1)
                cv2.ellipse(frame, racket, (45, 56), 0, 0, 360, swatch, 7)
                center, _, _ = detect(frame)
                np.testing.assert_allclose(center, np.array(racket) * scale, atol=3)

    def test_hair_highlight_cannot_start_a_stroke_or_hide_another_racket(self):
        swatch = (183, 158, 205)
        detector = ColorRacketDetector(ColorRacketDetector.from_swatch(swatch))
        for scale in (1.0, 0.75):
            with self.subTest(scale=scale):
                frame = np.full((480, 640, 3), 60, np.uint8)
                # A broken, wide arc above the eyes passes the ordinary color filter.
                cv2.ellipse(frame, (300, 220), (75, 48), 0, 180, 360, swatch, 12)
                def detect(eyes):
                    image = cv2.resize(frame, None, fx=scale, fy=scale)
                    return detector.detect(image, eyes, [], (540*scale, 420*scale))

                eyes = (300*scale, 250*scale, None, None, 50*scale, True)
                self.assertIsNotNone(detect(None))
                self.assertIsNone(detect(eyes))
                cv2.ellipse(frame, (500, 320), (33, 27), 0, 0, 360, swatch, 6)
                center, _, _ = detect(eyes)
                np.testing.assert_allclose(center, np.array([500, 320])*scale, atol=3)

    def test_rim_and_continuous_sweep_can_cross_hairline(self):
        swatch = (183, 158, 205)
        detector = ColorRacketDetector(ColorRacketDetector.from_swatch(swatch))
        eyes = (320, 260, (290, 260), (350, 260), 60, True)
        frame = np.full((480, 640, 3), 60, np.uint8)
        cv2.ellipse(frame, (320, 190), (45, 48), 0, 0, 360, swatch, 8)
        center, _, _ = detector.detect(frame, eyes, [])
        np.testing.assert_allclose(center, (320, 190), atol=3)

        # Motion blur opens the rim. A large isolated jump or jitter is insufficient.
        frame[180:205, 320:] = 60
        self.assertIsNone(detector.detect(frame, eyes, [], (560, 400)))
        self.assertIsNone(detector.detect(frame, eyes, [], (320, 192), (0, -2)))
        self.assertIsNone(detector.detect(frame, eyes, [], (320, 260), (0, 60)))
        center, _, _ = detector.detect(frame, eyes, [], (320, 260), (0, -60))
        np.testing.assert_allclose(center, (320, 190), atol=3)

    def test_guided_enrollment_follows_live_color_and_tracks_after_confirm(self):
        detector = ColorRacketDetector()
        frame = np.full((480, 640, 3), 60, np.uint8)
        for _ in range(6):
            profile, fallback, _ = detector.enrollment_frame(frame, frame.copy(), None, [])
            self.assertIsNone(profile)
            self.assertIsNone(fallback)
        for bgr in ((150, 110, 220), (70, 160, 50)):
            current = frame.copy()
            cv2.ellipse(current, (460, 220), (45, 56), 0, 0, 360, bgr, 7)
            profile, _, _ = detector.enrollment_frame(current, current.copy(), None, [])
            self.assertEqual(profile.rgb_swatch, bgr[::-1])
            self.assertIsNone(detector.detect(current, None, []))
        detector.profile = profile
        current = frame.copy()
        cv2.ellipse(current, (160, 300), (45, 56), 0, 0, 360, bgr, 7)
        center, _, _ = detector.detect(current, None, [])
        np.testing.assert_allclose(center, (160, 300), atol=4)

    def test_confirmed_setup_persists_and_reset_can_be_cancelled(self):
        from badminton3d.app import Badminton3DApp
        from badminton3d.camera_devices import CameraInfo
        with TemporaryDirectory() as tmp, patch("badminton3d.config.SETTINGS_PATH", Path(tmp) / "settings.json"):
            app = Badminton3DApp()
            app.ui = Mock()
            app.tracker = EyeTracker()
            app.cameras = [CameraInfo(0, "A", "a"), CameraInfo(1, "B", "b")]
            self.assertEqual(app.screen, "camera_setup")
            app._on_ui_action("confirm_camera_setup")
            self.assertEqual(app.screen, "camera_setup")
            app._select_camera(1)
            sample, _, _ = app.tracker.get_snapshot()
            sample.camera_ok = True
            sample.capture_size = (1280, 720)
            sample.enrollment_profile = ColorRacketDetector.from_swatch((155, 135, 223))
            sample.enrollment_seq = app.tracker._enrollment_seq
            app.ui.displayed_enrollment = replace(sample)
            displayed_color = sample.enrollment_profile.rgb_swatch[::-1]
            sample.enrollment_profile = ColorRacketDetector.from_swatch((40, 180, 100))  # New camera frame before the click is handled.
            with patch.object(app.settings, "save", return_value=False):
                app._on_ui_action("confirm_camera_setup")
            self.assertEqual(app.screen, "camera_setup")
            self.assertIsNone(app.tracker._color_detector.profile)
            app._on_ui_action("confirm_camera_setup")
            self.assertEqual(app.screen, "lobby")
            restored = Badminton3DApp()
            self.assertEqual(restored.screen, "lobby")
            self.assertEqual(restored.settings.rim_color_bgr, displayed_color)
            self.assertEqual(restored.settings.capture_size, (1280, 720))
            self.assertEqual((restored.settings.camera_index, restored.settings.camera_uid), (1, "b"))
            app._on_ui_action("open_camera_setup")
            self.assertEqual(app.screen, "camera_setup")
            app._on_ui_action("confirm_camera_setup")  # stale candidate from the last setup
            self.assertEqual(app.screen, "camera_setup")
            app._select_camera(0)
            app._on_ui_action("cancel_camera_setup")
            self.assertEqual(app.screen, "lobby")
            self.assertEqual(Badminton3DApp().settings.camera_index, 1)
            self.assertEqual(app.tracker._target_cam_index, 1)
            with patch.object(app, "_sync_opponent_name"):
                app._on_ui_action("challenge_rana")
            self.assertEqual(app.screen, "match")

    def test_existing_rgb_swatch_can_be_restored(self):
        from badminton3d.config import Settings
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"camera_index":1,"racket_color_data":{"rgb_swatch":[210,130,150]}}')
            with patch("badminton3d.config.SETTINGS_PATH", path):
                self.assertEqual(Settings.load().rim_color_bgr, (150, 130, 210))

    def test_uses_frames_to_find_a_working_wide_mode(self):
        cap = Capture((640, 480), [(1920, 1080)])
        with patch.object(cv2, "VideoCapture", return_value=cap):
            self.assertIs(_open_camera(2, (1920, 1080)), cap)
        self.assertEqual(cap.read()[1].shape[:2], (1080, 1920))

    def test_tries_other_backend_before_settling_for_standard_aspect(self):
        first = Capture((640, 480))
        second = Capture((640, 480), [(960, 540)])
        with patch("badminton3d.eye_tracker.sys.platform", "win32"), \
                patch.object(cv2, "VideoCapture", side_effect=[first, second]):
            self.assertIs(_open_camera(2, (960, 540)), second)
        self.assertFalse(first.isOpened())
        self.assertEqual(second.read()[1].shape[:2], (540, 960))

    def test_default_prefers_standard_capture_over_native_wide(self):
        cap = Capture((1280, 720), [(640, 480)])
        with patch.object(cv2, "VideoCapture", return_value=cap):
            self.assertIs(_open_camera(0), cap)
        self.assertEqual(cap.read()[1].shape[:2], (480, 640))

    def test_unsupported_selection_restores_previous_capture(self):
        with patch("badminton3d.eye_tracker.sys.platform", "linux"), \
                patch.object(cv2, "VideoCapture", side_effect=lambda *_: Capture((640, 480), [(1280, 720)])):
            cap = _open_camera(0, preferred=(1920, 1080), previous=(1280, 720))
        self.assertEqual(cap.read()[1].shape[:2], (720, 1280))

    def test_wide_only_device_with_no_readable_default_stream(self):
        class WideOnly(Capture):
            def read(self):
                if tuple(self.request) != (1280, 720):
                    return False, None
                return super().read()

        with patch("badminton3d.eye_tracker.sys.platform", "linux"), \
                patch("badminton3d.eye_tracker.time.sleep"), \
                patch.object(cv2, "VideoCapture", side_effect=lambda *_: WideOnly((640, 480), [(1280, 720)])):
            cap = _open_camera(0)
        self.assertEqual(cap.read()[1].shape[:2], (720, 1280))

    def test_native_wide_and_standard_only_cameras(self):
        for native in ((1280, 720), (640, 480)):
            with self.subTest(native=native):
                opened = []

                def open_capture(index, backend):
                    opened.append(Capture(native))
                    return opened[-1]

                with patch("badminton3d.eye_tracker.sys.platform", "linux"), \
                        patch.object(cv2, "VideoCapture", side_effect=open_capture):
                    cap = _open_camera(0)
                self.assertTrue(cap.isOpened())
                self.assertEqual(tuple(cap.request), native)
                self.assertEqual(cap.read()[1].shape[:2], native[::-1])
                self.assertTrue(all(not item.isOpened() for item in opened[:-1]))


class ShuttleCameraTests(unittest.TestCase):
    def test_shuttle_turns_yellow_only_while_hittable_with_highlight_enabled(self):
        from contextlib import ExitStack
        from badminton3d.scene import BadmintonScene

        match = BadmintonMatch()
        match.phase = "RALLY_TO_PLAYER"
        match.flight = ShuttleFlight((0, 1.4, 4.2), (0, 0.02, 5), 1.45, 1, "opponent")
        match.shuttle_pos, match.shuttle_vel = match.flight.sample(0)
        stance = (0, 4.2)
        outside = match.update(0, 1, (2.2, 4.2), RacketState())
        inside = match.update(0, 1, stance, RacketState())
        self.assertFalse(outside.in_hit_zone)
        self.assertTrue(inside.in_hit_zone)
        scene = BadmintonScene()
        with ExitStack() as stack:
            for name in ("glBegin", "glEnd", "glEnable", "glDisable", "glDepthMask", "glLineWidth", "glColor4f",
                         "glNormal3f", "glVertex3f", "glPushMatrix", "glPopMatrix", "glTranslatef", "glRotatef",
                         "glScalef", "_draw_sphere", "_draw_cylinder_y"):
                stack.enter_context(patch("badminton3d.scene." + name))
            color = stack.enter_context(patch("badminton3d.scene.glColor3f"))
            for snap, enabled, yellow in ((outside, True, False), (inside, True, True), (inside, False, False),
                                          (replace(inside, phase="POINT_REPLAY"), True, False),
                                          (replace(inside, phase="PLAYER_SERVE"), True, True)):
                with self.subTest(phase=snap.phase, in_range=snap.in_hit_zone, enabled=enabled):
                    color.reset_mock()
                    scene._draw_shuttle_and_trail(snap, enabled)
                    red, green, blue = color.call_args_list[2].args
                    self.assertEqual(red >= 0.8 and green >= 0.7 and blue < 0.25, yellow)

    def test_offscreen_return_requires_a_new_visible_swing(self):
        def in_view(point, stance):
            pose = compute_court_camera(0, 0, 50, 32, 18, stance, shuttle_pos=point)
            return pose.offscreen_direction(point, 1280, 720) is None

        match = BadmintonMatch()
        match.phase = "RALLY_TO_PLAYER"
        match.flight = ShuttleFlight((1.75, 1.4, 4.2), (1.75, 0.02, 5), 1.45, 1, "opponent")
        match.shuttle_pos, match.shuttle_vel = match.flight.sample(0)
        swing = RacketState(detected=True, shape_confirmed=True,
                            trail_length_px=60, norm_xy=(0, 0.25), swing_start_xy=(0, 0),
                            vel_px_s=(0, -700), speed_px_s=700)

        def step(stance, stroke, now):
            return match.update(0.01, now, stance, stroke, shuttle_in_view=in_view)

        outside = step((0, 4.2), swing, 1)
        self.assertFalse(in_view(outside.shuttle_pos, outside.player_pos_m))
        self.assertFalse(outside.in_hit_zone)
        self.assertEqual(outside.phase, "RALLY_TO_PLAYER")
        inside = step((1.75, 4.2), swing, 1.01)
        self.assertTrue(inside.in_hit_zone)
        self.assertEqual(inside.phase, "RALLY_TO_PLAYER")
        self.assertIsNone(match.last_player_hit)
        self.assertEqual(step((1.75, 4.2), replace(swing), 1.02).phase, "RALLY_TO_OPPONENT")

    def test_hidden_serve_cannot_launch_with_tracked_swing(self):
        match = BadmintonMatch()
        match.server = "player"
        match._begin_next_rally()
        swing = RacketState(detected=True, shape_confirmed=True, vel_px_s=(0, -700),
                            speed_px_s=700, trail_length_px=70, swing_start_xy=(0, 0))
        snap = match.update(0.02, 1, match.player_pos_m, swing,
                            shuttle_in_view=lambda point, stance: False)
        self.assertEqual(snap.phase, "PLAYER_SERVE")
        self.assertIsNone(match.last_player_hit)
        self.assertFalse(snap.in_hit_zone)

    def test_high_shots_stay_in_view_and_return_to_court_framing(self):
        # An offset eye on a small screen gives an asymmetric vertical field of view.
        camera_args = (10, 13, 55, 36, 20.25, (0, 6.15))
        base = compute_court_camera(*camera_args)
        width, height = 1280, 720
        for flight in (
            ShuttleFlight((0, 1.15, -2.60), (0.20, 0.02, 3.55), 3.45, 1.6, "opponent"),
            ShuttleFlight((0.25, 1.60, 5.85), (0, 0.02, -5.25), 4.8, 1.8, "player"),
        ):
            with self.subTest(hitter=flight.hitter):
                steps = round(60 * flight.duration)
                saw_above_frame = False
                for i in range(steps + 1):
                    point, _ = flight.sample(i / steps)
                    pose = compute_court_camera(*camera_args, shuttle_pos=point)
                    pixel = pose.project(point, width, height)
                    self.assertIsNotNone(pixel)
                    self.assertTrue(0 < pixel[1] < height, (i, point, pixel))
                    self.assertTrue(0 < pixel[0] < width, (i, point, pixel))
                    if base.project(point, width, height)[1] < 0:
                        saw_above_frame = True
                        self.assertLess(pose.win_pitch_deg, base.win_pitch_deg)
                        self.assertEqual(pose.frustum, base.frustum)
                        for value, expected in zip(pose.cam_pos_m, base.cam_pos_m):
                            self.assertAlmostEqual(value, expected)
                self.assertTrue(saw_above_frame)
                self.assertAlmostEqual(pose.win_pitch_deg, base.win_pitch_deg, delta=0.25)

    def test_shuttle_directly_over_a_front_court_player(self):
        camera_args = (0, 0, 50, 32, 18, (0.50, 1.35))
        base = compute_court_camera(*camera_args)
        x, eye_height, z = base.cam_pos_m
        overhead = (x, eye_height + 1.5, z)
        self.assertIsNone(base.project(overhead, 1280, 720))
        pose = compute_court_camera(*camera_args, shuttle_pos=overhead)
        pixel = pose.project(overhead, 1280, 720)
        self.assertIsNotNone(pixel)
        self.assertTrue(0 < pixel[1] < 720)


class OffscreenDirectionTests(unittest.TestCase):
    def setUp(self):
        base = compute_court_camera(0, 0, 50, 48, 27)
        self.pose = framed_camera(base, (0, 0, 0), (0, 0, -1), 90, 16 / 9)

    def test_standing_eye_level_above_net_at_both_ends_of_player_range(self):
        for player_z in (1.35, 6.15):
            pose = compute_court_camera(0, 0, 50, 48, 27, player_pos_m=(0, player_z))
            self.assertAlmostEqual(pose.cam_pos_m[1], 1.60)
            self.assertAlmostEqual(pose.cam_pos_m[1] - net_top_height(3.05), 0.05)
            y_net = pose.project((0, net_top_height(0), 0), 1280, 720)[1]
            y_level = pose.project((0, 1.60, 0), 1280, 720)[1]
            self.assertGreater(y_net, y_level)
            self.assertTrue(0 < y_net < 720)

    def test_singles_line_edges_for_serve_and_rally(self):
        for serve in (True, False):
            for x, z, legal in ((2.59, 6.70, True), (2.591, 6.70, False),
                                (2.59, 6.701, False), (2.8, 4.7, False)):
                for side, hitter in ((1, "opponent"), (-1, "player")):
                    flight = ShuttleFlight((-1, 2, -4 * side), (x, 0.02, z * side), 2.5, 1, hitter, is_serve=serve)
                    self.assertEqual(flight.lands_in_bounds(), legal)

    def test_edges_and_return_to_view(self):
        for point, direction in (((3, 0, -1), (1, 0)), ((-3, 0, -1), (-1, 0)),
                                 ((0, 2, -1), (0, -1)), ((0, -2, -1), (0, 1))):
            self.assertEqual(self.pose.offscreen_direction(point, 1280, 720), direction)
        self.assertIsNone(self.pose.offscreen_direction((0.5, 0.25, -1), 1280, 720))

    def test_through_eye_plane_without_mirroring(self):
        for z in (-0.04, 0, 0.04, 2):
            for x in (-1, 1):
                dx, dy = self.pose.offscreen_direction((x, 0, z), 1280, 720)
                self.assertGreater(x * dx, 0)
                self.assertAlmostEqual(math.hypot(dx, dy), 1)
        self.assertEqual(self.pose.offscreen_direction((0, 0, 2), 1280, 720), (0, 1))

    def test_asymmetric_frustum_with_rotated_camera(self):
        pose = replace(self.pose, frustum=(-0.02, 0.18, -0.08, 0.08), view_yaw_deg=90)
        # Looking along +X, a -Z offset is on the left of the viewport.
        inside = (2, 0, -0.4)
        outside = (2, 0, -0.6)
        self.assertAlmostEqual(pose.project(inside, 1280, 720)[0], 25.6)
        self.assertIsNone(pose.offscreen_direction(inside, 1280, 720))
        self.assertLess(pose.project(outside, 1280, 720)[0], 0)
        self.assertEqual(pose.offscreen_direction(outside, 1280, 720), (-1, 0))
