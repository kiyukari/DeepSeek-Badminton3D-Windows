import unittest
from dataclasses import replace
from unittest.mock import patch

from badminton3d.app import Badminton3DApp
from badminton3d.camera_devices import CameraInfo
from badminton3d.config import Settings


class CameraDefaultsTests(unittest.TestCase):
    external = CameraInfo(0, "Studio Display", "usb")
    builtin = CameraInfo(1, "MacBook Pro", "internal", is_builtin=True)

    def launch(self, cameras, saved, cli=None):
        settings = Settings(camera_index=saved.index, camera_uid=saved.uid)
        with patch.object(Settings, "load", return_value=settings), patch(
            "badminton3d.app.list_cameras", return_value=cameras,
        ):
            app = Badminton3DApp(cam_index=cli)
            app._refresh_camera_list()
        return app

    def test_builtin_overrides_saved_display_camera_without_reordering_indices(self):
        cameras = [self.external, self.builtin]
        app = self.launch(cameras, self.external)
        self.assertEqual((app.settings.camera_index, app.settings.camera_uid), (1, "internal"))
        self.assertEqual(app._get_camera_name(0), "Studio Display")
        self.assertEqual(app._get_camera_name(1), "MacBook Pro")

    def test_cli_override_wins(self):
        app = self.launch([self.external, self.builtin], self.builtin, cli=0)
        self.assertEqual(app.settings.camera_index, 0)

    def test_refresh_preserves_manual_selection(self):
        cameras = [self.external, self.builtin]
        app = self.launch(cameras, self.builtin)
        with patch.object(Settings, "save"), patch("badminton3d.app.list_cameras", return_value=cameras):
            app._select_camera(0)
            app._refresh_camera_list(notify=True)
        self.assertEqual((app.settings.camera_index, app.settings.camera_uid), (0, "usb"))

    def test_suspended_builtin_yields_to_active_camera(self):
        app = self.launch([self.external, replace(self.builtin, suspended=True)], self.builtin)
        self.assertEqual((app.settings.camera_index, app.settings.camera_uid), (0, "usb"))

    def test_without_builtin_saved_uid_survives_index_change(self):
        saved = CameraInfo(0, "Webcam", "other")
        app = self.launch([self.external, replace(saved, index=1)], saved)
        self.assertEqual((app.settings.camera_index, app.settings.camera_uid), (1, "other"))
