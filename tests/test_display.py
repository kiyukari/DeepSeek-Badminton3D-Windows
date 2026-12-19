import ctypes
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pygame
from pygame._sdl2.video import WINDOWPOS_CENTERED

from badminton3d import app, screen_info
from badminton3d.config import Settings


class DisplayTests(unittest.TestCase):
    def test_windows_loads_sdl2_from_pygame_package_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            pygame_dir = Path(tmp) / "pygame"
            pygame_dir.mkdir()
            (pygame_dir / "SDL2.dll").write_bytes(b"")
            with patch.object(screen_info, "sys", SimpleNamespace(platform="win32")), \
                    patch.object(pygame, "__file__", str(pygame_dir / "__init__.py")), \
                    patch.object(screen_info.ctypes, "CDLL", return_value="sdl") as cdll:
                self.assertEqual(screen_info._pygame_sdl(), "sdl")
                cdll.assert_called_once_with(str(pygame_dir.resolve() / "SDL2.dll"))

    def test_equal_size_displays_use_global_position_for_id_and_physical_size(self):
        sdl, cg = Mock(), Mock()
        sdl.SDL_GetNumVideoDisplays.return_value = 2

        def bounds(index, out):
            rect = ctypes.cast(out, ctypes.POINTER(ctypes.c_int * 4)).contents
            rect[:] = (-1512 * index, 0, 1512, 993)
            return 0

        def display_at(point, limit, display, count):
            ctypes.cast(display, ctypes.POINTER(ctypes.c_uint32))[0] = 42 if point.x < 0 else 71
            ctypes.cast(count, ctypes.POINTER(ctypes.c_uint32))[0] = 1
            return 0

        sdl.SDL_GetDisplayBounds.side_effect = bounds
        cg.CGGetDisplaysWithPoint.side_effect = display_at
        cg.CGDisplayIsBuiltin.side_effect = lambda display: display == 42
        cg.CGDisplayScreenSize.return_value = SimpleNamespace(width=302, height=198)
        with patch.multiple(screen_info, sys=SimpleNamespace(platform="darwin"),
                            _core_graphics=Mock(return_value=cg), _pygame_sdl=Mock(return_value=sdl)):
            index = screen_info.builtin_display_index()
            self.assertEqual(index, 1)
            self.assertEqual(screen_info.detect_physical_size_cm(index)[:2], (30.2, 19.8))
            cg.CGDisplayScreenSize.assert_called_once_with(42)
            cg.CGDisplayIsBuiltin.side_effect = None
            cg.CGDisplayIsBuiltin.return_value = False
            self.assertIsNone(screen_info.builtin_display_index())

    def test_retina_fullscreen_and_msaa_retry_use_internal_display(self):
        with patch.object(Settings, "load", return_value=Settings()):
            game = app.Badminton3DApp()
        game.scene = Mock()
        game._load_opponent = Mock()
        window = Mock(display_index=1)
        display = Mock()
        def verify_hints():
            self.assertEqual(os.environ["SDL_VIDEO_MAC_FULLSCREEN_SPACES"], "0")
            self.assertEqual(os.environ["SDL_MOUSE_FOCUS_CLICKTHROUGH"], "1")

        display.init.side_effect = verify_hints
        display.get_desktop_sizes.return_value = [(2560, 1440), (1512, 993)]
        display.get_window_size.return_value = (1512, 993)
        display.set_mode.side_effect = [pygame.error("no MSAA"), None]
        viewport = Mock()
        metrics = Mock(return_value=((3024, 1986), 40.0))
        with patch.dict(os.environ, SDL_VIDEO_MAC_FULLSCREEN_SPACES="1"), patch.multiple(
            app, sys=SimpleNamespace(platform="darwin"), Window=Mock(from_display_module=Mock(return_value=window)),
            builtin_display_index=Mock(return_value=1), configure_frame_limit=Mock(),
            drawable_metrics=metrics, glViewport=viewport,
        ), patch.multiple(pygame, display=display, font=Mock()):
            game._init_display()
            self.assertEqual(display.set_mode.call_count, 2)
            for mode in display.set_mode.call_args_list:
                self.assertEqual(mode.args[0], (1512, 993))
                self.assertEqual(mode.kwargs["display"], 1)
                self.assertTrue(mode.args[1] & pygame.HIDDEN)
                self.assertTrue(mode.args[1] & pygame.NOFRAME)
                self.assertFalse(mode.args[1] & pygame.RESIZABLE)
            self.assertEqual(window.method_calls, [call.set_fullscreen(desktop=True), call.show()])
            viewport.assert_called_once_with(0, 0, 3024, 1986)
            self.assertEqual((game.dpi_scale, game.safe_top), (2.0, 40.0))

            window.reset_mock()
            window.display_index = 0
            window.show.side_effect = lambda: setattr(window, "display_index", 1)
            with patch.object(app, "detect_physical_size_cm", return_value=(30.2, 19.8, "test")) as detect:
                game._on_display_change()
            detect.assert_called_once_with(1)
            self.assertEqual(window.position, (WINDOWPOS_CENTERED | 1,) * 2)
            self.assertEqual(window.method_calls, [
                call.hide(), call.set_windowed(), call.set_fullscreen(desktop=True), call.show(),
            ])
            viewport.assert_called_with(0, 0, 3024, 1986)
            self.assertEqual(game.safe_top, 40.0)
