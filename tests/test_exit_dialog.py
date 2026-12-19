import unittest
from unittest.mock import Mock, patch

import pygame

from badminton3d.app import Badminton3DApp
from badminton3d.config import Settings
from badminton3d.eye_tracker import EyeSample
from badminton3d.ui import GameUI, _ui_transform


def key(code):
    return pygame.event.Event(pygame.KEYDOWN, key=code)


class ExitDialogTests(unittest.TestCase):
    def setUp(self):
        self.ui = GameUI(Settings(), Mock(), Mock())

    def test_default_is_continue_and_escape_always_cancels(self):
        size = (1280, 720)
        self.ui.open_exit_dialog()
        self.assertFalse(self.ui.handle_exit_event(key(pygame.K_RETURN), size))
        self.assertFalse(self.ui.exit_dialog_open)
        self.ui.open_exit_dialog()
        self.assertFalse(self.ui.handle_exit_event(key(pygame.K_RIGHT), size))
        self.assertFalse(self.ui.handle_exit_event(key(pygame.K_ESCAPE), size))
        self.assertFalse(self.ui.exit_dialog_open)

    def test_mouse_uses_window_points_and_ignores_outside_clicks(self):
        def click(x, y):
            event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, y))
            return self.ui.handle_exit_event(event, (1512, 993))

        self.ui.open_exit_dialog()
        self.assertFalse(click(20, 20))
        self.assertTrue(self.ui.exit_dialog_open)
        self.assertFalse(click(640, 545))
        self.assertFalse(self.ui.exit_dialog_open)
        self.ui.open_exit_dialog()
        self.assertTrue(click(872, 545))
        self.ui.on_action.assert_not_called()

    def test_first_click_follows_button_during_panel_animation(self):
        self.ui.text = Mock()
        with patch("badminton3d.ui._fill_rect"), patch("badminton3d.ui._stroke_rect"), _ui_transform(dx=160):
            self.ui._draw_styled_button("reset_match", "重置", (40, 30, 100, 40), 1.0, 0.016)
        event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(250, 50))
        self.assertTrue(self.ui.handle_event(event, (1280, 720), (1280, 720)))
        self.ui.on_action.assert_called_once_with("reset_match")

    def run_game(self, frames):
        with patch.object(Settings, "load", return_value=Settings()):
            game = Badminton3DApp(test_frames=len(frames))
        game.screen = "match"
        game.audio, game.scene, game.live2d, game.vrm = Mock(), Mock(), Mock(), Mock(program=None)
        game._window = Mock(display_index=0)
        game.win_size = (1512, 993)
        tracker = Mock()
        tracker.stop.side_effect = game._window.hide.assert_called_once
        tracker.get_snapshot.return_value = (EyeSample(), None, 0)
        tracker.get_filtered_pose_cm.return_value = (0, 0, 50, (0, 0, 50))
        with patch.multiple(game, _init_display=Mock(), _refresh_camera_list=Mock(),
                            _resolve_screen_physical_size=Mock()), patch(
            "badminton3d.app.EyeTracker", return_value=tracker
        ), patch.object(pygame.event, "get", side_effect=frames), patch.object(
            pygame.display, "flip"
        ), patch.object(pygame, "quit") as quit_game, patch.object(GameUI, "render"):
            game.run()

        tracker.stop.assert_called_once()
        quit_game.assert_called_once()
        return game

    def test_modal_pauses_play_blocks_shortcuts_and_exits_through_cleanup(self):
        esc, tab = key(pygame.K_ESCAPE), key(pygame.K_TAB)
        game = self.run_game([
            [], [esc], [key(pygame.K_v), key(pygame.K_n)], [esc, tab], [],
            [esc], [key(pygame.K_RIGHT), key(pygame.K_RETURN)],
        ])
        self.assertEqual(game.audio.update.call_count, 2)
        self.assertEqual(game.scene.render.call_count, 6)
        self.assertFalse(game.settings.show_panel)
        self.assertFalse(game.settings.show_debug)

    def test_first_click_in_same_event_batch_as_escape_is_not_lost(self):
        esc = key(pygame.K_ESCAPE)
        resume = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(640, 545))
        quit_button = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(872, 545))
        game = self.run_game([[], [esc, resume, key(pygame.K_TAB)], [], [esc, quit_button], []])
        self.assertEqual(game.scene.render.call_count, 3)
        self.assertEqual(game.audio.update.call_count, 2)
        self.assertFalse(game.settings.show_panel)
