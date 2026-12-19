"""Opening court choreography shared by the character renderer and its picking UI."""
from dataclasses import replace
import math

from .config import OPPONENT_NAMES
from .geometry import CAM_BEHIND_PLAYER_M, PLAYER_MAX_X_M, framed_camera


LOGO_DELAY = 0.45
LOGO_DESCENT = 2.0


LOBBY_ACTOR_Z = 1.05
LOBBY_ACTOR_X = 1.52


def lobby_camera(base, player_x, eye_y, aspect, *, at_bound_x=False):
    aim_y = max(-0.50, min(0.50, eye_y * 0.05))
    camera_z = 6.9
    # Use one framing for the whole strafe so the characters stay the same size.
    half_width = PLAYER_MAX_X_M + LOBBY_ACTOR_X + 1.0
    horizontal_tangent = half_width / (camera_z - LOBBY_ACTOR_Z)
    fov = max(39.0, math.degrees(2 * math.atan(horizontal_tangent / aspect)))
    pose = framed_camera(base, (player_x, 2.32, camera_z), (player_x, 1.02 + aim_y, -0.5), fov, aspect)
    return replace(pose, player_pos_m=(player_x, camera_z - CAM_BEHIND_PLAYER_M), at_bound_xy=(at_bound_x, False))


def lobby_players(idle, elapsed):
    if elapsed < LOGO_DELAY + LOGO_DESCENT:
        return {}
    return {
        key: replace(
            idle, phase="LOBBY", opponent_name=OPPONENT_NAMES[key], opponent_pos=(x, LOBBY_ACTOR_Z),
            opponent_vel=(0.0, 0.0), opponent_run_phase=0.0, opponent_run_blend=0.0,
            opponent_swing_style="idle", opponent_swing_phase=0.0, opponent_jump_y=0.0,
            opponent_mood="idle", opponent_look=(0.0, 0.0),
        )
        for key, x in (("deepseek-chan", -LOBBY_ACTOR_X), ("rana", LOBBY_ACTOR_X))
    }
