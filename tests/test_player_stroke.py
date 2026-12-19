import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from badminton3d.eye_tracker import MAX_RACKET_SAMPLE_AGE, EyeSample, EyeTracker, RacketState
from badminton3d.geometry import COURT_HALF_L, SINGLES_HALF_W, compute_court_camera
from badminton3d.match import BadmintonMatch, LOB_SPEED_M_S, SHUTTLE_FLOOR_Y, ShuttleFlight, net_top_height



def tracked_frames(centers, fps=30, width=640, tracker=None):
    """Feed timestamped racket head detections through the live motion tracker."""
    if tracker is None:
        tracker = EyeTracker()
    for i, center in enumerate(centers):
        head = None
        if center is not None:
            x, y = (value * width / 640 for value in center)
            head = ((x, y), (x - 15, y - 20, x + 15, y + 20))
        yield tracker._track_racket(head, width, width * 3 // 4, 1 + i / fps)


def player_serve(centers, fps=30, width=640):
    match = BadmintonMatch()
    match.server = "player"
    match._begin_next_rally()
    tracker = EyeTracker()
    # Keep rendering while the camera sees the end of the stroke.
    centers = centers + [centers[-1]] * math.ceil(0.16 * fps)
    for i, racket in enumerate(tracked_frames(centers, fps, width, tracker)):
        now = 1 + i / fps
        stroke = tracker.recent_swing(now, since=1, sample=EyeSample(timestamp=now, racket=racket))
        match.update(1 / fps, now, match.player_pos_m, racket, tracked_swing=stroke or RacketState())
        if match.flight is not None:
            break
    return match


def shot_from_velocity(vx, vy, *, width=640, sensitivity=1.0, serve=False, score=0):
    match = BadmintonMatch()
    if serve:
        match.server = "player"
        match.player_score = score
        match._begin_next_rally()
    else:
        match.shuttle_pos = (0.5, 1.5, 3.0)
    racket = RacketState(detected=True, shape_confirmed=True, frame_width=width,
                         vel_px_s=(vx, vy), speed_px_s=math.hypot(vx, vy),
                         trail_length_px=240 * width / 640, swing_start_xy=(0.0, -0.5), norm_xy=(0.0, 0.5))
    match._try_player_swing_hit(racket, sensitivity, is_serve=serve)
    return match.flight


class OpponentReceptionTests(unittest.TestCase):
    def play_incoming(self, flight, opponent, fps=60, *, score=(0, 0)):
        match = BadmintonMatch()
        match.player_score, match.opponent_score = score
        match.phase = "RALLY_TO_OPPONENT"
        match.flight = flight
        match.shuttle_pos, match.shuttle_vel = flight.sample(0)
        match.opp_x, match.opp_z = opponent
        match.opp_reaction_cd = 0.16
        match._smash_contact_time = match._plan_smash(flight)
        idle = RacketState()
        dt = 1 / fps
        previous = opponent
        for frame in range(1, math.ceil(fps * flight.duration) + 2):
            snap = match.update(dt, frame * dt, match.player_pos_m, idle)
            self.assertLessEqual(math.dist(previous, snap.opponent_pos), 2.60 * dt + 1e-9)
            previous = snap.opponent_pos
            if snap.phase != "RALLY_TO_OPPONENT":
                return match, snap
        self.fail("Incoming shot neither returned nor landed")

    def test_opponent_returns_reachable_shots_with_out_of_bounds_landings(self):
        # Use both sidelines, a long clear, and a serve headed for the wrong service court.
        cases = (
            ((-1.6, 1.9, 2.75), (-3.16, SHUTTLE_FLOOR_Y, -4.6), (-1.4, -3.5), False, False),
            ((1.6, 1.9, 2.75), (3.16, SHUTTLE_FLOOR_Y, -4.6), (1.4, -3.5), False, False),
            ((0.8, 1.9, 2.75), (1.4, SHUTTLE_FLOOR_Y, -6.98), (0.5, -5.0), False, False),
            ((0.8, 1.9, 2.75), (1.4, SHUTTLE_FLOOR_Y, -6.98), (0.5, -5.0), False, True),
            ((1.1, 1.9, 2.75), (0.8, SHUTTLE_FLOOR_Y, -4.6), (1.25, -3.0), True, False),
        )
        for start, end, opponent, serve, smash in cases:
            with self.subTest(end=end, serve=serve, smash=smash):
                flight = ShuttleFlight(start, end, 3.0 if smash else 2.3, 1.5, "player", is_serve=serve)
                self.assertFalse(flight.lands_in_bounds())
                score = (5, 0) if smash else (0, 0)
                match, snap = self.play_incoming(flight, opponent, score=score)
                self.assertEqual(snap.phase, "RALLY_TO_PLAYER")
                self.assertEqual(match.flight.hitter, "opponent")
                if abs(end[0]) > SINGLES_HALF_W:
                    self.assertGreater(abs(match.flight.start_pos[0]), SINGLES_HALF_W)
                self.assertEqual(snap.opponent_swing_style, "smash" if smash else "clear")
                self.assertEqual((snap.player_score, snap.opponent_score), score)
                self.assertIsNone(snap.landing_mark)

    def test_opponent_jumps_to_smash_high_and_net_shots(self):
        cases = (
            ((0, 1.4, 3.0), -5.5, 3.1, -3.6, True),
            ((0, 1.75, 2.0), -3.9, 2.2, -1.3, True),
            ((0, 1.75, 2.0), -3.9, 2.2, -3.1, False),
            ((0, 1.50, 2.0), -3.9, 1.7, -1.3, False),
        )
        for start, end_z, peak, opponent_z, smash in cases:
            with self.subTest(peak=peak, opponent_z=opponent_z):
                flight = ShuttleFlight.lob(start, (0, SHUTTLE_FLOOR_Y, end_z), peak, "player")
                match, snap = self.play_incoming(flight, (0, opponent_z), score=(9, 4))
                self.assertEqual(snap.phase, "RALLY_TO_PLAYER")
                self.assertEqual(snap.opponent_swing_style, "smash" if smash else "clear")
                if smash:
                    self.assertGreater(snap.opponent_jump_y, 0.25)
                    self.assertLess(snap.shuttle_vel[1], 0)
                    self.assertGreater(math.hypot(snap.shuttle_vel[0], snap.shuttle_vel[2]),
                                       LOB_SPEED_M_S)
                else:
                    for progress in (0.0, 0.5, 1.0):
                        _, velocity = match.flight.sample(progress)
                        self.assertAlmostEqual(math.hypot(*velocity), LOB_SPEED_M_S)

    def test_deepseek_smashes_only_when_player_leads_by_five_or_more(self):
        for score, expected in [((2, 10), False), ((9, 9), False), ((12, 8), False), ((13, 8), True)]:
            with self.subTest(score=score), patch("badminton3d.match.random.random", return_value=0.9):
                flight = ShuttleFlight.lob((0, 1.4, 3), (0, SHUTTLE_FLOOR_Y, -5.5), 3.1, "player")
                match, snap = self.play_incoming(flight, (0, -3.6), score=score)
                self.assertEqual(snap.phase, "RALLY_TO_PLAYER")
                self.assertEqual(snap.opponent_swing_style, "smash" if expected else "clear")
                if score[0] < score[1]:
                    self.assertAlmostEqual(math.hypot(*match.shuttle_vel), 4.2)

    def test_deepseek_slows_serves_and_returns_until_player_catches_up(self):
        match = BadmintonMatch()
        match.opponent_score = 10
        for player_score, speed in [(4, 4.2), (5, 4.2), (7, 4.6), (9, 5.0), (10, 6.0), (11, 6.0)]:
            with self.subTest(player_score=player_score), patch("badminton3d.match.random.random", return_value=0.9):
                match.player_score = player_score
                match._launch_opponent_serve(4.0)
                self.assertAlmostEqual(math.hypot(*match.flight.sample(0.5)[1]), speed)
                match._launch_opponent_return(0, 4, (0, 1.7, -3))
                self.assertAlmostEqual(math.hypot(*match.flight.sample(0.5)[1]), speed)

    def test_opponent_serves_at_fixed_speed(self):
        for choice in (0.0, 1.0):
            with self.subTest(choice=choice), patch("badminton3d.match.random.random", side_effect=[choice, 0.5]):
                match = BadmintonMatch()
                match._launch_opponent_serve(4.0)
                self.assertTrue(match.flight.is_serve)
                for progress in (0.0, 0.5, 1.0):
                    _, velocity = match.flight.sample(progress)
                    self.assertAlmostEqual(math.hypot(*velocity), LOB_SPEED_M_S)

    def test_deepseek_errors_are_decided_once_and_scored_at_impact(self):
        for shot in ("serve", "return", "smash"):
            for roll, outcome in ((0.049, "NET"), (0.05, "OUT"), (0.099, "OUT"), (0.10, "in")):
                with self.subTest(shot=shot, roll=roll):
                    match = BadmintonMatch()
                    match.player_score = 5
                    rolls = [0.5, roll] if shot == "serve" else [roll]
                    with patch("badminton3d.match.random.random", side_effect=rolls):
                        if shot == "serve":
                            match._launch_opponent_serve(4.0)
                        else:
                            height = 2.05 if shot == "smash" else 1.2
                            match._launch_opponent_return(0, 4, (0, height, -3), smash=shot == "smash")
                        for frame in range(1, 181):
                            self.assertEqual((match.player_score, match.opponent_score), (5, 0))
                            snap = match.update(1 / 60, frame / 60, (0, 4), RacketState())
                            if snap.phase == "POINT_AFTERMATH":
                                break
                    self.assertEqual(snap.point_winner, "opponent" if outcome == "in" else "player")
                    if outcome == "NET":
                        self.assertIn("NET", snap.point_reason)
                        self.assertEqual(snap.shuttle_pos[2], 0)
                        self.assertLess(match.shuttle_vel[2], 0)
                    elif outcome == "OUT":
                        self.assertIn("OUT", snap.point_reason)
                        self.assertGreater(abs(snap.shuttle_pos[0]), SINGLES_HALF_W)
                        self.assertFalse(snap.landing_mark.is_in)
                    else:
                        self.assertTrue(snap.landing_mark.is_in)

    def test_switching_to_rana_disables_deepseek_errors(self):
        match = BadmintonMatch()
        match.settings.opponent_id = "rana"
        match.opponent_score = 6
        with patch("badminton3d.match.random.random", side_effect=[0.0]):
            match._launch_opponent_serve(4.0)
        self.assertAlmostEqual(math.hypot(*match.shuttle_vel), LOB_SPEED_M_S)
        self.assertTrue(match._opponent_can_smash)
        self.assertTrue(match.flight.lands_in_bounds())
        self.assertIsNone(match.flight.net_fault(match.flight.start_pos[2], match.flight.end_pos[2]))

    def test_opponent_chases_an_unreachable_wide_shot_until_it_lands(self):
        start = (-1.5, 1.9, 2.75)
        end = (-3.3, SHUTTLE_FLOOR_Y, -3.4)
        opponent = (2.2, -5.0)
        flight = ShuttleFlight(start, end, 2.5, 0.65, "player")
        _, snap = self.play_incoming(flight, opponent)
        self.assertLess(snap.opponent_pos[0], opponent[0])
        self.assertEqual(snap.phase, "POINT_AFTERMATH")
        self.assertEqual(snap.shuttle_pos, end)
        self.assertFalse(snap.landing_mark.is_in)
        self.assertEqual(snap.point_winner, "opponent")
        self.assertEqual((snap.player_score, snap.opponent_score), (0, 1))

    def test_opponent_cannot_cover_the_open_corner_before_a_lob_lands(self):
        for fps in (30, 60, 120):
            with self.subTest(fps=fps):
                start = (0, 1.5, 2.5)
                end = (2.5, SHUTTLE_FLOOR_Y, -6.3)
                flight = ShuttleFlight.lob(start, end, 2.25, "player")
                _, snap = self.play_incoming(flight, (-2.0, -1.5), fps=fps)
                self.assertGreater(snap.opponent_pos[0], 0.0)
                self.assertEqual(snap.phase, "POINT_AFTERMATH")
                self.assertEqual(snap.shuttle_pos, end)
                self.assertTrue(snap.landing_mark.is_in)
                self.assertEqual((snap.player_score, snap.opponent_score), (1, 0))

    def test_opponent_cannot_use_movement_after_the_jump_smash_contact_time(self):
        match = BadmintonMatch()
        match.player_score = 5
        match.phase = "RALLY_TO_OPPONENT"
        match.flight = ShuttleFlight.lob((0, 1.75, 2.0), (0, SHUTTLE_FLOOR_Y, -3.9), 2.2, "player")
        when = match.flight.time_at_z(-1.15)
        match.flight.elapsed = when - 0.01
        match.shuttle_pos, match.shuttle_vel = match.flight.sample(match.flight.elapsed / match.flight.duration)
        match._smash_contact_time = when
        match.opp_x, match.opp_z = 0.91, -1.45

        snap = match.update(0.05, 1.0, match.player_pos_m, RacketState())

        self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")
        self.assertLessEqual(math.dist((0.91, -1.45), snap.opponent_pos), 2.60 * 0.01 + 1e-9)


class PlayerStrokeTests(unittest.TestCase):
    @staticmethod
    def incoming_match():
        match = BadmintonMatch()
        match.phase = "RALLY_TO_PLAYER"
        match.flight = ShuttleFlight((0, 1.4, 4.2), (0, SHUTTLE_FLOOR_Y, 5), 1.45, 1, "opponent")
        match.shuttle_pos, match.shuttle_vel = match.flight.sample(0)
        match.record_hit_checks = True
        return match

    def test_delayed_return_uses_last_visible_contact_and_expires(self):
        stroke = list(tracked_frames([(320, 410), (320, 320), (320, 170)]))[-1]
        stance = (0, 4.2)
        for delay, paused, expected in [(0.123, False, True), (0.151, False, False), (0.040, True, False)]:
            with self.subTest(delay=delay, paused=paused):
                match = self.incoming_match()
                visible = match.update(0.02, 10, stance, RacketState(), player_yaw_deg=5)
                if paused:
                    match.update(0, 10, stance, RacketState(), paused=True)
                snap = match.update(0.04, 10 + delay, stance, stroke, player_yaw_deg=-15,
                                    shuttle_in_view=lambda *_: False)
                self.assertEqual(snap.phase == "RALLY_TO_OPPONENT", expected)
                if expected:
                    self.assertEqual(match.flight.start_pos, visible.shuttle_pos)
                    self.assertAlmostEqual(match.last_player_hit.yaw_deg, 10)
                    self.assertAlmostEqual(match.last_hit_check["contact_delay_s"], delay)

    def test_late_camera_confirmation_requires_motion_in_reach_and_a_live_ball(self):
        stance = (0, 4.2)
        # Camera and game clocks have different origins. The peak was captured
        # 50 ms ago, but the player has since moved out of reach.
        for start, landed, expected in [(79.89, False, True), (79.91, False, False), (79.89, True, False)]:
            with self.subTest(start=start, landed=landed):
                match = self.incoming_match()
                if landed:
                    match.flight.elapsed = 0.95
                first = match.update(0, 10, stance, RacketState())
                self.assertTrue(first.in_hit_zone)
                stroke = RacketState.from_track([(300, 410, start), (300, 300, 79.93), (300, 200, 79.95)],
                                                 640, 480, shape_confirmed=True)
                snap = match.update(0.06, 10.1, (2.5, 4.2), stroke, input_time=80)
                self.assertEqual(snap.phase == "RALLY_TO_OPPONENT", expected)
                if landed:
                    self.assertEqual(snap.phase, "POINT_AFTERMATH")

    def test_early_return_survives_direction_change_but_not_expiry_or_pause(self):
        tracker = EyeTracker()
        _, _, up, down = tracked_frames([(320, y) for y in (320, 300, 255, 290)], tracker=tracker)
        now = up.swing_sample_at + 0.096
        selected = tracker.recent_swing(now, 1, for_return=True)
        self.assertIs(selected, up)
        self.assertIsNone(tracker.recent_swing(now, 1))
        self.assertIsNone(tracker.recent_swing(now, up.swing_sample_at + 0.01, for_return=True))
        self.assertIsNone(tracker.recent_swing(now + 0.08, 1, for_return=True))
        match = self.incoming_match()
        snap = match.update(0.01, 10, (0, 4.2), down, tracked_swing=selected, input_time=now)
        self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")
        self.assertAlmostEqual(match.last_hit_check["stroke_age_s"], 0.096)

    def test_fast_rise_is_confirmed_before_a_reversal_or_loss(self):
        for end in ((553, 238), (616, 395), None):
            with self.subTest(end=end):
                tracker = EyeTracker()
                for i, point in enumerate([(616, 399), (539, 205), end]):
                    head = None
                    if point:
                        x, y = point
                        head = (point, (x - 90, y - 90, x + 90, y + 90))
                    now = 1 + i / 30
                    state = tracker._track_racket(head, 640, 480, now)
                    if i == 1:
                        self.assertIs(tracker.recent_swing(now, 1), state)
                    stroke = tracker.recent_swing(now, 1, for_return=True)
                    self.assertEqual(stroke is not None, i >= 1)
                self.assertEqual(stroke.net_center_px, (539, 205))
                self.assertAlmostEqual(stroke.swing_sample_at, 1 + 1 / 30)
                self.assertLess(stroke.vel_px_s[1], 0)

    def test_two_frame_rise_after_corner_and_two_missing_frames(self):
        tracker = EyeTracker()
        frames = list(tracked_frames([(341, 247), (434, 396), None, None], tracker=tracker))
        stroke = tracker._track_racket(((581, 55), (522, 0, 639, 110)), 640, 480, 1 + 4/30)
        self.assertEqual(stroke.trail_px, [frames[1].net_center_px, (581, 55)])
        self.assertAlmostEqual(stroke.swing_started_at, 1 + 1/30)
        self.assertAlmostEqual(stroke.vel_px_s[1], -3410)

    def test_two_frame_rise_allows_clipped_head_but_rejects_small_interior_jump(self):
        for x, expected in [(460, False), (616, True)]:
            with self.subTest(x=x):
                tracker = EyeTracker()
                tracker._track_racket(((416, 372), (386, 328, 446, 416)), 640, 480, 1)
                stroke = tracker._track_racket(((x, 130), (x-23, 90, x+23, 170)), 640, 480, 1.03)
                self.assertEqual(stroke.swing_start_xy is not None, expected)

    def test_faster_same_direction_follow_through_speeds_up_the_existing_flight(self):
        for centers in ([(320, 440), (320, 410), (320, 380), (320, 220)],
                        [(320, 440), (320, 386), (320, 332), (320, 234)]):
            with self.subTest(centers=centers):
                match = BadmintonMatch()
                match.server = "player"
                match._begin_next_rally()
                _, _, contact, follow = tracked_frames(centers, fps=100)
                match.update(0.01, 1.02, match.player_pos_m, contact)
                before = match.update(0.08, 1.10, match.player_pos_m, contact)
                flight = match.flight
                duration, end_pos = flight.duration, flight.end_pos
                progress = flight.elapsed / duration
                boosted = match.update(0, 1.10, match.player_pos_m, follow)

                self.assertIs(match.flight, flight)
                self.assertEqual(boosted.shuttle_pos, before.shuttle_pos)
                self.assertEqual(flight.end_pos, end_pos)
                self.assertAlmostEqual(flight.elapsed / flight.duration, progress)
                self.assertLess(flight.duration, duration)
                self.assertGreater(math.hypot(*boosted.shuttle_vel), math.hypot(*before.shuttle_vel))
                self.assertEqual(match.last_player_hit.shot_style, "扣球")
                duration = flight.duration
                match.update(0, 1.11, match.player_pos_m, follow)
                self.assertEqual(flight.duration, duration)

    def test_follow_through_requires_the_same_swing_and_respects_the_time_limit(self):
        centers = [(320, 440), (320, 410), (320, 380), (320, 220)]
        _, _, contact, follow = tracked_frames(centers, fps=100)
        _, _, _, another = tracked_frames([(320, 440), (320, 390), (320, 320), (320, 230)], fps=100)
        _, _, _, slower = tracked_frames(centers[:3] + [(320, 350)], fps=100)
        for stroke, delay, accelerates in ((follow, 0.300, True), (follow, 0.301, False),
                                           (slower, 0.050, False),
                                           (replace(another, swing_started_at=1.04), 0.050, False),
                                           (replace(follow, vel_px_s=(0, follow.speed_px_s)), 0.050, False)):
            with self.subTest(delay=delay, stroke=stroke):
                match = BadmintonMatch()
                match.server = "player"
                match._begin_next_rally()
                match.update(0.01, 1.02, match.player_pos_m, contact)
                duration = match.flight.duration
                match.update(0.02, 1.02 + delay, match.player_pos_m, stroke)
                self.assertEqual(match.flight.duration < duration, accelerates)
                if not accelerates:
                    self.assertAlmostEqual(math.hypot(*match.shuttle_vel), LOB_SPEED_M_S)

    def test_follow_through_measures_the_added_motion_at_camera_frame_rate(self):
        tracker = EyeTracker()
        _, _, contact, follow = tracked_frames([(320, 460), (320, 430), (320, 400), (320, 170)],
                                               tracker=tracker)
        observed = 1.10
        now = 1.30
        sample = EyeSample(timestamp=observed, racket=follow)
        self.assertLess(follow.speed_px_s, 3000)
        self.assertIsNone(tracker.recent_swing(now, 1, sample))
        self.assertIs(tracker.recent_swing(now, 1, sample, max_age=0.300), follow)

        match = BadmintonMatch()
        match.server = "player"
        match._begin_next_rally()
        match.update(1 / 60, 1 + 2 / 30, match.player_pos_m, contact)
        boost = match.update(1 / 60, now, match.player_pos_m, follow)

        self.assertAlmostEqual(match.last_player_hit.raw_speed_px_s, 230 * 30)
        self.assertGreater(math.hypot(*boost.shuttle_vel), LOB_SPEED_M_S)

    def test_track_reconnects_by_missed_camera_frames_independent_of_fps(self):
        for fps in (5, 30, 120):
            for gap in (0, 1, 2, 3):
                with self.subTest(fps=fps, gap=gap):
                    centers = [(200, 300)] + [None] * gap + [(200, 250)]
                    stroke = list(tracked_frames(centers, fps=fps))[-1]
                    if gap <= 2:
                        self.assertEqual(stroke.swing_started_at, 1)
                        self.assertAlmostEqual(stroke.speed_px_s, 50 * fps / (gap + 1))
                    else:
                        self.assertEqual(stroke.trail_px, [(200, 250)])
                        self.assertIsNone(stroke.swing_start_xy)

    def test_stationary_jitter_jump_and_tracking_loss_do_not_serve(self):
        for xs in ([367] * 6, [366, 369, 365, 368], [150, 150, 367, 367],
                   [300, 320, None, 367, 367], [300, 330, 300, 330]):
            with self.subTest(xs=xs):
                centers = [(x, 258) if x is not None else None for x in xs]
                self.assertEqual(player_serve(centers).phase, "PLAYER_SERVE")

    def test_fast_short_strokes_leave_no_hit(self):
        tracker = EyeTracker()
        short = [(200, 300), (200, 275), (200, 250.1)]
        centers = short + short + [None]
        frames = list(tracked_frames(centers, fps=120, tracker=tracker))
        self.assertAlmostEqual(frames[-2].trail_length_px, 49.9)
        for frame in frames:
            self.assertIsNone(frame.swing_start_xy)
        self.assertIsNone(tracker.recent_swing(1 + 6/120, since=1))
        match = player_serve(centers[:-1], fps=120)
        self.assertIsNone(match.flight)
        self.assertIsNone(match.last_player_hit)

    def test_exactly_fifty_pixels_of_curved_travel_can_hit(self):
        centers = [(200, 300), (200, 275), (215, 255)]
        self.assertLess(math.dist(centers[0], centers[-1]), 50)
        match = player_serve(centers)
        self.assertIsNotNone(match.flight)
        self.assertEqual(match.last_player_hit.trail_length_px, 50)

    def test_fast_swing_after_corner_hits_in_the_same_frame(self):
        tracker = EyeTracker()
        match = BadmintonMatch()
        match.phase = "RALLY_TO_PLAYER"
        match.flight = ShuttleFlight((0, 1.4, 4.2), (0, SHUTTLE_FLOOR_Y, 5), 1.45, 1, "opponent")
        match.shuttle_pos, match.shuttle_vel = match.flight.sample(0)
        stance = (0, 4.2)

        # Approximate the tracked centers and timestamps visible in the recording.
        for x, y, now in ((225, 456, 9.208), (197, 448, 9.225), (162, 374, 9.275)):
            racket = tracker._track_racket(((x, y), (x-10, y-10, x+10, y+10)), 640, 480, now)
            stroke = tracker.recent_swing(now, since=9.2)
            snap = match.update(1 / 60, now, stance, racket, tracked_swing=stroke or RacketState())
            if now < 9.275:
                self.assertTrue(snap.in_hit_zone)
                self.assertIsNone(stroke)

        self.assertEqual(racket.trail_px, [(197, 448), (162, 374)])
        self.assertIs(stroke, racket)
        self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")
        self.assertAlmostEqual(match.last_player_hit.trail_length_px, math.hypot(35, 74))

    def test_sideways_jump_after_jitter_or_reversal_is_not_a_swing(self):
        for centers in ([(316, 299), (316, 300), (376, 290)],
                        [(300, 300), (330, 300), (260, 300)]):
            with self.subTest(centers=centers):
                tracker = EyeTracker()
                racket = list(tracked_frames(centers, tracker=tracker))[-1]
                self.assertGreater(racket.trail_length_px, 50)
                self.assertIsNone(tracker.recent_swing(1 + 2 / 30, since=1))

    def test_faster_lob_swing_changes_depth_at_the_same_flight_speed(self):
        centers = [(368, 358), (368, 308), (368, 258)]
        slow = player_serve(centers, fps=15).flight
        fast = player_serve(centers, fps=30).flight
        for flight in (slow, fast):
            self.assertAlmostEqual(math.hypot(*flight.sample(0)[1]), LOB_SPEED_M_S)
            self.assertEqual(flight.end_pos[0], 0.0)
        self.assertLess(fast.end_pos[2], slow.end_pos[2])
        smaller = player_serve(centers, fps=30, width=320).flight
        self.assertAlmostEqual(smaller.end_pos[2], fast.end_pos[2], delta=0.2)

    def test_accelerating_serve_uses_the_average_through_contact(self):
        # At 30 Hz the first two moving intervals are only 180 and 300 px/s.
        centers = [(368, y) for y in (390, 384, 374, 338, 283, 226, 210, 210)]
        match = player_serve(centers)
        self.assertIsNotNone(match.flight)
        contact = match.flight.shot_label
        self.assertAlmostEqual(match.last_player_hit.raw_speed_px_s, 52 / (3 / 30))
        self.assertIn(f"{match.last_player_hit.raw_speed_px_s:.0f}px/s", contact)

    def test_confirmed_upswing_hits_on_the_visible_frame_even_if_camera_has_already_reversed(self):
        tracker = EyeTracker()
        _, _, up, down = tracked_frames([(320, y) for y in (320, 300, 255, 260)], tracker=tracker)
        self.assertEqual(up.trail_length_px, 65)
        self.assertIsNone(down.swing_start_xy)
        captured = 1 + 2 / 30
        sample = EyeSample(camera_ok=True, timestamp=captured, racket=up)
        now = 1 + 3 / 30
        self.assertIsNone(tracker.recent_swing(now, since=1))
        self.assertIsNone(tracker.recent_swing(now, since=captured + 0.001, sample=sample))
        stroke = tracker.recent_swing(now, since=1, sample=sample)
        self.assertIs(stroke, up)
        match = BadmintonMatch()
        match.server = "player"
        match._begin_next_rally()
        def in_view(point, stance):
            camera = compute_court_camera(0, 0, 50, 34, 22, stance, shuttle_pos=point)
            return camera.offscreen_direction(point, 1280, 800) is None
        snap = match.update(1 / 60, now, match.player_pos_m, up, tracked_swing=stroke,
                            shuttle_in_view=in_view)
        self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")
        self.assertEqual(match.last_player_hit.trail_length_px, 65)

    def test_contact_uses_latest_full_stroke_after_deceleration(self):
        tracker = EyeTracker()
        centers = [(368, y) for y in (398, 368, 328, 278, 228, 202, 191, 183)]
        frames = list(tracked_frames(centers, tracker=tracker))
        now = 1 + (len(frames) - 1) / 30
        peak = max(racket.speed_px_s for racket in frames)
        self.assertLess(frames[-1].speed_px_s, peak * 0.75)
        stroke = tracker.recent_swing(now, since=now - MAX_RACKET_SAMPLE_AGE)
        self.assertIsNotNone(stroke)
        self.assertAlmostEqual(stroke.speed_px_s, (398 - 183) / (7 / 30), delta=8)
        self.assertIs(tracker.recent_swing(now, since=now), frames[-1])

    def test_long_curved_upswing_starts_at_turn_and_is_not_drawn_on_preview(self):
        tracker = EyeTracker()
        down = [(200, y) for y in range(270, 331, 10)]
        up = [(200 + i, 330 - 5*i) for i in range(1, 22)]
        up += [(221 + 4*i, 225 - 3*i) for i in range(1, 16)]
        centers = down + up
        frames = []
        for i, frame in enumerate(tracked_frames(centers + [None], tracker=tracker)):
            frames.append(frame)
            if i <= len(down):
                self.assertIsNone(tracker.recent_swing(1 + i / 30, since=1))
        end_time = 1 + (len(centers) - 1) / 30
        stroke = tracker.recent_swing(end_time, since=1)
        path = [frame.net_center_px for frame in frames[len(down)-1:-1]]
        self.assertEqual(stroke.trail_px, path)
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        self.assertAlmostEqual(stroke.speed_px_s, length / ((len(path)-1) / 30))
        self.assertAlmostEqual(stroke.swing_angle_deg, math.degrees(math.atan2(
            path[0][1] - path[-1][1], path[-1][0] - path[0][0])))
        stroke = replace(stroke, net_box_px=tuple(map(round, stroke.net_box_px)))
        for rgb in (True, False):
            active = np.zeros((480, 640, 3), np.uint8)
            position_only = active.copy()
            EyeTracker._draw_racket_annotations(active, stroke, is_rgb=rgb)
            EyeTracker._draw_racket_annotations(
                position_only, replace(stroke, trail_px=[], trail_length_px=0, vel_px_s=(0, 0)), is_rgb=rgb,
            )
            self.assertTrue(active.any())
            np.testing.assert_array_equal(active, position_only)
            idle = np.zeros_like(active)
            EyeTracker._draw_racket_annotations(idle, frames[-1], is_rgb=rgb)
            self.assertFalse(idle.any())

    def test_only_latest_corner_free_path_supplies_contact_power(self):
        tracker = EyeTracker()
        # A 60-degree corner, then a smooth bend, with sharp changes in speed at 60 Hz.
        approach = [(100, 200), (120, 200), (140, 200), (160, 200)]
        stroke = [approach[-1], (162, 196), (182, 156), (202, 136), (204, 134)]
        centers = approach + stroke[1:]
        frames = list(tracked_frames(centers, fps=60, tracker=tracker))
        now = 1 + (len(centers) - 1) / 60
        accepted = tracker.recent_swing(now, since=1)
        self.assertEqual(accepted.trail_px, stroke)
        length = sum(math.dist(a, b) for a, b in zip(stroke, stroke[1:]))
        speed = length / ((len(stroke) - 1) / 60)
        match = BadmintonMatch()
        match.server = "player"
        match._begin_next_rally()
        match.update(1/60, now, match.player_pos_m, frames[-1], tracked_swing=accepted)
        self.assertAlmostEqual(match.last_player_hit.raw_speed_px_s, speed)
        self.assertAlmostEqual(accepted.trail_length_px, length)
        self.assertAlmostEqual(match.last_player_hit.trail_length_px, length)
        self.assertAlmostEqual(match.last_player_hit.power, 0.18 + 0.78 * ((speed - 130) / 1480) ** 0.78)

    def test_shot_trajectories_at_known_racket_velocities(self):
        # Check power-based depth, net clearance, and fixed lob pace.
        cases = (
            (800, "抛球", -2.234700),
            (2350, "抛球", -4.206111),
            (3400, "抛球", -5.103971),
            (5400, "扣球", -6.70),
        )
        for speed, style, z in cases:
            with self.subTest(speed=speed):
                flight = shot_from_velocity(0, -speed)
                self.assertIn(style, flight.shot_label)
                vx, vy, vz = flight.sample(0)[1]
                if style == "抛球":
                    self.assertGreaterEqual(math.degrees(math.atan2(vy, math.hypot(vx, vz))), 29.5 - 1e-9)
                    for progress in (0.0, 0.25, 0.5, 0.75, 1.0):
                        _, instant_velocity = flight.sample(progress)
                        self.assertAlmostEqual(math.hypot(*instant_velocity), LOB_SPEED_M_S)
                else:
                    self.assertGreater(math.hypot(vx, vz), LOB_SPEED_M_S)
                self.assertEqual(flight.end_pos[0], 0.0)
                self.assertAlmostEqual(flight.end_pos[2], z, places=5)
                self.assertTrue(flight.lands_in_bounds())
                self.assertIsNone(flight.net_fault(flight.start_pos[2], flight.end_pos[2]))

    def test_stronger_smash_flies_faster(self):
        slow = shot_from_velocity(0, -5300)
        fast = shot_from_velocity(0, -6500)
        self.assertEqual(slow.end_pos, fast.end_pos)
        self.assertLess(fast.duration, slow.duration)
        self.assertGreater(abs(fast.sample(0)[1][2]), abs(slow.sample(0)[1][2]))

    def test_rally_return_yaw_combines_incidence_view_and_swing(self):
        for side in (-1, 1):
            for speed, swing_offset in ((1000, -8), (5400, -8), (1000, 8), (5400, 8)):
                with self.subTest(side=side, speed=speed, swing=swing_offset):
                    match = BadmintonMatch()
                    match.phase = "RALLY_TO_PLAYER"
                    match.flight = ShuttleFlight.lob((-1.35 * side, 2.0, -3.0),
                                                     (1.35 * side, SHUTTLE_FLOOR_Y, 6.0), 2.75, "opponent")
                    match.flight.elapsed = match.flight.time_at_z(4.0)
                    match.shuttle_pos, match.shuttle_vel = match.flight.sample(match.flight.elapsed / match.flight.duration)
                    swing_yaw = swing_offset * side
                    stroke = RacketState(detected=True, shape_confirmed=True, speed_px_s=speed, trail_length_px=100,
                                         swing_start_xy=(0, 0), vel_px_s=(speed * math.sin(math.radians(swing_yaw)),
                                                                         -speed * math.cos(math.radians(swing_yaw))))
                    snap = match.update(0, 1, (0, 4.2), stroke, player_yaw_deg=5.0 * side)
                    self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")
                    expected = side * (5 + 5 + math.degrees(math.atan(0.3)) + swing_offset)
                    self.assertAlmostEqual(match.last_player_hit.yaw_deg, expected)
                    self.assertAlmostEqual(match.flight.end_pos[0], SINGLES_HALF_W * expected / 50.0)

    def test_diagonal_tracked_swings_set_landing_width(self):
        for dx in (-15, 15):
            for fps in (15, 30):
                with self.subTest(dx=dx, fps=fps):
                    centers = [(320 + i * dx, 250 - i * 20) for i in range(3)]
                    match = player_serve(centers, fps=fps)
                    yaw = math.degrees(math.atan2(dx, 20))
                    self.assertAlmostEqual(match.last_player_hit.yaw_deg, yaw)
                    self.assertAlmostEqual(match.flight.end_pos[0], SINGLES_HALF_W * yaw / 50.0)

    def test_longer_curved_path_with_same_endpoints_launches_higher(self):
        pitches = []
        for mid_x in (300, 312):
            match = player_serve([(300, 320), (mid_x, 280), (300, 240)], fps=90)
            reading = match.last_player_hit
            self.assertAlmostEqual(reading.trail_length_px, 2 * math.hypot(mid_x - 300, 40))
            vx, vy, vz = match.flight.sample(0)[1]
            pitch = math.degrees(math.atan2(vy, math.hypot(vx, vz)))
            self.assertAlmostEqual(pitch, reading.pitch_deg)
            pitches.append(pitch)
        self.assertGreater(pitches[1], pitches[0])

    def test_path_length_sets_lob_pitch_and_smash_ignores_it(self):
        def launch(rise, speed, scale):
            # Same diagonal heading, different vertical travel and duration.
            dx = rise * 0.75
            duration = math.hypot(dx, rise) / speed
            history = [((100 + dx * u) * scale, (400 - rise * u) * scale, 1 + duration * u)
                       for u in (0, 0.5, 1)]
            racket = RacketState.from_track(history, 640 * scale, 480 * scale, shape_confirmed=True)
            match = BadmintonMatch()
            match.shuttle_pos = (0.5, 2.3, 3.0)
            self.assertTrue(match._try_player_swing_hit(racket, 1.0, is_serve=False))
            reading = match.last_player_hit
            vx, vy, vz = match.flight.sample(0)[1]
            if reading.pitch_deg is not None:
                self.assertAlmostEqual(math.degrees(math.atan2(vy, math.hypot(vx, vz))), reading.pitch_deg)
            return reading, match.flight

        for speed in (1000, 5400):
            short, short_flight = launch(48, speed, 1)
            tall, tall_flight = launch(192, speed, 1)
            faster, _ = launch(192, speed + 200, 1)
            smaller, _ = launch(192, speed, 0.5)
            self.assertAlmostEqual(short.power, tall.power)
            self.assertAlmostEqual(short.yaw_deg, tall.yaw_deg)
            if speed == 5400:
                self.assertIsNone(short.pitch_deg)
                self.assertIsNone(tall.pitch_deg)
                self.assertIsNone(faster.pitch_deg)
                self.assertIsNone(smaller.pitch_deg)
                for t in (0, 0.5, 1):
                    np.testing.assert_allclose(short_flight.sample(t), tall_flight.sample(t))
            else:
                self.assertGreater(tall.pitch_deg, short.pitch_deg)
                self.assertGreaterEqual(short.pitch_deg, 0)
                self.assertAlmostEqual(faster.pitch_deg, tall.pitch_deg)
                self.assertAlmostEqual(smaller.pitch_deg, tall.pitch_deg)
            self.assertGreater(faster.power, tall.power)
            self.assertAlmostEqual(smaller.power, tall.power)

    def test_yaw_maps_to_opponent_court_width_for_lobs_and_smashes(self):
        for serve in (False, True):
            for speed in (1600, 5400):
                for degrees, ratio in ((-89, -1), (-50, -1), (-25, -0.5), (0, 0),
                                       (25, 0.5), (50, 1), (89, 1)):
                    with self.subTest(serve=serve, speed=speed, degrees=degrees):
                        yaw = math.radians(degrees)
                        flight = shot_from_velocity(speed * math.sin(yaw), -speed * math.cos(yaw), serve=serve)
                        self.assertAlmostEqual(flight.end_pos[0], SINGLES_HALF_W * ratio)

    def test_smash_starts_above_180_percent_for_upward_swings(self):
        threshold = 1610 + (1.80 - 0.96) * 1480 / 0.34
        for serve in (False, True):
            for dx, dy in ((0, -1), (-0.6, -0.8), (0.6, -0.8)):
                landings = []
                for speed, smash in ((threshold - 1, False), (threshold, False), (threshold + 1, True)):
                    with self.subTest(serve=serve, direction=(dx, dy), speed=speed):
                        flight = shot_from_velocity(dx * speed, dy * speed, serve=serve)
                        self.assertIn("扣球" if smash else "抛球", flight.shot_label)
                        landings.append(flight.end_pos)
                self.assertGreater(landings[0][2], -COURT_HALF_L)
                self.assertEqual(landings[1][2], -COURT_HALF_L)
                np.testing.assert_allclose(landings[1], landings[2], rtol=0, atol=1e-12)

    def test_minimum_power_clears_net_and_lands_at_ratio_depth(self):
        threshold = 130 + 1480 * ((0.30 - 0.18) / 0.78) ** (1 / 0.78)
        for serve in (False, True):
            with self.subTest(serve=serve):
                weak = shot_from_velocity(0, -(threshold - 1), serve=serve)
                self.assertIn("轻击", weak.shot_label)
                self.assertGreater(weak.end_pos[2], 0)

                lob = shot_from_velocity(0, -threshold, serve=serve)
                self.assertIn("抛球", lob.shot_label)
                self.assertAlmostEqual(lob.end_pos[2], -COURT_HALF_L * 0.30 / 1.80)
                net, _ = lob.sample(lob.time_at_z(0) / lob.duration)
                self.assertGreater(net[1], net_top_height(net[0]))

    def test_contact_keeps_the_full_path_across_shallow_turns(self):
        tracker = EyeTracker()
        centers = [(100, 102), (130, 101), (160, 102), (190, 100), (220, 98), (250, 97)]
        frames = list(tracked_frames(centers, tracker=tracker))
        self.assertEqual(frames[-1].trail_px, centers)
        self.assertIs(tracker.recent_swing(1 + 5/30, since=1), frames[-1])

    def test_speed_controls_power_without_blocking_contact(self):
        for serve in (True, False):
            for width, sensitivity in ((320, 1.0), (640, 1.0), (1280, 0.5)):
                scale = width / 640 / sensitivity
                with self.subTest(serve=serve, width=width, sensitivity=sensitivity):
                    slow = shot_from_velocity(0, -50 * scale, width=width, sensitivity=sensitivity, serve=serve)
                    minimum_power = shot_from_velocity(0, -130, serve=serve)
                    self.assertEqual(slow.end_pos, minimum_power.end_pos)
                    flight = shot_from_velocity(300 * scale, -400 * scale, width=width,
                                                sensitivity=sensitivity, serve=serve)
                    reference = shot_from_velocity(300, -400, serve=serve)
                    self.assertEqual(flight.end_pos, reference.end_pos)
                    self.assertEqual(flight.peak_y, reference.peak_y)
                    self.assertEqual(flight.duration, reference.duration)

    def test_service_court_does_not_override_measured_direction(self):
        for score in (0, 1):
            with self.subTest(score=score):
                left, straight, right = (shot_from_velocity(vx, -800, serve=True, score=score)
                                         for vx in (-200, 0, 200))
                self.assertLess(left.end_pos[0], 0.0)
                self.assertEqual(straight.end_pos[0], 0.0)
                self.assertGreater(right.end_pos[0], 0.0)
                self.assertEqual(left.lands_in_bounds(), score == 0)
                self.assertTrue(straight.lands_in_bounds())
                self.assertEqual(right.lands_in_bounds(), score == 1)

    def test_serve_from_either_side_of_webcam_frame(self):
        for x in (90, 180, 320, 368, 470, 520):
            with self.subTest(x=x):
                self.assertIsNotNone(player_serve([(x, 318), (x, 288), (x, 258)]).flight)

    def test_low_camera_frame_rate_still_measures_velocity(self):
        centers = [(500, 350), (500, 310), (500, 270)]
        stroke = list(tracked_frames(centers, fps=8))[-1]
        self.assertAlmostEqual(stroke.speed_px_s, 320, delta=12)
        self.assertIsNotNone(player_serve(centers, fps=8).flight)

    def test_rally_requires_motion_and_player_in_reach(self):
        for offset, step, player_x, expected in [(0, 0, 0, "RALLY_TO_PLAYER"),
                                                (120, 3, 0, "RALLY_TO_PLAYER"),
                                                (120, 4, 0, "RALLY_TO_OPPONENT"),
                                                (120, 8, 0, "RALLY_TO_OPPONENT"),
                                                (0, 18, 2.8, "RALLY_TO_PLAYER")]:
            with self.subTest(offset=offset, step=step, player_x=player_x):
                match = BadmintonMatch()
                match.phase = "RALLY_TO_PLAYER"
                match.flight = ShuttleFlight((0, 2, -2), (0, 0.02, 4.7), 2.5, 1, "opponent")
                match.flight.elapsed = 0.75
                match.shuttle_pos, match.shuttle_vel = match.flight.sample(0.75)
                contact, _ = match.flight.sample(0.78)
                y = 240 * (1 - (contact[1] - 1.32) / 1.12)
                centers = [(320 + offset, y + i * step) for i in range(13, -1, -1)]
                racket = list(tracked_frames(centers))[-1]
                snap = match.update(0.03, 2.0, (player_x, 4.2), racket)
                self.assertEqual(snap.phase, expected)

    def test_serve_and_rally_ignore_horizontal_and_downward_swings(self):
        for dx, dy in ((25, 0), (-25, 0), (0, 25), (25, 25)):
            with self.subTest(dx=dx, dy=dy):
                centers = [(460 + i * dx, 200 + i * dy) for i in range(3)]
                self.assertIsNone(player_serve(centers).flight)
                tracker = EyeTracker()
                frames = list(tracked_frames(centers, tracker=tracker))
                now = 1 + 2 / 30
                self.assertGreaterEqual(frames[-1].trail_length_px, 50)
                self.assertIsNone(tracker.recent_swing(now, since=1))
                match = BadmintonMatch()
                match.phase = "RALLY_TO_PLAYER"
                match.flight = ShuttleFlight((0, 1.4, 4.2), (0, SHUTTLE_FLOOR_Y, 5), 1.45, 1, "opponent")
                match.shuttle_pos, match.shuttle_vel = match.flight.sample(0)
                self.assertTrue(match.update(0, 1, (0, 4.2), RacketState()).in_hit_zone)
                stroke = replace(frames[-1], swing_start_xy=(0, 0))
                snap = match.update(1 / 60, now, (0, 4.2), frames[-1], tracked_swing=stroke)
                self.assertEqual(snap.phase, "RALLY_TO_PLAYER")
                self.assertIsNone(match.last_player_hit)

    def test_swing_that_turns_down_before_confirmation_does_not_serve(self):
        centers = [(320, 300), (350, 290), (380, 293)]
        self.assertIsNone(player_serve(centers).flight)

    def test_swing_between_render_ticks_has_a_bounded_contact_window(self):
        racket = list(tracked_frames([(490, 320), (490, 295), (490, 270)]))[-1]
        for delay, expected in [(0.15, "RALLY_TO_OPPONENT"), (0.20, "RALLY_TO_PLAYER")]:
            with self.subTest(delay=delay):
                match = BadmintonMatch()
                match.phase = "RALLY_TO_PLAYER"
                match.flight = ShuttleFlight((0, 2, -2), (0, 0.02, 4.7), 2.5, 1, "opponent")
                match.flight.elapsed = 0.68
                match.shuttle_pos, match.shuttle_vel = match.flight.sample(0.68)
                entry, _ = match.flight.sample(0.72)
                stance = (0, entry[2] + match.settings.hit_reach_front_m)
                first = match.update(0.02, 1, stance, racket)
                self.assertFalse(first.in_hit_zone)
                second = match.update(0.04, 1 + delay, stance, racket)
                self.assertEqual(second.phase, expected)

    def test_accelerating_rally_stroke_can_hit_immediately_before_landing(self):
        tracker = EyeTracker()
        racket = list(tracked_frames([(368, 360), (368, 345), (368, 305)], tracker=tracker))[-1]
        now, dt = 1 + 2 / 30, 1 / 60
        stance = (0, 4.2)
        for elapsed in (0.75, 0.92):
            with self.subTest(elapsed=elapsed):
                match = BadmintonMatch()
                match.phase = "RALLY_TO_PLAYER"
                match.flight = ShuttleFlight((0, 2, -2), (0, 0.02, 4.7), 2.5, 1, "opponent")
                match.flight.elapsed = elapsed
                match.shuttle_pos, match.shuttle_vel = match.flight.sample(elapsed)
                stroke = tracker.recent_swing(now, since=1)
                self.assertIs(stroke, racket)
                snap = match.update(dt, now, stance, racket, tracked_swing=stroke)
                self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")

    def test_confirmed_swing_survives_a_later_preview_frame(self):
        tracker = EyeTracker()
        frames = list(tracked_frames([(460, 320), (460, 298), None, (460, 254), (460, 232),
                                      (460, 232)], tracker=tracker))
        self.assertEqual(frames[3].swing_started_at, 1)  # continue across one missed detection
        self.assertIsNone(frames[-1].swing_start_xy)
        contact_time = 1 + 4 / 30
        stroke = tracker.recent_swing(contact_time + 0.04, since=1)
        self.assertIs(stroke, frames[4])
        match = BadmintonMatch()
        match.server = "player"
        match._begin_next_rally()
        snap = match.update(0.04, 1, match.player_pos_m, frames[-1], tracked_swing=stroke)
        self.assertEqual(snap.phase, "RALLY_TO_OPPONENT")
        self.assertIsNone(tracker.recent_swing(contact_time + MAX_RACKET_SAMPLE_AGE + 0.01, since=1))
        self.assertIsNone(tracker.recent_swing(contact_time + 0.04, since=contact_time + 0.01))

    def test_hit_reading_uses_accepted_sample_and_survives_idle_frames(self):
        match = BadmintonMatch()
        match.server = "player"
        match._begin_next_rally()
        idle = RacketState()
        self.assertIsNone(idle.swing_angle_deg)
        self.assertIsNone(match.last_player_hit)
        stroke = RacketState(detected=True, shape_confirmed=True, frame_width=320,
                             vel_px_s=(-150, -200), speed_px_s=250, trail_length_px=80, swing_start_xy=(0, 0))
        match.update(0.02, 1.0, match.player_pos_m, idle, swing_sensitivity=1.5, tracked_swing=stroke)
        hit = match.last_player_hit
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.angle_deg, 126.8699, places=4)
        self.assertEqual((hit.source, hit.raw_speed_px_s, hit.effective_speed_px_s), ("相机", 250, 750))
        match.update(0.02, 1.02, match.player_pos_m, idle)
        self.assertIs(match.last_player_hit, hit)
        match.reset_match()
        self.assertIsNone(match.last_player_hit)

    def test_untracked_input_cannot_start_a_serve(self):
        match = player_serve([(368, 258)] * 3)
        swing = RacketState(detected=True, vel_px_s=(0, -700), speed_px_s=700, trail_length_px=70, swing_start_xy=(0, 0))
        snap = match.update(0.02, 2.0, match.player_pos_m, swing)
        self.assertEqual(snap.phase, "PLAYER_SERVE")
        self.assertIsNone(match.last_player_hit)

    def test_skip_replay_keeps_score_and_plays_the_usual_result(self):
        idle = RacketState()
        for skip_at in (None, "playback", "hold"):
            for prior_score in (0, 20):
                with self.subTest(skip_at=skip_at, prior_score=prior_score):
                    m = BadmintonMatch()
                    m.opponent_score = prior_score
                    m.phase = "RALLY_TO_PLAYER"
                    m.flight = ShuttleFlight((0, 2, -2), (0, 0.02, 4.7), 2.5, 1, "opponent")
                    m.flight.elapsed = 0.98
                    m.shuttle_pos, m.shuttle_vel = m.flight.sample(0.98)
                    contact = m.update(0.03, 1, m.player_pos_m, idle)
                    self.assertEqual(contact.phase, "POINT_AFTERMATH")
                    replay = m.update(1, 2, m.player_pos_m, idle)
                    self.assertEqual(replay.phase, "POINT_REPLAY")
                    frozen = m.update(0.01, 1, m.player_pos_m, idle, paused=True, skip_replay=True)
                    self.assertEqual(frozen.phase, "POINT_REPLAY")
                    if skip_at != "playback":
                        last = m.update(m.REPLAY_SLOW_SEC, 5, m.player_pos_m, idle)
                        self.assertTrue(last.replay_frozen)
                    dt = 1.0 if skip_at is None else 0.016
                    zoom = m.update(dt, 2 + m.phase_timer + dt, m.player_pos_m, idle,
                                    skip_replay=skip_at is not None)
                    self.assertEqual(zoom.phase, "POINT_ZOOM")
                    self.assertFalse(zoom.shuttle_visible)
                    self.assertEqual(zoom.opponent_score, prior_score + 1)
                    after = m.update(m.TOTAL_ZOOM_SEC + 0.1, 8, m.player_pos_m, idle)
                    self.assertEqual(after.phase, "GAME_RESULT" if prior_score == 20 else "OPPONENT_SERVE")
