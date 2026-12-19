import unittest
from dataclasses import replace

from badminton3d.eye_tracker import RacketState
from badminton3d.match import BadmintonMatch, SHUTTLE_FLOOR_Y, ShuttleFlight


class PointReplayTests(unittest.TestCase):
    def start_flight(self, start, end, peak, hitter, opponent=(0, -2.75), *, match=None):
        self.match = match if match is not None else BadmintonMatch()
        self.match.phase = "RALLY_TO_PLAYER" if hitter == "opponent" else "RALLY_TO_OPPONENT"
        self.match.flight = ShuttleFlight(start, end, peak, 1.0, hitter)
        self.match.shuttle_pos, self.match.shuttle_vel = self.match.flight.sample(0)
        self.match.opp_x, self.match.opp_z = opponent
        self.match.opp_reaction_cd = 2.0
        self.now = 0.0
        self.racket = RacketState()
        for _ in range(70):
            snap = self.step(1 / 60)
            if snap.phase == "POINT_AFTERMATH":
                return snap
        self.fail("No point awarded during flight")

    def step(self, dt):
        self.now += dt
        return self.match.update(dt, self.now, self.match.player_pos_m, self.racket)

    def test_landing_rebounds_live_then_replays_and_holds_the_first_contact(self):
        for hitter, end_z, winner in (("player", -4.7, "player"), ("opponent", 4.7, "opponent"),
                                     ("player", -7.3, "opponent"), ("opponent", 7.3, "player")):
            with self.subTest(hitter=hitter, end_z=end_z):
                end = (2.59, SHUTTLE_FLOOR_Y, end_z)
                start = (2.59, 2, 2 if hitter == "player" else -2)
                contact = self.start_flight(start, end, 2.5, hitter)
                point_time = self.now
                self.assertEqual(contact.shuttle_pos, end)
                self.assertEqual(contact.point_winner, winner)
                self.assertEqual(contact.landing_mark.is_in, winner == hitter)
                paused = self.match.update(2, self.now, (0, 3), self.racket, paused=True)
                self.assertIs(paused, contact)
                hop = self.step(0.125)
                self.assertGreater(hop.shuttle_pos[1], SHUTTLE_FLOOR_Y)
                self.assertGreater(hop.shuttle_vel[1], 0)
                self.assertEqual(self.step(0.75).phase, "POINT_AFTERMATH")
                replay = self.step(0.125)
                self.assertEqual(replay.phase, "POINT_REPLAY")
                self.assertAlmostEqual(replay.replay_scene_time, point_time - 0.5)
                approach = self.step(2.99)
                self.assertGreater(approach.shuttle_pos[1], contact.shuttle_pos[1])
                self.assertIsNone(approach.landing_mark)
                held = self.step(0.011)
                self.assertEqual(held, replace(contact, phase="POINT_REPLAY",
                                               replay_frozen=True, replay_scene_time=point_time))
                self.assertEqual(self.step(0.998), held)
                zoom = self.step(0.002)
                self.assertEqual(zoom.phase, "POINT_ZOOM")
                self.assertEqual(zoom.player_score + zoom.opponent_score, 1)

    def test_weak_return_lands_on_players_side_and_replays_only_the_final_return(self):
        self.match = BadmintonMatch()
        self.match.phase = "RALLY_TO_PLAYER"
        self.match.flight = ShuttleFlight((0, 0.9, 0.3), (0, SHUTTLE_FLOOR_Y, 1.3), 1.05, 1, "opponent")
        self.match.player_pos_m = (0, 1.5)
        self.match.shuttle_pos, self.match.shuttle_vel = self.match.flight.sample(0)
        self.racket = RacketState()
        self.now = 0.0
        while self.match.shuttle_pos[2] < 0.5:
            self.step(1 / 60)
        self.now += 1 / 60
        swing = RacketState(detected=True, shape_confirmed=True, vel_px_s=(0, -200),
                            speed_px_s=200, trail_length_px=100, swing_start_xy=(0, 0))
        launch = self.match.update(1 / 60, self.now, self.match.player_pos_m, swing)
        launch_time = self.now
        self.assertEqual(launch.phase, "RALLY_TO_OPPONENT")
        self.assertEqual(launch.shuttle_trail, [launch.shuttle_pos])
        follow = replace(swing, vel_px_s=(0, -6500), speed_px_s=6500, trail_length_px=200)
        self.match.update(0, self.now, self.match.player_pos_m, follow)
        self.assertEqual(self.match.last_player_hit.shot_style, "轻击")
        for _ in range(30):
            contact = self.step(1 / 60)
            if contact.phase == "POINT_AFTERMATH":
                break
        self.assertEqual(contact.point_reason, "我方回球未过网")
        self.assertEqual(contact.point_winner, "opponent")
        self.assertEqual(contact.shuttle_pos[1], SHUTTLE_FLOOR_Y)
        self.assertGreater(contact.shuttle_pos[2], 0)
        self.assertLess(self.now - launch_time, self.match.REPLAY_SOURCE_SEC)
        snap = self.step(self.match.POST_POINT_LIVE_SEC)
        self.assertEqual(snap.replay_scene_time, launch_time)
        prev_z = launch.shuttle_pos[2]
        for _ in range(30):
            self.assertEqual(snap.phase, "POINT_REPLAY")
            self.assertLess(snap.shuttle_vel[2], 0)
            self.assertLessEqual(snap.shuttle_pos[2], prev_z)
            self.assertTrue(all(p[2] <= launch.shuttle_pos[2] for p in snap.shuttle_trail))
            prev_z = snap.shuttle_pos[2]
            snap = self.step(0.1)

    def test_net_rebound_then_floor_bounce_from_either_side(self):
        for side, hitter in ((1, "player"), (-1, "opponent")):
            with self.subTest(hitter=hitter):
                contact = self.start_flight((0, 1.35, side * 0.8), (0, SHUTTLE_FLOOR_Y, -3 * side),
                                            1.4, hitter)
                self.assertIn("NET", contact.point_reason)
                self.assertEqual(contact.shuttle_pos[2], 0)
                self.assertEqual(contact.shuttle_trail[-1], contact.shuttle_pos)
                self.assertLess(self.step(0.0625).shuttle_vel[2] * contact.shuttle_vel[2], 0)
                fallen = self.step(0.5)
                self.assertGreater(fallen.shuttle_pos[2] * side, 0)
                self.assertLess(fallen.shuttle_pos[1], contact.shuttle_pos[1])
                self.assertGreater(fallen.shuttle_vel[1], 0)  # already bounced off the floor
                held = self.step(3.5)
                self.assertTrue(held.replay_frozen)
                self.assertEqual(held.shuttle_pos, contact.shuttle_pos)
                self.assertIsNone(held.landing_mark)

    def test_body_deflection_replays_original_contact_before_the_reaction(self):
        contact = self.start_flight((0, 1.18, -2), (0, SHUTTLE_FLOOR_Y, -5.5), 1.26, "player")
        self.assertIn("身体", contact.point_reason)
        self.assertGreater(self.step(0.125).shuttle_pos[2], contact.shuttle_pos[2])
        held = self.step(4.0)
        self.assertTrue(held.replay_frozen)
        self.assertAlmostEqual(self.match.phase_timer, 3.125)
        self.assertEqual(held.shuttle_pos, contact.shuttle_pos)
        self.assertEqual(held.opponent_pos, contact.opponent_pos)
        zoom = self.step(0.9)
        self.assertEqual(zoom.phase, "POINT_ZOOM")
        self.assertEqual(zoom.opponent_mood, "furious")
        self.assertAlmostEqual(zoom.point_anim_time, 0.025)

    def test_skip_point_result_advances_to_serve_or_game_result(self):
        for winner, prior_score, games, next_phase in (
            ("player", 0, 0, "PLAYER_SERVE"),
            ("opponent", 20, 0, "GAME_RESULT"),
            ("player", 20, 1, "GAME_RESULT"),
        ):
            with self.subTest(winner=winner, prior_score=prior_score, games=games):
                match = BadmintonMatch()
                if winner == "player":
                    match.player_score, match.player_games = prior_score, games
                    contact = self.start_flight((0, 1.18, -2), (0, SHUTTLE_FLOOR_Y, -5.5), 1.26,
                                                winner, match=match)
                else:
                    match.opponent_score = prior_score
                    contact = self.start_flight((2.59, 2, -2), (2.59, SHUTTLE_FLOOR_Y, 4.7), 2.5,
                                                winner, match=match)
                self.assertEqual(contact.point_winner, winner)
                zoom = self.step(match.POST_POINT_LIVE_SEC + match.REPLAY_SLOW_SEC + match.REPLAY_HOLD_SEC + 0.5)
                self.assertEqual(zoom.phase, "POINT_ZOOM")
                paused = match.update(1 / 60, self.now, match.player_pos_m, self.racket,
                                      paused=True, skip_point_result=True)
                self.assertIs(paused, zoom)
                after = match.update(1 / 60, self.now + 1 / 60, match.player_pos_m, self.racket,
                                     skip_point_result=True)
                self.assertEqual(after.phase, next_phase)
                self.assertEqual(match.phase_timer, 0.0)
                self.assertEqual((after.player_score, after.opponent_score),
                                 (contact.player_score, contact.opponent_score))
                self.assertEqual((after.player_games, after.opponent_games),
                                 (contact.player_games, contact.opponent_games))
                self.assertEqual(after.server, winner)
                self.assertEqual(after.match_finished, games == 1)
