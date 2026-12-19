import unittest
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch

import numpy as np

from badminton3d.config import VRM_MODEL_PATH
from badminton3d.geometry import compute_court_camera
from badminton3d.match import BadmintonMatch
from badminton3d.vrm_opponent import _Avatar
from badminton3d.vrm_reactions import LOSS_REACTIONS, WIN_REACTIONS, reaction_clip


def skinned_triangles(region, bones, face):
    """Apply the shader's morph weights and skin transforms to indexed triangles."""
    v, local = region
    positions = v[:, :3] + np.einsum("nkj,k->nj", v[:, 13:].reshape(-1, 4, 3), face)
    homogeneous = np.column_stack((positions, np.ones(len(v))))
    joints = bones[v[:, 5:9].astype(int), :3]
    skinned = np.einsum("njik,nk,nj->ni", joints, homogeneous, v[:, 9:13])
    return skinned[local]


def cuts_surface(a, b):
    """Detect an edge cutting another triangle by at least 3 mm on both sides."""
    lo = np.maximum(a.min(axis=(0, 1)), b.min(axis=(0, 1)))
    hi = np.minimum(a.max(axis=(0, 1)), b.max(axis=(0, 1)))
    if np.any(lo > hi):
        return False

    def candidates(triangles):
        return triangles[((triangles.max(axis=1) >= lo) & (triangles.min(axis=1) <= hi)).all(axis=1)]

    a, b = candidates(a), candidates(b)
    b_min, b_max = b.min(axis=1), b.max(axis=1)
    for start in range(0, len(a), 64):
        group = a[start:start + 64]
        i, j = np.nonzero(((group.max(axis=1)[:, None] >= b_min)
                           & (group.min(axis=1)[:, None] <= b_max)).all(axis=2))
        if not len(i):
            continue
        for edges, surfaces in ((group[i], b[j]), (b[j], group[i])):
            s0, s1, s2 = surfaces.transpose(1, 0, 2)
            ab, ac = s1 - s0, s2 - s0
            normal = np.cross(ab, ac)
            length = np.linalg.norm(normal, axis=1)
            for k in range(3):
                p, q = edges[:, k], edges[:, (k + 1) % 3]
                d0 = np.einsum("ij,ij->i", p - s0, normal)
                d1 = np.einsum("ij,ij->i", q - s0, normal)
                crosses = (d0 * d1 < 0) & (np.minimum(abs(d0), abs(d1)) > 0.003 * length)
                if not crosses.any():
                    continue
                t = (d0[crosses] / (d0 - d1)[crosses])[:, None]
                hit = p[crosses] + t * (q[crosses] - p[crosses])
                tri = surfaces[crosses]
                edge = np.roll(tri, -1, axis=1) - tri
                side = np.einsum("nkj,nj->nk", np.cross(edge, hit[:, None] - tri), normal[crosses])
                if np.any(np.all(side >= 0, axis=1)):
                    return True
    return False


def palm_contact_area(pad, triangles, tolerance=0.003):
    """Estimate the area of palm skin that lies within tolerance of the opposite pad."""
    # Split each triangle into four equal-area triangles and sample their centroids.
    center = pad.mean(axis=1, keepdims=True)
    points = np.concatenate((center, (pad + center) / 2), axis=1).reshape(-1, 3)
    area = np.linalg.norm(np.cross(pad[:, 1] - pad[:, 0], pad[:, 2] - pad[:, 0]), axis=1) / 2
    edge = np.roll(triangles, -1, axis=1) - triangles
    normal = np.cross(edge[:, 0], edge[:, 1])
    offset = points[:, None] - triangles[:, 0]
    plane = np.einsum("ijk,jk->ij", offset, normal)
    i, j = np.nonzero(abs(plane) < tolerance * np.linalg.norm(normal, axis=1))
    if not len(i):
        return 0.0
    # The oriented edge tests ignore displacement along the triangle normal.
    sides = np.cross(edge[j], points[i, None] - triangles[j])
    inside = np.all(np.einsum("ijk,ik->ij", sides, normal[j]) >= 0, axis=1)
    sample_area = np.repeat(area / 4, 4)
    return sample_area[np.unique(i[inside])].sum()


class VrmReactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.avatar = _Avatar(VRM_MODEL_PATH)
        cls.rig = cls.avatar.rig
        cls.idle = BadmintonMatch().paused_snapshot()

    def point(self, winner, score, **changes):
        snap = replace(self.idle, phase="POINT_ZOOM", point_winner=winner, closeup_blend=1.0,
                       opponent_mood="positive" if winner == "opponent" else "negative",
                       opponent_score=score if winner == "opponent" else 3,
                       player_score=score if winner == "player" else 3)
        return replace(snap, **changes)

    def pose(self, snap, elapsed):
        return self.rig.pose(replace(snap, point_anim_time=elapsed), elapsed,
                             (-0.22, 1.06, 0.18), (0.2, 1.40, 0.24))

    def test_each_side_cycles_through_five_reactions_using_its_own_score(self):
        for winner, clips in (("opponent", WIN_REACTIONS), ("player", LOSS_REACTIONS)):
            self.assertEqual(len(set(clips)), 5)
            for score in range(1, 11):
                with self.subTest(winner=winner, score=score):
                    self.assertIs(reaction_clip(self.point(winner, score)), clips[(score - 1) % 5])

    def test_game_winning_reaction_survives_the_transition_to_the_results_screen(self):
        for winner, mood, clips in (("opponent", "taunt", WIN_REACTIONS), ("player", "angry", LOSS_REACTIONS)):
            snap = self.point(winner, 22, opponent_mood=mood,
                              player_score=22 if winner == "player" else 20,
                              opponent_score=22 if winner == "opponent" else 20)
            self.assertIs(reaction_clip(snap), clips[0])
            self.assertIs(reaction_clip(replace(snap, phase="GAME_RESULT")), clips[0])

    def test_point_reactions_wait_for_the_closeup_and_body_hit_response(self):
        snap = self.point("player", 2)
        for phase in ("POINT_AFTERMATH", "POINT_REPLAY", "PLAYER_SERVE", "RALLY_TO_PLAYER", "LOBBY"):
            with self.subTest(phase=phase):
                self.assertIsNone(reaction_clip(replace(snap, phase=phase)))
        self.assertIsNone(reaction_clip(replace(snap, opponent_mood="furious")))
        self.assertIs(reaction_clip(snap), LOSS_REACTIONS[1])
        lead_in = BadmintonMatch.BODY_HIT_REACTION_SEC
        after_hit = replace(snap, point_anim_total=BadmintonMatch.TOTAL_ZOOM_SEC + lead_in)
        normal_bones, _ = self.pose(snap, 0.8)
        delayed_bones, _ = self.pose(after_hit, lead_in + 0.8)
        np.testing.assert_allclose(delayed_bones, normal_bones, atol=1e-5)

    def test_all_ten_clips_move_distinctly_on_the_bundled_avatar(self):
        tracks = []
        slots = [self.rig.slot[name] for name in ("head", "leftLowerArm", "rightLowerArm")]
        for winner in ("opponent", "player"):
            for score in range(1, 6):
                with self.subTest(winner=winner, score=score):
                    snap = self.point(winner, score)
                    track = []
                    for elapsed in (0.62, 1.14, 1.78):
                        bones, face = self.pose(snap, elapsed)
                        self.assertTrue(np.isfinite(bones).all())
                        self.assertTrue(np.isfinite(face).all())
                        track.append(bones[slots])
                    self.assertFalse(np.allclose(track, track[0], atol=1e-3))
                    tracks.append(np.stack(track))
        for first, second in combinations(tracks, 2):
            self.assertFalse(np.allclose(first, second, atol=1e-3))

    def palm(self, bones, side):
        bind = (self.rig.pivots[side + "Hand"] + self.rig.pivots[side + "MiddleProximal"]) * 0.5
        return (bones[self.rig.slot[side + "Hand"]] @ np.r_[bind, 1])[:3]

    def material_triangles(self, index):
        _, _, count, byte_offset = self.avatar.materials[index]
        offset = byte_offset // self.avatar.indices.itemsize
        return self.avatar.indices[offset:offset + count].reshape(-1, 3)

    def inner_palm(self, side):
        skin = self.material_triangles(3)
        points = self.avatar.vertices[skin, :3]
        center = points.mean(axis=1)
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        # In the bind pose both palms face down. Use the palm pad between the wrist
        # and knuckles, inside the index and little fingers, so tips cannot score a clap.
        wrist = self.rig.pivots[side + "Hand"]
        knuckle = self.rig.pivots[side + "MiddleProximal"]
        along = (center[:, 0] - wrist[0]) / (knuckle[0] - wrist[0])
        inside = ((center[:, 2] >= self.rig.pivots[side + "LittleProximal"][2])
                  & (center[:, 2] <= self.rig.pivots[side + "IndexProximal"][2]))
        palm = skin[(along > 0.18) & (along < 0.92) & inside
                    & (normals[:, 1] < -0.6 * np.linalg.norm(normals, axis=1))]
        vertices, local = np.unique(palm, return_inverse=True)
        return self.avatar.vertices[vertices], local.reshape(-1, 3)

    def test_claps_touch_palm_pads_twice_with_a_visible_release(self):
        snap = self.point("opponent", 3)
        left, right = [self.inner_palm(side) for side in ("left", "right")]
        gaps, touching = [], []
        for t in np.arange(0.4, 2.6, 1 / 30):
            bones, face = self.pose(snap, t)
            pads = [skinned_triangles(region, bones, face) for region in (left, right)]
            normals = [np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).sum(axis=0) for p in pads]
            facing = np.dot(*normals) / (np.linalg.norm(normals[0]) * np.linalg.norm(normals[1]))
            samples = [np.concatenate((p.reshape(-1, 3), p.mean(axis=1))) for p in pads]
            delta = samples[0][:, None] - samples[1]
            gaps.append(np.sqrt(np.min(np.sum(delta * delta, axis=2))))
            # At least 6 cm² of each pad must approach within 3 mm, with part
            # of that patch reaching 1 mm. A lone meeting edge fails.
            touching.append(facing < -0.8 and all(
                palm_contact_area(a, b, 0.003) > 6e-4 and palm_contact_area(a, b, 0.001) > 0
                for a, b in (pads, pads[::-1])))
        gaps = np.array(gaps)
        touching = np.array(touching)
        # Each contact must last across frames, with open air visible between claps.
        contact = touching[1:] & touching[:-1]
        self.assertTrue(contact.any())
        first, last = np.flatnonzero(contact)[[0, -1]]
        self.assertGreater(gaps[:first + 1].max(), 0.075)
        self.assertGreater(gaps[first:last + 1].max(), 0.075)
        self.assertGreater(gaps[last + 1:].max(), 0.075)

    def test_fourth_loss_punch_extends_toward_the_closeup_camera_and_retracts(self):
        snap = self.point("player", 4)
        # At full zoom the rig has zero scene yaw and the camera frames its head
        # to one side of the screen. Test the line to that lens in avatar space.
        camera = np.array(compute_court_camera(
            0, 0, 65, 52, 29.25, closeup_blend=1,
            closeup_opponent_m=self.rig.pivots["head"]).cam_pos_m)
        times = np.arange(0.40, 2.6, 1 / 30)
        poses = [self.pose(snap, t)[0] for t in times]
        palms = np.array([self.palm(b, "right") for b in poses])
        distance = np.linalg.norm(camera - palms, axis=1)
        peak = int(distance.argmin())
        self.assertGreater(distance[:peak + 1].max() - distance[peak], 0.24)
        self.assertGreater(distance[peak:].max() - distance[peak], 0.24)
        bones = poses[peak]
        shoulder = (bones[self.rig.slot["chest"]] @ np.r_[self.rig.pivots["rightUpperArm"], 1])[:3]
        extended = palms[peak] - shoulder
        aim = camera - shoulder
        self.assertGreater(np.dot(extended, aim) / (np.linalg.norm(extended) * np.linalg.norm(aim)), 0.97)
        for finger in ("Index", "Middle", "Ring", "Little"):
            bind = self.rig.pivots["right" + finger + "Distal"] - self.rig.pivots["right" + finger + "Intermediate"]
            bind /= np.linalg.norm(bind)
            opened = bones[self.rig.slot["rightHand"], :3, :3] @ bind
            bent = bones[self.rig.slot["right" + finger + "Intermediate"], :3, :3] @ bind
            self.assertLess(np.dot(opened, bent), 0.15, finger)
        # Return the thumb to bind-hand space. On this model -Y is into the palm
        # and -Z runs from the thumb side across the fingers.
        bind_thumb = self.rig.pivots["rightThumbDistal"]
        thumb = bones[self.rig.slot["rightThumbDistal"]] @ np.r_[bind_thumb, 1]
        tucked = np.linalg.solve(bones[self.rig.slot["rightHand"]], thumb)[:3]
        self.assertLess(tucked[1], bind_thumb[1] - 0.020)
        self.assertLess(tucked[2], bind_thumb[2] - 0.010)

    def test_victory_fists_accelerate_and_settle_at_different_times(self):
        snap = self.point("opponent", 2)
        heights = []
        for t in np.arange(0.30, 0.96, 0.05):
            bones, _ = self.pose(snap, t)
            heights.append([self.palm(bones, side)[1] for side in ("right", "left")])
        right, left = np.array(heights).T
        steps = np.diff(right)  # Equal-time displacements during the lift.
        self.assertGreater(steps.max(), 2 * abs(steps[0]))
        self.assertLess(abs(steps[-1]), 0.3 * steps.max())
        self.assertLess(right.argmax(), left.argmax())

    def test_skirt_constraint_weights_do_not_change_the_arm_pose(self):
        snap = self.point("opponent", 2)
        normal, _ = self.pose(snap, 0.75)
        unweighted = [(slot, parent, source, 0.0, pivot)
                      for slot, parent, source, _, pivot in self.rig.skirt]
        with patch.object(self.rig, "skirt", unweighted):
            modified, _ = self.pose(snap, 0.75)
        skirt_slots = [entry[0] for entry in unweighted]
        arm_slots = [self.rig.slot[side + part] for side in ("left", "right")
                     for part in ("UpperArm", "LowerArm")]
        self.assertFalse(np.allclose(normal[skirt_slots], modified[skirt_slots]))
        np.testing.assert_allclose(normal[arm_slots], modified[arm_slots], atol=1e-6)

    def test_forearms_and_hands_clear_the_model_during_closeup_gestures(self):
        # Include the forearms' cuffs and skin. The central bodice excludes sleeves.
        skin, shirt = self.material_triangles(3), self.material_triangles(0)
        arms = np.concatenate((skin, shirt))
        x = self.avatar.vertices[arms, 0]
        regions = {
            "left": arms[(x > self.rig.pivots["leftLowerArm"][0]).all(axis=1)],
            "right": arms[(x < self.rig.pivots["rightLowerArm"][0]).all(axis=1)],
            "bodice": shirt[(abs(self.avatar.vertices[shirt, 0]) < 0.162).all(axis=1)],
            "face": self.material_triangles(5), "hair": self.material_triangles(4),
        }
        for key, triangles in regions.items():
            indices, local = np.unique(triangles, return_inverse=True)
            regions[key] = (self.avatar.vertices[indices], local.reshape(-1, 3))
        for winner in ("opponent", "player"):
            for score in range(1, 6):
                snap = self.point(winner, score, opponent_swing_style="clear")
                with self.subTest(clip=reaction_clip(snap).__name__):
                    for t in (0.20, 0.35, 0.45, 0.60, 0.90, 1.20, 1.80, 2.35, 2.95):
                        zoom = min(1.0, t / BadmintonMatch.ZOOM_IN_SEC,
                                   (BadmintonMatch.TOTAL_ZOOM_SEC - t) / BadmintonMatch.ZOOM_OUT_SEC)
                        bones, face = self.pose(replace(snap, closeup_blend=zoom), t)
                        mesh = {key: skinned_triangles(region, bones, face) for key, region in regions.items()}
                        for hand in ("left", "right"):
                            for region in ("bodice", "face", "hair"):
                                self.assertFalse(cuts_surface(mesh[hand], mesh[region]), (t, hand, region))
                        self.assertFalse(cuts_surface(mesh["left"], mesh["right"]), (t, "hands"))

    def test_cat_paws_alternate_and_crying_hand_wipes_beside_the_face(self):
        paw_heights = []
        wipes = []
        for elapsed in np.arange(0.4, 2.4, 0.1):
            bones, face = self.pose(self.point("opponent", 1), elapsed)
            paw_heights.append(self.palm(bones, "left")[1] - self.palm(bones, "right")[1])
            self.assertGreater(face[0], face[1])
            bones, face = self.pose(self.point("player", 1), elapsed)
            head = (bones[self.rig.slot["head"]] @ np.r_[self.rig.pivots["head"], 1])[:3]
            offset = self.palm(bones, "right") - head
            if abs(offset[1]) < 0.08 and np.linalg.norm(offset) < 0.30:
                wipes.append(offset[0])
            self.assertGreater(face[1], max(face[0], face[2]))
        self.assertLess(min(paw_heights), -0.05)
        self.assertGreater(max(paw_heights), 0.05)
        self.assertGreater(len(wipes), 2)
        self.assertGreater(max(wipes) - min(wipes), 0.03)
