"""Point and game reactions for the DeepSeek-chan humanoid rig."""
from dataclasses import dataclass


def ease_keys(time, keys):
    """Sample a scalar motion curve with continuous velocity and no overshoot."""
    if time <= keys[0][0]:
        return keys[0][1]
    if time >= keys[-1][0]:
        return keys[-1][1]

    def tangent(i):
        if i == 0 or i == len(keys) - 1:
            return 0.0
        t, value = keys[i]
        incoming = (value - keys[i - 1][1]) / (t - keys[i - 1][0])
        outgoing = (keys[i + 1][1] - value) / (keys[i + 1][0] - t)
        if incoming * outgoing <= 0:
            return 0.0
        return 2 * incoming * outgoing / (incoming + outgoing)

    i = next(j for j in range(len(keys) - 1) if time <= keys[j + 1][0])
    t0, a = keys[i]
    t1, b = keys[i + 1]
    dt = t1 - t0
    u = (time - t0) / dt
    # Cubic Hermite basis, with tangents expressed in units per second.
    return (a + (b - a) * u * u * (3 - 2 * u)
            + dt * u * (1 - u) * ((1 - u) * tangent(i) - u * tangent(i + 1)))


@dataclass(frozen=True)
class ReactionPose:
    """Palm targets in bind-space metres, joint rotations and finger bends in degrees."""
    right: tuple[float, float, float]
    left: tuple[float, float, float]
    head: tuple[float, float, float] = (0, 0, 0)
    chest: tuple[float, float, float] = (0, 0, 0)
    curl: tuple[float, float] = (0, 0)
    face: tuple[float, float, float, float] = (0, 0, 0, 0)  # happy, sad, angry, blink
    stride: float = 0.0
    elbow_forward: float = 0.0  # extra forward component of the elbow's bend direction
    palms_inward: float = 0.0
    fist: float = 0.0  # close the striking hand, including fingertips and thumb


def cat_paws(elapsed: float) -> ReactionPose:
    """猫爪招手"""
    t = elapsed % 2.52
    paw = ((0, 0), (0.18, -0.15), (0.48, 1), (0.64, 0.90), (0.89, 0.92), (1.27, 0))
    left = ease_keys(t, paw)
    right = ease_keys(t - 1.15, paw)
    tilt = ease_keys(t, ((0, 4), (0.63, 13), (1.09, 10), (1.91, -8), (2.52, 4)))
    return ReactionPose(
        right=(-0.19 - 0.044 * right, 1.43 + 0.16 * right, 0.29 + 0.044 * ease_keys(t - 1.23, paw)),
        left=(0.20 + 0.04 * left, 1.42 + 0.15 * left, 0.29 + 0.045 * ease_keys(t - 0.08, paw)),
        head=(3 - 2 * right, -4 * (right - left), tilt),
        chest=(2, 3 * (right - left), -0.24 * tilt),
        curl=(40 + 20 * right, 41 + 19 * left), face=(0.9, 0, 0, 0),
    )


def victory_v(elapsed: float) -> ReactionPose:
    """双拳高举"""
    t = elapsed % 2.78
    lift = ((0, 0), (0.29, -0.15), (0.73, 1), (0.94, 0.92),
            (1.34, 0.92), (1.66, 1), (1.95, 0.94), (2.59, 0))
    right = ease_keys(t, lift)
    left = ease_keys(t - 0.10, lift)
    chin = ease_keys(t - 0.18, lift)
    return ReactionPose(
        right=(-0.25 - 0.084 * right, 1.38 + 0.43 * right, 0.25 - 0.11 * right),
        left=(0.25 + 0.074 * left, 1.37 + 0.42 * left, 0.26 - 0.115 * left),
        head=(4 - 14 * chin, 2 * left, -2 * right), chest=(3 - 7 * right, 0, -2 * (right - left)),
        curl=(38 + 22 * right, 40 + 20 * left), face=(0.92, 0, 0, 0), stride=0.18 * right,
    )


def side_claps(elapsed: float) -> ReactionPose:
    """左右击掌。先亮出双掌，拍合短暂停住，再弹开换边。"""
    t = elapsed
    close = ((0, 0), (0.42, -0.10), (0.59, 0.08), (0.76, 1), (0.92, 1),
             (1.13, 0.26), (1.39, -0.10), (1.59, 0.08), (1.77, 1), (1.94, 1),
             (2.17, 0.22), (2.48, 0))
    clap = ease_keys(t, close)
    sway = ease_keys(t, ((0, 0), (0.68, 1), (0.98, 1), (1.68, -1), (1.98, -1), (2.54, 0)))
    center = 0.0525 + 0.0125 * sway
    # The close-up frames her on the left. Let her left hand do more of the
    # opening so both palms stay in frame between the two claps.
    right_gap = 0.080 + (0.01926 - 0.080) * clap
    left_gap = 0.20 + (0.01926 - 0.20) * clap
    height = 1.40 + 0.038 * clap
    lift = ease_keys(t, ((0, 0), (0.09, 0), (0.53, 1), (2.55, 1), (3.05, 0)))
    return ReactionPose(
        right=(-0.28 + (center - right_gap + 0.28) * lift, 1.10 + (height + 0.00283 - 1.10) * lift,
               0.22 + (0.10 + 0.02439 * clap) * lift),
        left=(0.29 + (center + left_gap - 0.29) * lift, 1.07 + (height - 0.00283 - 1.07) * lift,
              0.21 + (0.12 + 0.04561 * clap) * lift),
        head=(3 - 2 * clap, 8 * sway, -3 * sway), chest=(1, 5 * sway, 2 * sway),
        face=(0.92, 0, 0, 0), stride=0.16 * sway, palms_inward=lift, elbow_forward=1.1 * lift,
    )


def blown_kiss(elapsed: float) -> ReactionPose:
    """单手飞吻"""
    t = elapsed % 2.74
    lips = ease_keys(t, ((0, 0), (0.52, 1), (0.82, 1), (1.38, 0.26), (1.62, 0.26), (2.56, 0)))
    send = ease_keys(t, ((0, 0), (0.75, 0), (1.13, 1), (1.49, 0.94), (1.72, 0.94), (2.54, 0)))
    chin = ease_keys(t, ((0, 0), (0.65, 6), (0.90, 5), (1.31, -9), (1.71, -8), (2.64, 0)))
    return ReactionPose(
        right=(-0.19 + 0.135 * lips - 0.11 * send, 1.34 + 0.192 * lips + 0.12 * send,
               0.263 - 0.077 * lips ** 4 + 0.15 * send),
        left=(0.29 + 0.02 * send, 1.12 + 0.035 * lips, 0.21),
        head=(chin, -5 * send, -6 * lips - 4 * send), chest=(2 - 5 * send, -5 * send, 0),
        curl=(20 + 6 * lips - 17 * send, 16), face=(0.72 + 0.23 * send, 0, 0, 0),
    )


def curtain_bow(elapsed: float) -> ReactionPose:
    """谢幕鞠躬"""
    t = elapsed % 3.16
    hand = ease_keys(t, ((0, 0), (0.45, 1), (1.68, 1), (2.05, 0.90), (2.95, 0)))
    bow = ((0, 0), (0.36, -0.06), (1.24, 1), (1.64, 1), (2.58, 0))
    torso = ease_keys(t, bow)
    chin = ease_keys(t - 0.12, bow)
    return ReactionPose(
        right=(-0.20 + 0.17 * hand, 1.24 + 0.125 * hand, 0.296 + 0.071 * hand),
        left=(0.31 + 0.105 * hand, 1.16 + 0.12 * hand - 0.08 * torso, 0.20 - 0.024 * hand),
        head=(2 + 17 * chin, -3 * hand, -2), chest=(2 + 21 * torso, 2 * hand, 0),
        curl=(12, 5), face=(0.76, 0, 0, 0.76 * max(0, chin) ** 3),
    )


WIN_REACTIONS = (cat_paws, victory_v, side_claps, blown_kiss, curtain_bow)


def cry(elapsed: float) -> ReactionPose:
    """低头擦泪。先低头收肩，以右手背擦过眼角，抽泣后慢慢放下。"""
    t = elapsed % 3.4
    lift = ease_keys(t, ((0, 0), (0.15, -0.08), (0.63, 1), (1.76, 1), (2.52, 0.16), (3.4, 0)))
    wipe = ease_keys(t, ((0, 0), (0.68, 0), (0.94, 1), (1.24, 0.28), (1.57, 0.91),
                         (1.83, 0.80), (2.48, 0), (3.4, 0)))
    sob = ease_keys(t, ((0, 0), (0.67, 0), (0.83, 1), (1.11, 0.21), (1.36, 0.79),
                        (1.81, 0), (2.10, 0.33), (2.51, 0), (3.4, 0)))
    bow = ease_keys(t, ((0, 0), (0.34, 0.83), (0.94, 1), (1.96, 0.87), (2.89, 0), (3.4, 0)))
    # Approach from in front of the hanging curls; keep the other hand outside the bodice.
    return ReactionPose(
        right=(-0.29 + 0.212 * lift - 0.074 * wipe, 1.26 + 0.337 * lift - 0.026 * wipe,
               0.267 - 0.080 * lift + 0.011 * wipe),
        left=(0.26 - 0.12 * bow, 1.16 + 0.17 * bow + 0.014 * sob, 0.225 + 0.09 * bow),
        head=(8 + 14 * bow + 3 * sob, -5 * bow, -6 * bow + 2 * wipe),
        chest=(3 + 6 * bow + 3 * sob, 2 * bow, -2 * sob),
        curl=(24 + 13 * lift, 26 + 19 * bow), face=(0, 1, 0, 0.22 + 0.52 * sob),
    )


def clutch_head(elapsed: float) -> ReactionPose:
    """抱头懊恼。先抬右手、再抬左手，指尖从前外侧靠近额头。"""
    t = elapsed % 3.7
    arc = ((0, 0), (0.18, -0.09), (0.69, 1), (1.98, 1), (2.43, 0.73), (2.92, 0), (3.7, 0))
    right = ease_keys(t, arc)
    left = ease_keys(t - 0.19, arc)
    bow = ease_keys(t, ((0, 0), (0.4, -0.2), (1.01, 1), (1.57, 0.84), (2.09, 1),
                        (2.86, 0.19), (3.44, 0), (3.7, 0)))
    shake = ease_keys(t, ((0, 0), (0.89, 0), (1.17, -1), (1.53, 0.85), (1.96, -0.5),
                          (2.48, 0), (3.7, 0)))
    return ReactionPose(
        right=(-0.31 + 0.13 * right, 1.24 + 0.435 * right, 0.245 - 0.080 * right),
        left=(0.34 - 0.164 * left, 1.20 + 0.457 * left, 0.249 - 0.11 * left),
        head=(4 + 16 * bow, 6 * shake, 2.5 * shake), chest=(2 + 9 * bow, -2 * shake, 2 * bow),
        curl=(8 + 12 * right, 9 + 11 * left), face=(0, 0.74, 0.24, 0.13 + 0.45 * max(0, bow)),
    )


def stomp(elapsed: float) -> ReactionPose:
    """攥拳跺脚。先沉腰蓄力，膝盖先抬，右拳落下后身体回弹。"""
    t = elapsed % 2.18
    knee = ease_keys(t, ((0, 0), (0.22, -0.14), (0.56, 0.91), (0.66, 1), (0.83, 0),
                         (1.11, 0.14), (1.41, 0), (2.18, 0)))
    fist = ease_keys(t, ((0, 0), (0.26, -0.10), (0.73, 1), (0.79, 1), (0.96, -0.12),
                         (1.19, 0.18), (1.67, 0), (2.18, 0)))
    lean = ease_keys(t, ((0, 0), (0.27, 0.34), (0.68, -0.39), (0.93, 1), (1.13, 0.16),
                         (1.35, 0.34), (1.74, 0), (2.18, 0)))
    return ReactionPose(
        right=(-0.32 + 0.028 * fist, 1.16 + 0.29 * fist, 0.23 + 0.065 * fist),
        left=(0.32 + 0.022 * lean, 1.14 - 0.026 * lean, 0.22 + 0.035 * lean),
        head=(5 + 10 * lean, -7 + 4 * fist, -5 * knee), chest=(4 + 9 * lean, 9 * fist, -5 * knee),
        curl=(60, 56), face=(0, 0, 1, 0.13 * max(0, lean)), stride=0.80 * knee,
    )


def screen_punch(elapsed: float) -> ReactionPose:
    """朝镜头出拳。抬拳蓄势，前送右肩和拳头，短暂停住后收回。"""
    guard = ease_keys(elapsed, ((0, 0), (0.17, 0.05), (0.57, 1), (1.83, 1), (2.66, 0)))
    draw_back = ease_keys(elapsed, ((0, 0), (0.32, 0), (0.70, 1), (0.78, 1), (1.00, 0)))
    reach = ease_keys(elapsed, ((0, 0), (0.76, 0), (0.86, 0.17), (1.01, 1),
                                (1.17, 1), (1.44, 0.62), (1.85, 0)))
    shoulder = ease_keys(elapsed, ((0, 0), (0.70, 0), (0.90, 0.78), (1.05, 1),
                                   (1.21, 1), (1.60, 0.28), (1.93, 0)))
    return ReactionPose(
        right=(-0.25 + 0.15 * guard - 0.005 * draw_back,
               1.20 + 0.245 * guard + 0.037 * draw_back + 0.16 * reach,
               0.27 + 0.06 * guard - 0.042 * draw_back + 0.184 * reach),
        left=(0.29 - 0.055 * guard, 1.18 + 0.245 * guard, 0.24 + 0.065 * guard),
        chest=(2 - 6 * draw_back + 9 * shoulder, -9 * draw_back + 16 * shoulder, 2 * draw_back),
        head=(-2 + 3 * draw_back - 8 * shoulder, 6 + 8 * draw_back - 13 * shoulder, -2 * draw_back),
        curl=(37 + 37 * guard, 28 + 29 * guard), face=(0, 0, 0.88, 0), stride=0.25 * shoulder,
        fist=guard,
    )


def shrug(elapsed: float) -> ReactionPose:
    """摊手叹气。先抬眼，先后摊开双手，呼气时双腕滞后落下。"""
    t = elapsed % 3.32
    arm = ((0, 0), (0.18, -0.1), (0.69, 0.93), (0.86, 1), (1.48, 0.90),
           (1.76, 0.56), (2.38, -0.05), (2.76, 0), (3.32, 0))
    right = ease_keys(t, arm)
    left = ease_keys(t - 0.16, arm)
    sigh = ease_keys(t, ((0, 0), (0.54, 1), (1.35, 0.83), (1.81, -0.29),
                         (2.30, -0.22), (2.82, 0), (3.32, 0)))
    return ReactionPose(
        right=(-0.32 - 0.155 * right, 1.12 + 0.227 * right, 0.21 + 0.068 * right),
        left=(0.33 + 0.14 * left, 1.14 + 0.236 * left, 0.26 + 0.082 * left),
        head=(8 - 19 * sigh, -6 * left, 5 * right), chest=(5 - 8 * sigh, -3 * right, 0),
        curl=(7 * (1 - right), 9 * (1 - left)), face=(0, 0.66, 0, 0.28 * (1 - sigh)),
    )


LOSS_REACTIONS = (cry, clutch_head, stomp, screen_punch, shrug)


def reaction_clip(snap):
    if snap.phase not in ("POINT_ZOOM", "GAME_RESULT") or snap.opponent_mood == "furious":
        return None
    if snap.point_winner == "opponent":
        clips, score = WIN_REACTIONS, snap.opponent_score
    elif snap.point_winner == "player":
        clips, score = LOSS_REACTIONS, snap.player_score
    else:
        return None
    if snap.phase == "GAME_RESULT" or snap.opponent_mood in ("taunt", "angry"):
        return clips[0]
    return clips[(score - 1) % len(clips)]
