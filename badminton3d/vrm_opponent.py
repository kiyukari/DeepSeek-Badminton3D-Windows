"""Render the bundled VRM 1.0 opponent in the court's OpenGL context."""
import ctypes
import io
import json
import math
import struct

import cv2
import numpy as np
from OpenGL import GL
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image

from .config import VRM_MODEL_PATH
from .match import BadmintonMatch, body_hit_motion
from .vrm_reactions import reaction_clip


_REACTION_BLEND_SEC = 0.32
_GESTURE_ARM_WEIGHT = 0.65


def _rotation(axis, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _transform(rotation, pivot, destination):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = destination - rotation @ pivot
    return matrix


def _align(source, target):
    """Shortest rotation between two nonzero bone directions."""
    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    cosine = np.clip(a @ b, -1.0, 1.0)
    if cosine < -0.99999:
        axis = np.cross(a, np.eye(3)[np.argmin(abs(a))])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    x, y, z = np.cross(a, b)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + cross + cross @ cross / (1 + cosine)


class _BadmintonRig:
    """Skin transforms in bind space. Passive joints inherit the nearest posed bone."""

    # Keep the face visible above the net while leaving room for overhead serves.
    COURT_SCALE = 1.07

    def __init__(self, doc, accessor):
        skin, = doc["skins"]
        joints = skin["joints"]
        inverse_bind = accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        pivots = dict(zip(joints, np.linalg.inv(inverse_bind)[:, :3, 3]))
        bones = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        self.origin = pivots[bones["hips"]["node"]].copy()
        self.origin[1] = 0
        self.pivots = {key: (pivots[bone["node"]] - self.origin) * self.COURT_SCALE for key, bone in bones.items()}

        names = ["chest", "head"]
        for side in ("left", "right"):
            names.extend(side + part for part in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg"))
            names.extend(side + finger + bend for finger in ("Index", "Middle", "Ring", "Little")
                         for bend in ("Proximal", "Intermediate"))
        names.extend("right" + finger + "Distal" for finger in ("Index", "Middle", "Ring", "Little"))
        names.extend(("rightThumbMetacarpal", "rightThumbProximal", "rightThumbDistal"))
        self.slot = {name: i + 1 for i, name in enumerate(names)}
        slots = {bones[name]["node"]: slot for name, slot in self.slot.items()}
        parents = {child: i for i, node in enumerate(doc["nodes"]) for child in node.get("children", [])}
        constraints = []
        pending = list(doc["scenes"][doc["scene"]]["nodes"])
        while pending:
            i = pending.pop()
            node = doc["nodes"][i]
            pending.extend(node.get("children", []))
            ext = node.get("extensions", {}).get("VRMC_node_constraint", {})
            rotation = ext.get("constraint", {}).get("rotation")
            if rotation:
                slots[i] = len(slots) + 1
                constraints.append((i, rotation))

        def nearest(node):
            while node is not None and node not in slots:
                node = parents.get(node)
            return slots.get(node, 0)

        self.palette_index = np.array([nearest(node) for node in joints], np.uint8)
        self.skirt = [
            (slots[i], nearest(parents.get(i)), slots[con["source"]], con["weight"],
             (pivots[i] - self.origin) * self.COURT_SCALE)
            for i, con in constraints
        ]
        self.count = len(slots) + 1
        self.cuff = {}
        for side in ("right", "left"):
            # The flared fabric shares the forearm weights in this VRM. Give it
            # a separate palette entry so it can gather behind a raised wrist.
            self.cuff[side] = self.count
            self.count += 1

    def _pose_arm(self, palette, side, target, reaction_weight, elbow_forward, palms_inward):
        # Solve the elbow for the actual exported limb lengths. Aim the palm at
        # the grip / shuttle, so racket timing can use the existing shot curves.
        shoulder = self.pivots[side + "UpperArm"]
        elbow = self.pivots[side + "LowerArm"]
        wrist = self.pivots[side + "Hand"]
        palm = (wrist + self.pivots[side + "MiddleProximal"]) * 0.5
        upper, lower = elbow - shoulder, palm - elbow
        if palms_inward:
            # For a clap the palm is upright and the thumbs face the chest.
            # Aim the arm at the wrist so the independent hand lands on target.
            sign = 1 if side == "left" else -1
            # Stagger the fingers in the contact plane so the flared cuffs can pass.
            upright = (_rotation("y", -15) @ _rotation("z", -13.013 * sign)
                       @ _rotation("x", 68.38 if sign == 1 else -8.677)
                       @ _rotation("z", 90 * sign) @ _rotation("x", 180))
            wrist_to_palm = (palm - wrist) * palms_inward
            target = np.asarray(target) - upright @ wrist_to_palm
            lower = lower - wrist_to_palm
        upper_len, lower_len = np.linalg.norm(upper), np.linalg.norm(lower)
        delta = np.asarray(target) - shoulder
        reach = np.linalg.norm(delta)
        direction = delta / max(reach, 1e-6)
        distance = np.clip(reach, abs(upper_len - lower_len) + 1e-5, upper_len + lower_len - 1e-5)
        # Keep the elbow outside the torso. It comes forward as the racket is
        # put away, so a folded forearm can pass in front of the blouse and hair.
        pole = np.array([0.8 if side == "left" else -0.8, -0.5, -0.65 + (0.72 + elbow_forward) * reaction_weight])
        bend = pole - direction * (direction @ pole)
        bend /= max(np.linalg.norm(bend), 1e-6)
        along = (upper_len**2 - lower_len**2 + distance**2) / (2 * distance)
        joint = shoulder + along * direction + math.sqrt(max(0, upper_len**2 - along**2)) * bend
        tip = shoulder + direction * distance
        chest = palette[self.slot["chest"]]
        upper_rotation = _align(upper, joint - shoulder)
        if reaction_weight > 0:
            # Carry the upper arm's twist through the elbow. Aligning each arm
            # bone from the T-pose independently can spin the wrist as it folds.
            reference = upper_rotation if reaction_weight == 1 else _align(
                upper, upper + reaction_weight * (joint - shoulder - upper))
            lower_rotation = _align(reference @ lower, tip - joint) @ reference
        else:
            lower_rotation = _align(lower, tip - joint)
        palette[self.slot[side + "UpperArm"]] = chest @ _transform(upper_rotation, shoulder, shoulder)
        forearm = chest @ _transform(lower_rotation, elbow, joint)
        palette[self.slot[side + "LowerArm"]] = forearm
        if palms_inward:
            axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
            # Bunch the loose sleeve along the forearm as the hands come up.
            radial = 1 - 0.40 * palms_inward
            axial = 1 - 0.16 * palms_inward
            gather = radial * np.eye(3) + (axial - radial) * np.outer(axis, axis)
            palette[self.cuff[side]] = forearm @ _transform(gather, elbow, elbow)
        else:
            palette[self.cuff[side]] = forearm
        hand_slot = self.slot[side + "Hand"]
        if palms_inward:
            rotation = upright
            if palms_inward < 1:
                # Scale the relative rotation angle, preserving the authored ease
                # even when the ready wrist and the clapping wrist are far apart.
                delta, _ = cv2.Rodrigues(upright @ lower_rotation.T)
                partial, _ = cv2.Rodrigues(delta * palms_inward)
                rotation = partial @ lower_rotation
            wrist_position = joint + lower_rotation @ (wrist - elbow)
            palette[hand_slot] = chest @ _transform(rotation, wrist, wrist_position)
        else:
            palette[hand_slot] = palette[self.slot[side + "LowerArm"]]

    def _pose_hand(self, palette, side, curl, fist):
        hand = self.slot[side + "Hand"]
        proximal = _rotation("z", curl + (89 - curl) * fist)
        middle = _rotation("z", curl + (77 - curl) * fist)
        if fist:
            wrist = self.pivots[side + "Hand"]
            turn = _rotation("x", 20 * fist) @ _rotation("z", 4 * fist)
            palette[hand] = palette[hand] @ _transform(turn, wrist, wrist)
            distal = _rotation("z", 48 * fist)
            index_z = self.pivots[side + "IndexProximal"][2]
            little_z = self.pivots[side + "LittleProximal"][2]
            center_z, half_width = (index_z + little_z) / 2, (index_z - little_z) / 2

        for finger in ("Index", "Middle", "Ring", "Little"):
            root = side + finger
            pivot = self.pivots[root + "Proximal"]
            rotation, destination = proximal, pivot
            if fist:
                # Cup the palm and bring the four fingers together at the knuckles.
                offset = pivot[2] - center_z
                destination = pivot.copy()
                destination[2] -= 0.07 * offset * fist
                rotation = _rotation("x", 5 * fist * offset / half_width) @ proximal
            knuckle = palette[hand] @ _transform(rotation, pivot, destination)
            palette[self.slot[root + "Proximal"]] = knuckle
            pivot = self.pivots[root + "Intermediate"]
            curled = knuckle @ _transform(middle, pivot, pivot)
            palette[self.slot[root + "Intermediate"]] = curled
            if side == "right":
                pivot = self.pivots[root + "Distal"]
                palette[self.slot[root + "Distal"]] = curled @ _transform(distal, pivot, pivot) if fist else curled

        if side == "right":
            # Turn the thumb across the fingers after they begin to fold.
            thumb = palette[hand]
            thumb_turn = fist ** 1.7
            for bone, twist, bend in (("Metacarpal", 0, 28), ("Proximal", -30, 12), ("Distal", -42, 5)):
                name = "rightThumb" + bone
                if fist:
                    pivot = self.pivots[name]
                    rotation = _rotation("y", twist * thumb_turn) @ _rotation("z", bend * fist)
                    thumb = thumb @ _transform(rotation, pivot, pivot)
                palette[self.slot[name]] = thumb

    def pose(self, snap, time, grip, toss):
        palette = np.repeat(np.eye(4)[None, :, :], self.count, axis=0)
        run = snap.opponent_run_blend * (1 - snap.closeup_blend)
        step = math.sin(snap.opponent_run_phase) * run
        mood = snap.opponent_mood
        clip = reaction_clip(snap)
        lead_in = max(0.0, snap.point_anim_total - BadmintonMatch.TOTAL_ZOOM_SEC)
        elapsed = max(0.0, snap.point_anim_time - lead_in)
        body_hit = mood == "furious" or (clip is not None and lead_in > 0 and elapsed < _REACTION_BLEND_SEC)
        left = np.array([0.28, 0.95 - 0.08 * step, 0.15 - 0.16 * step])
        lx, ly = snap.opponent_look
        head = (-12 * ly, 15 * lx, 0.0)
        curl = (52.0, 0.0)
        blink = max(0, 1 - abs(time % 3.7 - 2.0) / 0.095)
        face = (0.0, 0.0, 0.32 * (mood == "serious"), blink)
        if body_hit:
            recoil, stomp = body_hit_motion(min(snap.point_anim_time, BadmintonMatch.BODY_HIT_REACTION_SEC))
            step = 0.85 * stomp
            grip = (-0.25, 1.46 + 0.15 * recoil + 0.16 * stomp, 0.29 + 0.04 * stomp)
            left = (0.25, 1.46 + 0.15 * recoil - 0.16 * stomp, 0.29 - 0.04 * stomp)
            head = (14 - 29 * recoil + 6 * abs(stomp), 0, 9 * stomp)
            curl = (52, 52)
            face = (0, 0, 1, blink)
        elif snap.phase == "LOBBY":
            grip = (-0.24, 0.98, 0.08 + 0.24 * step)
        elif clip is None and (snap.opponent_swing_style == "serve_ready" or (
                snap.opponent_swing_style == "serve" and snap.opponent_swing_phase > 0)):
            u = 1 - snap.opponent_swing_phase
            if snap.opponent_swing_style == "serve_ready" or u <= BadmintonMatch.SERVE_RELEASE_U:
                left = toss
            else:
                follow = max(0, 1 - (u - BadmintonMatch.SERVE_RELEASE_U) / 0.42)
                left = left * (1 - follow) + np.array([0.17, 1.46, 0.25]) * follow

        weight = 0.0
        elbow_forward = 0.0
        palms_inward = fist = 0.0
        if clip is not None:
            pose = clip(elapsed)
            elbow_forward = pose.elbow_forward
            fade = min(snap.closeup_blend, elapsed / _REACTION_BLEND_SEC, 1.0)
            weight = fade * fade * (3 - 2 * fade)
            palms_inward = weight * pose.palms_inward
            fist = weight * pose.fist

            def blend(start, end):
                return np.asarray(start) * (1 - weight) + np.asarray(end) * weight

            def palm_path(start, end):
                hand = blend(start, end)
                # Lift the wrist in front of the costume while entering or
                # leaving a gesture. The arc vanishes at both authored poses.
                travel = math.hypot(end[0] - start[0], end[1] - start[1])
                hand[2] += min(0.16, 0.35 * travel) * 4 * weight * (1 - weight)
                return hand

            grip, left = palm_path(grip, pose.right), palm_path(left, pose.left)
            head, curl = blend(head, pose.head), blend(curl, pose.curl)
            expression = (*pose.face[:3], max(pose.face[3], blink * (1 - max(pose.face[:3]))))
            face = blend(face, expression)
            step += weight * (pose.stride - step)
            pitch, yaw, roll = np.asarray(pose.chest) * weight
            rotation = _rotation("z", roll) @ _rotation("y", yaw) @ _rotation("x", pitch)
            pivot = self.pivots["chest"]
            palette[self.slot["chest"]] = _transform(rotation, pivot, pivot)

        angles = {}
        for side, stride in (("right", step), ("left", -step)):
            parent = 0
            for part, angle in (("UpperLeg", -31 * stride), ("LowerLeg", 38 * max(0, -stride))):
                name = side + part
                pivot, slot = self.pivots[name], self.slot[name]
                angles[slot] = angle
                palette[slot] = palette[parent] @ _transform(_rotation("x", angle), pivot, pivot)
                parent = slot
        # The skirt's rotation constraints link its folds to the corresponding legs.
        for slot, parent, source, skirt_weight, pivot in self.skirt:
            palette[slot] = palette[parent] @ _transform(_rotation("x", angles[source] * skirt_weight), pivot, pivot)

        arm_weight = (1 - weight if body_hit else 0.0) + _GESTURE_ARM_WEIGHT * weight
        for side, target, angle in (("right", grip, curl[0]), ("left", left, -curl[1])):
            self._pose_arm(palette, side, target, arm_weight, elbow_forward, palms_inward)
            self._pose_hand(palette, side, angle, fist if side == "right" else 0.0)

        pitch, yaw, roll = head
        rotation = _rotation("z", roll) @ _rotation("y", yaw) @ _rotation("x", pitch)
        pivot = self.pivots["head"]
        palette[self.slot["head"]] = palette[self.slot["chest"]] @ _transform(rotation, pivot, pivot)
        return palette.astype(np.float32), face


class _Avatar:
    def __init__(self, path):
        with path.open("rb") as stream:
            magic, version, _, size, kind = struct.unpack("<4sIII4s", stream.read(20))
            if (magic, version, kind) != (b"glTF", 2, b"JSON"):
                raise ValueError("VRM 文件缺少 glTF 2.0 文件头")
            doc = json.loads(stream.read(size))
            size, kind = struct.unpack("<I4s", stream.read(8))
            if kind != b"BIN\0":
                raise ValueError("VRM 文件缺少模型数据")
            data = stream.read(size)

        def view(index):
            entry = doc["bufferViews"][index]
            offset = entry.get("byteOffset", 0)
            return memoryview(data)[offset:offset + entry["byteLength"]]

        def accessor(index):
            entry = doc["accessors"][index]
            dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[entry["componentType"]]
            width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[entry["type"]]
            stride = doc["bufferViews"][entry["bufferView"]].get("byteStride", width * np.dtype(dtype).itemsize)
            return np.ndarray((entry["count"], width), dtype, view(entry["bufferView"]),
                              offset=entry.get("byteOffset", 0), strides=(stride, np.dtype(dtype).itemsize))

        self.rig = _BadmintonRig(doc, accessor)
        vrm = doc["extensions"]["VRMC_vrm"]
        self.name = vrm["meta"]["name"]
        presets = vrm["expressions"]["preset"]
        vertices = []
        normals = []
        by_material = [[] for _ in doc["materials"]]
        start = 0
        for node_id, node in enumerate(doc["nodes"]):
            if "mesh" not in node:
                continue
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                attr = prim["attributes"]
                pos = accessor(attr["POSITION"])
                nrm = accessor(attr["NORMAL"]) if "NORMAL" in attr else np.tile([0.0, 0.0, 1.0], (len(pos), 1))
                joints = self.rig.palette_index[accessor(attr["JOINTS_0"])]
                if doc["materials"][prim["material"]].get("name") == "Material_upper_body":
                    for side, cuff in self.rig.cuff.items():
                        joints[joints == self.rig.slot[side + "LowerArm"]] = cuff
                columns = [(pos - self.rig.origin) * self.rig.COURT_SCALE, accessor(attr["TEXCOORD_0"]),
                           joints, accessor(attr["WEIGHTS_0"])]
                for name in ("happy", "sad", "angry", "blink"):
                    delta = np.zeros_like(pos)
                    for bind in presets[name]["morphTargetBinds"]:
                        if bind["node"] == node_id:
                            target = prim["targets"][bind["index"]]
                            delta += accessor(target["POSITION"]) * bind["weight"]
                    columns.append(delta * self.rig.COURT_SCALE)
                vertices.append(np.column_stack(columns))
                normals.append(np.array(nrm, dtype=np.float32, copy=True))
                by_material[prim["material"]].append(accessor(prim["indices"]).ravel().astype(np.uint32) + start)
                start += len(pos)
        self.vertices = np.concatenate(vertices).astype(np.float32, copy=False)
        self.normals = np.concatenate(normals).astype(np.float32, copy=False)
        self.indices = np.concatenate([i for group in by_material for i in group])
        self.materials = []
        self.material_names = []
        offset = 0
        for material, group in zip(doc["materials"], by_material):
            pbr = material["pbrMetallicRoughness"]
            tex = pbr.get("baseColorTexture")
            image = doc["textures"][tex["index"]]["source"] if tex else None
            count = sum(map(len, group))
            self.materials.append((image, pbr["baseColorFactor"], count, offset))
            self.material_names.append(material.get("name", ""))
            offset += count * self.indices.itemsize
        self.images = [bytes(view(image["bufferView"])) for image in doc["images"]]


_LAYOUT = (("position", 3), ("uv", 2), ("joints", 4), ("weights", 4),
           ("happy", 3), ("sad", 3), ("angry", 3), ("blink", 3))

_VERTEX = """#version 120
attribute vec3 position, happy, sad, angry, blink;
attribute vec3 normal;
attribute vec2 uv;
attribute vec4 joints, weights;
uniform mat4 bones[BONE_COUNT];
uniform vec4 expression;
uniform float outlinePush;
varying vec2 texCoord;
varying vec3 vEyeNormal;
varying vec3 vEyePos;
void main() {
    vec3 p = position + happy * expression.x + sad * expression.y
                      + angry * expression.z + blink * expression.w;
    mat4 skin = bones[int(joints.x)] * weights.x + bones[int(joints.y)] * weights.y
              + bones[int(joints.z)] * weights.z + bones[int(joints.w)] * weights.w;
    vec3 skinnedN = normalize(mat3(skin[0].xyz, skin[1].xyz, skin[2].xyz) * normal);
    vec4 localPos = skin * vec4(p, 1.0);
    localPos.xyz += skinnedN * outlinePush;
    vec4 eyePos = gl_ModelViewMatrix * localPos;
    gl_Position = gl_ModelViewProjectionMatrix * localPos;
    gl_ClipVertex = eyePos;
    vEyePos = eyePos.xyz;
    vEyeNormal = normalize(gl_NormalMatrix * skinnedN);
    texCoord = uv;
}
"""
_FRAGMENT = """#version 120
uniform sampler2D diffuse;
uniform vec4 tint;
uniform vec3 sunEyeDir;
uniform vec4 shadeParams; // x=wrapSoftness, y=rimStrength, z=hairSpec, w=isOutline
varying vec2 texCoord;
varying vec3 vEyeNormal;
varying vec3 vEyePos;
void main() {
    if (shadeParams.w > 0.5) {
        gl_FragColor = vec4(0.16, 0.13, 0.17, 1.0);
        return;
    }
    vec3 base = texture2D(diffuse, texCoord).rgb * tint.rgb;
    vec3 N = normalize(vEyeNormal);
    vec3 V = normalize(-vEyePos);
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    vec3 L = normalize(sunEyeDir);
    float ndl = dot(N, L);
    // 日式拟真赛璐璐冷暖光影: 亮部带柔和午后暖阳光泽, 暗部呈通透青蓝灰层次, 面部保持柔美明亮
    float lit = smoothstep(-0.22 - 0.35 * shadeParams.x, 0.42 + 0.25 * shadeParams.x, ndl);
    vec3 shadowCol = mix(vec3(0.76, 0.80, 0.90), vec3(0.92, 0.92, 0.96), shadeParams.x);
    vec3 litCol = mix(vec3(1.06, 1.00, 0.93), vec3(1.02, 0.99, 0.96), shadeParams.x);
    vec3 shaded = base * mix(shadowCol, litCol, lit);

    // 枫木地板暖色下反弹光
    float bounce = clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
    shaded += base * vec3(0.06, 0.04, 0.02) * bounce * (1.0 - shadeParams.x * 0.5);

    // 发丝柔光天使环高光 (Material_hair)
    if (shadeParams.z > 0.1) {
        vec3 H = normalize(L + V);
        float hairBand = pow(clamp(1.0 - abs(dot(N, H) - 0.18), 0.0, 1.0), 14.0);
        shaded += vec3(0.95, 0.92, 0.88) * (hairBand * 0.14 * shadeParams.z * lit);
    }

    // 明确轮廓边缘光 (Rim Light), 随角色移动与镜头角度动态流转
    float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.4);
    float sunRim = clamp(dot(N, L) * 0.5 + 0.5, 0.2, 1.0);
    shaded += vec3(1.0, 0.93, 0.78) * (fresnel * shadeParams.y * sunRim);

    gl_FragColor = vec4(clamp(shaded, 0.0, 1.0), 1.0);
}
"""


class VrmOpponentRenderer:
    def __init__(self):
        self.character_name = VRM_MODEL_PATH.stem
        self.program = 0
        self.buffers = []
        self.normal_buffer = 0
        self.textures = []
        self.index_count = 0
        self.material_names = []

    def init_gl(self):
        avatar = _Avatar(VRM_MODEL_PATH)
        self.rig = avatar.rig
        self.character_name = avatar.name
        self.materials = avatar.materials
        self.material_names = avatar.material_names
        self.index_count = len(avatar.indices)
        try:
            self.program = compileProgram(
                compileShader(_VERTEX.replace("BONE_COUNT", str(self.rig.count)), GL.GL_VERTEX_SHADER),
                compileShader(_FRAGMENT, GL.GL_FRAGMENT_SHADER))
            self.attributes = [(GL.glGetAttribLocation(self.program, name), width) for name, width in _LAYOUT]
            self.normal_loc = GL.glGetAttribLocation(self.program, "normal")
            self.uniforms = {name: GL.glGetUniformLocation(self.program, name)
                             for name in ("bones[0]", "expression", "tint", "diffuse",
                                          "outlinePush", "sunEyeDir", "shadeParams")}
            self.stride = avatar.vertices.strides[0]
            self.buffers = list(GL.glGenBuffers(2))
            for target, buf, values in ((GL.GL_ARRAY_BUFFER, self.buffers[0], avatar.vertices),
                                        (GL.GL_ELEMENT_ARRAY_BUFFER, self.buffers[1], avatar.indices)):
                GL.glBindBuffer(target, buf)
                GL.glBufferData(target, values.nbytes, values, GL.GL_STATIC_DRAW)
                GL.glBindBuffer(target, 0)

            self.normal_buffer = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.normal_buffer)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, avatar.normals.nbytes, avatar.normals, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

            # Preserve glTF's upper-left UV origin by uploading rows in file order.
            self.textures = list(GL.glGenTextures(len(avatar.images) + 1))
            for texture, raw in zip(self.textures, [*avatar.images, None]):
                GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
                if raw is None:
                    size, pixels = (1, 1), bytes([255] * 4)
                else:
                    with Image.open(io.BytesIO(raw)) as img:
                        img.draft("RGB", (1024, 1024))
                        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                        size, pixels = img.size, img.convert("RGBA").tobytes()
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, *size, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, pixels)
                GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        except Exception:
            self.cleanup_gl()
            raise

    def closeup_focus(self, court_target):
        x, _, z = court_target
        head = self.rig.pivots["head"]
        return x + head[0], head[1], z + head[2]

    def draw(self, snap, time, grip, toss, orientation, *, shadow_pass: bool = False,
             sun_eye_dir=(0.45, 0.78, 0.42), draw_outline: bool = True):
        yaw, roll, pitch = orientation
        to_local = _rotation("x", -pitch) @ _rotation("z", -roll) @ _rotation("y", -yaw)
        toss = to_local @ toss
        matrices, expression = self.rig.pose(snap, time, grip, toss)
        prev_program = int(GL.glGetIntegerv(GL.GL_CURRENT_PROGRAM))
        GL.glUseProgram(self.program)
        GL.glUniformMatrix4fv(self.uniforms["bones[0]"], len(matrices), GL.GL_TRUE, matrices)
        GL.glUniform4f(self.uniforms["expression"], *expression)
        GL.glUniform1i(self.uniforms["diffuse"], 0)
        GL.glUniform3f(self.uniforms["sunEyeDir"], *sun_eye_dir)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buffers[0])
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buffers[1])
        offset = 0
        for location, width in self.attributes:
            if location >= 0:
                GL.glEnableVertexAttribArray(location)
                GL.glVertexAttribPointer(location, width, GL.GL_FLOAT, False, self.stride, ctypes.c_void_p(offset))
            offset += width * 4
        if self.normal_loc >= 0 and self.normal_buffer:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.normal_buffer)
            GL.glEnableVertexAttribArray(self.normal_loc)
            GL.glVertexAttribPointer(self.normal_loc, 3, GL.GL_FLOAT, False, 12, ctypes.c_void_p(0))

        if shadow_pass:
            GL.glUniform1f(self.uniforms["outlinePush"], 0.0)
            GL.glUniform4f(self.uniforms["shadeParams"], 0.0, 0.0, 0.0, 1.0)
            GL.glDrawElements(GL.GL_TRIANGLES, self.index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        else:
            # 1. 日式外轮廓描边通道 (仅服装、发丝与肢体背面微外扩, 面部五官不描边保持清透细腻)
            if draw_outline:
                GL.glEnable(GL.GL_CULL_FACE)
                GL.glCullFace(GL.GL_FRONT)
                GL.glUniform4f(self.uniforms["shadeParams"], 0.0, 0.0, 0.0, 1.0)
                for (image, tint, count, index_offset), mname in zip(self.materials, self.material_names):
                    if "head" in mname or "Mouth" in mname:
                        continue
                    push = 0.0014 if "hair" in mname else 0.0021
                    GL.glUniform1f(self.uniforms["outlinePush"], push)
                    GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(index_offset))
                GL.glCullFace(GL.GL_BACK)
                GL.glDisable(GL.GL_CULL_FACE)

            # 2. 主材质赛璐璐-PBR 暖阳与边缘光通道
            GL.glUniform1f(self.uniforms["outlinePush"], 0.0)
            for (image, tint, count, index_offset), mname in zip(self.materials, self.material_names):
                is_face = ("head" in mname or "Mouth" in mname)
                is_skin = ("skin" in mname)
                is_hair = ("hair" in mname)
                wrap = 0.85 if is_face else (0.52 if is_skin else 0.16)
                rim = 0.10 if is_face else 0.24
                hair_spec = 1.0 if is_hair else 0.0
                GL.glUniform4f(self.uniforms["shadeParams"], wrap, rim, hair_spec, 0.0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self.textures[-1 if image is None else image])
                GL.glUniform4f(self.uniforms["tint"], *tint)
                GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(index_offset))

        for location, _ in self.attributes:
            if location >= 0:
                GL.glDisableVertexAttribArray(location)
        if self.normal_loc >= 0:
            GL.glDisableVertexAttribArray(self.normal_loc)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUseProgram(prev_program)

    def cleanup_gl(self):
        if self.textures:
            GL.glDeleteTextures(self.textures)
            self.textures.clear()
        if self.buffers:
            GL.glDeleteBuffers(len(self.buffers), self.buffers)
            self.buffers.clear()
        if self.normal_buffer:
            GL.glDeleteBuffers(1, [self.normal_buffer])
            self.normal_buffer = 0
        if self.program:
            GL.glDeleteProgram(self.program)
            self.program = 0
