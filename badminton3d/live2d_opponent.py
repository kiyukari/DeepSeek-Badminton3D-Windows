"""对手角色模型加载器、离屏透明 FBO 渲染器、跑步/抛球发球/挥拍骨骼驱动及胜负表情控制。"""
import glob
import json
import math
from pathlib import Path
import random
import re
import zipfile
from typing import Optional, Tuple

from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_ATTACHMENT0,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FRAMEBUFFER,
    GL_FRAMEBUFFER_COMPLETE,
    GL_LINEAR,
    GL_INVALID_VALUE,
    GL_NO_ERROR,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glActiveTexture,
    glBindBuffer,
    glBindFramebuffer,
    glBindTexture,
    glBlendFunc,
    glCheckFramebufferStatus,
    glClear,
    glClearColor,
    glDeleteFramebuffers,
    glDeleteTextures,
    glEnable,
    glFramebufferTexture2D,
    glGenFramebuffers,
    glGenTextures,
    glGetError,
    glTexImage2D,
    glTexParameteri,
    glUseProgram,
    glViewport,
)

from .config import LIVE2D_DIR, LIVE2D_MODEL_JSON, LIVE2D_ZIP_PATH, resolve_opponent_name
from .match import body_hit_motion

try:
    import live2d.v3 as l2d
    HAS_LIVE2D = True
except Exception as _exc:  # noqa: BLE001
    l2d = None
    HAS_LIVE2D = False
    print(f"[Character] 未能加载角色渲染扩展 ({_exc}), 将使用 3D 角色回退。")

_SCI_RE = re.compile(r"(?<=[:,\[\s])[-+]?\d*\.?\d+[eE][-+]?\d+")
_L2D_CORE_INITED = False

# 表情与动作按情绪配对，每组动作都有正面、向左、向右三个版本。
RESULT_REACTIONS = {
    "furious": ((("angry01",), ("angry01",)),),
    "angry": ((("angry01",), ("angry01",)),),
    "taunt": ((("kime02", "smile05"), ("kime01", "smile02")),),
    "positive": (
        (("smile01", "smile02", "smile03", "smile04", "smile05", "smile06"),
         ("smile01", "smile02", "nod01", "nod02")),
        (("kime01", "kime02"), ("kime01",)),
    ),
    "negative": (
        (("angry01", "shadow01"), ("angry01", "denial01")),
        (("sad01", "pale01", "pale02"), ("sad01", "denial01")),
        (("cry01",), ("cry01",)),
    ),
}


def ensure_live2d_assets() -> Optional[Path]:
    """确保角色模型资源包已解压且所有 JSON 已规范化为 C++ 解析器兼容格式。"""
    marker = LIVE2D_DIR / ".normalized_ok"
    if not LIVE2D_MODEL_JSON.exists():
        if not LIVE2D_ZIP_PATH.exists():
            print(f"[Character] 未找到模型压缩包: {LIVE2D_ZIP_PATH}")
            return None
        LIVE2D_DIR.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(LIVE2D_ZIP_PATH, "r") as zf:
            zf.extractall(LIVE2D_DIR.parent)
        print(f"[Character] 已自动解压 {LIVE2D_ZIP_PATH.name} -> {LIVE2D_DIR}")

    if not marker.exists():
        for jp in glob.glob(str(LIVE2D_DIR / "**" / "*.json"), recursive=True):
            try:
                data = json.loads(Path(jp).read_text("utf-8"))
                pretty = json.dumps(data, indent=2, ensure_ascii=False)
                pretty = _SCI_RE.sub(lambda m: f"{float(m.group(0)):.7f}", pretty)
                Path(jp).write_text(pretty + "\n", "utf-8")
            except Exception as exc:  # noqa: BLE001
                print(f"[Character] 规范化 JSON 跳过 {jp}: {exc}")
        marker.write_text("ok\n", "utf-8")

    return LIVE2D_MODEL_JSON if LIVE2D_MODEL_JSON.exists() else None


class Live2DOpponentRenderer:
    """将对手角色实时渲染到高分辨率透明纹理, 驱动跑步摆臂、左手高抛发球与挥拍扣杀动作, 并响应胜负表情特写。"""

    FBO_W = 1024
    FBO_H = 1280

    def __init__(self) -> None:
        self._gl_initialized = False
        self.available: bool = False
        self.character_name: str = resolve_opponent_name()
        self._model = None
        self._fbo: Optional[int] = None
        self._tex: Optional[int] = None
        self._frame_ready = False
        self._mood: str = "idle"

        # 实时运动骨骼状态 (跑步 + 抛球发球/挥拍)
        self._run_blend: float = 0.0
        self._run_phase: float = 0.0
        self._run_vx: float = 0.0
        self._swing_phase: float = 0.0
        self._swing_style: str = "serve"
        self._closeup_blend: float = 0.0
        self._point_anim_time: float = 0.0

    @property
    def texture_id(self) -> Optional[int]:
        return self._tex if self.available else None

    def init_gl(self) -> None:
        global _L2D_CORE_INITED
        self.cleanup_gl()

        model_json = ensure_live2d_assets()
        if model_json is not None:
            self.character_name = resolve_opponent_name(model_json)
        if not HAS_LIVE2D or model_json is None:
            return

        try:
            if hasattr(l2d, "enableLog"):
                l2d.enableLog(False)
            if not _L2D_CORE_INITED:
                l2d.init()
                _L2D_CORE_INITED = True
            l2d.glInit()
            self._gl_initialized = True

            tex = int(glGenTextures(1))
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA,
                self.FBO_W,
                self.FBO_H,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                None,
            )

            fbo = int(glGenFramebuffers(1))
            glBindFramebuffer(GL_FRAMEBUFFER, fbo)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0)
            status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glBindTexture(GL_TEXTURE_2D, 0)
            if status != GL_FRAMEBUFFER_COMPLETE:
                glDeleteFramebuffers(1, [fbo])
                glDeleteTextures([tex])
                return

            model = l2d.LAppModel()
            model.LoadModelJson(str(model_json))
            model.Resize(self.FBO_W, self.FBO_H)
            model.SetAutoBlinkEnable(True)
            model.SetAutoBreathEnable(True)
            model.SetScale(1.06)
            model.SetOffset(0.0, 0.0)
            model.SetExpression("exp_idle01")
            model.StartMotion("Idle", 0, 1)

            self._fbo = fbo
            self._tex = tex
            self._model = model
            self._frame_ready = False
            self._mood = "idle"
            self.available = True
            self.look_at(0.0, 0.0)
            self._restore_fixed_pipeline_gl()
            print(f"[Character] 对手角色【{self.character_name}】模型已就绪!")
        except Exception as exc:  # noqa: BLE001
            print(f"[Character] 初始化失败, 使用 3D 回退角色: {exc}")
            self.available = False
            self._restore_fixed_pipeline_gl()

    def set_mood(self, mood: str, force_restart: bool = False) -> None:
        """在女孩得分或失分时，从对应情绪中选择一套表情和动作。"""
        if not self.available or self._model is None:
            return
        if mood == self._mood and not force_restart:
            return
        self._mood = mood
        self._frame_ready = False
        try:
            if mood in RESULT_REACTIONS:
                expressions, motions = random.choice(RESULT_REACTIONS[mood])
                motion = random.choice(motions)
                direction = random.choice(("C", "L", "R"))
                self._model.SetAutoBlinkEnable(False)
                self._model.SetExpression(f"exp_{random.choice(expressions)}")
                self._model.StartMotion(f"mtn_{motion}_{direction}", 0, 3)
            elif mood == "serious":
                self._model.SetAutoBlinkEnable(True)
                self._model.SetExpression("exp_serious01")
                self._model.StartMotion("mtn_serious01_C", 0, 2)
            else:
                self._model.SetAutoBlinkEnable(True)
                self._model.SetExpression("exp_idle01")
                self._model.StartMotion("Idle", 0, 1)
        except Exception as exc:  # noqa: BLE001
            print(f"[Character] 切换表情 {mood} 异常: {exc}")

    def set_action_state(
        self,
        run_blend: float,
        run_phase: float,
        run_vx: float,
        swing_phase: float,
        swing_style: str = "clear",
        closeup_blend: float = 0.0,
        point_anim_time: float = 0.0,
    ) -> None:
        """同步对手当前的跑步步伐、左手抛球与挥拍击球相位。"""
        self._run_blend = max(0.0, min(1.0, run_blend))
        self._run_phase = run_phase
        self._run_vx = run_vx
        self._swing_phase = max(0.0, min(1.0, swing_phase))
        self._swing_style = swing_style
        self._closeup_blend = max(0.0, min(1.0, closeup_blend))
        self._point_anim_time = point_anim_time

    def look_at(self, norm_x: float, norm_y: float) -> None:
        if not self.available or self._model is None:
            return
        nx = max(-1.0, min(1.0, norm_x))
        ny = max(-1.0, min(1.0, norm_y))
        px = self.FBO_W * 0.5 + nx * (self.FBO_H * 0.5)
        py = self.FBO_H * 0.5 - ny * (self.FBO_H * 0.5)
        self._model.Drag(px, py)

    def _apply_sport_pose_overrides(self) -> None:
        """在比赛进行中驱动角色双臂交替摆臂跑步、左手高抛羽毛球发球与高举球拍扣杀/回击动作。"""
        if self._model is None:
            return
        if self._mood == "furious":
            recoil, beat = body_hit_motion(self._point_anim_time)
            model = self._model
            model.SetParameterValue("ParamAngleY", 20 * recoil - 12)
            model.SetParameterValue("ParamAngleZ", 12 * beat)
            model.SetParameterValue("ParamBodyAngleZ", -7 * beat)
            model.SetParameterValue("ParamMouthOpenY", 0.35 + 0.60 * abs(beat))
            for side, swing in (("L", beat), ("R", -beat)):
                model.SetParameterValue(f"ParamBrow{side}Y", -0.95)
                model.SetParameterValue(f"ParamShoulder{side}", 0.55 + 0.40 * swing)
                model.SetParameterValue(f"paramArm{side}_layer", 0.0)
                model.SetParameterValue(f"paramArm{side}01", 17 + 10 * swing)
                model.SetParameterValue(f"paramArm{side}02", 95 + 40 * swing)
            return
        # 特写镜头期间完全保留原生细腻面部表情动作
        sport_w = max(0.0, min(1.0, (0.38 - self._closeup_blend) / 0.38))
        if sport_w <= 0.01:
            return

        m = self._model
        rb = self._run_blend
        rp = self._run_phase
        s1 = math.sin(rp)
        c1 = math.cos(rp)
        b2 = math.sin(rp * 2.0)

        # 1. 基础备战持拍姿态 + 跑步交替摆臂与躯干律动
        lean_z = max(-8.0, min(8.0, -self._run_vx * 2.4)) * rb + 2.8 * s1 * rb
        body_x = 5.8 * s1 * rb
        body_y = -2.2 * rb + 1.8 * b2 * rb
        body_ud = 5.2 * b2 * rb

        arm_r1 = 5.5 + 11.5 * s1 * rb
        arm_r2 = 52.0 + 38.0 * s1 * rb
        arm_r3 = -6.0 + 12.0 * c1 * rb
        sh_r = 0.18 + 0.45 * s1 * rb

        arm_l1 = 4.0 - 12.0 * s1 * rb
        arm_l2 = 34.0 - 42.0 * s1 * rb
        arm_l3 = 10.0 * s1 * rb
        sh_l = 0.10 - 0.45 * s1 * rb

        skirt_sway = 0.78 * s1 * rb
        tail_sway = -(0.68 + 0.32 * abs(s1)) * rb

        sw = self._swing_phase
        arm_r_front_layer = -1.0
        arm_l_front_layer = -1.0
        force_body = False

        # 2A. 发球前持球待发姿态 (左手托住羽毛球, 右手持拍预备)
        if self._swing_style == "serve_ready" and rb < 0.75:
            hold_w = max(0.0, 1.0 - rb * 1.15)
            arm_r_front_layer = 0.0
            arm_l_front_layer = 0.0
            arm_l1 = arm_l1 * rb + 10.0 * hold_w
            arm_l2 = arm_l2 * rb + 64.0 * hold_w
            arm_l3 = arm_l3 * rb + 18.0 * hold_w
            sh_l = sh_l * rb + 0.28 * hold_w
            arm_r1 = arm_r1 * rb + 7.0 * hold_w
            arm_r2 = arm_r2 * rb + 56.0 * hold_w
            arm_r3 = arm_r3 * rb - 4.0 * hold_w
            sh_r = sh_r * rb + 0.22 * hold_w

        # 2B. 左手高抛发球 + 跃起过顶挥拍击球动作 (serve) vs 常规扣杀/高远球挥拍 (smash / clear)
        elif sw > 0.005:
            u = 1.0 - sw  # 0.0 -> 1.0
            arm_r_front_layer = 0.0
            force_body = True

            if self._swing_style == "serve":
                arm_l_front_layer = 0.0
                if u < 0.22:
                    # 阶段1: 屈膝蓄力 + 左手向上高高抛球 (Toss Release)
                    k = u / 0.22
                    ease_toss = math.sin(k * math.pi * 0.5)
                    dip = math.sin(k * math.pi)
                    sw_l1 = 10.0 + 18.0 * ease_toss
                    sw_l2 = 64.0 - 14.0 * dip + 82.0 * ease_toss
                    sw_l3 = 14.0 + 15.0 * ease_toss
                    sw_shl = 0.28 + 0.65 * ease_toss

                    sw_r1 = 7.0 + 10.0 * ease_toss
                    sw_r2 = 56.0 + 48.0 * ease_toss
                    sw_r3 = -4.0 + 16.0 * ease_toss
                    sw_shr = 0.22 + 0.38 * ease_toss

                    sw_bx = -3.5 * ease_toss
                    sw_by = -2.8 * dip + 3.5 * ease_toss
                    sw_bz = -2.2 * ease_toss
                    sw_ud = -4.5 * dip + 5.0 * ease_toss
                    sw_w = min(1.0, u / 0.08)
                elif u < 0.54:
                    # 阶段2: 球在空中升至最高点 -> 左手指天随挥 + 右臂过顶大幅引拍蓄力 (High Toss & Overhead Windup)
                    k = (u - 0.22) / 0.32
                    ease_cock = math.sin(k * math.pi * 0.5)
                    sw_l1 = 28.0 - 6.0 * k
                    sw_l2 = 146.0 - 26.0 * k
                    sw_l3 = 29.0 * (1.0 - 0.35 * k)
                    sw_shl = 0.93 - 0.25 * k

                    sw_r1 = 17.0 + 7.0 * ease_cock
                    sw_r2 = 104.0 + 56.0 * ease_cock
                    sw_r3 = 12.0 + 14.0 * ease_cock
                    sw_shr = 0.60 + 0.35 * ease_cock

                    sw_bx = -3.5 - 5.0 * ease_cock
                    sw_by = 3.5 + 3.2 * ease_cock
                    sw_bz = -2.2 - 2.6 * ease_cock
                    sw_ud = 5.0 + 3.0 * ease_cock
                    sw_w = 1.0
                elif u < 0.74:
                    # 阶段3: 跃起鞭打挥拍击中空中下落的球 (u=0.66 为精确击球点)
                    k = (u - 0.54) / 0.20
                    ease = 1.0 - (1.0 - k) ** 2
                    sw_l1 = 22.0 - 17.0 * ease
                    sw_l2 = 120.0 - 90.0 * ease
                    sw_l3 = 19.0 * (1.0 - ease)
                    sw_shl = 0.68 - 0.58 * ease

                    sw_r1 = 24.0 - 34.0 * ease
                    sw_r2 = 160.0 - 138.0 * ease
                    sw_r3 = 26.0 - 52.0 * ease
                    sw_shr = 0.95 - 1.20 * ease

                    sw_bx = -8.5 + 17.0 * ease
                    sw_by = 6.7 - 14.2 * ease
                    sw_bz = -4.8 + 9.8 * ease
                    sw_ud = 8.0 - 12.5 * ease
                    sw_w = 1.0
                else:
                    # 阶段4: 击球后顺势收拍落地回位 (Follow-through)
                    k = (u - 0.74) / 0.26
                    rem = 1.0 - k
                    sw_l1 = 5.0 * rem + 4.0 * k
                    sw_l2 = 30.0 * rem + 34.0 * k
                    sw_l3 = 0.0
                    sw_shl = 0.10

                    sw_r1 = -10.0 * rem + 5.5 * k
                    sw_r2 = 22.0 * rem + 52.0 * k
                    sw_r3 = -26.0 * rem - 6.0 * k
                    sw_shr = -0.25 * rem + 0.18 * k

                    sw_bx = 8.5 * rem
                    sw_by = -7.5 * rem
                    sw_bz = 5.0 * rem
                    sw_ud = -4.5 * rem
                    sw_w = rem

                arm_l3 = arm_l3 * (1.0 - sw_w) + sw_l3 * sw_w
                sh_l = sh_l * (1.0 - sw_w) + sw_shl * sw_w
                body_ud = body_ud * (1.0 - sw_w) + sw_ud * sw_w
            else:
                peak_elbow = 164.0 if self._swing_style == "smash" else 142.0
                peak_sh_ang = 23.0
                if u < 0.30:
                    k = math.sin((u / 0.30) * (math.pi * 0.5))
                    sw_r1 = 5.5 + (peak_sh_ang - 5.5) * k
                    sw_r2 = 52.0 + (peak_elbow - 52.0) * k
                    sw_r3 = 22.0 * k
                    sw_l1 = 14.0 * k
                    sw_l2 = 34.0 + 40.0 * k
                    sw_bx = -8.0 * k
                    sw_by = 4.8 * k
                    sw_bz = -4.2 * k
                    sw_shr = 0.90 * k
                    sw_w = min(1.0, u / 0.12)
                elif u < 0.66:
                    k = (u - 0.30) / 0.36
                    ease = 1.0 - (1.0 - k) ** 2
                    sw_r1 = peak_sh_ang + (-10.0 - peak_sh_ang) * ease
                    sw_r2 = peak_elbow + (18.0 - peak_elbow) * ease
                    sw_r3 = 22.0 - 48.0 * ease
                    sw_l1 = 14.0 * (1.0 - 0.7 * ease)
                    sw_l2 = 74.0 - 46.0 * ease
                    sw_bx = -8.0 + 16.5 * ease
                    sw_by = 4.8 - 12.5 * ease
                    sw_bz = -4.2 + 9.2 * ease
                    sw_shr = 0.90 - 1.15 * ease
                    sw_w = 1.0
                else:
                    k = (u - 0.66) / 0.34
                    rem = 1.0 - k
                    sw_r1 = -10.0 * rem + 5.5 * k
                    sw_r2 = 18.0 * rem + 52.0 * k
                    sw_r3 = -26.0 * rem - 6.0 * k
                    sw_l1 = 4.2
                    sw_l2 = 28.0 * rem + 34.0 * k
                    sw_bx = 8.5 * rem
                    sw_by = -7.7 * rem
                    sw_bz = 5.0 * rem
                    sw_shr = -0.25 * rem
                    sw_w = rem

            arm_r1 = arm_r1 * (1.0 - sw_w) + sw_r1 * sw_w
            arm_r2 = arm_r2 * (1.0 - sw_w) + sw_r2 * sw_w
            arm_r3 = arm_r3 * (1.0 - sw_w) + sw_r3 * sw_w
            arm_l1 = arm_l1 * (1.0 - sw_w) + sw_l1 * sw_w
            arm_l2 = arm_l2 * (1.0 - sw_w) + sw_l2 * sw_w
            body_x = body_x * (1.0 - sw_w) + sw_bx * sw_w
            body_y = body_y * (1.0 - sw_w) + sw_by * sw_w
            lean_z = lean_z * (1.0 - sw_w) + sw_bz * sw_w
            sh_r = sh_r * (1.0 - sw_w) + sw_shr * sw_w
            skirt_sway += 0.55 * math.sin(u * math.pi * 2.0) * sw_w
            tail_sway -= 0.65 * math.sin(u * math.pi * 2.0) * sw_w

        try:
            m.SetParameterValue("paramArmR_layer", arm_r_front_layer, sport_w)
            m.SetParameterValue("paramArmR01", max(-30.0, min(30.0, arm_r1)), sport_w)
            m.SetParameterValue("paramArmR02", max(-180.0, min(180.0, arm_r2)), sport_w)
            m.SetParameterValue("paramArmR03", max(-30.0, min(30.0, arm_r3)), sport_w)
            m.SetParameterValue("ParamShoulderR", max(-1.0, min(1.0, sh_r)), sport_w)

            m.SetParameterValue("paramArmL_layer", arm_l_front_layer, sport_w)
            m.SetParameterValue("paramArmL01", max(-30.0, min(30.0, arm_l1)), sport_w)
            m.SetParameterValue("paramArmL02", max(-180.0, min(180.0, arm_l2)), sport_w)
            m.SetParameterValue("paramArmL03", max(-30.0, min(30.0, arm_l3)), sport_w)
            m.SetParameterValue("ParamShoulderL", max(-1.0, min(1.0, sh_l)), sport_w)

            if rb > 0.01 or force_body:
                w_body = sport_w * min(1.0, max(rb, 1.0 if force_body else 0.0))
                m.SetParameterValue("ParamBodyAngleX", max(-10.0, min(10.0, body_x)), w_body)
                m.SetParameterValue("ParamBodyAngleY", max(-10.0, min(10.0, body_y)), w_body)
                m.SetParameterValue("ParamBodyAngleZ", max(-10.0, min(10.0, lean_z)), w_body)
                m.SetParameterValue("ParamBodyAngleupdown", max(-10.0, min(10.0, body_ud)), w_body)
                m.SetParameterValue("Param31", max(-1.0, min(1.0, skirt_sway)), w_body)
                m.SetParameterValue("Param33", max(-1.0, min(1.0, -skirt_sway * 0.85)), w_body)
                m.SetParameterValue("Param7", max(-1.0, min(1.0, tail_sway)), w_body)
                m.SetParameterValue("Param13", max(-1.0, min(1.0, tail_sway * 0.8)), w_body)
        except Exception:  # noqa: BLE001
            pass

    def update_fbo(self, main_viewport: Tuple[int, int, int, int], paused: bool = False) -> Optional[int]:
        """更新角色动画并叠加跑步/抛球发球/挥拍骨骼姿态, 渲染至离屏透明纹理。"""
        if not self.available or self._model is None or self._fbo is None or self._tex is None:
            return None

        if paused and self._frame_ready:
            return self._tex

        if self._model.IsMotionFinished():
            if self._mood == "idle":
                self._model.StartMotion("Idle", random.randint(0, 2), 1)
            elif self._mood in ("angry", "taunt"):
                self.set_mood(self._mood, force_restart=True)

        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
        glViewport(0, 0, self.FBO_W, self.FBO_H)
        glClearColor(0.0, 0.0, 0.0, 0.0)
        glClear(GL_COLOR_BUFFER_BIT)

        self._model.Update()
        self._apply_sport_pose_overrides()
        self._model.Draw()
        self._frame_ready = True

        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        self._restore_fixed_pipeline_gl()
        glViewport(*main_viewport)
        glClearColor(0.83, 0.81, 0.77, 1.0)
        return self._tex

    @staticmethod
    def _restore_fixed_pipeline_gl() -> None:
        glUseProgram(0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def cleanup_gl(self) -> None:
        self.available = False
        self._model = None
        if self._fbo is not None:
            try:
                glDeleteFramebuffers(1, [self._fbo])
            except Exception:  # noqa: BLE001
                pass
            self._fbo = None
        if self._tex is not None:
            try:
                glDeleteTextures([self._tex])
            except Exception:  # noqa: BLE001
                pass
            self._tex = None

        if self._gl_initialized:
            try:
                l2d.glRelease()
                # Cubism 5.1 can leave INVALID_VALUE after releasing shared shaders.
                # Consume the SDK status here before returning to PyOpenGL.
                status = glGetError()
                if status not in (GL_NO_ERROR, GL_INVALID_VALUE):
                    print(f"[Character] Live2D 释放着色器时报告 OpenGL 错误 {status:#x}")
            except Exception:  # noqa: BLE001
                pass
            self._gl_initialized = False

    def shutdown(self) -> None:
        self.cleanup_gl()
