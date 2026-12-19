"""可持久化的用户设置 (保存在项目根目录 settings.json)、字体查找与对手模型角色名解析。"""
import glob
import json
import os
from tempfile import NamedTemporaryFile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "settings.json"
DEFAULT_POSE_MODEL = ROOT / "models" / "yolo11n-pose.pt"
DEFAULT_MODEL = DEFAULT_POSE_MODEL
LIVE2D_ZIP_PATH = ROOT / "003_halloween_01.zip"
LIVE2D_DIR = ROOT / "assets" / "003_halloween_01"
LIVE2D_MODEL_JSON = LIVE2D_DIR / "003_halloween_01.model3.json"
VRM_MODEL_PATH = ROOT / "assets" / "deepseek-chan" / "DeepSeek-chan.vrm"
YOLO_CFG_DIR = ROOT / ".yolo_config"

# 模型编号到角色姓名的标准映射表 (003_halloween_01 -> 要乐奈)
MODEL_CHARACTER_NAMES: Dict[str, str] = {
    "001": "高松灯",
    "002": "千早爱音",
    "003": "要乐奈",
    "004": "长崎素世",
    "005": "椎名立希",
    "006": "丰川祥子",
    "007": "若叶睦",
    "008": "八幡海铃",
    "009": "祐天寺若麦",
    "010": "三角初华",
}


def resolve_opponent_name(model_json: Path = LIVE2D_MODEL_JSON) -> str:
    """从对手模型配置文件或模型编号解析角色名 (默认 003_halloween_01 -> 要乐奈)。"""
    try:
        if model_json.exists():
            data = json.loads(model_json.read_text("utf-8"))
            for key in ("CharacterName", "Name", "character_name", "name"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    except Exception:  # noqa: BLE001
        pass

    stem = model_json.stem.split(".")[0]
    prefix = stem.split("_")[0]
    if prefix in MODEL_CHARACTER_NAMES:
        return MODEL_CHARACTER_NAMES[prefix]
    if stem in MODEL_CHARACTER_NAMES:
        return MODEL_CHARACTER_NAMES[stem]
    return "要乐奈"


OPPONENT_NAMES = {"deepseek-chan": VRM_MODEL_PATH.stem, "rana": resolve_opponent_name()}


def find_cjk_font_path() -> Optional[str]:
    """优先查找系统高清晰度无衬线中文字体 (macOS PingFang / Hiragino -> Windows 微软雅黑 -> Linux Noto)。"""
    candidates: List[str] = [
        "/System/Library/Fonts/PingFang.ttc",
    ]
    # macOS 15+ 将 PingFang.ttc 移至 MobileAsset 目录
    candidates.extend(
        sorted(glob.glob("/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"))
    )
    candidates.extend(
        [
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
    )
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return None


# Adjustable player reach in metres, in display order.
HIT_RANGE_LIMITS = {
    "hit_reach_front_m": (0.0, 6.70),
    "hit_reach_back_m": (0.0, 6.70),
    "hit_reach_x_m": (0.0, 5.18),
    "hit_min_y_m": (0.0, 6.0),
    "hit_max_y_m": (0.0, 6.0),
}


@dataclass
class Settings:
    camera_index: int = 0              # 当前选中的摄像头索引
    camera_uid: str = ""               # 当前选中摄像头的硬件唯一标识
    racket_color_data: Optional[Dict] = None
    rim_color_bgr: Optional[Tuple[int, int, int]] = None
    capture_size: Tuple[int, int] = (640, 480)
    eye_distance_cm: float = 50.0      # 基准人眼-屏幕距离 Z (cm, 默认50cm)
    camera_hfov_deg: float = 65.0      # 摄像头水平视场角 (度)
    camera_offset_cm: float = 0.8      # 摄像头镜头中心高出屏幕可视区上沿的距离 (cm)
    smoothing: float = 0.45            # 0=最灵敏 1=最平滑
    view_scale: float = 1.75           # 视窗视野倍率
    parallax_scale: float = 3.2        # 空间视差倍率
    swing_sensitivity: float = 1.0     # 挥拍力度灵敏度倍率 (0.5 ~ 2.2)
    move_sensitivity: float = 1.0      # 玩家身体前后左右球场移动灵敏度 (0.5 ~ 2.0)
    hit_reach_front_m: float = 2.16
    hit_reach_back_m: float = 1.44
    hit_reach_x_m: float = 1.90
    hit_min_y_m: float = 0.14
    hit_max_y_m: float = 2.55
    manual_screen_w_cm: Optional[float] = None
    manual_screen_h_cm: Optional[float] = None
    calib_x_cm: float = 0.0
    calib_y_cm: float = 0.0
    calib_z_cm: float = 50.0           # 校准时的基准人距 (cm), 用于前后移动解算
    show_debug: bool = False           # 默认不展开左下调试视窗
    show_panel: bool = False           # 默认不展开右上调试参数面板
    fps_limit: int = 0                  # 0 跟随显示器刷新率
    opponent_id: str = "deepseek-chan"
    highlight_hittable_shuttle: bool = True

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            data = json.loads(SETTINGS_PATH.read_text("utf-8"))
            if not isinstance(data, dict):
                return s
            legacy = data.get("racket_color_data")
            if "rim_color_bgr" not in data and isinstance(legacy, dict):
                rgb = legacy.get("rgb_swatch")
                if isinstance(rgb, list):
                    data["rim_color_bgr"] = rgb[::-1]
            names = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
        for key, (low, high) in HIT_RANGE_LIMITS.items():
            value = getattr(s, key)
            if type(value) not in (int, float) or not low <= value <= high:
                setattr(s, key, getattr(cls, key))
        if s.hit_min_y_m > s.hit_max_y_m:
            s.hit_min_y_m, s.hit_max_y_m = cls.hit_min_y_m, cls.hit_max_y_m
        color = s.rim_color_bgr
        s.rim_color_bgr = (tuple(color) if isinstance(color, (list, tuple)) and len(color) == 3
                           and all(type(v) is int and 0 <= v <= 255 for v in color) else None)
        size = s.capture_size
        s.capture_size = (tuple(size) if isinstance(size, (list, tuple)) and len(size) == 2
                          and all(type(v) is int and v > 0 for v in size) else cls.capture_size)
        if type(s.camera_index) is not int or s.camera_index < 0:
            s.camera_index = 0
            s.rim_color_bgr = None
        # 每次启动默认收起调试界面，运行中通过快捷键展开。
        s.show_debug = False
        s.show_panel = False
        if type(s.fps_limit) is not int or s.fps_limit < 0:
            s.fps_limit = cls.fps_limit
        if type(s.highlight_hittable_shuttle) is not bool:
            s.highlight_hittable_shuttle = cls.highlight_hittable_shuttle
        if not isinstance(s.opponent_id, str) or s.opponent_id not in OPPONENT_NAMES:
            s.opponent_id = cls.opponent_id
        return s

    def save(self) -> bool:
        tmp_path = None
        try:
            with NamedTemporaryFile("w", dir=SETTINGS_PATH.parent, encoding="utf-8", delete=False) as f:
                tmp_path = Path(f.name)
                json.dump(asdict(self), f, indent=2, ensure_ascii=False)
            tmp_path.replace(SETTINGS_PATH)
            return True
        except OSError as e:
            print(f"[settings] 保存失败: {e}")
            return False
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
