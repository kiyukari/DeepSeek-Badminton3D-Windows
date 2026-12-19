"""裸眼3D 第一人称羽毛球场 (Head-Coupled Perspective)."""
import os
from pathlib import Path

_yolo_cfg = Path(__file__).resolve().parent.parent / ".yolo_config"
_yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_yolo_cfg))
