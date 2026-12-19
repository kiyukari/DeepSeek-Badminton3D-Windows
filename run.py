#!/usr/bin/env python3
"""启动入口: 直接运行 `python3 run.py` 即可全屏启动裸眼3D羽毛球场。

若当前不是项目的 .venv 虚拟环境且缺少依赖, 将自动切换至 .venv/bin/python 运行。
参数说明可查看: `python3 run.py --help`
"""
import os
from pathlib import Path
import sys


def _ensure_venv() -> None:
    root = Path(__file__).resolve().parent
    yolo_cfg = root / ".yolo_config"
    yolo_cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg))

    venv_dir = root / ".venv"
    venv_py = (
        venv_dir / "Scripts" / "python.exe"
        if sys.platform.startswith("win")
        else venv_dir / "bin" / "python"
    )
    if not venv_py.exists():
        return
    try:
        import OpenGL  # noqa: F401
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError:
        if Path(sys.prefix).resolve() != venv_dir.resolve():
            os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    _ensure_venv()
    from badminton3d.app import main

    main()
