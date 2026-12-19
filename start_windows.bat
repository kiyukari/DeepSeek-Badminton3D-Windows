@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "DEPS_MARK=%VENV_DIR%\.deps_ok"

rem 国内网络较慢时，可取消下一行注释，让 pip 走清华镜像下载依赖：
rem set "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple"

echo ============================================
echo  DeepSeek-Badminton3D - Windows 一键启动
echo ============================================

rem 1) 选择 64 位 Python 3.11+（live2d-py 1.x 仅提供 Python 3.11 及以上的轮子）
set "PY_CMD="
py -3.11 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.11"
if not defined PY_CMD py -3.12 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.12"
if not defined PY_CMD python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) and sys.maxsize > 2**32 else 1)" >nul 2>nul && set "PY_CMD=python"
if not defined PY_CMD (
    echo [错误] 未找到 64 位 Python 3.11 或更高版本。
    echo        请先从 https://www.python.org/downloads/ 安装 Python 3.11 或 3.12，
    echo        安装时勾选 "Add python.exe to PATH"，然后重新双击本脚本。
    pause
    exit /b 1
)

rem 2) 创建虚拟环境
if not exist "%VENV_PY%" (
    echo [1/3] 创建虚拟环境 .venv ...
    %PY_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败。
        pause
        exit /b 1
    )
)

rem 3) 安装依赖（仅首次，标记文件可避免重复安装）
if not exist "%DEPS_MARK%" (
    echo [2/3] 安装依赖，首次运行需要下载 PyTorch 等组件，耗时取决于网速 ...
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络后重新双击本脚本。
        pause
        exit /b 1
    )
    > "%DEPS_MARK%" echo ok
)

echo [3/3] 启动游戏 ...
"%VENV_PY%" "%~dp0run.py" %*
if errorlevel 1 (
    echo.
    echo [提示] 游戏异常退出，请把上面的错误信息反馈给开发者。
    pause
)
endlocal
