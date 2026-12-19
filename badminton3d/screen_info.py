"""显示器选择、Retina 视口、帧率与物理尺寸检测。"""
import ctypes
import ctypes.util
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional


def _pygame_sdl():
    import pygame
    if sys.platform.startswith("win"):
        # pygame 的 Windows wheel 把 SDL2.dll 放在 pygame 包目录内，而 Python 3.8+
        # 不再从当前目录搜索普通 DLL，直接 CDLL("SDL2.dll") 可能失败。
        dll = Path(pygame.__file__).resolve().with_name("SDL2.dll")
        if dll.exists():
            return ctypes.CDLL(str(dll))
        return ctypes.CDLL("SDL2.dll")
    return ctypes.CDLL(pygame.display.__file__)


def _core_graphics():
    lib = ctypes.util.find_library("CoreGraphics") or "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
    return ctypes.CDLL(lib)


def _macos_display_id(cg, sdl, index):
    """用桌面坐标匹配 SDL 和 CoreGraphics，避免依赖枚举顺序或分辨率。"""
    class CGPoint(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

    bounds = (ctypes.c_int * 4)()
    if sdl.SDL_GetDisplayBounds(index, ctypes.byref(bounds)) != 0:
        return None
    x, y, w, h = bounds
    display_id, count = ctypes.c_uint32(), ctypes.c_uint32()
    uint_ptr = ctypes.POINTER(ctypes.c_uint32)
    cg.CGGetDisplaysWithPoint.argtypes = [CGPoint, ctypes.c_uint32, uint_ptr, uint_ptr]
    status = cg.CGGetDisplaysWithPoint(CGPoint(x + w / 2, y + h / 2), 1,
                                      ctypes.byref(display_id), ctypes.byref(count))
    return display_id.value if status == 0 and count.value else None


def builtin_display_index() -> Optional[int]:
    """返回启用中的 Mac 内屏在 SDL 中的索引。合盖或没有内屏时保留默认显示器。"""
    if sys.platform != "darwin":
        return None
    try:
        cg, sdl = _core_graphics(), _pygame_sdl()
        cg.CGDisplayIsBuiltin.argtypes = [ctypes.c_uint32]
        for index in range(sdl.SDL_GetNumVideoDisplays()):
            display_id = _macos_display_id(cg, sdl, index)
            if display_id is not None and cg.CGDisplayIsBuiltin(display_id):
                return index
    except (AttributeError, OSError):
        pass
    return None


def _cocoa_drawable_metrics(window_size):
    """Pygame's SDL window lacks ALLOW_HIGHDPI. Opt the NSOpenGL view in and
    measure that same view in backing pixels (also when moving between screens).
    """
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ptr
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ptr

    def send(obj, selector, result, types=(), args=()):
        msg = ctypes.CFUNCTYPE(result, ptr, ptr, *types)(("objc_msgSend", objc))
        return msg(obj, objc.sel_registerName(selector), *args)

    context = send(objc.objc_getClass(b"NSOpenGLContext"), b"currentContext", ptr)
    view = send(context, b"view", ptr)
    if not view:
        return None
    if not send(view, b"wantsBestResolutionOpenGLSurface", ctypes.c_bool):
        send(view, b"setWantsBestResolutionOpenGLSurface:", None, (ctypes.c_bool,), (True,))
    send(context, b"update", None)

    class NSSize(ctypes.Structure):
        _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

    backing = send(view, b"convertSizeToBacking:", NSSize, (NSSize,), (NSSize(*window_size),))
    top = 0.0
    screen = send(send(view, b"window", ptr), b"screen", ptr)
    insets = objc.sel_registerName(b"safeAreaInsets")
    if screen and send(screen, b"respondsToSelector:", ctypes.c_bool, (ptr,), (insets,)):
        class NSEdgeInsets(ctypes.Structure):
            _fields_ = [(edge, ctypes.c_double) for edge in ("top", "left", "bottom", "right")]

        # x86_64（包括 Rosetta）通过 stret 返回超过 16 字节的结构体。
        symbol = "objc_msgSend_stret" if platform.machine() == "x86_64" else "objc_msgSend"
        get_insets = ctypes.CFUNCTYPE(NSEdgeInsets, ptr, ptr)((symbol, objc))
        top = get_insets(screen, insets).top
    return (round(backing.width), round(backing.height)), top


def drawable_metrics(window_size):
    """返回完整 OpenGL 像素尺寸和顶部遮挡高度（逻辑点，仅供 UI 避让）。"""
    try:
        if sys.platform == "darwin":
            metrics = _cocoa_drawable_metrics(window_size)
            if metrics and min(metrics[0]) > 0:
                return metrics
        sdl = _pygame_sdl()
        sdl.SDL_GL_GetCurrentWindow.restype = ctypes.c_void_p
        window = sdl.SDL_GL_GetCurrentWindow()
        if window:
            w, h = ctypes.c_int(), ctypes.c_int()
            sdl.SDL_GL_GetDrawableSize(ctypes.c_void_p(window), ctypes.byref(w), ctypes.byref(h))
            if w.value > 0 and h.value > 0:
                return (w.value, h.value), 0.0
    except (AttributeError, OSError):
        pass
    return None, 0.0


def configure_frame_limit(fps_limit: int, display_index: int = 0) -> int:
    """返回需要软件限帧的帧率。垂直同步生效时由交换缓冲区控制节奏。"""
    import pygame

    try:
        # 使用创建当前 OpenGL 窗口的同一个 SDL 实例。
        sdl = _pygame_sdl()
        sdl.SDL_GL_SetSwapInterval(int(fps_limit == 0))
        if fps_limit > 0 or sdl.SDL_GL_GetSwapInterval() != 0:
            return fps_limit

        class SDLDisplayMode(ctypes.Structure):
            _fields_ = [("format", ctypes.c_uint32), ("w", ctypes.c_int), ("h", ctypes.c_int),
                        ("refresh_rate", ctypes.c_int), ("driverdata", ctypes.c_void_p)]

        mode = SDLDisplayMode()
        if sdl.SDL_GetCurrentDisplayMode(display_index, ctypes.byref(mode)) == 0:
            return max(0, mode.refresh_rate)
    except (OSError, ImportError, AttributeError, pygame.error):
        pass
    return fps_limit


def _macos(display_index):
    cg = _core_graphics()

    class CGSize(ctypes.Structure):
        _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

    cg.CGMainDisplayID.restype = ctypes.c_uint32
    cg.CGDisplayScreenSize.restype = CGSize
    cg.CGDisplayScreenSize.argtypes = [ctypes.c_uint32]
    display_id = _macos_display_id(cg, _pygame_sdl(), display_index) if display_index is not None else None
    s = cg.CGDisplayScreenSize(display_id or cg.CGMainDisplayID())
    return s.width / 10.0, s.height / 10.0, "macOS CoreGraphics"


def _windows():
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
    hdc = user32.GetDC(0)
    try:
        w_mm = gdi32.GetDeviceCaps(hdc, 4)   # HORZSIZE
        h_mm = gdi32.GetDeviceCaps(hdc, 6)   # VERTSIZE
    finally:
        user32.ReleaseDC(0, hdc)
    return w_mm / 10.0, h_mm / 10.0, "Windows GDI"


def _linux():
    out = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=2).stdout
    best = None
    for line in out.splitlines():
        if " connected" not in line:
            continue
        m = re.search(r"(\d+)mm x (\d+)mm", line)
        if m:
            cand = (int(m.group(1)) / 10.0, int(m.group(2)) / 10.0, "xrandr")
            if " primary" in line:
                return cand
            best = best or cand
    return best


def detect_physical_size_cm(display_index: Optional[int] = None):
    try:
        if sys.platform == "darwin":
            r = _macos(display_index)
        elif sys.platform.startswith("win"):
            r = _windows()
        else:
            r = _linux()
    except Exception as e:  # noqa: BLE001
        print(f"[screen] 自动检测失败: {e}")
        return None
    if not r:
        return None
    w, h, src = r
    diag_in = (w * w + h * h) ** 0.5 / 2.54
    if not (7.0 <= diag_in <= 120.0) or w <= h * 0.5:
        print(f"[screen] 检测值不可信 ({w:.1f}x{h:.1f}cm), 忽略")
        return None
    return w, h, src
