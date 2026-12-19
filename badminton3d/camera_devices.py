"""跨平台系统摄像头枚举 (严格对齐 OpenCV 底层索引排序规则并获取真实设备名称)。"""
import ctypes
import ctypes.util
from dataclasses import dataclass
from functools import cmp_to_key
from pathlib import Path
import re
import sys
from typing import List, Tuple

import cv2

DEFAULT_CAPTURE_SIZE = (640, 480)
COMMON_CAPTURE_SIZES = (DEFAULT_CAPTURE_SIZE, (800, 600), (1024, 768), (1280, 960),
                        (640, 360), (960, 540), (1280, 720), (1920, 1080), (3840, 2160))


@dataclass
class CameraInfo:
    index: int
    name: str
    uid: str = ""
    resolutions: Tuple[Tuple[int, int], ...] = ()
    is_builtin: bool = False
    suspended: bool = False

    @property
    def display_label(self) -> str:
        return f"[{self.index}] {self.name}"


def _list_macos_avfoundation() -> List[CameraInfo]:
    """通过 AVFoundation 枚举视频输入设备, 并严格复刻 OpenCV cap_avfoundation_mac.mm 的排序逻辑。

    OpenCV 在 CvCaptureCAM::startCaptureDevice(int) 中会将 AVMediaTypeVideo 与 AVMediaTypeMuxed
    合并后按 `[d1.uniqueID compare: d2.uniqueID]` 升序排列再取下标, 而非直接使用 devicesWithMediaType:
    返回的动态顺序 (后者会把最近活跃或内置相机排在前面, 导致与 OpenCV 索引顺序相反)。
    """
    objc_path = ctypes.util.find_library("objc") or "/usr/lib/libobjc.dylib"
    objc = ctypes.CDLL(objc_path)
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    cm = ctypes.CDLL("/System/Library/Frameworks/CoreMedia.framework/CoreMedia")
    class Dimensions(ctypes.Structure):
        _fields_ = [("width", ctypes.c_int32), ("height", ctypes.c_int32)]
    cm.CMVideoFormatDescriptionGetDimensions.argtypes = [ctypes.c_void_p]
    cm.CMVideoFormatDescriptionGetDimensions.restype = Dimensions

    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    msg0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg1_ptr = ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    )(("objc_msgSend", objc))
    msg1_idx = ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong
    )(("objc_msgSend", objc))
    msg0_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg0_int32 = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg0_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg0_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    msg1_cmp = ctypes.CFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    )(("objc_msgSend", objc))

    ns_string = objc.objc_getClass(b"NSString")
    sel_str = objc.sel_registerName(b"stringWithUTF8String:")
    sel_cmp = objc.sel_registerName(b"compare:")
    media_video = msg1_ptr(ns_string, sel_str, b"vide")
    media_muxed = msg1_ptr(ns_string, sel_str, b"muxx")

    av_dev_cls = objc.objc_getClass(b"AVCaptureDevice")
    sel_devs = objc.sel_registerName(b"devicesWithMediaType:")
    sel_count = objc.sel_registerName(b"count")
    sel_obj = objc.sel_registerName(b"objectAtIndex:")
    sel_name = objc.sel_registerName(b"localizedName")
    sel_uid = objc.sel_registerName(b"uniqueID")
    sel_utf8 = objc.sel_registerName(b"UTF8String")
    sel_formats = objc.sel_registerName(b"formats")
    sel_description = objc.sel_registerName(b"formatDescription")
    sel_transport = objc.sel_registerName(b"transportType")
    sel_suspended = objc.sel_registerName(b"isSuspended")
    # Studio Display 也可能报告 BuiltInWideAngleCamera，按硬件连接方式区分。
    builtin_transport = int.from_bytes(b"bltn", "big")  # kIOAudioDeviceTransportTypeBuiltIn

    raw_items = []
    seen_uids = set()

    for mtype in (media_video, media_muxed):
        arr = msg1_ptr(av_dev_cls, sel_devs, mtype)
        if not arr:
            continue
        count = msg0_ulong(arr, sel_count)
        for i in range(count):
            dev = msg1_idx(arr, sel_obj, i)
            if not dev:
                continue
            uid_ns = msg0(dev, sel_uid)
            uid_raw = msg0_cstr(uid_ns, sel_utf8) if uid_ns else None
            uid = uid_raw.decode("utf-8", "replace") if uid_raw else f"dev_{len(raw_items)}"
            if uid in seen_uids:
                continue
            seen_uids.add(uid)

            name_ns = msg0(dev, sel_name)
            name_raw = msg0_cstr(name_ns, sel_utf8) if name_ns else None
            name = (
                name_raw.decode("utf-8", "replace").strip()
                if name_raw
                else f"摄像头 {len(raw_items)}"
            )
            sizes = set()
            formats = msg0(dev, sel_formats)
            for j in range(msg0_ulong(formats, sel_count)):
                fmt = msg1_idx(formats, sel_obj, j)
                desc = msg0(fmt, sel_description)
                if desc:
                    d = cm.CMVideoFormatDescriptionGetDimensions(desc)
                    if d.width > 0 and d.height > 0:
                        sizes.add((d.width, d.height))
            builtin = msg0_int32(dev, sel_transport) == builtin_transport
            suspended = msg0_bool(dev, sel_suspended)
            raw_items.append((uid_ns, uid, name, tuple(sorted(sizes)), builtin, suspended))

    def _ns_uid_cmp(a, b) -> int:
        if a[0] and b[0]:
            return int(msg1_cmp(a[0], sel_cmp, b[0]))
        return -1 if a[1] < b[1] else (1 if a[1] > b[1] else 0)

    raw_items.sort(key=cmp_to_key(_ns_uid_cmp))

    return [
        CameraInfo(index=idx, name=name, uid=uid, resolutions=sizes, is_builtin=builtin, suspended=suspended)
        for idx, (_, uid, name, sizes, builtin, suspended) in enumerate(raw_items)
    ]


def _list_linux_v4l2() -> List[CameraInfo]:
    cams: List[CameraInfo] = []
    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.exists():
        return cams
    for entry in sorted(v4l_root.glob("video*")):
        m = re.match(r"video(\d+)$", entry.name)
        if not m:
            continue
        idx = int(m.group(1))
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2 if hasattr(cv2, "CAP_V4L2") else cv2.CAP_ANY)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            continue
        cap.release()
        name_file = entry / "name"
        try:
            name = name_file.read_text("utf-8").strip()
        except OSError:
            name = f"Video {idx}"
        cams.append(CameraInfo(index=idx, name=name, uid=entry.name))
    return cams


def _list_opencv_probe(max_probe: int = 5) -> List[CameraInfo]:
    cams: List[CameraInfo] = []
    backend = cv2.CAP_DSHOW if (sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW")) else cv2.CAP_ANY
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx, backend)
        if cap is not None and cap.isOpened():
            cams.append(CameraInfo(index=idx, name=f"系统摄像头 {idx}", uid=f"cam_{idx}"))
            cap.release()
        else:
            if cap is not None:
                cap.release()
            if idx > 0 and not cams:
                break
    return cams


def list_cameras() -> List[CameraInfo]:
    """返回当前系统可用的全部摄像头列表; 若未检测到任何设备则保底返回默认索引 0。"""
    try:
        if sys.platform == "darwin":
            cams = _list_macos_avfoundation()
            if cams:
                return cams
        elif sys.platform.startswith("linux"):
            cams = _list_linux_v4l2()
            if cams:
                return cams
        else:
            cams = _list_opencv_probe()
            if cams:
                return cams
    except Exception as exc:  # noqa: BLE001
        print(f"[Camera] 枚举摄像头列表异常, 回退探测: {exc}")

    fallback = _list_opencv_probe(max_probe=4)
    if fallback:
        return fallback
    return [CameraInfo(index=0, name="默认摄像头 (0)", uid="default_0")]
