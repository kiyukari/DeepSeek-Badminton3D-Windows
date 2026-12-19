"""开局前球拍颜色录入与超高速颜色识别追踪器 (HSV + CIE Lab 融合, 单帧耗时 ~1ms)。"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def preview_scale(image: np.ndarray) -> float:
    h, w = image.shape[:2]
    return min(w / 640.0, h / 480.0)


def _describe_hsv_color(h: float, s: float, v: float, is_chromatic: bool) -> str:
    """根据 HSV 中心值生成直观中文颜色名称。"""
    if not is_chromatic or s < 36:
        if v >= 185:
            return "亮白色/银色"
        if v <= 78:
            return "深黑色/碳纤色"
        return "银灰色"
    if h < 9 or h >= 168:
        return "绯红色"
    if h < 21:
        return "亮橙色"
    if h < 35:
        return "明黄色"
    if h < 78:
        return "荧光绿"
    if h < 102:
        return "青蓝色"
    if h < 134:
        return "宝石蓝"
    if h < 154:
        return "电光紫"
    return "玫粉色"


def _circular_hue_diff_u8(h_arr: np.ndarray, h_center: float) -> np.ndarray:
    """计算 OpenCV Hue [0..179] 的环形绝对差值 [0..90]。"""
    hc = int(round(h_center)) % 180
    diff = np.abs(h_arr.astype(np.int16) - hc)
    return np.minimum(diff, 180 - diff)


@dataclass
class RacketColorProfile:
    """已录入的羽毛球拍颜色特征模型 (支持单色/双拼色拍框及无彩色球拍)。"""
    is_chromatic: bool = True
    h_center: float = 28.0
    h_tol: float = 16.0
    s_min: int = 52
    s_max: int = 255
    v_min: int = 42
    v_max: int = 255
    lab_a: float = 128.0
    lab_b: float = 165.0
    lab_ab_tol: float = 26.0
    # 可选副色簇 (针对双拼色羽毛球拍框)
    has_secondary: bool = False
    h2_center: float = 0.0
    h2_tol: float = 14.0
    lab2_a: float = 128.0
    lab2_b: float = 128.0
    lab2_ab_tol: float = 24.0
    rgb_swatch: Tuple[int, int, int] = (255, 215, 50)
    color_name: str = "明黄色"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_chromatic": bool(self.is_chromatic),
            "h_center": round(float(self.h_center), 2),
            "h_tol": round(float(self.h_tol), 2),
            "s_min": int(self.s_min),
            "s_max": int(self.s_max),
            "v_min": int(self.v_min),
            "v_max": int(self.v_max),
            "lab_a": round(float(self.lab_a), 2),
            "lab_b": round(float(self.lab_b), 2),
            "lab_ab_tol": round(float(self.lab_ab_tol), 2),
            "has_secondary": bool(self.has_secondary),
            "h2_center": round(float(self.h2_center), 2),
            "h2_tol": round(float(self.h2_tol), 2),
            "lab2_a": round(float(self.lab2_a), 2),
            "lab2_b": round(float(self.lab2_b), 2),
            "lab2_ab_tol": round(float(self.lab2_ab_tol), 2),
            "rgb_swatch": [int(c) for c in self.rgb_swatch],
            "color_name": str(self.color_name),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["RacketColorProfile"]:
        if not data or not isinstance(data, dict):
            return None
        try:
            sw = data.get("rgb_swatch", [255, 215, 50])
            swatch = (int(sw[0]), int(sw[1]), int(sw[2]))
            return cls(
                is_chromatic=bool(data.get("is_chromatic", True)),
                h_center=float(data.get("h_center", 28.0)),
                h_tol=float(data.get("h_tol", 16.0)),
                s_min=int(data.get("s_min", 52)),
                s_max=int(data.get("s_max", 255)),
                v_min=int(data.get("v_min", 42)),
                v_max=int(data.get("v_max", 255)),
                lab_a=float(data.get("lab_a", 128.0)),
                lab_b=float(data.get("lab_b", 165.0)),
                lab_ab_tol=float(data.get("lab_ab_tol", 26.0)),
                has_secondary=bool(data.get("has_secondary", False)),
                h2_center=float(data.get("h2_center", 0.0)),
                h2_tol=float(data.get("h2_tol", 14.0)),
                lab2_a=float(data.get("lab2_a", 128.0)),
                lab2_b=float(data.get("lab2_b", 128.0)),
                lab2_ab_tol=float(data.get("lab2_ab_tol", 24.0)),
                rgb_swatch=swatch,
                color_name=str(data.get("color_name", "自定义颜色")),
            )
        except (KeyError, TypeError, ValueError, IndexError):
            return None


class ColorRacketDetector:
    """负责开局前指定区域球拍颜色采样建模, 以及比赛中的毫秒级颜色识别。"""

    # 指定录入框在摄像头画面中的归一化区域 (偏右侧持拍区, 避免遮挡面部)
    ROI_NORM = (0.555, 0.175, 0.885, 0.785)
    DETECT_W = 320
    DETECT_H = 240
    # Minimum head dimensions in the detection frame, before adding display padding.
    MIN_HEAD_LONG_PX = 30.0
    MIN_HEAD_SHORT_PX = 18.0
    HEAD_FRACTION_WITH_SHAFT = 0.58

    @classmethod
    def _detection_frame(cls, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = min(cls.DETECT_W / w, cls.DETECT_H / h)
        size = max(1, round(w * scale)), max(1, round(h * scale))
        return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)

    def __init__(self, initial_profile: Optional[RacketColorProfile] = None) -> None:
        self.profile: Optional[RacketColorProfile] = initial_profile
        self._bg_roi_accum = []
        self._bg_roi_lab = None
        self._bg_small_lab = None
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    @classmethod
    def get_enroll_rect(cls, fw: int, fh: int) -> Tuple[int, int, int, int]:
        x1 = int(round(cls.ROI_NORM[0] * fw))
        y1 = int(round(cls.ROI_NORM[1] * fh))
        x2 = int(round(cls.ROI_NORM[2] * fw))
        y2 = int(round(cls.ROI_NORM[3] * fh))
        return x1, y1, x2, y2

    @staticmethod
    def _build_oval_mask(h: int, w: int) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        cx, cy = w // 2, int(round(h * 0.46))
        rx = max(12, int(round(w * 0.42)))
        ry = max(16, int(round(h * 0.41)))
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 255, -1)
        return mask

    @staticmethod
    def _fit_profile_from_pixels(
        bgr_pts: np.ndarray,
        hsv_pts: np.ndarray,
        lab_pts: np.ndarray,
    ) -> Optional[RacketColorProfile]:
        """从候选球拍像素集合拟合鲁棒的 HSV + Lab 颜色特征。"""
        n = len(bgr_pts)
        if n < 35:
            return None

        h_arr = hsv_pts[:, 0].astype(np.float32)
        s_arr = hsv_pts[:, 1].astype(np.float32)
        v_arr = hsv_pts[:, 2].astype(np.float32)

        chrom_sel = (s_arr >= 42.0) & (v_arr >= 32.0)
        chrom_count = int(np.count_nonzero(chrom_sel))

        # 优先使用高饱和度拍框/拍面像素建模, 过滤黑色拍杆或暗部阴影
        if chrom_count >= max(45, int(n * 0.22)):
            bgr_c = bgr_pts[chrom_sel]
            h_c = h_arr[chrom_sel]
            s_c = s_arr[chrom_sel]
            v_c = v_arr[chrom_sel]
            lab_c = lab_pts[chrom_sel].astype(np.float32)

            # 环形加权 Hue 直方图寻峰 (权重 = S)
            hist = np.bincount(h_c.astype(np.int32) % 180, weights=s_c, minlength=180).astype(np.float64)
            # 环形窗口半径 ±6 平滑聚合
            smooth = np.zeros(180, dtype=np.float64)
            for shift in range(-6, 7):
                w_k = 1.0 - abs(shift) / 8.0
                smooth += w_k * np.roll(hist, shift)

            peak1_h = int(np.argmax(smooth))
            dh1 = _circular_hue_diff_u8(h_c, float(peak1_h))
            in1 = dh1 <= 18
            if int(np.count_nonzero(in1)) < 25:
                in1 = np.ones(len(h_c), dtype=bool)

            # 环形均值精确计算主色相中心
            ang1 = h_c[in1] * (2.0 * math.pi / 180.0)
            mean_ang = math.atan2(float(np.mean(np.sin(ang1))), float(np.mean(np.cos(ang1))))
            h_center = math.degrees(mean_ang) / 2 % 180
            lab_a, lab_b = np.median(lab_c[in1, 1:], axis=0)
            rgb = tuple(int(x) for x in np.median(bgr_c[in1], axis=0)[::-1])
            profile = RacketColorProfile(
                h_center=h_center, h_tol=max(13, min(26, np.percentile(dh1[in1], 90) + 6)),
                s_min=int(max(34, np.percentile(s_c[in1], 10) - 35)),
                v_min=int(max(20, np.percentile(v_c[in1], 10) - 48)),
                lab_a=lab_a, lab_b=lab_b,
                lab_ab_tol=float(np.clip(np.percentile(np.hypot(lab_c[in1, 1]-lab_a,
                                                                lab_c[in1, 2]-lab_b), 90) + 16, 24, 42)),
                rgb_swatch=rgb, color_name=_describe_hsv_color(h_center, np.median(s_c[in1]),
                                                               np.median(v_c[in1]), True))
            outside = dh1 > 28
            if np.count_nonzero(outside) >= max(40, chrom_count * .18):
                peak2 = np.argmax(np.where(_circular_hue_diff_u8(np.arange(180), peak1_h) > 28, smooth, 0))
                in2 = _circular_hue_diff_u8(h_c, peak2) <= 14
                if np.count_nonzero(in2) >= max(40, chrom_count * .18):
                    profile.has_secondary = True
                    profile.h2_center = float(peak2)
                    profile.lab2_a, profile.lab2_b = np.median(lab_c[in2, 1:], axis=0)
            return profile

        rgb = tuple(int(x) for x in np.median(bgr_pts, axis=0)[::-1])
        lab_a, lab_b = np.median(lab_pts[:, 1:], axis=0)
        return RacketColorProfile(is_chromatic=False, s_min=0,
                                  s_max=int(min(255, np.percentile(s_arr, 85) + 28)),
                                  v_min=int(max(0, np.percentile(v_arr, 15) - 32)),
                                  v_max=int(min(255, np.percentile(v_arr, 85) + 32)),
                                  lab_a=lab_a, lab_b=lab_b, lab_ab_tol=18.0, rgb_swatch=rgb,
                                  color_name=_describe_hsv_color(0, 0, np.median(v_arr), False))

    @classmethod
    def from_swatch(cls, bgr):
        # Older configurations sometimes saved only the preview swatch.
        pixels = np.full((64, 1, 3), bgr, np.uint8)
        return cls._fit_profile_from_pixels(pixels[:, 0], cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)[:, 0],
                                            cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB)[:, 0])

    def enrollment_frame(self, frame_bgr, vis_bgr, eye_det, wrists_info):
        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.get_enroll_rect(fw, fh)
        rw, rh = x2 - x1, y2 - y1
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        if self._bg_roi_lab is not None and self._bg_roi_lab.shape != roi_lab.shape:
            self._bg_roi_lab = None
        if self._bg_roi_accum and self._bg_roi_accum[0].shape != roi_lab.shape:
            self._bg_roi_accum.clear()

        # 1. 前 6 帧快速建立空框参考背景 (约 0.18 秒)
        if self._bg_roi_lab is None:
            self._bg_roi_accum.append(roi_lab.astype(np.float32))
            if len(self._bg_roi_accum) >= 6:
                self._bg_roi_lab = np.mean(self._bg_roi_accum, axis=0).astype(np.float32)
                self._bg_roi_accum.clear()
                small_bgr = self._detection_frame(frame_bgr)
                self._bg_small_lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            self._draw_guide(vis_bgr, (x1, y1, x2, y2), None, None)
            return None, None, "正在采样背景，请先留空右侧框"

        oval_mask = self._build_oval_mask(rh, rw)
        for _, (wx, wy), _ in wrists_info:
            cv2.circle(oval_mask, (round(wx - x1), round(wy - y1)), 26, 0, -1)

        # 2. 提取框内前景球拍像素 (兼顾镂空网面球拍边框与实心拍套/球拍)
        diff_lab = np.linalg.norm(roi_lab.astype(np.float32) - self._bg_roi_lab, axis=2)
        fg_mask = ((diff_lab >= 18.5) & (oval_mask > 0)).astype(np.uint8) * 255
        fg_count = int(np.count_nonzero(fg_mask))

        # 备选高饱和度显著色掩码 (应对摄像头开启前球拍已提前静止放在框内的情况)
        sat_mask = (
            (roi_hsv[:, :, 1] >= 58)
            & (roi_hsv[:, :, 2] >= 36)
            & (roi_hsv[:, :, 2] <= 252)
            & (oval_mask > 0)
        ).astype(np.uint8) * 255
        sat_count = int(np.count_nonzero(sat_mask))

        chosen_mask: Optional[np.ndarray] = None
        if fg_count >= 130:
            # 若前景中包含明显彩色像素, 突出显示彩色部分
            fg_chrom = fg_mask & (roi_hsv[:, :, 1] >= 42).astype(np.uint8) * 255
            chosen_mask = fg_chrom if int(np.count_nonzero(fg_chrom)) >= 75 else fg_mask
        elif sat_count >= 210:
            chosen_mask = sat_mask
        cand_profile: Optional[RacketColorProfile] = None
        matched_px = 0
        if chosen_mask is not None:
            ys, xs = np.nonzero(chosen_mask)
            matched_px = len(xs)
            if matched_px >= 45:
                cand_profile = self._fit_profile_from_pixels(
                    roi_bgr[ys, xs], roi_hsv[ys, xs], roi_lab[ys, xs]
                )

        self._draw_guide(vis_bgr, (x1, y1, x2, y2), chosen_mask, cand_profile)
        # Keep this frame's ROI for the original manual edge-sampling fallback.
        fallback = None if cand_profile else (roi_bgr.copy(), oval_mask)
        return cand_profile, fallback, "请将拍头放入右侧高亮框"

    @classmethod
    def manual_profile(cls, fallback):
        roi, oval = fallback
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 40, 110)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        selected = (cv2.dilate(edges, kernel) > 0) & (oval > 0)
        if np.count_nonzero(selected) < 60:
            selected = oval > 0
        return cls._fit_profile_from_pixels(roi[selected], cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[selected],
                                            cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[selected])

    @staticmethod
    def _draw_guide(vis_bgr, rect, mask, cand):
        x1, y1, x2, y2 = rect
        rw, rh = x2 - x1, y2 - y1
        cx, cy = x1 + rw // 2, y1 + round(rh * .46)
        rx, ry = max(12, round(rw * .42)), max(16, round(rh * .41))
        progress = float(cand is not None)
        if mask is not None:
            roi = vis_bgr[y1:y2, x1:x2]
            selected = mask > 0
            roi[selected] = roi[selected] * .48 + np.array([85, 245, 165]) * .52
        # 绘制球拍拍头椭圆 + 拍杆虚线示意
        guide_col = (85, 245, 165) if cand is not None else (90, 215, 255)
        cv2.ellipse(vis_bgr, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, guide_col, 2, cv2.LINE_AA)
        cv2.line(vis_bgr, (cx, cy + ry), (cx, y2 - 8), guide_col, 3, cv2.LINE_AA)

        # 绘制外框四角加粗瞄准折线
        border_col = (80, 250, 150) if progress > 0.15 else (65, 200, 255)
        cv2.rectangle(vis_bgr, (x1, y1), (x2, y2), (25, 42, 62), 2, cv2.LINE_AA)
        c_len = 24
        for px, dx in ((x1, c_len), (x2, -c_len)):
            for py, dy in ((y1, c_len), (y2, -c_len)):
                cv2.line(vis_bgr, (px, py), (px + dx, py), border_col, 3, cv2.LINE_AA)
                cv2.line(vis_bgr, (px, py), (px, py + dy), border_col, 3, cv2.LINE_AA)

        # 底部进度条
        bar_y1, bar_y2 = y2 + 7, min(vis_bgr.shape[0] - 4, y2 + 16)
        if bar_y2 > bar_y1 + 3:
            cv2.rectangle(vis_bgr, (x1, bar_y1), (x2, bar_y2), (28, 38, 52), -1)
            fill_w = int(round((x2 - x1) * max(0.0, min(1.0, progress))))
            if fill_w > 0:
                cv2.rectangle(vis_bgr, (x1, bar_y1), (x1 + fill_w, bar_y2), (75, 245, 150), -1)
            cv2.rectangle(vis_bgr, (x1, bar_y1), (x2, bar_y2), (90, 160, 210), 1)

        tag = "TARGET: PUT RACKET HERE"
        tx = max(6, x1 - 4)
        ty = max(20, y1 - 9)
        scale = preview_scale(vis_bgr)
        cv2.putText(vis_bgr, tag, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (0, 0, 0), max(1, round(3 * scale)), cv2.LINE_AA)
        cv2.putText(vis_bgr, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, border_col, max(1, round(scale)), cv2.LINE_AA)

    @staticmethod
    def _looks_like_hair(eye_det, bounds, mask, sx, sy, previous, step):
        """Only scrutinize compact patches above the eyes, in eye-distance units."""
        if eye_det is None:
            return False
        ex, ey, _, _, ipd, both = eye_det
        if not both or ipd < 8:
            return False
        left, top, right, bottom = bounds
        x, y = (left + right) / (2 * sx), (top + bottom) / (2 * sy)
        if abs(x - ex) > 1.55 * ipd or not 0.18 * ipd <= ey - y <= 2.0 * ipd:
            return False
        # A broken highlight across the hair can merge into one wide strip.
        if (right - left) / sx > 3.8 * ipd or (bottom - top) / sy > 2.5 * ipd:
            return False

        # A visible rim can cross the hairline even before motion is established.
        roi = mask[int(top):int(bottom), int(left):int(right)]
        contours, hierarchy = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and any(
            link[3] >= 0 and cv2.contourArea(contour) >= 0.15 * roi.size
            for contour, link in zip(contours, hierarchy[0])
        ):
            return False

        # A blurred rim may be open. Require a sustained sweep, not a single
        # jump from a disappearing racket to a highlight on the player's head.
        if previous is not None and step is not None:
            dx, dy = x - previous[0], y - previous[1]
            vx, vy = step
            before, after = math.hypot(vx, vy), math.hypot(dx, dy)
            if (min(before, after) >= 0.30 * ipd and 0.25 * before <= after <= 4 * before
                    and vx * dx + vy * dy > math.cos(math.radians(45)) * before * after):
                return False
        return True

    def detect(
        self,
        frame_bgr: np.ndarray,
        eye_det: Optional[Tuple],
        wrists_info: List[Tuple],
        last_center_px: Optional[Tuple[float, float]] = None,
        last_step_px: Optional[Tuple[float, float]] = None,
    ) -> Optional[Tuple[Tuple[float, float], Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
        """在单帧图像上执行毫秒级颜色匹配, 返回 (net_center_px, net_box_px, full_box_px)。"""
        prof = self.profile
        if prof is None:
            return None

        fh, fw = frame_bgr.shape[:2]
        small = self._detection_frame(frame_bgr)
        sh, sw = small.shape[:2]
        sx = sw / float(fw)
        sy = sh / float(fh)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)

        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        a_ch = lab[:, :, 1].astype(np.float32)
        b_ch = lab[:, :, 2].astype(np.float32)

        if prof.is_chromatic:
            dh = _circular_hue_diff_u8(h_ch, prof.h_center)
            ab_sq = (a_ch - prof.lab_a) ** 2 + (b_ch - prof.lab_b) ** 2
            match = (
                (dh <= prof.h_tol)
                & (s_ch >= prof.s_min)
                & (v_ch >= prof.v_min)
                & (v_ch <= prof.v_max)
                & (ab_sq <= prof.lab_ab_tol ** 2)
            )
            if prof.has_secondary:
                dh2 = _circular_hue_diff_u8(h_ch, prof.h2_center)
                ab2_sq = (a_ch - prof.lab2_a) ** 2 + (b_ch - prof.lab2_b) ** 2
                match2 = (
                    (dh2 <= prof.h2_tol)
                    & (s_ch >= prof.s_min)
                    & (v_ch >= prof.v_min)
                    & (v_ch <= prof.v_max)
                    & (ab2_sq <= prof.lab2_ab_tol ** 2)
                )
                match = match | match2
        else:
            ab_sq = (a_ch - prof.lab_a) ** 2 + (b_ch - prof.lab_b) ** 2
            match = (
                (s_ch <= prof.s_max)
                & (v_ch >= prof.v_min)
                & (v_ch <= prof.v_max)
                & (ab_sq <= prof.lab_ab_tol ** 2)
            )
            if self._bg_small_lab is not None and self._bg_small_lab.shape == lab.shape:
                bg_diff_sq = np.sum((lab.astype(np.float32) - self._bg_small_lab) ** 2, axis=2)
                match = match & (bg_diff_sq >= 18.0 ** 2)

        mask = (match.astype(np.uint8)) * 255

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return None

        # 提取候选连通域并合并同一镂空拍框被高光断开的相邻弧段
        raw_blobs: List[List[float]] = []
        for i in range(1, num_labels):
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 14 or (bw < 6 and bh < 6):
                continue
            if bw > int(sw * 0.72) and bh > int(sh * 0.72):
                continue
            cx_i, cy_i = float(centroids[i][0]), float(centroids[i][1])
            raw_blobs.append([float(bx), float(by), float(bx + bw), float(by + bh), float(area), cx_i, cy_i])

        if not raw_blobs:
            return None

        # 按面积降序合并间距 <= 14px 的同色拍框碎片 (总框尺寸不超过合理拍面)
        raw_blobs.sort(key=lambda b: b[4], reverse=True)
        merged: List[List[float]] = []
        used = [False] * len(raw_blobs)
        max_merge_w, max_merge_h = sw * 0.42, sh * 0.56
        gap_thr = 14.0
        for i, b in enumerate(raw_blobs):
            if used[i]:
                continue
            used[i] = True
            x1_m, y1_m, x2_m, y2_m, area_m, cx_m, cy_m = b
            min_fragment_area = 0.12 * area_m
            changed = True
            while changed:
                changed = False
                for j, other in enumerate(raw_blobs):
                    if used[j]:
                        continue
                    ox1, oy1, ox2, oy2, oarea, ocx, ocy = other
                    if oarea < min_fragment_area:
                        continue
                    dx_gap = max(0.0, max(x1_m - ox2, ox1 - x2_m))
                    dy_gap = max(0.0, max(y1_m - oy2, oy1 - y2_m))
                    nx1, ny1 = min(x1_m, ox1), min(y1_m, oy1)
                    nx2, ny2 = max(x2_m, ox2), max(y2_m, oy2)
                    if (
                        math.hypot(dx_gap, dy_gap) <= gap_thr
                        and (nx2 - nx1) <= max_merge_w
                        and (ny2 - ny1) <= max_merge_h
                    ):
                        tot = area_m + oarea
                        cx_m = (cx_m * area_m + ocx * oarea) / tot
                        cy_m = (cy_m * area_m + ocy * oarea) / tot
                        x1_m, y1_m, x2_m, y2_m, area_m = nx1, ny1, nx2, ny2, tot
                        used[j] = True
                        changed = True
            merged.append([x1_m, y1_m, x2_m, y2_m, area_m, cx_m, cy_m])

        bg_lab = (
            self._bg_small_lab
            if (self._bg_small_lab is not None and self._bg_small_lab.shape == lab.shape)
            else None
        )

        best_score = -1.0
        best_blob: Optional[List[float]] = None
        best_wrist_full: Optional[Tuple[float, float]] = None
        best_head_fraction = 1.0

        for b in merged:
            bx1, by1, bx2, by2, area, bcx, bcy = b
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            long_side, short_side = max(bw, bh), min(bw, bh)
            if area < 20 or short_side < self.MIN_HEAD_SHORT_PX:
                continue

            aspect = long_side / short_side
            if aspect > 4.2:
                continue
            head_fraction = self.HEAD_FRACTION_WITH_SHAFT if aspect > 2.10 else 1.0
            if long_side * head_fraction < self.MIN_HEAD_LONG_PX:
                continue

            # Rims leave open space even when we join broken arcs or include the shaft.
            if area > 0.68 * bw * bh:
                continue
            if self._looks_like_hair(eye_det, (bx1, by1, bx2, by2), mask, sx, sy,
                                     last_center_px, last_step_px):
                continue

            score = (area ** 0.58)
            if aspect <= 1.85:
                score *= 1.22

            # 前景运动/新增物体加分 (压制房间背景中同色静止杂物)
            if bg_lab is not None:
                ix1, iy1 = max(0, int(bx1)), max(0, int(by1))
                ix2, iy2 = min(sw, int(bx2) + 1), min(sh, int(by2) + 1)
                sub_mask = mask[iy1:iy2, ix1:ix2] > 0
                if np.any(sub_mask):
                    sub_diff = np.linalg.norm(
                        lab[iy1:iy2, ix1:ix2].astype(np.float32) - bg_lab[iy1:iy2, ix1:ix2],
                        axis=2,
                    )
                    fg_ratio = float(np.mean(sub_diff[sub_mask] >= 15.0))
                    score *= 0.38 + 0.85 * fg_ratio

            # 换算回原图分辨率坐标用于与上一帧轨迹及手腕对比
            fcx, fcy = bcx / sx, bcy / sy

            if last_center_px is not None:
                d_prev = math.hypot(fcx - last_center_px[0], fcy - last_center_px[1])
                if d_prev < 260.0:
                    score *= 1.0 + 0.55 * (1.0 - d_prev / 260.0)

            nearest_w = None
            nearest_d = 1e9
            for _, w_pt, _ in wrists_info:
                d_w = math.hypot(fcx - w_pt[0], fcy - w_pt[1])
                if d_w < nearest_d:
                    nearest_d = d_w
                    nearest_w = w_pt
            if nearest_w is not None and nearest_d < 260.0:
                score *= 1.0 + 0.45 * (1.0 - nearest_d / 260.0)

            if score > best_score:
                best_score = score
                best_blob = b
                best_wrist_full = nearest_w
                best_head_fraction = head_fraction

        if best_blob is None:
            return None

        x1 = best_blob[0] / sx
        y1 = best_blob[1] / sy
        x2 = best_blob[2] / sx
        y2 = best_blob[3] / sy
        bw_f, bh_f = x2 - x1, y2 - y1
        full_box = (
            max(0, int(round(x1))),
            max(0, int(round(y1))),
            min(fw - 1, int(round(x2))),
            min(fh - 1, int(round(y2))),
        )

        # 沿拍杆方向截取拍头，采用候选尺寸判定时的裁切比例。
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        if best_head_fraction < 1.0:
            if bh_f >= bw_f:
                head_height = best_head_fraction * bh_f
                if best_wrist_full is None or best_wrist_full[1] <= (y1 + y2) * 0.5:
                    ny2 = y1 + head_height
                else:
                    ny1 = y2 - head_height
            else:
                head_width = best_head_fraction * bw_f
                if best_wrist_full is None or best_wrist_full[0] <= (x1 + x2) * 0.5:
                    nx2 = x1 + head_width
                else:
                    nx1 = x2 - head_width
        net_cx = 0.5 * (nx1 + nx2)
        net_cy = 0.5 * (ny1 + ny2)

        # 确保最小拍网显示尺寸美观稳定
        min_half = 18.0
        if (nx2 - nx1) < min_half * 2:
            nx1, nx2 = net_cx - min_half, net_cx + min_half
        if (ny2 - ny1) < min_half * 2:
            ny1, ny2 = net_cy - min_half, net_cy + min_half

        net_box = (
            max(0, int(round(nx1))),
            max(0, int(round(ny1))),
            min(fw - 1, int(round(nx2))),
            min(fh - 1, int(round(ny2))),
        )
        return (net_cx, net_cy), net_box, full_box
