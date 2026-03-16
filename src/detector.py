"""
detector.py
AOI 核心偵測演算法
- 自動偵測外框 (Frame) 與晶片 (Chip) 輪廓
- 計算四方向間距 (像素)
- 在圖像上標註量測結果
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# 資料結構
# ─────────────────────────────────────────────

@dataclass
class DetectionParams:
    """邊緣偵測參數"""
    blur_kernel: int = 5       # GaussianBlur 核心大小 (必須為奇數)
    canny_low: int = 50        # Canny 低閾值
    canny_high: int = 150      # Canny 高閾值
    min_area: int = 1000       # 最小有效輪廓面積 (px²)
    dilate_iter: int = 1       # 邊緣膨脹次數 (連接斷裂邊緣)


@dataclass
class GapResult:
    """四方向間距結果 (像素)"""
    left: float = 0.0
    right: float = 0.0
    top: float = 0.0
    bottom: float = 0.0

    def center_offset_x(self) -> float:
        """水平方向置中偏移 (正=偏左, 負=偏右)"""
        return (self.left - self.right) / 2.0

    def center_offset_y(self) -> float:
        """垂直方向置中偏移 (正=偏上, 負=偏下)"""
        return (self.top - self.bottom) / 2.0

    def as_dict(self) -> dict:
        return {'left': self.left, 'right': self.right,
                'top': self.top, 'bottom': self.bottom}


@dataclass
class DetectionResult:
    """偵測結果完整資料"""
    success: bool = False
    message: str = ""

    # 輪廓 (minAreaRect 格式: ((cx,cy),(w,h),angle))
    frame_rect: Optional[tuple] = None
    chip_rect: Optional[tuple] = None

    # 繪圖用的 box points
    frame_box: Optional[np.ndarray] = None
    chip_box: Optional[np.ndarray] = None

    # 軸對齊邊界框 (x, y, w, h)
    frame_bbox: Optional[tuple] = None
    chip_bbox: Optional[tuple] = None

    # 間距結果
    gaps: GapResult = field(default_factory=GapResult)

    # Debug 用的邊緣圖
    edge_image: Optional[np.ndarray] = None


# ─────────────────────────────────────────────
# 主偵測函式
# ─────────────────────────────────────────────

def detect_objects(image: np.ndarray, params: DetectionParams) -> DetectionResult:
    """
    對輸入圖像執行輪廓偵測。
    回傳 DetectionResult，包含外框、晶片位置及四方向間距。
    """
    result = DetectionResult()

    if image is None or image.size == 0:
        result.message = "圖像無效"
        return result

    # ── 1. 前處理 ──────────────────────────────
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 確保 blur_kernel 為奇數
    kernel = params.blur_kernel if params.blur_kernel % 2 == 1 else params.blur_kernel + 1
    blurred = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    # ── 2. Canny 邊緣偵測 ───────────────────────
    edged = cv2.Canny(blurred, params.canny_low, params.canny_high)

    # 膨脹：連接斷裂邊緣（kernel=None 即 cv2 預設 3×3 矩形）
    if params.dilate_iter > 0:
        edged = cv2.dilate(edged, None, iterations=params.dilate_iter)

    result.edge_image = edged.copy()

    # ── 3. 找輪廓 ───────────────────────────────
    # 使用 RETR_TREE 取得完整層級結構：
    #   - RETR_EXTERNAL 只抓最外層，晶片若被外框包住就偵測不到
    #   - RETR_TREE 抓所有輪廓（含內部），再用面積排序取前兩大
    contours, _ = cv2.findContours(
        edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    # 按面積篩選並降冪排序，取面積最大的前兩個
    contours = sorted(
        [c for c in contours if cv2.contourArea(c) > params.min_area],
        key=cv2.contourArea,
        reverse=True
    )

    if len(contours) == 0:
        result.message = "未偵測到任何輪廓。\n建議：降低 Canny 閾值 或 減少最小面積限制。"
        return result

    if len(contours) == 1:
        result.message = (
            f"只偵測到 1 個輪廓 (需要至少 2 個)。\n"
            f"建議：降低 Canny 閾值、減少最小面積，或增加邊緣膨脹次數。"
        )
        return result

    # 最大面積 = 外框 (Frame)，次大 = 晶片 (Chip)
    frame_cnt = contours[0]
    chip_cnt  = contours[1]

    # ── 4. 取得幾何資訊 ──────────────────────────
    result.frame_rect = cv2.minAreaRect(frame_cnt)
    result.chip_rect = cv2.minAreaRect(chip_cnt)

    result.frame_box = np.intp(cv2.boxPoints(result.frame_rect))
    result.chip_box = np.intp(cv2.boxPoints(result.chip_rect))

    # 軸對齊邊界框 (用於計算間距，較直覺)
    fx, fy, fw, fh = cv2.boundingRect(frame_cnt)
    cx, cy, cw, ch = cv2.boundingRect(chip_cnt)
    result.frame_bbox = (fx, fy, fw, fh)
    result.chip_bbox = (cx, cy, cw, ch)

    # ── 5. 計算四方向間距 ────────────────────────
    result.gaps = GapResult(
        left   = float(cx - fx),
        right  = float((fx + fw) - (cx + cw)),
        top    = float(cy - fy),
        bottom = float((fy + fh) - (cy + ch)),
    )

    result.success = True
    result.message = (
        f"偵測成功！共找到 {len(contours)} 個有效輪廓。"
    )
    return result


# ─────────────────────────────────────────────
# 標註繪製函式
# ─────────────────────────────────────────────

def draw_results(
    image: np.ndarray,
    result: DetectionResult,
    calibration=None,           # CalibrationManager 物件 (可選)
    show_gaps: bool = True,
) -> np.ndarray:
    """
    在圖像上繪製偵測結果。
    包含：外框/晶片輪廓、間距箭頭、數值標籤。
    """
    img = image.copy()

    if not result.success:
        return img

    # ── 顏色定義 ──────────────────────────────
    COLOR_FRAME   = (0,   220,  80)   # 綠色：外框
    COLOR_CHIP    = (80,  80,  255)   # 藍紫色：晶片
    COLOR_GAP     = (0,   200, 230)   # 青色：間距線
    COLOR_TEXT_BG = (20,  20,  20)    # 文字背景
    COLOR_CENTER  = (255, 180,  0)    # 橘色：中心點

    h_img, w_img = img.shape[:2]

    # ── 1. 繪製輪廓 ───────────────────────────
    if result.frame_box is not None:
        cv2.drawContours(img, [result.frame_box], 0, COLOR_FRAME, 2)
    if result.chip_box is not None:
        cv2.drawContours(img, [result.chip_box], 0, COLOR_CHIP, 2)

    # ── 2. 繪製中心點 ─────────────────────────
    if result.frame_rect:
        fc = (int(result.frame_rect[0][0]), int(result.frame_rect[0][1]))
        cv2.circle(img, fc, 6, COLOR_FRAME, -1)
        cv2.circle(img, fc, 8, (255, 255, 255), 1)

    if result.chip_rect:
        cc = (int(result.chip_rect[0][0]), int(result.chip_rect[0][1]))
        cv2.circle(img, cc, 5, COLOR_CHIP, -1)
        cv2.circle(img, cc, 7, (255, 255, 255), 1)
        # 連線兩中心
        if result.frame_rect:
            cv2.line(img, fc, cc, COLOR_CENTER, 1, cv2.LINE_AA)

    # ── 3. 繪製四方向間距線 ───────────────────
    if show_gaps and result.frame_bbox and result.chip_bbox:
        fx, fy, fw, fh = result.frame_bbox
        cx, cy, cw, ch = result.chip_bbox
        gaps = result.gaps

        def fmt_gap(px: float) -> str:
            if calibration and calibration.is_calibrated():
                mm = calibration.pixels_to_mm(px)
                return f"{mm:.4f} mm"
            return f"{px:.1f} px"

        def draw_gap_line(pt1, pt2, label, label_pos):
            cv2.arrowedLine(img, pt1, pt2, COLOR_GAP, 1,
                            cv2.LINE_AA, tipLength=0.15)
            cv2.arrowedLine(img, pt2, pt1, COLOR_GAP, 1,
                            cv2.LINE_AA, tipLength=0.15)
            # 文字背景
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            lx, ly = label_pos
            cv2.rectangle(img,
                          (lx - 3, ly - th - 3),
                          (lx + tw + 3, ly + 3),
                          COLOR_TEXT_BG, -1)
            cv2.putText(img, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GAP, 1, cv2.LINE_AA)

        mid_y_frame = fy + fh // 2
        mid_x_frame = fx + fw // 2

        # 左側間距
        lbl = fmt_gap(gaps.left)
        draw_gap_line(
            (fx, mid_y_frame), (cx, mid_y_frame),
            lbl, (fx + 4, mid_y_frame - 6)
        )
        # 右側間距
        lbl = fmt_gap(gaps.right)
        draw_gap_line(
            (cx + cw, mid_y_frame), (fx + fw, mid_y_frame),
            lbl, (cx + cw + 4, mid_y_frame - 6)
        )
        # 上方間距
        lbl = fmt_gap(gaps.top)
        draw_gap_line(
            (mid_x_frame, fy), (mid_x_frame, cy),
            lbl, (mid_x_frame + 4, fy + int(gaps.top / 2) + 8)
        )
        # 下方間距
        lbl = fmt_gap(gaps.bottom)
        draw_gap_line(
            (mid_x_frame, cy + ch), (mid_x_frame, fy + fh),
            lbl, (mid_x_frame + 4, cy + ch + int(gaps.bottom / 2) + 8)
        )

    # ── 4. 圖例 (Legend) ─────────────────────
    _draw_legend(img, w_img, h_img, COLOR_FRAME, COLOR_CHIP, COLOR_GAP)

    return img


def _draw_legend(img, w, h, c_frame, c_chip, c_gap):
    """右上角繪製圖例"""
    items = [
        (c_frame, "外框 (Frame)"),
        (c_chip,  "晶片 (Chip)"),
        (c_gap,   "間距量測"),
    ]
    x0, y0 = w - 170, 10
    pad = 4
    row_h = 20

    bg_h = len(items) * row_h + pad * 2
    cv2.rectangle(img, (x0 - pad, y0 - pad),
                  (w - pad, y0 + bg_h), (20, 20, 20), -1)
    cv2.rectangle(img, (x0 - pad, y0 - pad),
                  (w - pad, y0 + bg_h), (80, 80, 80), 1)

    for i, (color, label) in enumerate(items):
        y = y0 + i * row_h + row_h // 2
        cv2.circle(img, (x0 + 6, y), 5, color, -1)
        cv2.putText(img, label, (x0 + 16, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
