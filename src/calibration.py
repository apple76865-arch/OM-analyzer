"""
calibration.py
管理 OM 圖像的像素-實際長度校正資料

校正分兩層：
  [第一層] OM 系統校正 (om_calibration) ─── 對應固定物鏡、固定放大倍率
           設定一次後以 🔒 鎖定，不會輕易被覆蓋。
           → 儲存於 config/om_calibration.json

  [第二層] 工作校正 (session_calibration) ─ 每次分析可臨時覆蓋
           若沒有臨時值，自動沿用 OM 系統校正。
           → 儲存於 config/calibration.json（向下相容）
"""

import json
import os
from datetime import datetime

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config')
OM_FILE      = os.path.join(CONFIG_DIR, 'om_calibration.json')   # OM 系統校正 (鎖定)
SESSION_FILE = os.path.join(CONFIG_DIR, 'calibration.json')      # 工作校正 (可覆蓋)


def _load_json(path: str) -> dict:
    """安全讀取 JSON，失敗回傳空 dict"""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def _save_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ──────────────────────────────────────────────────────────────
class CalibrationManager:
    """
    管理兩層校正資料，提供像素 → mm 換算功能。

    屬性：
        mm_per_pixel   — 當前有效校正值 (優先用 session，否則用 OM)
        om_mm_per_pixel — OM 系統校正值 (鎖定)
        is_om_locked   — True 代表 OM 校正已鎖定
    """

    def __init__(self):
        # ── OM 系統校正 ──────────────────────────
        self.om_mm_per_pixel: float | None = None
        self.om_calibration_date: str | None = None
        self.om_reference_mm: float | None = None
        self.om_reference_px: float | None = None
        self.is_om_locked: bool = False

        # ── 工作校正 (session) ───────────────────
        self.session_mm_per_pixel: float | None = None
        self.session_calibration_date: str | None = None
        self.session_reference_mm: float | None = None
        self.session_reference_px: float | None = None

        self._load_all()

    # ──────────────────────────────────────────
    # 讀取
    # ──────────────────────────────────────────
    def _load_all(self):
        # 讀取 OM 系統校正
        d = _load_json(OM_FILE)
        if d.get('mm_per_pixel'):
            self.om_mm_per_pixel     = d['mm_per_pixel']
            self.om_calibration_date = d.get('calibration_date')
            self.om_reference_mm     = d.get('reference_length_mm')
            self.om_reference_px     = d.get('reference_length_px')
            self.is_om_locked        = d.get('is_locked', False)

        # 讀取工作校正
        d = _load_json(SESSION_FILE)
        if d.get('mm_per_pixel'):
            self.session_mm_per_pixel     = d['mm_per_pixel']
            self.session_calibration_date = d.get('calibration_date')
            self.session_reference_mm     = d.get('reference_length_mm')
            self.session_reference_px     = d.get('reference_length_px')

    # ──────────────────────────────────────────
    # 儲存 OM 系統校正 (鎖定)
    # ──────────────────────────────────────────
    def save_om_calibration(self,
                             mm_per_pixel: float,
                             reference_mm: float,
                             reference_px: float,
                             locked: bool = True):
        """
        儲存 OM 系統校正並鎖定。
        locked=True 時會在 UI 顯示 🔒 圖示，防止誤覆蓋。
        """
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.om_mm_per_pixel     = mm_per_pixel
        self.om_calibration_date = now
        self.om_reference_mm     = reference_mm
        self.om_reference_px     = reference_px
        self.is_om_locked        = locked

        _save_json(OM_FILE, {
            'mm_per_pixel':       mm_per_pixel,
            'calibration_date':   now,
            'reference_length_mm': reference_mm,
            'reference_length_px': reference_px,
            'is_locked':          locked,
            'note':               'OM 系統固定校正 — 對應特定物鏡倍率',
        })

    def unlock_om(self):
        """解除 OM 鎖定（允許覆蓋）"""
        self.is_om_locked = False
        if os.path.exists(OM_FILE):
            d = _load_json(OM_FILE)
            d['is_locked'] = False
            _save_json(OM_FILE, d)

    def clear_om_calibration(self):
        """清除 OM 系統校正"""
        self.om_mm_per_pixel = None
        self.om_calibration_date = None
        self.om_reference_mm = None
        self.om_reference_px = None
        self.is_om_locked = False
        if os.path.exists(OM_FILE):
            os.remove(OM_FILE)

    # ──────────────────────────────────────────
    # 儲存工作校正 (session)
    # ──────────────────────────────────────────
    def save(self,
             mm_per_pixel: float,
             reference_mm: float,
             reference_px: float,
             as_om: bool = False):
        """
        儲存工作校正。
        as_om=True 時同時寫入 OM 系統校正檔（並鎖定）。
        """
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.session_mm_per_pixel     = mm_per_pixel
        self.session_calibration_date = now
        self.session_reference_mm     = reference_mm
        self.session_reference_px     = reference_px

        _save_json(SESSION_FILE, {
            'mm_per_pixel':       mm_per_pixel,
            'calibration_date':   now,
            'reference_length_mm': reference_mm,
            'reference_length_px': reference_px,
        })

        if as_om:
            self.save_om_calibration(mm_per_pixel, reference_mm, reference_px, locked=True)

    def clear_session(self):
        """清除工作校正（退回使用 OM 系統校正）"""
        self.session_mm_per_pixel = None
        self.session_calibration_date = None
        self.session_reference_mm = None
        self.session_reference_px = None
        if os.path.exists(SESSION_FILE):
            os.remove(SESSION_FILE)

    def clear(self):
        """清除全部校正（含 OM 鎖定）"""
        self.clear_session()
        self.clear_om_calibration()

    # ──────────────────────────────────────────
    # 有效校正值 (session 優先，否則用 OM)
    # ──────────────────────────────────────────
    @property
    def mm_per_pixel(self) -> float | None:
        """取得當前有效的 mm/pixel 值（工作校正優先，否則用 OM 系統校正）"""
        if self.session_mm_per_pixel is not None:
            return self.session_mm_per_pixel
        return self.om_mm_per_pixel

    @property
    def calibration_date(self) -> str | None:
        if self.session_calibration_date:
            return self.session_calibration_date
        return self.om_calibration_date

    # ──────────────────────────────────────────
    # 工具方法
    # ──────────────────────────────────────────
    def is_calibrated(self) -> bool:
        return self.mm_per_pixel is not None and self.mm_per_pixel > 0

    def pixels_to_mm(self, pixels: float) -> float:
        if not self.is_calibrated():
            raise ValueError("尚未完成校正！請先設定校正值。")
        return pixels * self.mm_per_pixel

    def get_summary(self) -> str:
        """取得校正狀態摘要（供 UI 顯示）"""
        if not self.is_calibrated():
            return "尚未校正"

        mpp = self.mm_per_pixel
        px_per_mm = 1.0 / mpp
        source = "OM系統" if self.session_mm_per_pixel is None else "工作校正"
        lock = " 🔒" if self.is_om_locked and self.session_mm_per_pixel is None else ""

        return (
            f"[{source}{lock}]\n"
            f"1 px = {mpp:.6f} mm\n"
            f"({px_per_mm:.2f} px/mm)\n"
            f"校正日期: {self.calibration_date}"
        )

    def get_om_summary(self) -> str:
        """取得 OM 系統校正摘要"""
        if self.om_mm_per_pixel is None:
            return "OM 系統校正：未設定"
        px_per_mm = 1.0 / self.om_mm_per_pixel
        lock_icon = " 🔒 已鎖定" if self.is_om_locked else " 🔓 未鎖定"
        return (
            f"OM 系統校正{lock_icon}\n"
            f"1 px = {self.om_mm_per_pixel:.6f} mm\n"
            f"({px_per_mm:.2f} px/mm)\n"
            f"設定日期: {self.om_calibration_date}"
        )
