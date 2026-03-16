"""
defect.py
缺陷視覺檢測分析工具
- 彩色 RGB / HSV / LAB 四通道顯示
- 顏色遮罩偵測殘膠、特定形狀破損
- AI 分類訓練（SVM + HOG / CNN 輕量模型）
- Tkinter GUI 介面
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import sys
import json
import threading
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

# ── 可選依賴（AI 訓練）──────────────────────────────
try:
    from sklearn.svm import SVC
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    import pickle
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

# ══════════════════════════════════════════════════
# 色彩主題
# ══════════════════════════════════════════════════
C = {
    'bg':       '#0D0F1A',
    'surface':  '#161B2E',
    'surface2': '#1E253D',
    'accent':   '#7C3AED',
    'cyan':     '#06B6D4',
    'green':    '#22C55E',
    'error':    '#EF4444',
    'warning':  '#F59E0B',
    'text':     '#E2E8F0',
    'dim':      '#64748B',
    'border':   '#2D3148',
}

# ══════════════════════════════════════════════════
# 資料結構
# ══════════════════════════════════════════════════

@dataclass
class ColorMask:
    name: str
    h_lo: int = 0
    h_hi: int = 180
    s_lo: int = 0
    s_hi: int = 255
    v_lo: int = 0
    v_hi: int = 255
    color_bgr: tuple = (0, 255, 0)
    enabled: bool = True

PRESET_MASKS = [
    ColorMask("殘膠（黃/金）", 15, 35, 80, 255, 80, 255, (0, 200, 255)),
    ColorMask("殘膠（棕/暗橘）", 5, 20, 60, 255, 40, 180, (0, 120, 200)),
    ColorMask("異物（藍色）",   100, 130, 60, 255, 60, 255, (255, 100, 0)),
    ColorMask("氧化（灰白）",   0,  180,  0,  40, 160, 255, (200, 200, 200)),
    ColorMask("破損（暗區）",   0,  180,  0, 255,  0,  50, (80, 80, 80)),
]

@dataclass
class DefectResult:
    mask_name: str
    contour_count: int
    total_area_px: float
    bboxes: List[Tuple] = field(default_factory=list)
    annotated: Optional[np.ndarray] = None


# ══════════════════════════════════════════════════
# 核心分析函式
# ══════════════════════════════════════════════════

def split_channels(image: np.ndarray):
    """回傳 B, G, R, Gray, H, S, V, L, A, B_lab 各通道（都轉為 BGR 顯示用）"""
    b, g, r = cv2.split(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab  = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    def to_bgr(ch):
        return cv2.cvtColor(ch, cv2.COLOR_GRAY2BGR)

    channels = {
        'RGB 原圖':   image,
        'R 通道':  to_bgr(r),
        'G 通道':  to_bgr(g),
        'B 通道':  to_bgr(b),
        '灰階':    to_bgr(gray),
        'HSV-H':   to_bgr(hsv[:, :, 0]),
        'HSV-S':   to_bgr(hsv[:, :, 1]),
        'HSV-V':   to_bgr(hsv[:, :, 2]),
        'LAB-L':   to_bgr(lab[:, :, 0]),
        'LAB-A':   to_bgr(lab[:, :, 1]),
        'LAB-B':   to_bgr(lab[:, :, 2]),
    }
    return channels


def apply_color_mask(image: np.ndarray, mask: ColorMask,
                     min_area: int = 200) -> DefectResult:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lo = np.array([mask.h_lo, mask.s_lo, mask.v_lo])
    hi = np.array([mask.h_hi, mask.s_hi, mask.v_hi])
    m = cv2.inRange(hsv, lo, hi)

    # 形態學去雜訊
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]

    ann = image.copy()
    bboxes = []
    total_area = 0.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        total_area += area
        x, y, w, h = cv2.boundingRect(cnt)
        bboxes.append((x, y, w, h))
        cv2.drawContours(ann, [cnt], -1, mask.color_bgr, 2)
        cv2.rectangle(ann, (x, y), (x+w, y+h), mask.color_bgr, 1)
        cv2.putText(ann, f"{area:.0f}px²", (x, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, mask.color_bgr, 1, cv2.LINE_AA)

    return DefectResult(mask.name, len(cnts), total_area, bboxes, ann)


def extract_hog_features(patch: np.ndarray, size=(64, 64)) -> np.ndarray:
    """提取 HOG 特徵（用於 SVM 訓練）"""
    gray = cv2.cvtColor(cv2.resize(patch, size), cv2.COLOR_BGR2GRAY)
    win_size   = size
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size  = (8, 8)
    n_bins     = 9
    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, n_bins)
    return hog.compute(gray).flatten()


# ══════════════════════════════════════════════════
# GUI 輔助
# ══════════════════════════════════════════════════

def _btn(parent, text, cmd, bg=None, fg='white', size=9, pady=7, side=None):
    bg = bg or C['accent']
    b = tk.Button(parent, text=text, command=cmd,
                  bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
                  font=('Segoe UI', size, 'bold'),
                  bd=0, pady=pady, cursor='hand2', relief='flat')
    if side:
        b.pack(side=side, padx=3, pady=3, fill='x', expand=True)
    else:
        b.pack(fill='x', padx=10, pady=2)
    return b


def _label(parent, text, fg=None, size=9, bold=False):
    font = ('Segoe UI', size, 'bold') if bold else ('Segoe UI', size)
    tk.Label(parent, text=text, bg=C['surface'], fg=fg or C['dim'],
             font=font).pack(anchor='w', padx=10, pady=(6, 2))


def _divider(parent):
    tk.Frame(parent, bg=C['border'], height=1).pack(fill='x', padx=10, pady=6)


def _style_notebook():
    s = ttk.Style()
    s.theme_use('default')
    s.configure('TNotebook', background=C['bg'], borderwidth=0)
    s.configure('TNotebook.Tab', background=C['surface2'],
                 foreground=C['dim'], padding=[12, 6])
    s.map('TNotebook.Tab',
          background=[('selected', C['accent'])],
          foreground=[('selected', 'white')])


def cv2pil(cv_img: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    h, w = cv_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
    return ImageTk.PhotoImage(pil)


# ══════════════════════════════════════════════════
# 主應用程式
# ══════════════════════════════════════════════════

class DefectApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("缺陷視覺分析工具  v1.0")
        self.root.geometry("1420x860")
        self.root.minsize(1100, 700)
        self.root.configure(bg=C['bg'])

        # 狀態
        self.image_path: Optional[str] = None
        self.cv_image: Optional[np.ndarray] = None
        self.display_image: Optional[np.ndarray] = None
        self._photo = None
        self.channels: dict = {}
        self.masks: List[ColorMask] = [ColorMask(**vars(m)) for m in PRESET_MASKS]
        self.det_results: List[DefectResult] = []

        # AI 訓練資料（patch list）
        self.train_patches: List[np.ndarray] = []
        self.train_labels: List[str] = []
        self.svm_model = None
        self.label_encoder = LabelEncoder() if SKLEARN_OK else None
        self.model_path = os.path.join(os.path.dirname(__file__), 'defect_model.pkl')

        _style_notebook()
        self._build_ui()

    # ── UI 建構 ──────────────────────────────────

    def _build_ui(self):
        # 標題列
        bar = tk.Frame(self.root, bg=C['surface'], height=50)
        bar.pack(fill='x')
        bar.pack_propagate(False)
        tk.Label(bar, text="🔬 缺陷分析 · Defect Inspector",
                 bg=C['surface'], fg=C['accent'],
                 font=('Segoe UI', 13, 'bold')).pack(side='left', padx=16)
        tk.Button(bar, text="📂 開啟圖片", command=self._open_image,
                  bg=C['surface'], fg=C['text'],
                  activebackground=C['surface2'], font=('Segoe UI', 10),
                  bd=0, padx=14, pady=14, cursor='hand2', relief='flat'
                  ).pack(side='left')
        tk.Button(bar, text="💾 儲存結果", command=self._save_result,
                  bg=C['surface'], fg=C['text'],
                  activebackground=C['surface2'], font=('Segoe UI', 10),
                  bd=0, padx=14, pady=14, cursor='hand2', relief='flat'
                  ).pack(side='left')
        tk.Label(bar, text="Defect Visual Inspector  v1.0",
                 bg=C['surface'], fg=C['dim'],
                 font=('Segoe UI', 8)).pack(side='right', padx=16)

        # 主體
        main = tk.Frame(self.root, bg=C['bg'])
        main.pack(fill='both', expand=True, padx=8, pady=(0, 8))

        self._build_canvas(main)
        self._build_right(main)

    def _build_canvas(self, parent):
        left = tk.Frame(parent, bg=C['bg'])
        left.pack(side='left', fill='both', expand=True, padx=(0, 6))

        self.canvas = tk.Canvas(left, bg='#080A14',
                                highlightthickness=1,
                                highlightbackground=C['border'])
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda e: self._redisplay())

        self.status_var = tk.StringVar(value="請開啟圖片以開始分析")
        tk.Label(left, textvariable=self.status_var,
                 bg=C['surface'], fg=C['dim'],
                 font=('Segoe UI', 9), anchor='w', padx=10, pady=4
                 ).pack(fill='x', pady=(3, 0))

        self.canvas.after(100, self._draw_welcome)

    def _build_right(self, parent):
        panel = tk.Frame(parent, bg=C['surface'], width=320)
        panel.pack(side='right', fill='y')
        panel.pack_propagate(False)

        nb = ttk.Notebook(panel)
        nb.pack(fill='both', expand=True, padx=5, pady=6)
        self.nb = nb

        t1 = tk.Frame(nb, bg=C['surface']); nb.add(t1, text='🎨 通道')
        t2 = tk.Frame(nb, bg=C['surface']); nb.add(t2, text='🔍 遮罩')
        t3 = tk.Frame(nb, bg=C['surface']); nb.add(t3, text='🤖 AI 訓練')
        t4 = tk.Frame(nb, bg=C['surface']); nb.add(t4, text='📊 結果')

        self._build_tab_channels(t1)
        self._build_tab_mask(t2)
        self._build_tab_ai(t3)
        self._build_tab_result(t4)

    # ── Tab 1：通道顯示 ───────────────────────────

    def _build_tab_channels(self, parent):
        _label(parent, "選擇顯示通道", bold=True)

        self.ch_var = tk.StringVar(value='RGB 原圖')
        self.ch_menu = ttk.Combobox(parent, textvariable=self.ch_var,
                                    state='readonly', font=('Segoe UI', 9))
        self.ch_menu['values'] = [
            'RGB 原圖','R 通道','G 通道','B 通道','灰階',
            'HSV-H','HSV-S','HSV-V','LAB-L','LAB-A','LAB-B'
        ]
        self.ch_menu.pack(fill='x', padx=10, pady=4)
        self.ch_menu.bind('<<ComboboxSelected>>', lambda e: self._show_channel())

        _divider(parent)
        _label(parent, "四格通道预览", bold=True)
        _btn(parent, "▶ 顯示四格通道（R/G/B/灰）",
             self._show_quad, bg=C['cyan'], fg='#0f172a')
        _btn(parent, "▶ 顯示 HSV 三通道",
             self._show_hsv_quad, bg=C['surface2'], fg=C['text'])
        _btn(parent, "▶ 顯示 LAB 三通道",
             self._show_lab_quad, bg=C['surface2'], fg=C['text'])
        _btn(parent, "↺ 回到原圖",
             self._show_original, bg=C['surface2'], fg=C['dim'])

        _divider(parent)
        _label(parent, "顏色統計直方圖", bold=True)
        _btn(parent, "📈 顯示顏色直方圖（新視窗）",
             self._show_histogram, bg=C['accent'])

    # ── Tab 2：顏色遮罩 ──────────────────────────

    def _build_tab_mask(self, parent):
        _label(parent, "預設遮罩", bold=True)

        self.mask_frame = tk.Frame(parent, bg=C['surface'])
        self.mask_frame.pack(fill='x', padx=6)
        self._refresh_mask_list()

        _divider(parent)
        _label(parent, "最小面積過濾 (px²)", bold=False)
        self.v_min_area = tk.IntVar(value=200)
        row = tk.Frame(parent, bg=C['surface'])
        row.pack(fill='x', padx=10)
        tk.Scale(row, from_=10, to=5000, orient='horizontal',
                 variable=self.v_min_area,
                 bg=C['surface'], fg=C['text'], troughcolor=C['bg'],
                 highlightthickness=0, bd=0, showvalue=True,
                 sliderlength=16).pack(fill='x')

        _divider(parent)
        _btn(parent, "▶ 執行顏色遮罩偵測",
             self._run_mask_detection, bg=C['accent'], size=10, pady=10)
        _btn(parent, "➕ 新增自訂遮罩",
             self._add_custom_mask, bg=C['surface2'], fg=C['text'])

    def _refresh_mask_list(self):
        for w in self.mask_frame.winfo_children():
            w.destroy()
        for i, m in enumerate(self.masks):
            row = tk.Frame(self.mask_frame, bg=C['surface2'])
            row.pack(fill='x', pady=1)
            var = tk.BooleanVar(value=m.enabled)
            m._enabled_var = var
            tk.Checkbutton(row, text=m.name, variable=var,
                           bg=C['surface2'], fg=C['text'],
                           selectcolor=C['bg'], activebackground=C['surface2'],
                           font=('Segoe UI', 8),
                           command=lambda i=i, v=var: self._toggle_mask(i, v)
                           ).pack(side='left', padx=4)
            swatch = tk.Frame(row, bg='#%02x%02x%02x' % (
                m.color_bgr[2], m.color_bgr[1], m.color_bgr[0]),
                width=14, height=14)
            swatch.pack(side='right', padx=6)

    def _toggle_mask(self, idx, var):
        self.masks[idx].enabled = var.get()

    def _add_custom_mask(self):
        self._open_mask_editor()

    def _open_mask_editor(self, mask: Optional[ColorMask] = None):
        win = tk.Toplevel(self.root)
        win.title("自訂顏色遮罩")
        win.configure(bg=C['surface'])
        win.geometry("360x420")
        win.grab_set()

        is_new = mask is None
        if is_new:
            mask = ColorMask("新遮罩")

        fields = {}
        rows = [
            ('遮罩名稱', 'name', None, None, mask.name),
            ('H 最小值', 'h_lo', 0, 180, mask.h_lo),
            ('H 最大值', 'h_hi', 0, 180, mask.h_hi),
            ('S 最小值', 's_lo', 0, 255, mask.s_lo),
            ('S 最大值', 's_hi', 0, 255, mask.s_hi),
            ('V 最小值', 'v_lo', 0, 255, mask.v_lo),
            ('V 最大值', 'v_hi', 0, 255, mask.v_hi),
        ]
        for lbl, key, lo, hi, val in rows:
            r = tk.Frame(win, bg=C['surface'])
            r.pack(fill='x', padx=16, pady=4)
            tk.Label(r, text=lbl, bg=C['surface'], fg=C['dim'],
                     font=('Segoe UI', 9), width=10, anchor='w').pack(side='left')
            if lo is None:
                var = tk.StringVar(value=str(val))
                tk.Entry(r, textvariable=var, bg=C['bg'], fg=C['text'],
                         insertbackground=C['text'], font=('Segoe UI', 9),
                         relief='flat', bd=6).pack(side='left', fill='x', expand=True)
            else:
                var = tk.IntVar(value=val)
                tk.Scale(r, from_=lo, to=hi, orient='horizontal', variable=var,
                         bg=C['surface'], fg=C['text'], troughcolor=C['bg'],
                         highlightthickness=0, bd=0, showvalue=True,
                         sliderlength=14).pack(side='left', fill='x', expand=True)
            fields[key] = var

        def apply():
            try:
                m = ColorMask(
                    name=fields['name'].get(),
                    h_lo=fields['h_lo'].get(), h_hi=fields['h_hi'].get(),
                    s_lo=fields['s_lo'].get(), s_hi=fields['s_hi'].get(),
                    v_lo=fields['v_lo'].get(), v_hi=fields['v_hi'].get(),
                )
                if is_new:
                    self.masks.append(m)
                self._refresh_mask_list()
                win.destroy()
            except Exception as e:
                messagebox.showerror("錯誤", str(e), parent=win)

        tk.Button(win, text="✅ 確定", command=apply,
                  bg=C['accent'], fg='white',
                  font=('Segoe UI', 10, 'bold'), bd=0, pady=8, cursor='hand2'
                  ).pack(fill='x', padx=16, pady=12)

    # ── Tab 3：AI 訓練 ───────────────────────────

    def _build_tab_ai(self, parent):
        if not SKLEARN_OK:
            tk.Label(parent, text="⚠ 需安裝 scikit-learn\npip install scikit-learn",
                     bg=C['surface'], fg=C['warning'],
                     font=('Segoe UI', 10), justify='center').pack(pady=40)
            return

        _label(parent, "AI 分類訓練（HOG + SVM）", bold=True)
        tk.Label(parent,
                 text="使用遮罩偵測結果裁切 patch 作為訓練樣本。\n"
                      "對每張圖片執行遮罩偵測後再進行訓練。",
                 bg=C['surface'], fg=C['dim'],
                 font=('Segoe UI', 8), justify='left', wraplength=280
                 ).pack(anchor='w', padx=10, pady=2)

        _divider(parent)
        _label(parent, "1. 收集訓練樣本", bold=True)

        label_row = tk.Frame(parent, bg=C['surface'])
        label_row.pack(fill='x', padx=10)
        tk.Label(label_row, text="類別標籤:", bg=C['surface'],
                 fg=C['dim'], font=('Segoe UI', 9)).pack(side='left')
        self.v_label = tk.StringVar(value="残胶")
        tk.Entry(label_row, textvariable=self.v_label,
                 bg=C['bg'], fg=C['text'], insertbackground=C['text'],
                 font=('Segoe UI', 9), relief='flat', bd=6, width=12
                 ).pack(side='left', padx=6)

        _btn(parent, "➕ 加入當前偵測結果為訓練樣本",
             self._collect_patches, bg=C['cyan'], fg='#0f172a')

        self.v_sample_count = tk.StringVar(value="樣本數：0")
        tk.Label(parent, textvariable=self.v_sample_count,
                 bg=C['surface'], fg=C['green'],
                 font=('Segoe UI', 9, 'bold')).pack(anchor='w', padx=10)

        _divider(parent)
        _label(parent, "2. 訓練模型", bold=True)
        _btn(parent, "🚀 開始訓練 SVM 模型",
             self._train_model, bg=C['accent'], size=10, pady=10)
        _btn(parent, "💾 儲存模型", self._save_model, bg=C['surface2'], fg=C['text'])
        _btn(parent, "📂 載入模型", self._load_model, bg=C['surface2'], fg=C['text'])

        self.train_log = tk.Text(parent, height=8, bg=C['bg'], fg=C['text'],
                                 font=('Consolas', 8), bd=0, relief='flat',
                                 insertbackground=C['text'])
        self.train_log.pack(fill='x', padx=10, pady=6)

        _divider(parent)
        _label(parent, "3. 推論（對當前圖分類）", bold=True)
        _btn(parent, "▶ 執行 AI 分類推論",
             self._run_inference, bg=C['green'], fg='#0a1a0a')

    # ── Tab 4：結果 ──────────────────────────────

    def _build_tab_result(self, parent):
        _label(parent, "偵測結果摘要", bold=True)

        self.result_text = tk.Text(parent, bg=C['bg'], fg=C['text'],
                                   font=('Consolas', 8), bd=0, relief='flat',
                                   insertbackground=C['text'])
        self.result_text.pack(fill='both', expand=True, padx=10, pady=6)

        _btn(parent, "📋 複製報告", self._copy_report,
             bg=C['surface2'], fg=C['text'])
        _btn(parent, "💾 儲存 JSON 報告",
             self._save_json_report, bg=C['accent'])

    # ── 事件處理 ─────────────────────────────────

    def _open_image(self):
        path = filedialog.askopenfilename(
            title="開啟圖片",
            filetypes=[("圖片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("所有檔案", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("錯誤", f"無法讀取：{path}")
            return
        self.image_path = path
        self.cv_image = img
        self.display_image = img
        self.channels = split_channels(img)
        self.det_results = []
        self._redisplay()
        h, w = img.shape[:2]
        self.status_var.set(
            f"已載入：{os.path.basename(path)}  ·  {w}×{h} px")

    def _show_channel(self):
        if not self.channels:
            return
        key = self.ch_var.get()
        img = self.channels.get(key, self.cv_image)
        self.display_image = img
        self._redisplay()
        self.status_var.set(f"通道：{key}")

    def _show_quad(self):
        if self.cv_image is None:
            return
        self.display_image = self._make_quad(
            ['R 通道', 'G 通道', 'B 通道', '灰階'])
        self._redisplay()
        self.status_var.set("四格顯示：R / G / B / 灰階")

    def _show_hsv_quad(self):
        if self.cv_image is None:
            return
        self.display_image = self._make_quad(
            ['RGB 原圖', 'HSV-H', 'HSV-S', 'HSV-V'])
        self._redisplay()
        self.status_var.set("HSV 四格顯示")

    def _show_lab_quad(self):
        if self.cv_image is None:
            return
        self.display_image = self._make_quad(
            ['RGB 原圖', 'LAB-L', 'LAB-A', 'LAB-B'])
        self._redisplay()
        self.status_var.set("LAB 四格顯示")

    def _make_quad(self, keys: List[str]) -> np.ndarray:
        imgs = []
        h, w = self.cv_image.shape[:2]
        th, tw = 30, w
        for k in keys[:4]:
            ch = self.channels.get(k, self.cv_image).copy()
            # 標題列
            title_bar = np.zeros((th, tw, 3), dtype=np.uint8)
            title_bar[:] = (40, 40, 60)
            cv2.putText(title_bar, k, (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            imgs.append(np.vstack([title_bar, ch]))
        if len(imgs) < 4:
            imgs += [np.zeros_like(imgs[0])] * (4 - len(imgs))
        top = np.hstack(imgs[:2])
        bot = np.hstack(imgs[2:])
        scale = 0.5
        top = cv2.resize(top, (0, 0), fx=scale, fy=scale)
        bot = cv2.resize(bot, (0, 0), fx=scale, fy=scale)
        return np.vstack([top, bot])

    def _show_original(self):
        if self.cv_image is None:
            return
        self.display_image = self.cv_image
        self._redisplay()
        self.status_var.set("顯示原圖")

    def _show_histogram(self):
        if self.cv_image is None:
            messagebox.showwarning("提示", "請先開啟圖片")
            return
        win = tk.Toplevel(self.root)
        win.title("顏色直方圖")
        win.configure(bg=C['bg'])
        win.geometry("700x420")

        # 計算直方圖並轉為圖像
        h_img = self._draw_histogram_image(self.cv_image)
        ph = cv2pil(h_img, 680, 400)

        lbl = tk.Label(win, image=ph, bg=C['bg'])
        lbl.image = ph
        lbl.pack(padx=10, pady=10)

    def _draw_histogram_image(self, img: np.ndarray) -> np.ndarray:
        h_img = np.ones((300, 670, 3), dtype=np.uint8) * 20
        colors = [(255, 60, 60), (60, 255, 60), (60, 60, 255)]
        labels = ['B', 'G', 'R']
        for ci, (col, lbl) in enumerate(zip(colors, labels)):
            hist = cv2.calcHist([img], [ci], None, [256], [0, 256])
            cv2.normalize(hist, hist, 0, 280, cv2.NORM_MINMAX)
            for x in range(256):
                y = int(hist[x])
                x0 = 10 + x * 2
                cv2.line(h_img, (x0, 290), (x0, 290 - y),
                         tuple(c // 2 + c2 // 2 for c, c2 in zip(col, (40, 40, 40))), 2)
            cv2.putText(h_img, lbl, (10 + ci * 80, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
        return h_img

    def _run_mask_detection(self):
        if self.cv_image is None:
            messagebox.showwarning("提示", "請先開啟圖片")
            return
        min_area = self.v_min_area.get()
        active = [m for m in self.masks if m.enabled]
        if not active:
            messagebox.showwarning("提示", "請至少啟用一個遮罩")
            return

        self.det_results = []
        ann = self.cv_image.copy()

        for m in active:
            res = apply_color_mask(self.cv_image, m, min_area)
            self.det_results.append(res)
            if res.contour_count > 0:
                ann = res.annotated.copy()

        self.display_image = ann
        self._redisplay()
        self._update_result_text()
        self.nb.select(3)

        total = sum(r.contour_count for r in self.det_results)
        self.status_var.set(f"遮罩偵測完成，共找到 {total} 個缺陷區域")

    def _update_result_text(self):
        self.result_text.delete('1.0', 'end')
        lines = [f"偵測時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                 f"圖片：{os.path.basename(self.image_path or '?')}",
                 "=" * 42]
        total_cnt = 0
        total_area = 0.0
        for r in self.det_results:
            lines.append(f"\n[{r.mask_name}]")
            lines.append(f"  缺陷數量：{r.contour_count}")
            lines.append(f"  總面積：{r.total_area_px:.1f} px²")
            for i, (x, y, w, h) in enumerate(r.bboxes):
                lines.append(f"  #{i+1}: ({x},{y}) {w}×{h}px")
            total_cnt  += r.contour_count
            total_area += r.total_area_px
        lines += ["", "=" * 42,
                  f"合計缺陷：{total_cnt}",
                  f"合計面積：{total_area:.1f} px²"]
        self.result_text.insert('end', '\n'.join(lines))

    # ── AI 功能 ──────────────────────────────────

    def _collect_patches(self):
        if not self.det_results:
            messagebox.showwarning("提示", "請先執行遮罩偵測")
            return
        label = self.v_label.get().strip()
        if not label:
            messagebox.showwarning("提示", "請輸入類別標籤")
            return

        count = 0
        for res in self.det_results:
            for (x, y, w, h) in res.bboxes:
                pad = 10
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(self.cv_image.shape[1], x + w + pad)
                y1 = min(self.cv_image.shape[0], y + h + pad)
                patch = self.cv_image[y0:y1, x0:x1]
                if patch.size > 0:
                    self.train_patches.append(patch)
                    self.train_labels.append(label)
                    count += 1

        self.v_sample_count.set(f"樣本數：{len(self.train_patches)}")
        self._log(f"已加入 {count} 個樣本（標籤：{label}）\n")

    def _train_model(self):
        if len(self.train_patches) < 4:
            messagebox.showwarning("提示", "樣本數太少，至少需 4 個")
            return

        def _train():
            self._log("提取 HOG 特徵...\n")
            X = np.array([extract_hog_features(p) for p in self.train_patches])
            y_raw = self.train_labels
            y = self.label_encoder.fit_transform(y_raw)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42,
                stratify=y if len(set(y_raw)) > 1 else None)

            self._log(f"訓練集：{len(X_tr)}，測試集：{len(X_te)}\n")
            self._log("訓練 SVM...\n")
            self.svm_model = SVC(kernel='rbf', probability=True, C=10)
            self.svm_model.fit(X_tr, y_tr)

            acc = self.svm_model.score(X_te, y_te)
            self._log(f"測試準確率：{acc*100:.1f}%\n")
            y_pred = self.svm_model.predict(X_te)
            report = classification_report(
                y_te, y_pred,
                target_names=self.label_encoder.classes_)
            self._log(report + "\n✅ 訓練完成！\n")

        threading.Thread(target=_train, daemon=True).start()

    def _save_model(self):
        if self.svm_model is None:
            messagebox.showwarning("提示", "尚未訓練模型")
            return
        path = filedialog.asksaveasfilename(
            title="儲存模型", initialfile="defect_model.pkl",
            defaultextension=".pkl",
            filetypes=[("PKL", "*.pkl")])
        if path:
            with open(path, 'wb') as f:
                pickle.dump({'model': self.svm_model,
                             'encoder': self.label_encoder}, f)
            messagebox.showinfo("完成", f"模型已儲存：{path}")

    def _load_model(self):
        path = filedialog.askopenfilename(
            title="載入模型", filetypes=[("PKL", "*.pkl")])
        if not path:
            return
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.svm_model = data['model']
            self.label_encoder = data['encoder']
            self._log(f"✅ 模型載入：{os.path.basename(path)}\n"
                      f"   類別：{list(self.label_encoder.classes_)}\n")
        except Exception as e:
            messagebox.showerror("錯誤", str(e))

    def _run_inference(self):
        if self.svm_model is None:
            messagebox.showwarning("提示", "請先訓練或載入模型")
            return
        if not self.det_results:
            messagebox.showwarning("提示", "請先執行遮罩偵測")
            return

        ann = self.cv_image.copy()
        for res in self.det_results:
            for (x, y, w, h) in res.bboxes:
                pad = 10
                x0, y0 = max(0, x-pad), max(0, y-pad)
                x1 = min(self.cv_image.shape[1], x+w+pad)
                y1 = min(self.cv_image.shape[0], y+h+pad)
                patch = self.cv_image[y0:y1, x0:x1]
                if patch.size == 0:
                    continue
                feat = extract_hog_features(patch).reshape(1, -1)
                pred_idx = self.svm_model.predict(feat)[0]
                prob = self.svm_model.predict_proba(feat).max()
                pred_label = self.label_encoder.inverse_transform([pred_idx])[0]
                text = f"{pred_label} {prob*100:.0f}%"
                cv2.rectangle(ann, (x, y), (x+w, y+h), (0, 200, 255), 2)
                cv2.putText(ann, text, (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 200, 255), 1, cv2.LINE_AA)

        self.display_image = ann
        self._redisplay()
        self.status_var.set("✅ AI 推論完成")

    def _log(self, msg: str):
        def _do():
            self.train_log.insert('end', msg)
            self.train_log.see('end')
        self.root.after(0, _do)

    # ── 儲存 ────────────────────────────────────

    def _save_result(self):
        if self.display_image is None:
            messagebox.showwarning("提示", "請先執行分析")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="儲存結果圖",
            initialfile=f"Defect_{ts}.png",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            cv2.imwrite(path, self.display_image)
            messagebox.showinfo("完成", f"已儲存：{path}")

    def _copy_report(self):
        text = self.result_text.get('1.0', 'end')
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def _save_json_report(self):
        if not self.det_results:
            messagebox.showwarning("提示", "請先執行偵測")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="儲存 JSON 報告",
            initialfile=f"Defect_{ts}.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")])
        if not path:
            return
        data = {
            'timestamp': ts,
            'image': self.image_path,
            'results': [
                {
                    'mask': r.mask_name,
                    'count': r.contour_count,
                    'total_area_px': r.total_area_px,
                    'bboxes': r.bboxes,
                }
                for r in self.det_results
            ]
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("完成", f"JSON 報告已儲存：{path}")

    # ── 顯示 ────────────────────────────────────

    def _redisplay(self):
        img = self.display_image
        if img is None:
            self._draw_welcome()
            return
        self.canvas.update_idletasks()
        cw = self.canvas.winfo_width() or 900
        ch = self.canvas.winfo_height() or 600
        ph = cv2pil(img, cw, ch)
        self._photo = ph
        self.canvas.delete('all')
        h = ch // 2 - (ph.height() // 2)
        w = cw // 2 - (ph.width()  // 2)
        self.canvas.create_image(max(0, w), max(0, h),
                                  anchor='nw', image=ph)

    def _draw_welcome(self):
        self.canvas.delete('all')
        cw = self.canvas.winfo_width() or 800
        ch = self.canvas.winfo_height() or 600
        cx, cy = cw // 2, ch // 2
        self.canvas.create_text(cx, cy - 30, text="🔬",
                                 font=('Segoe UI', 44), fill='#2D3148')
        self.canvas.create_text(cx, cy + 28,
                                 text="缺陷視覺分析工具",
                                 font=('Segoe UI', 15), fill='#3D4166')
        self.canvas.create_text(cx, cy + 58,
                                 text="請開啟圖片以開始分析",
                                 font=('Segoe UI', 10), fill='#2D3148')


# ══════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════

def main():
    root = tk.Tk()
    app = DefectApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
