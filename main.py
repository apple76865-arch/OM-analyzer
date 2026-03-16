"""
main.py
AOI 光學量測分析軟體 — 主程式入口
使用 Tkinter 建立桌面 GUI
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from detector import DetectionParams, DetectionResult, detect_objects, draw_results
from calibration import CalibrationManager

# ══════════════════════════════════════════════════════════════
# 色彩主題
# ══════════════════════════════════════════════════════════════
C = {
    'bg':        '#12131A',
    'surface':   '#1E2030',
    'surface2':  '#252840',
    'accent':    '#7C3AED',
    'accent_h':  '#6D28D9',
    'cyan':      '#06B6D4',
    'cyan_h':    '#0891B2',
    'text':      '#E2E8F0',
    'text_dim':  '#64748B',
    'success':   '#22C55E',
    'error':     '#EF4444',
    'warning':   '#F59E0B',
    'gold':      '#EAB308',
    'border':    '#2D3148',
}


# ══════════════════════════════════════════════════════════════
# 輔助 Widget 函式（定義在頂層方便所有處使用）
# ══════════════════════════════════════════════════════════════

def _btn(parent, text, cmd, bg=None, fg='white', size=10, pady=8, side=None):
    bg = bg or C['accent']
    b = tk.Button(parent, text=text, command=cmd,
                  bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
                  font=('Segoe UI', size, 'bold'),
                  bd=0, pady=pady, cursor='hand2', relief='flat')
    if side:
        b.pack(side=side, padx=3, pady=3, fill='x', expand=True)
    else:
        b.pack(fill='x', padx=12, pady=3)
    return b

def _entry(parent, var, width=10):
    return tk.Entry(parent, textvariable=var,
                    bg=C['bg'], fg=C['text'],
                    insertbackground=C['text'],
                    font=('Segoe UI', 10),
                    relief='flat', bd=6, width=width)

def _divider(parent, padx=12, pady=8):
    tk.Frame(parent, bg=C['border'], height=1).pack(fill='x', padx=padx, pady=pady)

def _section_label(parent, text):
    tk.Label(parent, text=text, bg=C['surface'], fg=C['text'],
             font=('Segoe UI', 10, 'bold')).pack(anchor='w', padx=12, pady=(12, 4))


# ══════════════════════════════════════════════════════════════
# 主應用程式類別
# ══════════════════════════════════════════════════════════════

class AOIApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AOI 光學量測分析軟體  v1.0")
        self.root.geometry("1380x820")
        self.root.minsize(1080, 680)
        self.root.configure(bg=C['bg'])

        # ── 圖像狀態 ──────────────────────────────
        self.current_image: np.ndarray | None = None
        self.annotated_image: np.ndarray | None = None
        self.image_path: str | None = None
        self.image_scale: float = 1.0
        self.image_offset: tuple = (0, 0)
        self._photo_image = None

        # ── 校正模式 ──────────────────────────────
        self.calibration_mode: bool = False
        self.calib_points: list = []
        self._pending_mm_per_px: float | None = None   # 等待決定要存哪層

        # ── 偵測 ──────────────────────────────────
        self.calibration = CalibrationManager()
        self.det_params = DetectionParams()
        self.det_result: DetectionResult | None = None

        self._build_ui()
        self._refresh_calib_ui()

    # ╔══════════════════════════════════════════╗
    # ║  UI 建構                                 ║
    # ╚══════════════════════════════════════════╝

    def _build_ui(self):
        self._build_titlebar()
        main = tk.Frame(self.root, bg=C['bg'])
        main.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        self._build_canvas_area(main)
        self._build_right_panel(main)

    # ── 頂部標題列 ────────────────────────────────
    def _build_titlebar(self):
        bar = tk.Frame(self.root, bg=C['surface'], height=52)
        bar.pack(fill='x')
        bar.pack_propagate(False)

        tk.Label(bar, text=" ⬡  AOI Analyzer",
                 bg=C['surface'], fg=C['accent'],
                 font=('Segoe UI', 14, 'bold')).pack(side='left', padx=16)
        _vsep(bar)

        def tb_btn(text, cmd, fg=C['text']):
            b = tk.Button(bar, text=text, command=cmd,
                          bg=C['surface'], fg=fg,
                          activebackground=C['surface2'], activeforeground=C['text'],
                          font=('Segoe UI', 10), bd=0, padx=14, pady=14,
                          cursor='hand2', relief='flat')
            b.pack(side='left')
            return b

        tb_btn("📂 開啟圖片",  self._open_image)
        tb_btn("💾 儲存結果圖", self._save_result_image)
        _vsep(bar)
        self.calib_btn = tb_btn("🔧 校正模式", self._toggle_calib_mode, fg=C['cyan'])

        # 校正狀態燈
        self.calib_dot      = tk.Label(bar, text="●", bg=C['surface'],
                                        fg=C['error'], font=('Segoe UI', 16))
        self.calib_dot.pack(side='left', padx=(4, 0))
        self.calib_dot_text = tk.Label(bar, text="未校正", bg=C['surface'],
                                        fg=C['text_dim'], font=('Segoe UI', 9))
        self.calib_dot_text.pack(side='left', padx=(0, 10))

        tk.Label(bar, text="Optical Measurement  |  v1.0",
                 bg=C['surface'], fg=C['text_dim'],
                 font=('Segoe UI', 8)).pack(side='right', padx=16)

    # ── Canvas 顯示區 ─────────────────────────────
    def _build_canvas_area(self, parent):
        left = tk.Frame(parent, bg=C['bg'])
        left.pack(side='left', fill='both', expand=True, padx=(0, 8))

        self.canvas = tk.Canvas(left, bg='#0A0B10',
                                highlightthickness=1,
                                highlightbackground=C['border'],
                                cursor='crosshair')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Button-1>', self._on_canvas_click)
        self.canvas.bind('<Motion>',   self._on_canvas_hover)
        self.canvas.bind('<Configure>', lambda e: self._redisplay())

        self.status_var = tk.StringVar(value="請開啟 OM 圖片以開始分析")
        tk.Label(left, textvariable=self.status_var,
                 bg=C['surface'], fg=C['text_dim'],
                 font=('Segoe UI', 9), anchor='w', padx=10, pady=5
                 ).pack(fill='x', pady=(4, 0))

        self.canvas.after(100, self._draw_welcome)

    # ── 右側控制面板 ──────────────────────────────
    def _build_right_panel(self, parent):
        panel = tk.Frame(parent, bg=C['surface'], width=300)
        panel.pack(side='right', fill='y')
        panel.pack_propagate(False)

        nb = ttk.Notebook(panel)
        nb.pack(fill='both', expand=True, padx=6, pady=8)
        _style_notebook()
        self.notebook = nb

        t1 = tk.Frame(nb, bg=C['surface']); nb.add(t1, text='📐 校正')
        t2 = tk.Frame(nb, bg=C['surface']); nb.add(t2, text='🔍 偵測')
        t3 = tk.Frame(nb, bg=C['surface']); nb.add(t3, text='📊 結果')

        self._build_tab_calib(t1)
        self._build_tab_detect(t2)
        self._build_tab_result(t3)

    # ╔══════════════════════════════════════════╗
    # ║  Tab 1：校正                             ║
    # ╚══════════════════════════════════════════╝
    def _build_tab_calib(self, parent):
        # ── [第一層] OM 系統校正卡片 ──────────────
        _section_label(parent, "🔬 第一層：OM 系統校正")

        om_card = tk.Frame(parent, bg=C['surface2'])
        om_card.pack(fill='x', padx=12, pady=4)

        tk.Label(om_card, text="固定物鏡 / 固定放大倍率\n設定一次後即可鎖定長期使用",
                 bg=C['surface2'], fg=C['text_dim'],
                 font=('Segoe UI', 8), justify='left').pack(anchor='w', padx=8, pady=(6, 4))

        self.om_info_label = tk.Label(om_card, text="OM 系統校正：未設定",
                                       bg=C['surface2'], fg=C['text_dim'],
                                       font=('Segoe UI', 9, 'bold'),
                                       justify='left', wraplength=260)
        self.om_info_label.pack(anchor='w', padx=8, pady=(0, 6))

        # OM 操作按鈕列
        om_btns = tk.Frame(om_card, bg=C['surface2'])
        om_btns.pack(fill='x', padx=6, pady=(0, 6))
        self.om_lock_btn = tk.Button(om_btns, text="🔒 鎖定 OM 校正",
                                      command=self._lock_om_calib,
                                      bg=C['gold'], fg='#1a1a00',
                                      font=('Segoe UI', 9, 'bold'),
                                      bd=0, padx=8, pady=6, cursor='hand2')
        self.om_lock_btn.pack(side='left', padx=(2, 2), fill='x', expand=True)

        tk.Button(om_btns, text="🔓 解鎖",
                  command=self._unlock_om_calib,
                  bg=C['surface'], fg=C['text_dim'],
                  font=('Segoe UI', 9), bd=0, padx=8, pady=6, cursor='hand2'
                  ).pack(side='left', padx=(0, 2), fill='x', expand=True)

        _divider(parent)

        # ── [第二層] 工作校正 ────────────────────
        _section_label(parent, "📏 第二層：工作校正（可覆蓋）")

        # 當前有效校正狀態
        curr_card = tk.Frame(parent, bg='#1A2236')
        curr_card.pack(fill='x', padx=12, pady=4)
        tk.Label(curr_card, text="當前有效校正值",
                 bg='#1A2236', fg=C['text_dim'], font=('Segoe UI', 8)
                 ).pack(anchor='w', padx=8, pady=(6, 2))
        self.calib_info_label = tk.Label(curr_card, text="尚未校正",
                                          bg='#1A2236', fg=C['error'],
                                          font=('Segoe UI', 10, 'bold'),
                                          justify='left', wraplength=260)
        self.calib_info_label.pack(anchor='w', padx=8, pady=(0, 8))

        # 互動式校正按鈕
        self.calib_mode_btn = _btn(parent, "🔧 開啟互動校正模式",
                                   self._toggle_calib_mode,
                                   bg=C['cyan'], fg='#0f172a')

        _divider(parent)

        # 手動輸入
        _section_label(parent, "⌨ 手動輸入校正值")
        grid = tk.Frame(parent, bg=C['surface'])
        grid.pack(fill='x', padx=12, pady=4)
        grid.columnconfigure(1, weight=1)

        tk.Label(grid, text="已知長度 (mm):",
                 bg=C['surface'], fg=C['text_dim'], font=('Segoe UI', 9)
                 ).grid(row=0, column=0, sticky='w', pady=3)
        self.v_known_mm = tk.StringVar(value="1.0")
        _entry(grid, self.v_known_mm).grid(row=0, column=1, padx=(8, 0), pady=3, sticky='e')

        tk.Label(grid, text="對應像素數 (px):",
                 bg=C['surface'], fg=C['text_dim'], font=('Segoe UI', 9)
                 ).grid(row=1, column=0, sticky='w', pady=3)
        self.v_known_px = tk.StringVar(value="500")
        _entry(grid, self.v_known_px).grid(row=1, column=1, padx=(8, 0), pady=3, sticky='e')

        # 套用按鈕列
        apply_row = tk.Frame(parent, bg=C['surface'])
        apply_row.pack(fill='x', padx=12, pady=3)
        _btn(apply_row, "✅ 套用為工作校正", self._apply_session_calib,
             bg=C['accent'], fg='white', side='left')
        _btn(apply_row, "🔬 存為 OM 校正", self._apply_as_om_calib,
             bg=C['gold'], fg='#1a1a00', side='left')

        _divider(parent)

        # 清除按鈕列
        clr_row = tk.Frame(parent, bg=C['surface'])
        clr_row.pack(fill='x', padx=12, pady=2)
        tk.Button(clr_row, text="清除工作校正",
                  command=self._clear_session_calib,
                  bg=C['surface2'], fg=C['text_dim'],
                  font=('Segoe UI', 9), bd=0, padx=8, pady=6, cursor='hand2'
                  ).pack(side='left', fill='x', expand=True, padx=(0, 3))
        tk.Button(clr_row, text="清除全部",
                  command=self._clear_all_calib,
                  bg=C['surface2'], fg=C['error'],
                  font=('Segoe UI', 9), bd=0, padx=8, pady=6, cursor='hand2'
                  ).pack(side='left', fill='x', expand=True, padx=(3, 0))

    # ╔══════════════════════════════════════════╗
    # ║  Tab 2：偵測參數                         ║
    # ╚══════════════════════════════════════════╝
    def _build_tab_detect(self, parent):
        _section_label(parent, "邊緣偵測參數")

        self.v_canny_lo  = self._add_slider(parent, "Canny 低閾值",           0, 255,  50)
        self.v_canny_hi  = self._add_slider(parent, "Canny 高閾值",           0, 255, 150)
        self.v_blur      = self._add_slider(parent, "高斯模糊核心 (奇數)",     1,  21,   5)
        self.v_min_area  = self._add_slider(parent, "最小輪廓面積 (×100 px²)", 1, 200,  10)
        self.v_dilate    = self._add_slider(parent, "邊緣膨脹次數",             0,   8,   1)

        _divider(parent)

        _btn(parent, "▶   開始分析", self._run_detection,
             bg=C['accent'], fg='white', size=12, pady=12)
        _btn(parent, "↺   重置為預設參數", self._reset_params,
             bg=C['surface2'], fg=C['text_dim'])

        self.v_show_edge = tk.BooleanVar(value=False)
        tk.Checkbutton(parent, text="顯示邊緣偵測預覽圖",
                       variable=self.v_show_edge,
                       command=self._redisplay_with_result,
                       bg=C['surface'], fg=C['text_dim'],
                       selectcolor=C['surface2'],
                       activebackground=C['surface'],
                       font=('Segoe UI', 9)).pack(anchor='w', padx=14, pady=(8, 0))

        # 演算法說明
        _divider(parent)
        info = (
            "偵測流程：\n"
            "1. GaussianBlur 去除雜訊\n"
            "2. Canny 抓取邊緣\n"
            "3. Dilate 連接斷邊\n"
            "4. RETR_TREE 取完整輪廓\n"
            "5. 面積排序 → 最大=外框, 次大=晶片"
        )
        tk.Label(parent, text=info,
                 bg=C['surface'], fg=C['text_dim'],
                 font=('Segoe UI', 8), justify='left'
                 ).pack(anchor='w', padx=14, pady=4)

    def _add_slider(self, parent, label, lo, hi, default) -> tk.IntVar:
        row = tk.Frame(parent, bg=C['surface'])
        row.pack(fill='x', padx=12, pady=(5, 0))
        tk.Label(row, text=label, bg=C['surface'], fg=C['text_dim'],
                 font=('Segoe UI', 9)).pack(side='left')
        var = tk.IntVar(value=default)
        tk.Label(row, textvariable=var, bg=C['surface'],
                 fg=C['cyan'], font=('Segoe UI', 9, 'bold'), width=4
                 ).pack(side='right')
        tk.Scale(parent, from_=lo, to=hi, orient='horizontal', variable=var,
                 bg=C['surface'], fg=C['text'], troughcolor=C['bg'],
                 activebackground=C['accent'], highlightthickness=0,
                 bd=0, showvalue=False, sliderlength=16
                 ).pack(fill='x', padx=12, pady=(1, 0))
        return var

    # ╔══════════════════════════════════════════╗
    # ║  Tab 3：結果                             ║
    # ╚══════════════════════════════════════════╝
    def _build_tab_result(self, parent):
        _section_label(parent, "量測結果")

        dirs = [('left', '⬅ 左側'), ('right', '➡ 右側'),
                ('top', '⬆ 上方'),  ('bottom', '⬇ 下方')]
        self.result_vars: dict[str, tuple[tk.StringVar, tk.StringVar]] = {}

        card = tk.Frame(parent, bg=C['surface2'])
        card.pack(fill='x', padx=12, pady=4)

        for i, (key, lbl) in enumerate(dirs):
            row = tk.Frame(card, bg=C['surface2'])
            row.pack(fill='x', padx=8, pady=5)
            tk.Label(row, text=lbl, bg=C['surface2'], fg=C['text_dim'],
                     font=('Segoe UI', 10), width=8, anchor='w').pack(side='left')
            mm_v = tk.StringVar(value="─")
            px_v = tk.StringVar(value="─")
            self.result_vars[key] = (px_v, mm_v)
            tk.Label(row, textvariable=mm_v, bg=C['surface2'],
                     fg=C['cyan'], font=('Segoe UI', 11, 'bold')).pack(side='right')
            tk.Label(row, textvariable=px_v, bg=C['surface2'],
                     fg=C['text_dim'], font=('Segoe UI', 9)).pack(side='right', padx=6)
            if i < len(dirs) - 1:
                tk.Frame(card, bg=C['border'], height=1).pack(fill='x', padx=4)

        _divider(parent)

        _section_label(parent, "置中偏移量")
        offset_card = tk.Frame(parent, bg=C['surface2'])
        offset_card.pack(fill='x', padx=12, pady=4)
        self.v_offset_x = tk.StringVar(value="X: ─")
        self.v_offset_y = tk.StringVar(value="Y: ─")
        tk.Label(offset_card, textvariable=self.v_offset_x,
                 bg=C['surface2'], fg=C['warning'],
                 font=('Segoe UI', 11, 'bold')).pack(anchor='w', padx=8, pady=(8, 2))
        tk.Label(offset_card, textvariable=self.v_offset_y,
                 bg=C['surface2'], fg=C['warning'],
                 font=('Segoe UI', 11, 'bold')).pack(anchor='w', padx=8, pady=(0, 8))

        _divider(parent)
        _btn(parent, "📋 複製結果到剪貼簿", self._copy_results,
             bg=C['surface2'], fg=C['text'])
        _btn(parent, "💾 儲存文字報告", self._save_report,
             bg=C['accent'], fg='white')

    # ╔══════════════════════════════════════════╗
    # ║  事件處理                                ║
    # ╚══════════════════════════════════════════╝

    def _open_image(self):
        path = filedialog.askopenfilename(
            title="開啟 OM 圖片",
            filetypes=[("圖片檔案", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("所有檔案", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("錯誤", f"無法讀取圖片：\n{path}")
            return
        self.image_path = path
        self.current_image = img
        self.annotated_image = None
        self.det_result = None
        self._clear_result_display()
        self._display_image(img)
        h, w = img.shape[:2]
        self.status_var.set(f"已載入：{os.path.basename(path)}  ·  {w} × {h} px")

    # ── 校正模式切換 ──────────────────────────────
    def _toggle_calib_mode(self):
        self.calibration_mode = not self.calibration_mode
        self.calib_points.clear()
        self.canvas.delete('calib')
        self.canvas.delete('calib_temp')

        if self.calibration_mode:
            self.calib_btn.config(text="❌ 取消校正模式", fg=C['error'])
            self.calib_mode_btn.config(text="❌ 取消校正模式",
                                       bg=C['error'], fg='white')
            self.canvas.config(bg='#120A1A')
            self.status_var.set("校正模式 ── 請點選圖片上「第 1 個」參考點")
            if self.current_image is None:
                messagebox.showinfo("提示", "請先開啟圖片再進行校正")
                self._toggle_calib_mode()
        else:
            self.calib_btn.config(text="🔧 校正模式", fg=C['cyan'])
            self.calib_mode_btn.config(text="🔧 開啟互動校正模式",
                                       bg=C['cyan'], fg='#0f172a')
            self.canvas.config(bg='#0A0B10')
            self.status_var.set("校正模式已關閉")

    def _on_canvas_click(self, event):
        if not self.calibration_mode or self.current_image is None:
            return
        img_x = (event.x - self.image_offset[0]) / self.image_scale
        img_y = (event.y - self.image_offset[1]) / self.image_scale
        self.calib_points.append((event.x, event.y, img_x, img_y))

        r = 6
        self.canvas.create_oval(event.x-r, event.y-r, event.x+r, event.y+r,
                                 fill=C['cyan'], outline='white', width=1, tags='calib')
        self.canvas.create_text(event.x+10, event.y-10,
                                 text=f"P{len(self.calib_points)}",
                                 fill=C['cyan'], font=('Segoe UI', 9, 'bold'), tags='calib')

        if len(self.calib_points) == 2:
            p1, p2 = self.calib_points
            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1],
                                     fill=C['cyan'], width=2, dash=(6, 3), tags='calib')
            px_dist = ((p2[2]-p1[2])**2 + (p2[3]-p1[3])**2) ** 0.5

            actual_mm = simpledialog.askfloat(
                "輸入實際長度",
                f"兩點間像素距離：{px_dist:.2f} px\n\n請輸入此段在現實中的長度 (mm)：",
                minvalue=0.0001, parent=self.root)

            if actual_mm:
                mm_per_px = actual_mm / px_dist
                self._pending_mm_per_px = mm_per_px
                self._ask_save_layer(mm_per_px, actual_mm, px_dist)

            self._toggle_calib_mode()

    def _ask_save_layer(self, mm_per_px: float, ref_mm: float, ref_px: float):
        """詢問要把校正值存到哪一層"""
        win = tk.Toplevel(self.root)
        win.title("選擇儲存方式")
        win.configure(bg=C['surface'])
        win.resizable(False, False)
        win.grab_set()

        # 置中
        win.geometry("380x220")
        win.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - 380) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - 220) // 2
        win.geometry(f"380x220+{x}+{y}")

        tk.Label(win, text="校正值已計算完成",
                 bg=C['surface'], fg=C['text'],
                 font=('Segoe UI', 12, 'bold')).pack(pady=(18, 4))
        tk.Label(win,
                 text=f"1 px = {mm_per_px:.6f} mm  ({1/mm_per_px:.2f} px/mm)",
                 bg=C['surface'], fg=C['cyan'],
                 font=('Segoe UI', 11, 'bold')).pack()
        tk.Label(win, text="請選擇儲存方式：",
                 bg=C['surface'], fg=C['text_dim'],
                 font=('Segoe UI', 9)).pack(pady=(10, 6))

        btn_row = tk.Frame(win, bg=C['surface'])
        btn_row.pack(fill='x', padx=20)

        def save_om():
            self.calibration.save(mm_per_px, ref_mm, ref_px, as_om=True)
            self._refresh_calib_ui()
            win.destroy()
            messagebox.showinfo("完成", "已儲存為 OM 系統校正 🔒\n此值將長期保存並鎖定。")

        def save_session():
            self.calibration.save(mm_per_px, ref_mm, ref_px, as_om=False)
            self._refresh_calib_ui()
            win.destroy()
            messagebox.showinfo("完成", "已儲存為工作校正。\n（不影響 OM 系統校正）")

        tk.Button(btn_row, text="🔬 儲存為 OM 系統校正",
                  command=save_om, bg=C['gold'], fg='#1a1a00',
                  font=('Segoe UI', 10, 'bold'), bd=0, padx=10, pady=10,
                  cursor='hand2').pack(side='left', fill='x', expand=True, padx=(0, 4))
        tk.Button(btn_row, text="📏 儲存為工作校正",
                  command=save_session, bg=C['accent'], fg='white',
                  font=('Segoe UI', 10, 'bold'), bd=0, padx=10, pady=10,
                  cursor='hand2').pack(side='left', fill='x', expand=True, padx=(4, 0))

        tk.Button(win, text="取消，不儲存",
                  command=win.destroy, bg=C['surface'], fg=C['text_dim'],
                  font=('Segoe UI', 9), bd=0, pady=6, cursor='hand2'
                  ).pack(pady=(10, 0))

    def _on_canvas_hover(self, event):
        if not self.calibration_mode or len(self.calib_points) != 1:
            return
        p1 = self.calib_points[0]
        self.canvas.delete('calib_temp')
        self.canvas.create_line(p1[0], p1[1], event.x, event.y,
                                 fill=C['cyan'], width=1, dash=(4, 4), tags='calib_temp')
        img_x = (event.x - self.image_offset[0]) / self.image_scale
        img_y = (event.y - self.image_offset[1]) / self.image_scale
        d = ((img_x - p1[2])**2 + (img_y - p1[3])**2) ** 0.5
        self.status_var.set(
            f"校正模式 ── 請點選「第 2 個」參考點  ·  目前距離：{d:.1f} px")

    # ── 校正儲存操作 ──────────────────────────────
    def _apply_session_calib(self):
        mm, px = self._parse_manual_input()
        if mm is None:
            return
        mm_per_px = mm / px
        self.calibration.save(mm_per_px, mm, px, as_om=False)
        self._refresh_calib_ui()
        messagebox.showinfo("工作校正完成",
                            f"已儲存工作校正！\n{px} px = {mm} mm\n1 px = {mm_per_px:.6f} mm")

    def _apply_as_om_calib(self):
        if self.calibration.is_om_locked:
            if not messagebox.askyesno("警告",
                    "OM 系統校正目前已鎖定！\n確定要用新值覆蓋並重新鎖定嗎？"):
                return
        mm, px = self._parse_manual_input()
        if mm is None:
            return
        mm_per_px = mm / px
        self.calibration.save(mm_per_px, mm, px, as_om=True)
        self._refresh_calib_ui()
        messagebox.showinfo("OM 系統校正完成",
                            f"✅ 已儲存並鎖定 OM 系統校正！\n\n"
                            f"{px} px = {mm} mm\n1 px = {mm_per_px:.6f} mm\n\n"
                            f"🔒 此值防止誤覆蓋，解鎖前不可更改。")

    def _parse_manual_input(self):
        try:
            mm = float(self.v_known_mm.get())
            px = float(self.v_known_px.get())
            if mm <= 0 or px <= 0:
                raise ValueError
            return mm, px
        except ValueError:
            messagebox.showerror("錯誤", "請輸入有效的正數值")
            return None, None

    def _lock_om_calib(self):
        if not self.calibration.is_calibrated():
            messagebox.showwarning("提示", "尚未有任何校正值，請先設定校正。")
            return
        if self.calibration.om_mm_per_pixel is None:
            # 把當前工作校正升格為 OM 校正
            mpp = self.calibration.session_mm_per_pixel
            self.calibration.save_om_calibration(
                mpp,
                self.calibration.session_reference_mm or 1.0,
                self.calibration.session_reference_px or (1.0/mpp),
                locked=True)
        else:
            self.calibration.is_om_locked = True
            from calibration import _load_json, _save_json, OM_FILE
            d = _load_json(OM_FILE)
            d['is_locked'] = True
            _save_json(OM_FILE, d)
        self._refresh_calib_ui()
        messagebox.showinfo("已鎖定", "🔒 OM 系統校正已鎖定！")

    def _unlock_om_calib(self):
        if self.calibration.om_mm_per_pixel is None:
            messagebox.showinfo("提示", "尚未設定 OM 系統校正。")
            return
        self.calibration.unlock_om()
        self._refresh_calib_ui()
        messagebox.showinfo("已解鎖", "🔓 OM 系統校正已解鎖，可重新設定。")

    def _clear_session_calib(self):
        if messagebox.askyesno("確認", "清除工作校正？\n（OM 系統校正不受影響）"):
            self.calibration.clear_session()
            self._refresh_calib_ui()

    def _clear_all_calib(self):
        if messagebox.askyesno("確認", "確定清除全部校正資料（含 OM 系統校正）？\n此操作無法復原！"):
            self.calibration.clear()
            self._refresh_calib_ui()

    # ── 偵測 ────────────────────────────────────
    def _run_detection(self):
        if self.current_image is None:
            messagebox.showwarning("提示", "請先開啟圖片")
            return

        kernel = self.v_blur.get()
        if kernel % 2 == 0:
            kernel += 1
        self.det_params.blur_kernel  = kernel
        self.det_params.canny_low    = self.v_canny_lo.get()
        self.det_params.canny_high   = self.v_canny_hi.get()
        self.det_params.min_area     = self.v_min_area.get() * 100
        self.det_params.dilate_iter  = self.v_dilate.get()

        result = detect_objects(self.current_image, self.det_params)
        self.det_result = result

        if not result.success:
            self.status_var.set("⚠ 偵測失敗")
            messagebox.showwarning("偵測失敗", result.message)
            return

        self.annotated_image = draw_results(
            self.current_image, result, calibration=self.calibration, show_gaps=True)
        self._display_image(self.annotated_image)
        self._update_result_display(result)
        self.notebook.select(2)
        self.status_var.set(f"✅ {result.message}  ·  綠框=外框  藍框=晶片")

    def _reset_params(self):
        self.v_canny_lo.set(50)
        self.v_canny_hi.set(150)
        self.v_blur.set(5)
        self.v_min_area.set(10)
        self.v_dilate.set(1)

    # ╔══════════════════════════════════════════╗
    # ║  圖像顯示                                ║
    # ╚══════════════════════════════════════════╝

    def _display_image(self, cv_img: np.ndarray):
        self.root.update_idletasks()
        cw = self.canvas.winfo_width() or 900
        ch = self.canvas.winfo_height() or 600

        h, w = cv_img.shape[:2]
        scale = min(cw / w, ch / h) * 0.97
        self.image_scale = scale
        nw, nh = int(w * scale), int(h * scale)
        ox = (cw - nw) // 2
        oy = (ch - nh) // 2
        self.image_offset = (ox, oy)

        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        self._photo_image = ImageTk.PhotoImage(pil)

        self.canvas.delete('all')
        self.canvas.create_image(ox, oy, anchor='nw', image=self._photo_image)
        self.canvas.create_text(cw // 2, 6,
                                 text=f"{w} × {h} px  │  顯示比例 {scale:.2f}×",
                                 fill='#2D3148', font=('Segoe UI', 8), anchor='n')

    def _redisplay(self):
        img = self.annotated_image if self.annotated_image is not None else self.current_image
        if img is not None:
            self._display_image(img)
        else:
            self._draw_welcome()

    def _redisplay_with_result(self):
        if self.det_result and self.det_result.success:
            if self.v_show_edge.get() and self.det_result.edge_image is not None:
                self._display_image(cv2.cvtColor(self.det_result.edge_image,
                                                  cv2.COLOR_GRAY2BGR))
            elif self.annotated_image is not None:
                self._display_image(self.annotated_image)

    def _draw_welcome(self):
        self.canvas.delete('all')
        cw = self.canvas.winfo_width() or 800
        ch = self.canvas.winfo_height() or 600
        cx, cy = cw // 2, ch // 2
        self.canvas.create_text(cx, cy - 28, text="📂",
                                 font=('Segoe UI', 42), fill='#2D3148', anchor='center')
        self.canvas.create_text(cx, cy + 28, text="請開啟 OM 圖片以開始分析",
                                 font=('Segoe UI', 14), fill='#3D4166', anchor='center')
        self.canvas.create_text(cx, cy + 58, text="支援格式：JPG · PNG · BMP · TIFF",
                                 font=('Segoe UI', 10), fill='#2D3148', anchor='center')

    # ╔══════════════════════════════════════════╗
    # ║  結果顯示 / UI 更新                      ║
    # ╚══════════════════════════════════════════╝

    def _refresh_calib_ui(self):
        """更新校正 tab 及標題列的所有校正相關 UI"""
        cal = self.calibration

        # ── OM 系統校正卡片 ──────────────────────
        if cal.om_mm_per_pixel is not None:
            px_mm = 1.0 / cal.om_mm_per_pixel
            lock_txt = " 🔒 已鎖定" if cal.is_om_locked else " 🔓 未鎖定"
            info = (f"1 px = {cal.om_mm_per_pixel:.6f} mm\n"
                    f"({px_mm:.2f} px/mm)  {lock_txt}\n"
                    f"設定日期：{cal.om_calibration_date}")
            self.om_info_label.config(text=info,
                                       fg=C['gold'] if cal.is_om_locked else C['warning'])
            self.om_lock_btn.config(text="🔒 鎖定 OM 校正" if not cal.is_om_locked
                                    else "🔒 OM 已鎖定", state='normal')
        else:
            self.om_info_label.config(text="OM 系統校正：未設定", fg=C['text_dim'])

        # ── 當前有效校正 ─────────────────────────
        if cal.is_calibrated():
            self.calib_info_label.config(text=cal.get_summary(), fg=C['success'])
            self.calib_dot.config(fg=C['success'])
            self.calib_dot_text.config(text="已校正")
        else:
            self.calib_info_label.config(text="尚未校正", fg=C['error'])
            self.calib_dot.config(fg=C['error'])
            self.calib_dot_text.config(text="未校正")

    def _update_result_display(self, result: DetectionResult):
        for key, (px_v, mm_v) in self.result_vars.items():
            gap_px = getattr(result.gaps, key)
            px_v.set(f"{gap_px:.1f} px")
            if self.calibration.is_calibrated():
                mm_v.set(f"{self.calibration.pixels_to_mm(gap_px):.4f} mm")
            else:
                mm_v.set("需校正")

        ox = result.gaps.center_offset_x()
        oy_val = result.gaps.center_offset_y()

        def fmt(v, axis):
            if axis == 'X':
                direction = "左偏" if v > 0 else "右偏"
            else:
                direction = "上偏" if v > 0 else "下偏"
            if self.calibration.is_calibrated():
                mm = self.calibration.pixels_to_mm(abs(v))
                return f"{axis}: {direction} {mm:.4f} mm  ({v:+.1f} px)"
            return f"{axis}: {direction}  {v:+.1f} px"

        self.v_offset_x.set(fmt(ox, 'X'))
        self.v_offset_y.set(fmt(oy_val, 'Y'))

    def _clear_result_display(self):
        for px_v, mm_v in self.result_vars.values():
            px_v.set("─"); mm_v.set("─")
        self.v_offset_x.set("X: ─")
        self.v_offset_y.set("Y: ─")

    # ── 匯出 ────────────────────────────────────
    def _save_result_image(self):
        if self.annotated_image is None:
            messagebox.showwarning("提示", "請先執行偵測")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="儲存結果圖片", initialfile=f"AOI_Result_{ts}.png",
            defaultextension=".png",
            filetypes=[("PNG 圖片", "*.png"), ("JPEG 圖片", "*.jpg")])
        if path:
            cv2.imwrite(path, self.annotated_image)
            messagebox.showinfo("儲存成功", f"結果圖片已儲存：\n{path}")

    def _copy_results(self):
        if self.det_result is None or not self.det_result.success:
            messagebox.showwarning("提示", "請先成功執行偵測")
            return
        cal = self.calibration
        lines = ["AOI 光學量測結果", "=" * 36,
                 f"圖片：{os.path.basename(self.image_path) if self.image_path else 'N/A'}"]
        if cal.is_calibrated():
            lines.append(f"校正：1 px = {cal.mm_per_pixel:.6f} mm")
        lines.append("")
        labels = {'left': '左側', 'right': '右側', 'top': '上方', 'bottom': '下方'}
        for key, (px_v, mm_v) in self.result_vars.items():
            lines.append(f"  {labels[key]}間距：{px_v.get()}  /  {mm_v.get()}")
        lines += ["", f"  {self.v_offset_x.get()}", f"  {self.v_offset_y.get()}"]
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        messagebox.showinfo("複製成功", "結果已複製到剪貼簿！")

    def _save_report(self):
        if self.det_result is None or not self.det_result.success:
            messagebox.showwarning("提示", "請先成功執行偵測")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="儲存量測報告", initialfile=f"AOI_Report_{ts}.txt",
            defaultextension=".txt", filetypes=[("文字檔案", "*.txt")])
        if not path:
            return
        cal = self.calibration
        lines = ["AOI 光學量測分析報告",
                 f"生成時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                 "=" * 44]
        if self.image_path:
            lines.append(f"分析圖片：{self.image_path}")
        if cal.om_mm_per_pixel:
            lines.append(f"OM 系統校正：1 px = {cal.om_mm_per_pixel:.6f} mm"
                         + (" 🔒" if cal.is_om_locked else ""))
        if cal.is_calibrated():
            lines.append(f"有效校正值：1 px = {cal.mm_per_pixel:.6f} mm")
        else:
            lines.append("校正狀態：未校正 (僅提供像素值)")
        lines += ["", "偵測參數：",
                  f"  Canny：{self.det_params.canny_low} / {self.det_params.canny_high}",
                  f"  模糊核心：{self.det_params.blur_kernel}",
                  f"  最小面積：{self.det_params.min_area} px²",
                  f"  膨脹次數：{self.det_params.dilate_iter}",
                  "", "量測結果：", "-" * 30]
        labels = {'left': '左側', 'right': '右側', 'top': '上方', 'bottom': '下方'}
        for key, (px_v, mm_v) in self.result_vars.items():
            lines.append(f"  {labels[key]}間距：{px_v.get()}  │  {mm_v.get()}")
        lines += ["", "置中偏移量：",
                  f"  {self.v_offset_x.get()}", f"  {self.v_offset_y.get()}"]
        with open(path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        messagebox.showinfo("儲存成功", f"報告已儲存：\n{path}")


# ══════════════════════════════════════════════════════════════
# 輔助函式
# ══════════════════════════════════════════════════════════════

def _vsep(bar):
    """標題列垂直分隔線"""
    tk.Frame(bar, bg=C['border'], width=1).pack(side='left', fill='y', pady=10)

def _style_notebook():
    s = ttk.Style()
    s.theme_use('clam')
    s.configure('TNotebook', background=C['surface'], borderwidth=0)
    s.configure('TNotebook.Tab', background=C['bg'], foreground=C['text_dim'],
                padding=[14, 8], font=('Segoe UI', 9))
    s.map('TNotebook.Tab',
          background=[('selected', C['surface2'])],
          foreground=[('selected', C['text'])])


# ══════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════

def main():
    root = tk.Tk()
    root.configure(bg=C['bg'])
    AOIApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()
