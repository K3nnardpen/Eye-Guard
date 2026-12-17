"""Eye Guard Adaptive Fuzzy Dashboard
Features:
- Two-Stage Hybrid Eye Tracking (MediaPipe 32 Eye Landmarks + Haar Cascade Fallback)
- Passive Anti-Spoofing (Procrustes-Normalized Facial Shape Deformation)
- Self-Calibrating Adaptive Zero-Order Sugeno Fuzzy Inference System
- Scientific Fatigue Accumulator (OSHA/AOA Diopter & 20-20-20 Recovery)
- Fullscreen Lockout + Windows Keyboard/Mouse Block

Install: python -m pip install opencv-python mediapipe numpy pillow
Run:     python eye_guard_adaptive.py (Run as Administrator on Windows for Input Lock)
"""
import collections
import ctypes
import sys
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

# --- KONSTANTA SISTEM ---
CAMERA_INDEX = 0
IPD_CM = 6.3
ASSUMED_HFOV_DEG = 60
CALIBRATION_SECONDS = 5
EMA_ALPHA = 0.22
SMOOTH_WINDOW = 15
ALERT_COOLDOWN_SEC = 15

# Konstanta Anti-Spoofing (Liveness Detection)
LIVENESS_WINDOW = 100       # ~4-5 detik riwayat frame
LIVENESS_MIN_FRAMES = 60    # Minimal frame sebelum mengevaluasi liveness
LIVENESS_THRESHOLD = 0.013  # Ambang batas variansi bentuk (di bawah ini = foto statis)

# Palet Warna UI
BG, PANEL, PANEL2 = "#101827", "#192538", "#22334b"
TEXT, MUTED, ACCENT = "#edf3fb", "#9aabc0", "#55b8ff"
GREEN, YELLOW, RED, ORANGE = "#35c98a", "#f4c15d", "#ff5d68", "#ff9a54"

# Indeks Landmark MediaPipe Face Mesh
L_IRIS, R_IRIS = 468, 473
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# 19 Titik Kunci Ekspresi & 3D Parallax untuk Anti-Spoofing
SHAPE_LANDMARKS = [
    70, 105, 107, 336, 334, 300,   # Alis (cemberut / angkat alis)
    159, 145, 386, 374,            # Kelopak mata (kedip)
    1, 4,                          # Ujung hidung (efek 3D parallax)
    61, 291, 13, 14,               # Sudut & bukaan bibir (senyum / bicara)
    152, 234, 454                  # Dagu & pipi kiri-kanan (kontur 3D)
]


# ==========================================
# 1. FUNGSI UTILITAS & MATEMATIKA FUZZY
# ==========================================

def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def trimf(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    return (x - a) / (b - a) if x < b else (c - x) / (c - b)


def trapmf(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def set_input_block(block: bool):
    """Blokir keyboard & mouse di Windows (memerlukan Run as Administrator)."""
    try:
        ctypes.windll.user32.BlockInput(bool(block))
    except Exception:
        pass


def beep():
    try:
        import winsound
        winsound.Beep(1000, 400)
    except (ImportError, RuntimeError):
        sys.stdout.write("\a")
        sys.stdout.flush()


# ==========================================
# 2. MODEL AI: FUZZY & SCIENTIFIC FATIGUE
# ==========================================

def scientific_fatigue_rate(distance_cm, lighting_stress):
    """
    Laju perubahan Fatigue Meter (% per detik) berdasarkan standar OSHA/AOA:
    - < 35 cm  : Sangat Dekat (> 2.85 D) -> 60 detik (100 / 60)
    - 35-49 cm : Dekat (2.0 - 2.85 D)    -> 300 detik (100 / 300)
    - >= 50 cm : Sedang/Aman (<= 2.0 D)  -> Pulih 20 detik (-5.0%/dtk) jika cahaya baik
    """
    light_mult = 1.0 + (0.5 * clamp(lighting_stress, 0.0, 1.0))

    if distance_cm < 35.0:
        return (100.0 / 60.0) * light_mult
    elif distance_cm < 50.0:
        return (100.0 / 300.0) * light_mult
    else:
        if lighting_stress >= 0.55:
            return (100.0 / 900.0) * light_mult  # Jarak aman tapi ruangan gelap (15 menit)
        return -5.0                              # Pemulihan 20 detik (Aturan 20-20-20)


def fuzzy_risk(distance, ambient, contrast, baseline):
    """Adaptive distance/light memberships + zero-order Sugeno output."""
    dr = distance / max(baseline["distance"], 1.0)
    close = trapmf(dr, 0.0, 0.0, 0.76, 0.92)
    normal = trimf(dr, 0.78, 1.0, 1.25)
    far = trapmf(dr, 1.12, 1.32, 2.0, 2.5)

    ambient_rel = ambient / max(baseline["ambient"], 1.0)
    contrast_rel = contrast / max(baseline["contrast"], 0.1)
    low_light = clamp((1.0 - ambient_rel) / 0.65)
    excess_contrast = clamp((contrast_rel - 1.0) / 1.4)
    stress = clamp(0.65 * low_light + 0.35 * excess_contrast)

    balanced = trapmf(stress, 0.0, 0.0, 0.18, 0.38)
    moderate = trimf(stress, 0.22, 0.48, 0.72)
    extreme = trapmf(stress, 0.58, 0.78, 1.0, 1.0)

    rules = [
        (min(close, balanced), 48), (min(close, moderate), 68),
        (min(close, extreme), 88), (min(normal, balanced), 5),
        (min(normal, moderate), 38), (min(normal, extreme), 72),
        (min(far, balanced), 8), (min(far, moderate), 32),
        (min(far, extreme), 62),
    ]
    total = sum(w for w, _ in rules)
    risk = sum(w * v for w, v in rules) / total if total else 50.0
    return clamp(risk, 0, 100), {
        "close": close, "normal": normal, "far": far,
        "balanced": balanced, "moderate": moderate, "extreme": extreme,
    }, dr, stress


# ==========================================
# 3. COMPUTER VISION & ANTI-SPOOFING
# ==========================================

def get_normalized_shape(landmarks, w, h):
    """
    Passive Anti-Spoofing via Procrustes-Normalized Shape Deformation.
    Menghapus translasi (geser), rotasi 2D (miring), dan skala (zoom)
    sehingga hanya perubahan bentuk internal (ekspresi/3D parallax) yang tersisa.
    """
    pts = np.array(
        [[landmarks[i].x * w, landmarks[i].y * h] for i in SHAPE_LANDMARKS],
        dtype=np.float32
    )
    # 1. Hapus Translasi (pusatkan ke titik tengah 0,0)
    pts -= pts.mean(axis=0)

    # 2. Hapus Rotasi 2D berdasarkan sudut garis kedua mata
    lx, ly = landmarks[L_IRIS].x * w, landmarks[L_IRIS].y * h
    rx, ry = landmarks[R_IRIS].x * w, landmarks[R_IRIS].y * h
    angle = np.arctan2(ry - ly, rx - lx)
    c, s = np.cos(-angle), np.sin(-angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = pts @ rot.T

    # 3. Hapus Skala (bagi dengan jarak antar-mata / IPD)
    ipd = max(float(np.hypot(rx - lx, ry - ly)), 1.0)
    pts /= ipd

    return pts.flatten()


def measure_frame(frame, landmarks):
    """Stage 1 Vision: Ekstrak IPD, lebar mata, 32 titik mata, cahaya CIELAB, dan shape vector."""
    h, w = frame.shape[:2]
    lx, ly = landmarks[L_IRIS].x * w, landmarks[L_IRIS].y * h
    rx, ry = landmarks[R_IRIS].x * w, landmarks[R_IRIS].y * h
    ipd = float(np.hypot(rx - lx, ry - ly))

    # Lebar horizontal rata-rata mata (stabil untuk mata sipit maupun belo)
    l_eye_w = np.hypot(
        (landmarks[133].x - landmarks[33].x) * w,
        (landmarks[133].y - landmarks[33].y) * h,
    )
    r_eye_w = np.hypot(
        (landmarks[263].x - landmarks[362].x) * w,
        (landmarks[263].y - landmarks[362].y) * h,
    )
    eye_w = float((l_eye_w + r_eye_w) / 2.0)

    eye_pts = [
        (int(landmarks[i].x * w), int(landmarks[i].y * h))
        for i in (LEFT_EYE_CONTOUR + RIGHT_EYE_CONTOUR)
    ]

    xs = np.array([p.x for p in landmarks]) * w
    ys = np.array([p.y for p in landmarks]) * h
    x1, x2 = int(max(xs.min(), 0)), int(min(xs.max(), w - 1))
    y1, y2 = int(max(ys.min(), 0)), int(min(ys.max(), h - 1))
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None

    # Konversi ke CIELAB untuk kanal L* (Lightness 0-100)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0].astype(np.float32) * (100.0 / 255.0)
    face = light[y1:y2, x1:x2]
    mask = np.ones((h, w), dtype=bool)
    mask[y1:y2, x1:x2] = False
    ambient_region = light[mask]
    if face.size == 0:
        return None
    face_l = float(face.mean())
    ambient_l = float(ambient_region.mean()) if ambient_region.size else face_l
    contrast = max(0.0, (face_l - ambient_l) / max(ambient_l, 1.0))

    shape_vec = get_normalized_shape(landmarks, w, h)

    return {
        "ipd": ipd, "eye_w": eye_w, "face": face_l, "ambient": ambient_l,
        "contrast": contrast, "box": (x1, y1, x2, y2),
        "iris": ((int(lx), int(ly)), (int(rx), int(ry))),
        "eye_pts": eye_pts, "shape_vec": shape_vec,
    }


def detect_close_eyes(frame, eye_cascade, baseline):
    """Stage 2 Fallback: Deteksi mata via Haar Cascade saat wajah terpotong karena terlalu dekat."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    base_ew = max(baseline.get("eye_w", 45.0), 20.0)
    min_sz = int(base_ew * 1.15)
    eyes = eye_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_sz, int(min_sz * 0.5))
    )
    if len(eyes) == 0:
        return None

    ex, ey, ew, eh = max(eyes, key=lambda b: b[2] * b[3])
    est_distance = baseline["distance"] * (base_ew / max(ew, 1.0))

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0].astype(np.float32) * (100.0 / 255.0)
    face_l = float(light[ey:ey + eh, ex:ex + ew].mean())
    ambient_l = float(light.mean())
    contrast = max(0.0, (face_l - ambient_l) / max(ambient_l, 1.0))

    return {
        "eye_box": (ex, ey, ew, eh),
        "distance": est_distance,
        "face": face_l,
        "ambient": ambient_l,
        "contrast": contrast,
    }


# ==========================================
# 4. GUI & SISTEM INTERVENSI (LOCKOUT)
# ==========================================

class LockOverlay:
    """Fullscreen warning overlay yang memblokir layar & Alt+F4 hingga kondisi aman."""
    def __init__(self, root, on_emergency_unlock=None):
        self.root = root
        self.win = None
        self.on_emergency_unlock = on_emergency_unlock
        self.msg_var = tk.StringVar(value="")

    def show(self, message):
        self.msg_var.set(message)
        if self.win is not None:
            return
        self.win = tk.Toplevel(self.root)
        self.win.configure(bg="#1a0508")
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        w = self.win.winfo_screenwidth()
        h = self.win.winfo_screenheight()
        self.win.geometry(f"{w}x{h}+0+0")

        self.win.protocol("WM_DELETE_WINDOW", lambda: None)
        self.win.bind("<Alt-F4>", lambda _e: "break")
        self.win.bind("<Escape>", lambda _e: "break")
        self.win.bind("<Control-Shift-U>", lambda _e: self._emergency())
        self.win.bind("<Control-Shift-u>", lambda _e: self._emergency())

        frame = tk.Frame(self.win, bg="#1a0508")
        frame.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(frame, text="WARNING: EYE FATIGUE LIMIT", bg="#1a0508", fg=RED,
                 font=("Segoe UI", 36, "bold")).pack(pady=(0, 18))
        tk.Label(frame, textvariable=self.msg_var, bg="#1a0508", fg=TEXT,
                 font=("Segoe UI", 17), justify="center").pack(pady=(0, 24))
        tk.Label(frame, text="Layar & input terbuka otomatis setelah pemulihan 20 detik di jarak >= 50 cm.",
                 bg="#1a0508", fg=MUTED, font=("Segoe UI", 12)).pack()

        self.win.focus_force()
        self.win.grab_set()

    def _emergency(self):
        self.hide()
        if self.on_emergency_unlock:
            self.on_emergency_unlock()

    def hide(self):
        set_input_block(False)
        if self.win is not None:
            try:
                self.win.grab_release()
                self.win.destroy()
            except tk.TclError:
                pass
            self.win = None


class EyeGuard:
    def __init__(self, root):
        self.root = root
        root.title("Eye Guard | Adaptive Fuzzy, Anti-Spoofing & Scientific Fatigue Monitor")
        root.geometry("1280x860")
        root.minsize(1050, 720)
        root.configure(bg=BG)
        self.running = True
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.mesh = None
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        self.focal = None
        self.last_ipd = None
        self.baseline = {"distance": 55.0, "ambient": 45.0, "contrast": 0.1, "eye_w": 45.0}
        self.calibrated = False
        self.calibration_end = None
        self.calibration_samples = []

        # Buffer temporal untuk smoothing & anti-spoofing
        self.distances = collections.deque(maxlen=SMOOTH_WINDOW)
        self.ambients = collections.deque(maxlen=SMOOTH_WINDOW)
        self.contrasts = collections.deque(maxlen=SMOOTH_WINDOW)
        self.shape_history = collections.deque(maxlen=LIVENESS_WINDOW)
        self.ema = {"distance": None, "ambient": None, "contrast": None, "risk": None}

        # State Scientific Fatigue & Lockout
        self.fatigue = 0.0
        self.last_tick = time.time()
        self.locked = False
        self.input_blocked = False
        self.last_alert = 0
        self.photo = None
        self.overlay = LockOverlay(root, on_emergency_unlock=self.force_unlock)

        self.vars = {k: tk.StringVar(value=v) for k, v in {
            "status": "Starting camera…", "detail": "Preparing monitoring.",
            "distance": "-- cm", "face": "--", "ambient": "--",
            "contrast": "--", "risk": "-- / 100", "fatigue": "0.0%",
            "liveness": "Calibrating…",
            "fuzzy": "Waiting for measurements",
            "baseline": "Baseline: default values (not calibrated)",
            "calibration": "Sit comfortably in normal lighting, then calibrate.",
            "camera": "CONNECTING"
        }.items()}
        self.build_ui()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _e: self.close())
        root.bind("<KeyPress-q>", lambda _e: self.close())
        root.bind("<KeyPress-Q>", lambda _e: self.close())

        if not self.cap.isOpened():
            self.vars["camera"].set("CAMERA UNAVAILABLE")
            self.vars["status"].set("Camera unavailable")
            self.status_label.configure(fg=RED)
            messagebox.showerror("Eye Guard", "Could not open webcam. Check camera permissions.")
        else:
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.vars["camera"].set("CAMERA CONNECTED")
            self.badge.configure(fg=GREEN)
            root.after(10, self.update)

    def force_unlock(self):
        self.locked = False
        self.input_blocked = False
        self.fatigue = 0.0
        set_input_block(False)
        self.overlay.hide()

    def build_ui(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 12))
        left = tk.Frame(header, bg=BG)
        left.pack(side="left")
        tk.Label(left, text="EYE GUARD", bg=BG, fg=TEXT,
                 font=("Segoe UI", 23, "bold")).pack(anchor="w")
        tk.Label(left, text="ADAPTIVE FUZZY • HYBRID EYE TRACKING • ANTI-SPOOFING", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.badge = tk.Label(header, textvariable=self.vars["camera"], bg=PANEL2,
                              fg=YELLOW, padx=14, pady=8, font=("Segoe UI", 9, "bold"))
        self.badge.pack(side="right")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        cam = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground="#2c3d55")
        cam.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        cam.grid_rowconfigure(1, weight=1)
        cam.grid_columnconfigure(0, weight=1)
        tk.Label(cam, text="LIVE CAMERA FEED", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 10, "bold"), anchor="w").grid(
                     row=0, column=0, sticky="ew", padx=15, pady=12)
        self.video = tk.Label(cam, bg="#080d15", text="Waiting for camera…", fg=MUTED)
        self.video.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        tk.Label(cam, textvariable=self.vars["calibration"], bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 9), anchor="w").grid(
                     row=2, column=0, sticky="ew", padx=15, pady=12)

        side = tk.Frame(body, bg=BG)
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_columnconfigure(0, weight=1)

        status = tk.Frame(side, bg=PANEL, padx=15, pady=13)
        status.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        tk.Label(status, text="CURRENT STATUS", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.status_label = tk.Label(status, textvariable=self.vars["status"], bg=PANEL,
                                     fg=YELLOW, font=("Segoe UI", 15, "bold"),
                                     wraplength=380, justify="left")
        self.status_label.pack(anchor="w", pady=(6, 4))
        tk.Label(status, textvariable=self.vars["detail"], bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9), wraplength=380, justify="left").pack(anchor="w")

        risk = tk.Frame(side, bg=PANEL, padx=15, pady=12)
        risk.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        top = tk.Frame(risk, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text="FUZZY RISK INDEX", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(top, textvariable=self.vars["risk"], bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 14, "bold")).pack(side="right")
        self.bar = tk.Canvas(risk, height=11, bg=PANEL2, highlightthickness=0)
        self.bar.pack(fill="x", pady=(6, 10))
        self.bar.bind("<Configure>", lambda _e: self.draw_bars())

        ft_top = tk.Frame(risk, bg=PANEL)
        ft_top.pack(fill="x")
        tk.Label(ft_top, text="SCIENTIFIC FATIGUE METER (LOCK AT 100%)", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(ft_top, textvariable=self.vars["fatigue"], bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 14, "bold")).pack(side="right")
        self.fatigue_bar = tk.Canvas(risk, height=11, bg=PANEL2, highlightthickness=0)
        self.fatigue_bar.pack(fill="x", pady=(6, 2))
        self.fatigue_bar.bind("<Configure>", lambda _e: self.draw_bars())

        metrics = tk.Frame(side, bg=PANEL, padx=15, pady=12)
        metrics.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        tk.Label(metrics, text="LIVE MEASUREMENTS", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 5))
        for label, key in [("Estimated distance", "distance"),
                           ("Face lightness (L*)", "face"),
                           ("Ambient lightness (L*)", "ambient"),
                           ("Face/background contrast", "contrast"),
                           ("Liveness (Shape Var)", "liveness")]:
            row = tk.Frame(metrics, bg=PANEL)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8)).pack(side="left")
            tk.Label(row, textvariable=self.vars[key], bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 11, "bold")).pack(side="right")

        fuzzy = tk.Frame(side, bg=PANEL, padx=15, pady=12)
        fuzzy.grid(row=3, column=0, sticky="ew")
        tk.Label(fuzzy, text="FUZZY MEMBERSHIP SNAPSHOT", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 5))
        tk.Label(fuzzy, textvariable=self.vars["fuzzy"], bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 9), justify="left", wraplength=380).pack(anchor="w")
        tk.Label(fuzzy, textvariable=self.vars["baseline"], bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 8), justify="left", wraplength=380).pack(anchor="w", pady=(7, 0))

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=24, pady=15)
        self.cal_btn = tk.Button(
            footer, text="CALIBRATE 5 SECONDS",
            command=self.start_calibration, bg=ACCENT, fg="#071321",
            activebackground="#83ceff", relief="flat", bd=0, padx=18, pady=11,
            font=("Segoe UI", 9, "bold"), cursor="hand2")
        self.cal_btn.pack(side="left")
        tk.Label(footer, text="Calibrate using your normal posture and room lighting.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=12)
        tk.Button(footer, text="EXIT", command=self.close, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=20, pady=11,
                  font=("Segoe UI", 9, "bold")).pack(side="right")

    def draw_bars(self):
        self.bar.delete("all")
        w1 = max(self.bar.winfo_width(), 1)
        score = self.ema["risk"] or 0
        c1 = GREEN if score < 30 else YELLOW if score < 50 else ORANGE if score < 80 else RED
        self.bar.create_rectangle(0, 0, w1, 11, fill=PANEL2, outline="")
        self.bar.create_rectangle(0, 0, w1 * clamp(score / 100), 11, fill=c1, outline="")

        self.fatigue_bar.delete("all")
        w2 = max(self.fatigue_bar.winfo_width(), 1)
        c2 = GREEN if self.fatigue < 35 else YELLOW if self.fatigue < 70 else RED
        self.fatigue_bar.create_rectangle(0, 0, w2, 11, fill=PANEL2, outline="")
        self.fatigue_bar.create_rectangle(0, 0, w2 * clamp(self.fatigue / 100), 11, fill=c2, outline="")

    def start_calibration(self):
        if self.calibration_end is not None:
            return
        self.calibration_samples = []
        self.calibration_end = time.time() + CALIBRATION_SECONDS
        self.cal_btn.configure(state="disabled", text="CALIBRATING…")
        self.vars["calibration"].set("Calibration started — keep normal posture and lighting.")

    def collect_calibration(self, m, distance):
        if self.calibration_end is None:
            return
        remaining = max(0, self.calibration_end - time.time())
        self.vars["calibration"].set(f"Calibrating… {remaining:.1f}s remaining")
        if m and distance is not None and "eye_w" in m and "ipd" in m:
            self.calibration_samples.append({
                "distance": distance, "ambient": m["ambient"],
                "contrast": m["contrast"], "ipd": m["ipd"], "eye_w": m["eye_w"]
            })
        if time.time() >= self.calibration_end:
            samples = self.calibration_samples
            self.calibration_end = None
            self.cal_btn.configure(state="normal", text="RECALIBRATE 5 SECONDS")
            if len(samples) < 10:
                self.vars["calibration"].set("Not enough face samples. Please try again.")
                return
            self.baseline = {
                k: float(np.median([s[k] for s in samples]))
                for k in ("distance", "ambient", "contrast", "eye_w")
            }
            median_ipd = float(np.median([s["ipd"] for s in samples]))
            if median_ipd > 1:
                self.focal = median_ipd * self.baseline["distance"] / IPD_CM
            self.calibrated = True
            for q in (self.distances, self.ambients, self.contrasts, self.shape_history):
                q.clear()
            for k in self.ema:
                self.ema[k] = None
            self.fatigue = 0.0
            self.vars["baseline"].set(
                f"Personal baseline: {self.baseline['distance']:.1f} cm | "
                f"Eye W: {self.baseline['eye_w']:.1f} px | "
                f"Ambient L*: {self.baseline['ambient']:.1f}")
            self.vars["calibration"].set(
                f"Calibration complete ({len(samples)} samples). Recalibrate if setup changes.")

    @staticmethod
    def smooth(previous, current):
        return current if previous is None else EMA_ALPHA * current + (1 - EMA_ALPHA) * previous

    def update(self):
        if not self.running or not self.cap or not self.cap.isOpened():
            return
        ok, frame = self.cap.read()
        if not ok:
            self.vars["status"].set("Camera feed interrupted")
            self.root.after(100, self.update)
            return

        now = time.time()
        dt = min(now - self.last_tick, 0.5)
        self.last_tick = now

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if self.focal is None:
            self.focal = (w / 2) / np.tan(np.radians(ASSUMED_HFOV_DEG / 2))

        result = self.mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        m, distance = None, None
        fallback_active = False
        is_static_photo = False
        shape_var = None

        if result.multi_face_landmarks:
            m = measure_frame(frame, result.multi_face_landmarks[0].landmark)
            if m:
                self.last_ipd = m["ipd"]
                if self.last_ipd > 1:
                    distance = self.focal * IPD_CM / self.last_ipd

                # Evaluasi Anti-Spoofing (Procrustes Shape Variance)
                self.shape_history.append(m["shape_vec"])
                if len(self.shape_history) >= LIVENESS_MIN_FRAMES:
                    shape_var = float(np.mean(np.std(self.shape_history, axis=0)))
                    is_static_photo = (shape_var < LIVENESS_THRESHOLD)

                x1, y1, x2, y2 = m["box"]
                box_color = (0, 140, 255) if is_static_photo else (255, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                for p in m["eye_pts"]:
                    cv2.circle(frame, p, 2, (0, 255, 255), -1)
                for p in m["iris"]:
                    cv2.circle(frame, p, 4, (0, 255, 0), -1)
                if is_static_photo:
                    cv2.putText(frame, "STATIC PHOTO / SPOOF", (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        else:
            self.shape_history.clear()
            close_eye = detect_close_eyes(frame, self.eye_cascade, self.baseline)
            if close_eye:
                fallback_active = True
                ex, ey, ew, eh = close_eye["eye_box"]
                cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (0, 0, 255), 2)
                cv2.putText(frame, "EXTREME CLOSE (EYE FALLBACK)", (ex, max(ey - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                m = close_eye
                distance = close_eye["distance"]

        self.collect_calibration(m, distance)

        if m and distance is not None:
            # Jika terdeteksi foto statis (KTP/KTM), hentikan akumulasi fatigue
            if is_static_photo:
                self.vars["status"].set("STATIC PHOTO DETECTED")
                self.status_label.configure(fg=ORANGE)
                self.vars["detail"].set("No non-rigid facial deformation detected. Monitoring paused to prevent spoofing.")
                self.vars["liveness"].set(f"SPOOF ({shape_var:.4f})")
                self.vars["distance"].set(f"{distance:.1f} cm (ignored)")
                cv2.putText(frame, f"Shape Var: {shape_var:.4f} (STATIC)",
                            (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)
            else:
                self.distances.append(distance)
                self.ambients.append(m["ambient"])
                self.contrasts.append(m["contrast"])
                raw = {
                    "distance": float(np.median(self.distances)),
                    "ambient": float(np.mean(self.ambients)),
                    "contrast": float(np.mean(self.contrasts)),
                }
                for key in raw:
                    self.ema[key] = self.smooth(self.ema[key], raw[key])
                score, mem, dr, stress = fuzzy_risk(
                    self.ema["distance"], self.ema["ambient"],
                    self.ema["contrast"], self.baseline)
                self.ema["risk"] = self.smooth(self.ema["risk"], score)
                score = self.ema["risk"]

                if self.calibration_end is None:
                    rate = scientific_fatigue_rate(self.ema["distance"], stress)
                    self.fatigue = clamp(self.fatigue + rate * dt, 0.0, 100.0)

                if self.ema["distance"] < 35.0:
                    zone_txt = "SANGAT DEKAT (< 35 cm)"
                elif self.ema["distance"] < 50.0:
                    zone_txt = "DEKAT (35-49 cm)"
                else:
                    zone_txt = "SEDANG / AMAN (>= 50 cm)"

                if fallback_active:
                    status, color = "EXTREME CLOSE • MOVE BACK", RED
                    detail = "Face cropped due to extreme proximity (eye zoom fallback)."
                elif score < 30:
                    status, color, detail = "LOW RISK • ALL GOOD", GREEN, "Measurements are near your calibrated baseline."
                elif score < 50:
                    status, color, detail = "MILD RISK • TAKE NOTE", YELLOW, "Consider a small posture or lighting adjustment."
                elif score < 80:
                    status, color, detail = "ELEVATED RISK", ORANGE, "Consider moving back or improving room lighting."
                else:
                    status, color, detail = "HIGH RISK • PLEASE ADJUST", RED, "Measurements differ substantially from baseline."

                self.vars["status"].set(status)
                self.status_label.configure(fg=color)
                self.vars["detail"].set(detail)
                self.vars["distance"].set(f"{self.ema['distance']:.1f} cm")
                self.vars["face"].set(f"{m['face']:.1f}")
                self.vars["ambient"].set(f"{self.ema['ambient']:.1f}")
                self.vars["contrast"].set(f"{self.ema['contrast']:.2f}")
                self.vars["risk"].set(f"{score:.0f} / 100")
                self.vars["fatigue"].set(f"{self.fatigue:.1f}%")
                if fallback_active:
                    self.vars["liveness"].set("EYE FALLBACK")
                elif shape_var is not None:
                    self.vars["liveness"].set(f"LIVE ({shape_var:.4f})")
                else:
                    self.vars["liveness"].set(f"Checking ({len(self.shape_history)}/{LIVENESS_MIN_FRAMES})")

                self.vars["fuzzy"].set(
                    f"Distance — Close {mem['close']:.2f} | Normal {mem['normal']:.2f} | Far {mem['far']:.2f}\n"
                    f"Lighting — Balanced {mem['balanced']:.2f} | Moderate {mem['moderate']:.2f} | Extreme {mem['extreme']:.2f}\n"
                    f"Zone: {zone_txt} | Lighting stress: {stress:.2f}")

                # Trigger Lockout saat Fatigue menyentuh 100%
                if not self.locked and self.fatigue >= 100.0:
                    self.locked = True
                    if not self.input_blocked:
                        set_input_block(True)
                        self.input_blocked = True
                    beep()
                    self.last_alert = now

                if self.locked:
                    self.overlay.show(
                        f"Kategori: {zone_txt} | Jarak: {self.ema['distance']:.1f} cm\n"
                        f"Fuzzy Risk: {score:.0f}/100 | Sisa Fatigue: {self.fatigue:.0f}%\n"
                        f"[SCREEN, KEYBOARD & MOUSE LOCKED]"
                    )
                    if now - self.last_alert >= ALERT_COOLDOWN_SEC and self.fatigue >= 95.0:
                        beep()
                        self.last_alert = now
                    if self.fatigue <= 0.0:
                        self.force_unlock()

                cv2.putText(frame, f"Distance: {self.ema['distance']:.1f} cm",
                            (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Fatigue: {self.fatigue:.1f}%",
                            (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (85, 184, 255), 2)
        else:
            if self.locked:
                self.fatigue = clamp(self.fatigue - 5.0 * dt, 0.0, 100.0)
                self.vars["fatigue"].set(f"{self.fatigue:.1f}%")
                self.overlay.show(
                    f"User menjauh dari layar — Pemulihan mata berjalan...\n"
                    f"Sisa Fatigue: {self.fatigue:.0f}%\n"
                    f"[SCREEN, KEYBOARD & MOUSE LOCKED]"
                )
                if self.fatigue <= 0.0:
                    self.force_unlock()
            else:
                self.vars["status"].set("FACE NOT DETECTED")
                self.status_label.configure(fg=YELLOW)
                self.vars["detail"].set("Move into the camera view to begin monitoring.")
                for k in ("distance", "face", "ambient", "contrast"):
                    self.vars[k].set("--")
                self.vars["liveness"].set("--")
                self.vars["risk"].set("-- / 100")
                self.vars["fuzzy"].set("Waiting for face measurements")

        self.draw_bars()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((900, 540), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.video.configure(image=self.photo, text="")
        self.video.image = self.photo
        self.root.after(15, self.update)

    def close(self):
        if not self.running:
            return
        self.running = False
        self.force_unlock()
        if self.cap:
            self.cap.release()
        if self.mesh:
            self.mesh.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    EyeGuard(root)
    root.mainloop()


if __name__ == "__main__":
    main()