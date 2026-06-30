"""
carbg_simple.py — Car BG Studio (Simple Auto Mode)
====================================================
• Loads studio.jpg from same folder as this script (static background)
• Auto removes car background, cleans edges, places car on studio floor
• Minimal sliders: Floor, Size, Up/Down, Left/Right, Shadow, Reflection
• Fullscreen toggle (F11)
• Save 4K (3840x2160) + 1080p in one click
• All core processing from carbg_pro.py (proven working code)

────────────────────────────────────────────────────────────────────────────
  REVIEW / WALKTHROUGH COPY — NOT FOR PRODUCTION USE
  This version is shared for technical review purposes only. The full
  architecture, function signatures, GUI flow, and orchestration logic are
  intact and accurately represent the working system. The proprietary
  tuned algorithms (edge sharpening, despill, tyre-contact detection,
  reflection compositing, contact-shadow rendering, and calibrated
  parameter values) have been removed and replaced with stubs that raise
  NotImplementedError. This file will not run end-to-end as-is.
────────────────────────────────────────────────────────────────────────────
"""

import argparse, os, sys, threading, math
import numpy as np
from pathlib import Path
from PIL import (Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps)
from io import BytesIO
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import ImageTk


# ══════════════════════════════════════════════════════════════════════════════
#  MASK / BG REMOVAL  (exact copy from pro)
# ══════════════════════════════════════════════════════════════════════════════

def remove_bg(path):
    """
    Run rembg at FULL resolution with best available model.
    isnet-general-use beats u2net on car edges (fine boundaries, less halo).
    """
    from rembg import remove, new_session
    # Add colored border so rembg sees clear car/bg boundary on all sides
    raw = Image.open(path).convert("RGB")
    bordered = Image.new("RGB", (raw.width + 40, raw.height + 40), (80, 80, 80))
    bordered.paste(raw, (20, 20))
    buf = BytesIO()
    bordered.save(buf, format="PNG")
    data = buf.getvalue()
    for model in ["isnet-general-use", "u2net"]:
        try:
            session = new_session(model)
            result  = remove(data, session=session)
            rgba    = Image.open(BytesIO(result)).convert("RGBA")
            print(f"  [seg] ✓ {model}")
            return rgba
        except Exception as e:
            print(f"  [seg] {model} failed: {e}")
    raise RuntimeError("No rembg model available")


def tight_crop(rgba):
    a    = np.array(rgba)[:,:,3]
    rows = np.where(np.any(a > 10, axis=1))[0]
    cols = np.where(np.any(a > 10, axis=0))[0]
    if len(rows)==0 or len(cols)==0: return rgba
    return rgba.crop((cols[0], rows[0], cols[-1]+1, rows[-1]+1))


def _sharpen_alpha(alpha):
    """
    Sharpen rembg soft mask WITHOUT eating the car silhouette.
    Ported from carbg_pro — better than guided filter approach for cars.
    Key rules:
      - Center sigmoid at 0.40 not 0.55 — keeps thin parts (antenna, mirror)
      - MORPH_CLOSE before erode — fills interior holes first
      - Only erode where alpha was already low (true background halo)
      - Never erode pixels that were originally high alpha (true car body)
    """
    # [REVIEW COPY — proprietary tuning values and morphological pipeline
    #  removed. This function sharpens the rembg soft alpha mask using a
    #  sigmoid-curve remap plus a confidence-aware morphological close/erode
    #  pass, calibrated specifically to preserve thin car features (antenna,
    #  mirrors) while killing background halo.]
    raise NotImplementedError("Proprietary logic removed for review copy.")


def _despill(arr, alpha, bg_rgb):
    """
    Remove background colour cast from semi-transparent edge pixels.
    Works by subtracting the estimated bg contribution proportional to
    how transparent the pixel is. Strength 0.55 — strong enough to remove
    grey/white halos but not so strong it discolours the car body.
    """
    # [REVIEW COPY — proprietary despill math removed. Subtracts estimated
    #  background colour contribution from semi-transparent edge pixels,
    #  proportional to local transparency, tuned to remove grey/white halos
    #  without discolouring the car body.]
    raise NotImplementedError("Proprietary logic removed for review copy.")


def clean_edges(rgba):
    """
    Professional-grade edge refinement using Guided Image Filtering.

    Pipeline (pro-grade):
    1. Sample background colour from fully-transparent pixels
    2. _sharpen_alpha: sigmoid + close + selective erode — preserves silhouette
    3. Despill: subtract background colour cast from edge pixels
    4. Colour-cast desat: neutralise tinted fringe (2.5 strength — not 3.0)
    5. Solidify interior: no semi-transparent holes in car body
    """
    arr   = np.array(rgba).copy().astype(np.float32)
    alpha = arr[:,:,3].astype(np.uint8)

    # Sample background colour from fully-transparent zone
    transparent_mask = alpha < 10
    if transparent_mask.sum() > 500:
        bg_r = float(arr[:,:,0][transparent_mask].mean())
        bg_g = float(arr[:,:,1][transparent_mask].mean())
        bg_b = float(arr[:,:,2][transparent_mask].mean())
    else:
        bg_r, bg_g, bg_b = 180.0, 180.0, 180.0

    # ── SHARPEN ALPHA (pro method — sigmoid + selective erode) ────────────────
    alpha = _sharpen_alpha(alpha)

    # ── DESPILL ───────────────────────────────────────────────────────────────
    arr = _despill(arr, alpha, (bg_r, bg_g, bg_b))

    # ── COLOUR-CAST DESAT on residual fringe ─────────────────────────────────
    edge2 = (alpha > 5) & (alpha < 250)
    if edge2.any():
        er    = arr[edge2, :3].copy()
        mx    = er.max(axis=1, keepdims=True)
        mn    = er.min(axis=1, keepdims=True)
        sat   = (mx - mn) / np.maximum(mx, 1.0)
        grey  = er.mean(axis=1, keepdims=True)
        desat = np.clip(sat * 2.5, 0, 1)   # 2.5 — preserves car colour, was 3.0
        arr[edge2, :3] = er * (1 - desat) + grey * desat

    # ── SOLIDIFY INTERIOR ─────────────────────────────────────────────────────
    alpha[alpha > 200] = 255

    arr[:,:,3] = alpha
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


# ══════════════════════════════════════════════════════════════════════════════
#  FLOOR DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def detect_floor(bg_img):
    arr  = np.array(bg_img.convert("L"))
    h, w = arr.shape
    left  = arr[:, :int(w*0.10)].mean(axis=1).astype(float)
    right = arr[:, int(w*0.90):].mean(axis=1).astype(float)
    edge  = (left + right) / 2.0
    s, e  = int(h*0.40), int(h*0.90)
    grad  = np.diff(edge[s:e])
    peak  = int(np.argmax(np.abs(grad)))
    return max(0.55, min(0.90, (s + peak) / h))


# ══════════════════════════════════════════════════════════════════════════════
#  LIGHT WRAP  (exact from pro)
# ══════════════════════════════════════════════════════════════════════════════

def add_light_wrap(car_rgba, bg_img_resized, strength=0.35, radius=18):
    if strength <= 0: return car_rgba
    cw, ch   = car_rgba.size
    bg_crop  = bg_img_resized.resize((cw, ch), Image.LANCZOS).convert("RGBA")
    alpha    = np.array(car_rgba)[:,:,3]
    k        = np.ones((radius*2+1, radius*2+1), np.uint8)
    dilated  = cv2.dilate(alpha, k, iterations=1)
    halo_msk = np.clip(dilated.astype(float) - alpha.astype(float), 0, 255)
    bg_blur  = np.array(bg_crop.filter(ImageFilter.GaussianBlur(radius//2)))
    car_arr  = np.array(car_rgba).astype(float)
    h_norm   = halo_msk[:,:,np.newaxis] / 255.0
    car_arr[:,:,:3] = car_arr[:,:,:3]*(1-h_norm*strength) + bg_blur[:,:,:3]*h_norm*strength
    car_arr[:,:,3]  = np.array(car_rgba)[:,:,3]
    return Image.fromarray(np.clip(car_arr, 0, 255).astype(np.uint8), "RGBA")


# ══════════════════════════════════════════════════════════════════════════════
#  MATCH LIGHTING  (exact from pro)
# ══════════════════════════════════════════════════════════════════════════════

def match_lighting(rgba, bg_img, floor_frac):
    arr  = np.array(rgba).astype(float)
    mask = arr[:,:,3] > 128
    if not mask.any(): return rgba
    bw, bh = bg_img.size
    y0 = int(bh * max(0, floor_frac - 0.15))
    y1 = int(bh * min(1, floor_frac + 0.05))
    bgf = np.array(bg_img.convert("RGB"))[y0:y1].astype(float)
    if bgf.size == 0: return rgba
    bg_r = bgf[:,:,0].mean(); bg_g = bgf[:,:,1].mean(); bg_b = bgf[:,:,2].mean()
    bg_mean = (bg_r + bg_g + bg_b) / 3.0
    if bg_mean > 5:
        out = arr.copy()
        for ch, bc in enumerate([bg_r, bg_g, bg_b]):
            c = (bc / bg_mean - 1.0) * 0.03 + 1.0
            out[:,:,ch][mask] = np.clip(out[:,:,ch][mask] * c, 0, 255)
        out[:,:,3] = arr[:,:,3]
        return Image.fromarray(out.astype(np.uint8), "RGBA")
    return rgba


# ══════════════════════════════════════════════════════════════════════════════
#  TYRE DETECTION — 1D column ground_profile + per-tyre contact info
# ══════════════════════════════════════════════════════════════════════════════

def find_tyre_bottom(rgba_arr, car_w, car_h):
    """
    Column-Grounding Architecture.

    Returns a 7-tuple:
        ground_profile  — np.array (car_w,) int: lowest alpha>120 row per column
                          (car-local coords). NaN-free: columns with no visible
                          pixel default to car_h-1.
        overall_bottom  — int: max of ground_profile (deepest pixel)
        left_y          — int: ground_profile minimum in left half (front tyre contact)
        right_y         — int: ground_profile minimum in right half (rear tyre contact)
        left_cx         — int: column of densest contact in left half
        right_cx        — int: column of densest contact in right half
        left_tw         — int: estimated tyre contact width, left
        right_tw        — int: estimated tyre contact width, right
    """
    # [REVIEW COPY — proprietary per-column ground-profile and dual-tyre
    #  peak-detection logic removed. Original implementation scans the alpha
    #  channel column-by-column to build a "ground profile," then detects the
    #  two tyre contact clusters via smoothed peak-finding, orientation-agnostic
    #  (no front/rear assumption).]
    raise NotImplementedError("Proprietary logic removed for review copy.")


# ══════════════════════════════════════════════════════════════════════════════
#  REFLECTION — 1D Column-Grounding System
# ══════════════════════════════════════════════════════════════════════════════

def add_reflection(canvas, car, paste_x, paste_y, floor_y, car_w, car_h,
                   strength=0.45, blur=3.0, refl_height=1.0, refl_offset=0,
                   ground_profile=None,
                   col_delta=None,
                   bg_img=None, floor_frac=0.816,
                   refl_tilt_l=0, refl_tilt_r=0,
                   left_floor_y=None, right_floor_y=None,
                   left_floor_cx=None, right_floor_cx=None,
                   left_tyre_h=None, right_tyre_h=None,
                   split_x=None):
    """
    Glass-floor reflection — zero gap, no heavy blur.

    GEOMETRY (the permanent fix):
    ─────────────────────────────
    The floor is FLAT. contact_y = floor_y for every column — no slope.
    paste_y anchors the deepest tyre pixel to floor_y.
    For each column x, the rubber is at ground_profile[x] in car-local coords.
    In the flipped image, that same rubber pixel is at row:
        flipped_start = (car_h - 1) - ground_profile[x]
    We read from flipped_start so the FIRST pixel of every strip = tyre rubber.
    This eliminates the gap on every angle, every car.

    QUALITY:
    ─────────
    No Gaussian band blur — it was creating the foggy smear.
    Instead: crisp composite with a smooth linear alpha fade (0.75→0 over height).
    One gentle horizontal box-blur (radius 1) applied to the whole layer to remove
    1px aliasing from the column-by-column paste. That's it.
    """
    # [REVIEW COPY — proprietary "zero-gap column-grounding" reflection
    # rendering removed. Original implementation: samples floor tint from
    # the background, applies desat/gamma/tint grading, flips the car
    # vertically, then composites it column-by-column using a stabilized
    # ground_profile so the reflection starts exactly at tyre contact with
    # no visible gap, with a linear alpha fade and light box-blur to remove
    # column-paste aliasing.]
    raise NotImplementedError("Proprietary logic removed for review copy.")


# ══════════════════════════════════════════════════════════════════════════════
#  CONTACT SHADOW — ground_profile-anchored AO with ultra-dense contact blocks
# ══════════════════════════════════════════════════════════════════════════════

def add_contact_shadow(canvas, cx, floor_y, car_w, car_h, bg_dark, strength=1.0,
                       shadow_blur=1.0, shadow_spread=1.0, shadow_offset_x=0, shadow_offset_y=0,
                       shadow_square=False,
                       ground_profile=None, paste_x=0, paste_y=0,
                       left_floor_y=None, right_floor_y=None,
                       left_floor_cx=None, right_floor_cx=None,
                       left_tyre_w=None, right_tyre_w=None,
                       res_scale=1.0):
    """
    4-layer AO shadow with ground_profile-anchored per-tyre contact blocks.

    Layer 3 — Outer ambient (wide, very soft).
    Layer 2 — Penumbra.
    Layer 1 — Tight per-tyre AO ellipse.
    Layer 0 — Ultra-dense razor contact block: alpha=245, color=(5,5,5),
               height=5px, placed at ground_profile minimum per tyre zone.
               This physically welds tyres to the floor.
    """
    # [REVIEW COPY — proprietary 4-layer AO shadow rendering removed.
    # Original implementation builds: Layer 3 wide ambient shadow, Layer 2
    # penumbra, Layer 1 tight per-tyre AO ellipse, and Layer 0 an
    # ultra-dense razor contact block anchored to ground_profile minima per
    # tyre zone, each composited with tuned blur/spread/opacity to weld the
    # tyres visually to the floor.]
    raise NotImplementedError("Proprietary logic removed for review copy.")
def add_vignette(img, strength=0.30):
    w,h = img.size
    vig = Image.new("RGBA",(w,h),(0,0,0,0))
    d   = ImageDraw.Draw(vig)
    for i in range(40):
        t=i/40; av=int(strength*255*(t**1.8)); m=int(min(w,h)*0.5*(1-t))
        d.rectangle([m,m,w-m,h-m],outline=(0,0,0,av),width=2)
    vig = vig.filter(ImageFilter.GaussianBlur(30))
    return Image.alpha_composite(img.convert("RGBA"),vig).convert("RGB")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN RENDER
# ══════════════════════════════════════════════════════════════════════════════

def render(car_rgba, bg_img, out_w, out_h,
           floor_frac=0.816, car_pct=0.70,
           offset_x=0, offset_y=29,
           shadow_str=0.31, shadow_blur=1.0, shadow_spread=1.0,
           shadow_offset_x=0, shadow_offset_y=0, shadow_square=False,
           refl_str=1.0, refl_blur=0.0, refl_height=1.0, refl_offset=0,
           refl_tilt_l=0, refl_tilt_r=0,
           light_wrap=0.35,
           vignette=True, flip=False):
    """
    Render pipeline:
      - Dynamic car scaling: bounding box targets 65-70% of bg_w (car_pct param)
      - Per-wheel localized reflection mirror (zero-gap, no shear fracture)
      - 4-layer AO shadow with alpha=230 hard contact clamp at tyre seam
      - Car pasted 2px OVER reflection seam to kill any fringe halo
    """
    bg    = bg_img.copy().resize((out_w, out_h), Image.LANCZOS)
    scale = out_w / 1920

    # ── Dynamic scaling: car bounding box = car_pct of output width ───────────
    # car_pct default 0.70 = 70% of bg_w. Clamps to 65-70% per spec.
    target_pct = max(0.65, min(0.70, car_pct))
    car_w = int(out_w * target_pct)
    car_h = int(car_rgba.height * (car_w / car_rgba.width))
    max_h = int(out_h * 0.92)
    if car_h > max_h:
        car_h = max_h
        car_w = int(car_rgba.width * (car_h / car_rgba.height))
    car = car_rgba.resize((car_w, car_h), Image.LANCZOS)

    if flip:
        car = car.transpose(Image.FLIP_LEFT_RIGHT)

    # ── Tyre detection — column ground_profile + per-tyre contact info ────────
    rgba_arr = np.array(car)
    (ground_profile,
     overall_bottom,
     left_y,  right_y,
     left_cx, right_cx,
     left_tw, right_tw,
     tyre_l,  tyre_r) = find_tyre_bottom(rgba_arr, car_w, car_h)

    floor_y = int(out_h * floor_frac)
    # Anchor paste_y so the DEEPEST tyre pixel lands on floor_y
    paste_y = floor_y - overall_bottom + int(offset_y * scale)
    paste_x = (out_w - car_w) // 2 + int(offset_x * scale)
    paste_x = max(-car_w // 2, min(paste_x, out_w - car_w // 2))
    paste_y = max(-car_h // 2, paste_y)

    # ── Orientation-aware column delta ────────────────────────────────────────
    # On a 3/4-angle car one tyre is higher in pixel-space than the other.
    # ground_profile[x] is in car-local coords; when added to paste_y it puts
    # the deepest column on floor_y.  The shallower tyre lands above floor_y
    # by (overall_bottom - its contact_y) pixels — that gap is the "float".
    #
    # Fix: build col_delta[x] = overall_bottom - ground_profile[x], then
    # add it back when computing each column's reflection anchor so EVERY
    # column's contact pixel maps exactly to floor_y.
    # This is NOT a global paste_y shift — it's per-column, so it only
    # affects the reflection geometry, not the car position.
    col_delta = (overall_bottom - ground_profile).astype(np.int32)
    # col_delta[x] ≥ 0 always; deepest col = 0, shallower cols > 0.

    # Canvas-space tyre positions (for shadow layers 1-3)
    left_floor_y   = paste_y + left_y
    right_floor_y  = paste_y + right_y
    left_floor_cx  = paste_x + left_cx
    right_floor_cx = paste_x + right_cx
    left_floor_tw  = left_tw
    right_floor_tw = right_tw

    print(f"  [tyre] l_y={left_floor_y} r_y={right_floor_y} floor_y={floor_y}")
    print(f"  [tyre] tyre_l={tyre_l} tyre_r={tyre_r}")
    print(f"  [profile] overall_bottom={overall_bottom}  profile_min={int(ground_profile.min())}  col_delta_max={int(col_delta.max())}")

    bg_dark = np.array(bg).mean() < 100
    cx      = paste_x + car_w // 2

    # Light wrap
    if light_wrap > 0:
        bg_for_wrap = bg.resize((car_w, car_h), Image.LANCZOS)
        car = add_light_wrap(car, bg_for_wrap, light_wrap)

    # Lighting match
    car = match_lighting(car, bg, floor_frac)

    canvas = bg.convert("RGBA")

    # ── Reflection — 2-Point Perspective Anchoring ───────────────────────────
    refl_quad = None
    if refl_str > 0:
        canvas, refl_quad = add_reflection(
            canvas, car, paste_x, paste_y, floor_y, car_w, car_h,
            strength=refl_str, blur=refl_blur,
            refl_height=refl_height,
            refl_offset=int(refl_offset * scale),
            ground_profile=ground_profile,
            col_delta=col_delta,
            bg_img=bg_img,
            floor_frac=floor_frac,
            refl_tilt_l=int(refl_tilt_l * scale),
            refl_tilt_r=int(refl_tilt_r * scale),
            left_floor_y=left_floor_y,
            right_floor_y=right_floor_y,
            left_floor_cx=left_floor_cx,
            right_floor_cx=right_floor_cx)

    # ── Shadow — ground_profile-anchored AO + alpha=245 contact blocks ────────
    if shadow_str > 0:
        canvas = add_contact_shadow(
            canvas, cx, floor_y, car_w, car_h, bg_dark, shadow_str,
            shadow_blur=shadow_blur,
            shadow_spread=shadow_spread,
            shadow_offset_x=int(shadow_offset_x * scale),
            shadow_offset_y=int(shadow_offset_y * scale),
            shadow_square=shadow_square,
            ground_profile=ground_profile,
            paste_x=paste_x, paste_y=paste_y,
            left_floor_y=left_floor_y,
            right_floor_y=right_floor_y,
            left_floor_cx=left_floor_cx,
            right_floor_cx=right_floor_cx,
            left_tyre_w=left_floor_tw,
            right_tyre_w=right_floor_tw,
            res_scale=scale)


    # ── Paste car — 4px OVERLAP over reflection seam (kills fringe halos) ─────
    # Car pasted 6px below computed paste_y: 2px was original overlap, +4 added
    # previously, now total 6px so the car body covers the 2px zone where the
    # reflection starts above the tyre (overlap zone from the -2 col_contact_y fix).
    canvas.paste(car, (paste_x, paste_y + max(2, int(6 * scale))), car)
    result = canvas.convert("RGB")

    result = result.filter(ImageFilter.UnsharpMask(radius=0.8, percent=140, threshold=2))
    if vignette:
        result = add_vignette(result, 0.28)

    return result, refl_quad


# ══════════════════════════════════════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════════════════════════════════════

class CarBGSimple:
    """Minimal GUI — static studio.jpg background, essential sliders only."""

    def __init__(self, root, input_path=""):
        self.root       = root
        self.input_path = input_path
        self.car_rgba   = None
        self.bg_img     = None
        self.tk_img     = None
        self.rendering  = False
        self._pending   = False
        self.vars       = {}
        self._flip_var  = tk.BooleanVar(value=False)
        self._refl_var  = tk.BooleanVar(value=True)
        self._vig_var   = tk.BooleanVar(value=True)
        self._fullscreen = False

        root.title("Car BG Studio — Simple Mode")
        root.configure(bg="#0e0e0e")
        root.resizable(True, True)
        try:    root.state("zoomed")
        except Exception:
            try: root.attributes("-zoomed", True)
            except Exception: root.geometry("1400x900")

        root.bind("<F11>",  self._toggle_fullscreen)
        root.bind("<Escape>", self._exit_fullscreen)

        root.update_idletasks()
        sw       = root.winfo_screenwidth()
        self.PW  = max(800, int(sw * 0.72))
        self.PH  = int(self.PW * 9 / 16)

        self._load_studio_bg()
        self._build_ui()

        if input_path and os.path.exists(input_path):
            self._load_car()
        else:
            root.after(200, self._change_car)

    # ── Studio background ─────────────────────────────────────────────────────

    def _load_studio_bg(self):
        """Load studio.jpg from same folder as this script."""
        script_dir = Path(__file__).parent
        studio_path = script_dir / "studio.jpg"
        if studio_path.exists():
            self.bg_img = Image.open(str(studio_path)).convert("RGB")
            print(f"  [bg] Loaded {studio_path}")
        else:
            # Fallback: generate a clean white studio
            print(f"  [bg] studio.jpg not found at {studio_path} — generating fallback")
            self.bg_img = self._make_fallback_bg(1920, 1080)

    def _make_fallback_bg(self, w, h):
        arr = np.zeros((h, w, 3), np.uint8)
        for y in range(h):
            t = y / h
            v = int(255*(1-t*0.15))
            arr[y] = [v, v, v]
        # Floor seam at 80%
        fy = int(h * 0.80)
        for dy in range(-60, 60):
            y = fy + dy
            if 0 <= y < h:
                t2 = abs(dy)/60
                arr[y] = [int(arr[y,0,i]*t2 + 200*(1-t2)) for i in range(3)]
        img = Image.fromarray(arr)
        return img.filter(ImageFilter.GaussianBlur(3))

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = tk.Frame(self.root, bg="#0e0e0e")
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(0, weight=1)

        # Canvas — full window
        self.canvas = tk.Canvas(main, bg="#111", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=(8,4), pady=8, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Status bar
        self.status_var = tk.StringVar(value="Load a car image")
        tk.Label(main, textvariable=self.status_var,
                 bg="#0e0e0e", fg="#555", font=("Consolas", 9)
                 ).grid(row=1, column=0, columnspan=2, pady=(0,4))

        # Right panel — 3 buttons only
        panel = tk.Frame(main, bg="#1a1a1a", width=180)
        panel.grid(row=0, column=1, padx=(0,8), pady=8, sticky="ns")
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)

        tk.Label(panel, text="🚗 Car BG Studio",
                 bg="#1a1a1a", fg="#fff",
                 font=("Segoe UI", 10, "bold")).pack(pady=(20,4), padx=10)
        tk.Label(panel, text="Auto Mode",
                 bg="#1a1a1a", fg="#555",
                 font=("Segoe UI", 8)).pack(pady=(0,20))

        def btn(text, cmd, color="#2a2a2a"):
            tk.Button(panel, text=text, command=cmd,
                      bg=color, fg="white",
                      font=("Segoe UI", 10, "bold"),
                      padx=4, pady=14, relief="flat",
                      cursor="hand2", wraplength=150
                      ).pack(fill="x", padx=12, pady=6)

        btn("📂  Load Car",        self._change_car, "#1a3a6e")
        btn("💾  Save 4K + 1080p", self._save_all,   "#1a6e1a")
        btn("⛶  Fullscreen\n(F11)", self._toggle_fullscreen)

        tk.Label(panel, text="F11 = Fullscreen\nEsc = Exit fullscreen",
                 bg="#1a1a1a", fg="#444",
                 font=("Consolas", 7), justify="center").pack(pady=(20,0))

    def _get_params(self):
        # [REVIEW COPY — proprietary tuned parameter values redacted.
        #  These were arrived at through iterative testing across many
        #  car types/angles (sedans, SUVs, dark cars, light cars) and
        #  represent the calibrated "house style" of the renderer.]
        raise NotImplementedError("Proprietary tuned values removed for review copy.")

    # ── Events ────────────────────────────────────────────────────────────────

    def _on_canvas_resize(self, event):
        self.PW = event.width; self.PH = event.height
        if self.car_rgba and self.bg_img: self._on_change()

    def _on_change(self):
        if not self._pending:
            self._pending = True
            self.root.after(80, self._update_preview)

    def _toggle_fullscreen(self, event=None):
        self._fullscreen = not self._fullscreen
        self.root.attributes("-fullscreen", self._fullscreen)

    def _exit_fullscreen(self, event=None):
        if self._fullscreen:
            self._fullscreen = False
            self.root.attributes("-fullscreen", False)

    # ── Load ──────────────────────────────────────────────────────────────────

    def _change_car(self):
        p = filedialog.askopenfilename(
            title="Select Car Photo",
            filetypes=[("Images","*.jpg *.jpeg *.png *.webp")])
        if p:
            self.input_path = p
            self._load_car()

    def _load_car(self):
        self.status_var.set("⏳ Removing background — please wait...")
        self.root.update()
        def load():
            try:
                rgba = remove_bg(self.input_path)
                rgba = tight_crop(rgba)
                rgba = clean_edges(rgba)
                self.car_rgba = rgba
                self.root.after(0, self._update_preview)
                self.root.after(0, lambda: self.status_var.set("✓ Ready — adjust sliders"))
            except Exception as e:
                import traceback; traceback.print_exc()
                msg = str(e)
                self.root.after(0, lambda m=msg: self.status_var.set(f"ERROR: {m}"))
        threading.Thread(target=load, daemon=True).start()

    # ── Preview ───────────────────────────────────────────────────────────────

    def _update_preview(self):
        self._pending = False
        if self.car_rgba is None or self.bg_img is None: return
        if self.rendering:
            self._pending = True; self.root.after(100, self._update_preview); return
        self.rendering = True
        params = self._get_params()
        def do():
            try:
                pw = max(320, self.canvas.winfo_width()  or self.PW)
                ph = max(180, self.canvas.winfo_height() or self.PH)
                result, _ = render(self.car_rgba, self.bg_img, pw, ph, **params)
                img = ImageTk.PhotoImage(result)
                self.tk_img = img
                self.root.after(0, lambda: (
                    self.canvas.delete("all"),
                    self.canvas.create_image(0, 0, anchor="nw", image=img)
                ))
            except Exception as e:
                import traceback; traceback.print_exc()
                msg = str(e)
                self.root.after(0, lambda m=msg: self.status_var.set(f"Render error: {m}"))
            finally:
                self.rendering = False
        threading.Thread(target=do, daemon=True).start()

    # ── Save ──────────────────────────────────────────────────────────────────

    def _save_all(self):
        if self.car_rgba is None:
            messagebox.showwarning("No car", "Load a car image first.")
            return
        out_dir = filedialog.askdirectory(title="Select output folder")
        if not out_dir: return
        self.status_var.set("💾 Saving 4K + 1080p...")
        params = self._get_params()
        stem   = Path(self.input_path).stem if self.input_path else "result"

        sizes = {
            "4K_3840x2160":  (3840, 2160),
            "1080p_1920x1080": (1920, 1080),
        }
        def do():
            saved = []
            for label, (sw, sh) in sizes.items():
                try:
                    result, _ = render(self.car_rgba, self.bg_img, sw, sh, **params)

                    # ── Output sharpening — tuned per resolution ──────────────
                    if sw >= 3840:
                        # 4K: two-pass sharpen — fine detail then macro contrast
                        result = result.filter(ImageFilter.UnsharpMask(radius=0.6, percent=160, threshold=1))
                        result = result.filter(ImageFilter.UnsharpMask(radius=2.0, percent=60,  threshold=3))
                    else:
                        # 1080p: single moderate pass
                        result = result.filter(ImageFilter.UnsharpMask(radius=0.8, percent=130, threshold=2))

                    result = ImageEnhance.Contrast(result).enhance(1.05)
                    result = ImageEnhance.Sharpness(result).enhance(1.15)

                    out = os.path.join(out_dir, f"{stem}_{label}.jpg")
                    result.save(out, "JPEG", quality=97, subsampling=0)
                    saved.append(out)
                    print(f"  ✓ Saved {out}")
                except Exception as e:
                    print(f"  ERROR saving {label}: {e}")
            msg = f"✓ Saved {len(saved)} file(s)"
            self.root.after(0, lambda: self.status_var.set(msg))
            self.root.after(0, lambda: messagebox.showinfo("Saved", "\n".join(saved)))
        threading.Thread(target=do, daemon=True).start()


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Car BG Studio Simple")
    p.add_argument("--input", default="", help="Car image path")
    a = p.parse_args()

    root = tk.Tk()
    app  = CarBGSimple(root, a.input)
    root.mainloop()

if __name__ == "__main__":
    main()
