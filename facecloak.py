#!/usr/bin/env python3
"""
FaceCloak: hides your head on the webcam with a mosaic or a "blur" and sends
the result to OBS Virtual Camera.

Privacy model (the reason this program exists):
  * the real face must never reach the output, not even for one frame;
  * every frame is either (a) covered by an opaque mask that follows the
    contour of the face (see facemask.py), or (b) blurred as a whole;
  * any error in the processing path falls back to (b), then to a black frame;
  * what is drawn inside the mask is NOT derived from camera pixels (see the
    "Effects" section below).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

import facemask
from facemask import log

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW = "FaceCloak preview (what others see)"

STYLES = ["mosaic", "mosaic-live", "soft", "glass"]

SHIFT = 3
SCALE = 1 << SHIFT


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


# --------------------------------------------------------------------------
# Effects.
#
# PRIVACY RULE: inside the mask NOTHING is computed from camera pixels.
# An ordinary mosaic or blur averages real pixels, so it keeps skin tone and
# hair colour, and over many video frames the face can be partly recovered.
# Here the mosaic and the "blur" are procedural textures that only LOOK like
# a mosaic / a blur. Their inputs are: time, the mask geometry, the chosen
# palette and one number for the brightness of the room measured OUTSIDE the
# mask. There is nothing of the face left to recover.
#
# The texture lives in face coordinates (it travels with the head), the block
# grid is anchored to the face centre, not to the frame. WHERE to paint comes
# only from facemask.py.
# --------------------------------------------------------------------------
PALETTES = {            # BGR: dark, middle, light. None of them is a skin tone.
    "gray":   ((40, 40, 42), (128, 128, 130), (216, 216, 220)),
    "term":   ((8, 28, 6), (40, 140, 50), (120, 255, 150)),
    "violet": ((70, 24, 40), (215, 95, 120), (255, 200, 218)),
}
PALETTE_NAMES = list(PALETTES)
LEVELS = 6
BLOCKS_MIN, BLOCKS_MAX, BLOCKS_STEP = 8, 30, 2      # blocks across the face
BLUR_MIN, BLUR_MAX = 1, 10
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")


def _gradient(name, n):
    d, m, l = (np.array(c, dtype=np.float32) for c in PALETTES[name])
    t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    return np.where(t < 0.5, d + (m - d) * (t * 2), m + (l - m) * (t * 2 - 1))


_LUT_STEPS = {n: _gradient(n, LEVELS) for n in PALETTES}
_LUT_SMOOTH = {n: _gradient(n, 256) for n in PALETTES}

_wrng = np.random.default_rng(20240607)
_W_ANG = _wrng.uniform(0, 2 * math.pi, 8)
_W_K = np.concatenate([_wrng.uniform(1.8, 4.2, 5), _wrng.uniform(5.5, 8.0, 3)])
_W_KX, _W_KY = _W_K * np.cos(_W_ANG), _W_K * np.sin(_W_ANG)
_W_AMP = np.array([1, 1, 1, 0.9, 0.9, 0.45, 0.4, 0.35])
_W_OM = _wrng.uniform(0.25, 0.7, 8) * _wrng.choice([-1, 1], 8)
_W_PH = _wrng.uniform(0, 2 * math.pi, 8)
_W_NORM = float(np.sqrt((_W_AMP ** 2).sum() / 2))
# film grain, stored as uint8 around 128 (1 unit = 1/16 sigma), 3 equal channels
_g = np.clip(128 + 16 * np.random.default_rng(7).normal(0, 1, (1100, 1960)), 0, 255).astype(np.uint8)
_GRAIN = cv2.merge([_g, _g, _g])
del _g
_grain_rng = np.random.default_rng()


def field(U, V, t, fscale=1.0, speed=1.0):
    """Smooth drifting 'clouds' in mask coordinates, values in 0..1."""
    s = np.zeros_like(U, dtype=np.float32)
    for i in range(len(_W_K)):
        s += _W_AMP[i] * np.sin(fscale * (_W_KX[i] * U + _W_KY[i] * V)
                                + _W_OM[i] * speed * t + _W_PH[i])
    return 0.5 + 0.5 * np.tanh(s / _W_NORM)


class Settings:
    """Look of the effect. Saved between runs."""

    def __init__(self):
        self.style = "mosaic"
        self.palette = "gray"
        self.blocks = 16
        self.blur = 6

    def clamp(self):
        if self.style not in STYLES:
            self.style = STYLES[0]
        if self.palette not in PALETTES:
            self.palette = PALETTE_NAMES[0]
        try:
            self.blocks = int(min(BLOCKS_MAX, max(BLOCKS_MIN, int(self.blocks))))
            self.blur = int(min(BLUR_MAX, max(BLUR_MIN, int(self.blur))))
        except (TypeError, ValueError):
            self.blocks, self.blur = 16, 6

    @classmethod
    def load(cls):
        s = cls()
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k in ("style", "palette", "blocks", "blur"):
                if k in d:
                    setattr(s, k, d[k])
        except Exception:
            pass
        s.clamp()
        return s

    def save(self):
        try:
            tmp = SETTINGS_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"style": self.style, "palette": self.palette,
                           "blocks": self.blocks, "blur": self.blur}, f, indent=1)
            os.replace(tmp, SETTINGS_PATH)
        except Exception:
            pass

    def stronger(self, step):
        """step=+1: bigger blocks / heavier blur; -1: the opposite."""
        if self.style.startswith("mosaic"):
            self.blocks -= BLOCKS_STEP * step
        else:
            self.blur += step
        self.clamp()

    def describe(self):
        if self.style.startswith("mosaic"):
            return f"blocks {self.blocks} across"
        return f"blur {self.blur}/{BLUR_MAX}"


def _hash01(i, j, k):
    """Deterministic pseudo-random 0..1 per (cell, tick): the flicker does not
    depend on where the region happens to start this frame."""
    x = np.sin(i * 12.9898 + j * 78.233 + k * 37.719) * 43758.5453
    return x - np.floor(x)


def texture_mosaic(fm, st, t, gain, live):
    """Blocks on a grid anchored to the face centre (not to the frame)."""
    lut = np.clip(_LUT_STEPS[st.palette] * gain, 0, 255)
    s = int(round(min(72, max(3, 2.0 * fm.s / st.blocks))))
    cx, cy = int(round(fm.c[0])), int(round(fm.c[1]))
    i0, i1 = (fm.x0 - cx) // s, -((cx - fm.x1) // s)
    j0, j1 = (fm.y0 - cy) // s, -((cy - fm.y1) // s)
    I, J = np.meshgrid(np.arange(i0, i1 + 1, dtype=np.float32),
                       np.arange(j0, j1 + 1, dtype=np.float32))
    unit = 0.8 * fm.s
    if live:
        tick = int(t * 7.5)                       # changes every ~4 frames
        rowh = _hash01(0.0, J, tick)
        Ish = I + np.where(rowh < 0.12, np.round((rowh / 0.12 - 0.5) * 6), 0)   # row glitch
    else:
        Ish = I
    lev = np.floor(field((Ish + 0.5) * s / unit, (J + 0.5) * s / unit, t,
                         1.0, 1.6 if live else 1.0) * LEVELS).astype(np.int32)
    if live:
        h = _hash01(I, J, tick)
        lev += np.where(h < 0.15, -1, np.where(h > 0.85, 1, 0))                  # flicker
        lev[_hash01(I + 7.0, J + 3.0, tick) < 0.015] = LEVELS - 1                # sparks
    cells = lut[np.clip(lev, 0, LEVELS - 1)].astype(np.uint8)
    big = cv2.resize(cells, (cells.shape[1] * s, cells.shape[0] * s), interpolation=cv2.INTER_NEAREST)
    ox, oy = fm.x0 - (cx + i0 * s), fm.y0 - (cy + j0 * s)
    return big[oy:oy + (fm.y1 - fm.y0), ox:ox + (fm.x1 - fm.x0)]


def texture_cloud(fm, st, t, gain, glass):
    """'soft': the look of a heavy blur. 'glass': frosted glass with grain."""
    k = st.blur
    rw, rh = fm.x1 - fm.x0, fm.y1 - fm.y0
    unit = 0.8 * fm.s
    U, V = np.meshgrid(((np.linspace(fm.x0, fm.x1, 32) - fm.c[0]) / unit).astype(np.float32),
                       ((np.linspace(fm.y0, fm.y1, 32) - fm.c[1]) / unit).astype(np.float32))
    val = field(U, V, t, 1.25 - 0.08 * k, 0.7)
    if glass:
        v = 0.5 + (val - 0.5) * 0.10 + 0.035 * np.sin((U + V) * 2.4)
        small = _LUT_SMOOTH[st.palette][np.clip(v * 255, 0, 255).astype(np.int32)] * 0.30 \
            + np.float32(226 * 0.70)
        grain = 4.0 + 0.5 * k
    else:
        v = 0.52 + (val - 0.5) * (0.62 - 0.03 * k)
        small = _LUT_SMOOTH[st.palette][np.clip(v * 255, 0, 255).astype(np.int32)]
        grain = 2.5
    tex = cv2.resize(np.clip(small * gain, 0, 255).astype(np.uint8), (rw, rh),
                     interpolation=cv2.INTER_CUBIC)
    if rh < _GRAIN.shape[0] and rw < _GRAIN.shape[1]:
        gy = int(_grain_rng.integers(0, _GRAIN.shape[0] - rh))
        gx = int(_grain_rng.integers(0, _GRAIN.shape[1] - rw))
        tex = cv2.addWeighted(tex, 1.0, _GRAIN[gy:gy + rh, gx:gx + rw], grain / 16.0,
                              -128.0 * grain / 16.0)
    return tex


def render_face(img, fm, st, t=None, gain=1.0):
    """Paint the effect through the mask. Where fm.alpha is 1 the camera
    pixels are replaced completely; they take no part in the texture."""
    t = time.monotonic() if t is None else t
    if st.style == "mosaic":
        tex = texture_mosaic(fm, st, t, gain, live=False)
    elif st.style == "mosaic-live":
        tex = texture_mosaic(fm, st, t, gain, live=True)
    else:
        tex = texture_cloud(fm, st, t, gain, glass=(st.style == "glass"))
    roi = img[fm.y0:fm.y1, fm.x0:fm.x1]
    roi[:] = cv2.blendLinear(np.ascontiguousarray(tex), roi, fm.alpha, 1.0 - fm.alpha)
    cv2.copyTo(tex, fm.core, roi)      # exact replacement on the opaque part


def safe_blur(frame):
    """Whole-frame failsafe: the picture collapses to a 24x14 thumbnail."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (24, 14), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.5)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


# --------------------------------------------------------------------------
# Pipeline: frame in -> safe frame out
# --------------------------------------------------------------------------
class Pipeline:
    def __init__(self, args):
        self.masker = facemask.FaceMasker(args)
        self.st = Settings.load()
        if args.style:
            self.st.style = args.style
        if args.palette:
            self.st.palette = args.palette
        self.gain = 1.0
        self.panic = False
        self.masks = []          # what was painted on the last frame
        self.status = "blur"
        self.ms_render = 0.0

    def close(self):
        self.masker.close()

    def _room_gain(self, frame, masks):
        """Brightness of the room measured OUTSIDE the masks, so the patch is
        not a glowing spot in a dark room. The face does not take part."""
        h, w = frame.shape[:2]
        th = cv2.cvtColor(cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY)
        keep = np.ones((18, 32), dtype=bool)
        for fm in masks:
            keep[fm.y0 * 18 // h:fm.y1 * 18 // h + 1, fm.x0 * 32 // w:fm.x1 * 32 // w + 1] = False
        if keep.sum() >= 40:
            target = clamp(float(th[keep].mean()) / 115.0, 0.55, 1.1)
            self.gain += 0.05 * (target - self.gain)

    def process(self, frame):
        """Returns a frame that is safe to publish. Modifies `frame` in place."""
        masks = self.masker.update(frame)
        if self.panic or not masks:
            self.status, self.masks = "blur", []
            return safe_blur(frame)
        t = time.perf_counter()
        self._room_gain(frame, masks)
        now = time.monotonic()
        for fm in masks:
            render_face(frame, fm, self.st, now, self.gain)
        self.ms_render += 0.1 * ((time.perf_counter() - t) * 1000 - self.ms_render)
        self.masks = masks
        self.status = "hold" if any(fm.lost for fm in masks) else "ok"
        return frame


# --------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------
VIRTUAL_WORDS = ("obs", "virtual", "snap camera", "mmhmm", "camo", "ndi")


def list_cameras():
    """[(index, name)] in OpenCV order. OpenCV's AVFoundation backend sorts
    devices by uniqueID, so we do the same with system_profiler's list."""
    try:
        raw = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                             capture_output=True, text=True, timeout=15).stdout
        items = json.loads(raw).get("SPCameraDataType", [])
        items.sort(key=lambda d: d.get("spcamera_unique-id", ""))
        return [(i, d.get("_name", "?")) for i, d in enumerate(items)]
    except Exception:
        return []


def is_virtual_name(name):
    n = name.lower()
    return any(w in n for w in VIRTUAL_WORDS)


def open_camera(index, width, height, fps):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def looks_live(cap, tries=60):
    """A physical sensor always has noise; a virtual camera placeholder is a
    still image. Returns (first_ok, live)."""
    prev, got = None, 0
    for _ in range(tries):
        ok, f = cap.read()
        if not ok or f is None:
            time.sleep(0.05)
            continue
        got += 1
        g = cv2.resize(f, (160, 90))
        if prev is not None and cv2.absdiff(g, prev).max() > 0:
            return True, True
        prev = g
        if got >= 12:
            break
    return got > 0, False


def pick_camera(args):
    cams = list_cameras()
    names = dict(cams)
    if args.camera is not None:
        order = [args.camera]
    else:
        order = [i for i, n in cams if not is_virtual_name(n)] or [0]
    for idx in order:
        name = names.get(idx, "unknown")
        if is_virtual_name(name) and not args.force_camera:
            log(f"[!] Camera {idx} is '{name}': this is a virtual camera, refusing to "
                f"use it as a source (--force-camera to override).")
            continue
        cap = open_camera(idx, args.width, args.height, args.fps)
        if cap is None:
            log(f"[!] Cannot open camera {idx} ('{name}').")
            continue
        got, live = looks_live(cap)
        if not got:
            log(f"[!] Camera {idx} ('{name}') gives no frames.")
            cap.release()
            continue
        if not live and not args.force_camera:
            log(f"[!] Camera {idx} ('{name}') shows a still image: looks like a virtual "
                f"camera placeholder, skipping (--force-camera to override).")
            cap.release()
            continue
        log(f"[ok] Source camera {idx}: {name}")
        return cap
    return None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def is_key(code, chars):
    """Letter keys also work with the Ukrainian layout switched on."""
    return code > 0 and any(code in (ord(c), ord(c.upper())) for c in chars)


def draw_hud(img, lines):
    y = 26
    for text, color in lines:
        cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        y += 24


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mosaic / blur mask over your head -> virtual camera")
    ap.add_argument("--camera", type=int, default=None, help="physical camera index (see --list-cameras)")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--force-camera", action="store_true", help="skip the virtual-camera source checks")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--style", choices=STYLES, default=None, help="default: the last one used")
    ap.add_argument("--palette", choices=PALETTE_NAMES, default=None, help="default: the last one used")
    ap.add_argument("--no-preview", action="store_true", help="background mode, no window")
    ap.add_argument("--no-vcam", action="store_true", help="preview only, no virtual camera")
    ap.add_argument("--mirror", action="store_true", help="flip the output horizontally")
    ap.add_argument("--max-faces", type=int, default=2)
    ap.add_argument("--margin", type=float, default=3.0,
                    help="extra pixels around the face contour (default 3)")
    ap.add_argument("--no-seg", action="store_true",
                    help="landmarks only, no segmentation (faster, forehead less exact)")
    ap.add_argument("--hold-frames", type=int, default=6,
                    help="frames to keep the (moving, growing) mask when tracking drops")
    ap.add_argument("--lost-blur-sec", type=float, default=1.5,
                    help="blur whole frame for this long after one of several faces is lost")
    ap.add_argument("--detect-width", type=int, default=640,
                    help="frame width used for face tracking (0 = full size)")
    ap.add_argument("--preview-scale", type=float, default=0.6)
    return ap.parse_args(argv)


class Engine(threading.Thread):
    """Camera -> mask -> virtual camera, on its own thread. The preview
    window lives on the main thread and can never slow the output down."""

    def __init__(self, args, cap, vcam):
        super().__init__(daemon=True)
        self.args, self.cap, self.vcam = args, cap, vcam
        self.pipe = None
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.failed = None
        self.mirror = args.mirror
        self.latest = None            # last published frame (never modified afterwards)
        self.fps = 0.0
        self.ms = 0.0
        self.errors = 0
        self.n_frames = 0
        self.t_run = time.monotonic()

    def run(self):
        args = self.args
        W, H = args.width, args.height
        black = np.zeros((H, W, 3), dtype=np.uint8)
        try:
            self.pipe = Pipeline(args)       # MediaPipe objects are created and used on this thread
        except Exception as e:
            self.failed = e
            self.ready.set()
            return
        pipe = self.pipe
        self.ready.set()
        fps_t, fps_n = time.monotonic(), 0
        bad_reads = 0
        last_report = self.t_run = time.monotonic()
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                t_start = time.monotonic()
                if not ok or frame is None:
                    bad_reads += 1
                    out = black
                    if bad_reads > 90:
                        log("[x] Camera stopped delivering frames.")
                        break
                    time.sleep(0.01)
                else:
                    bad_reads = 0
                    try:
                        if frame.shape[1] != W or frame.shape[0] != H:
                            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
                        out = pipe.process(frame)
                    except Exception as e:   # never let a raw frame through
                        self.errors += 1
                        if self.errors in (1, 10, 100) or self.errors % 1000 == 0:
                            log(f"[!] processing error #{self.errors}: {e!r} -> frame blurred")
                        pipe.status = "blur"
                        try:
                            out = safe_blur(frame)
                        except Exception:
                            out = black
                    if self.mirror:
                        out = cv2.flip(out, 1)
                if self.vcam is not None:
                    self.vcam.send(out)
                self.latest = out
                self.ms = 0.9 * self.ms + 0.1 * (time.monotonic() - t_start) * 1000
                fps_n += 1
                self.n_frames += 1
                now = time.monotonic()
                if now - fps_t >= 1.0:
                    self.fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
                if args.no_preview and now - last_report > 10:
                    last_report = now
                    log(f"  {self.fps:4.1f} fps  {self.timing()}  status={pipe.status}  "
                        f"style={pipe.st.style}/{pipe.st.palette}")
        finally:
            self.stop.set()
            self.cap.release()
            pipe.close()
            if self.vcam is not None:
                try:
                    self.vcam.send(black)
                    self.vcam.close()
                except Exception:
                    pass

    def timing(self):
        k = self.pipe.masker
        return (f"{self.ms:.1f} ms/frame (tracker {k.ms_landmarks:.1f}, second detection {k.ms_second:.1f}, "
                f"segmentation {k.ms_seg:.1f}, mask {k.ms_mask:.1f}, paint {self.pipe.ms_render:.1f})")


def main(argv=None):
    args = parse_args(argv)
    if args.list_cameras:
        for i, n in list_cameras():
            log(f"  {i}: {n}{'   <- virtual, not usable as a source' if is_virtual_name(n) else ''}")
        return 0

    facemask.ensure_models()
    cap = pick_camera(args)
    if cap is None:
        log("\n[x] No usable physical camera.\n"
            "    - allow Terminal in System Settings > Privacy & Security > Camera\n"
            "    - close other apps that hold the camera\n"
            "    - see indices: --list-cameras, choose: --camera N")
        return 2

    vcam = None
    if not args.no_vcam:
        try:
            import pyvirtualcam
            vcam = pyvirtualcam.Camera(width=args.width, height=args.height, fps=args.fps,
                                       fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
            log(f"[ok] Virtual camera: {vcam.device}")
        except Exception as e:
            log(f"\n[!] Virtual camera is NOT available: {e}\n"
                "    Install OBS 30+, open it, click Start Virtual Camera, then Stop, quit OBS.\n")
            if args.no_preview:
                cap.release()
                return 3
            log("    Continuing in PREVIEW-ONLY mode.\n")

    eng = Engine(args, cap, vcam)
    signal.signal(signal.SIGINT, lambda *_: eng.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: eng.stop.set())
    eng.start()
    eng.ready.wait()
    if eng.failed is not None:
        log(f"[x] Cannot start face tracking: {eng.failed!r}")
        cap.release()
        return 4
    pipe = eng.pipe
    log(f"[ok] Face mask: landmarks + segmentation on {pipe.masker.seg_backend}"
        if pipe.masker.segmenter is not None else "[ok] Face mask: landmarks only")

    preview = not args.no_preview
    hud = True
    if preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        log("Keys: 1 mosaic | 2 mosaic-live | 3 soft blur | 4 frosted glass | SPACE next style\n"
            "      0 or c palette | - / = weaker / stronger | ENTER or b panic blur\n"
            "      m mirror | h HUD | ESC or q quit")
    else:
        log("Background mode. Stop with Ctrl+C.")

    try:
        shown = None
        while not eng.stop.is_set():
            if not preview:
                eng.stop.wait(0.2)
                continue
            out = eng.latest
            if out is not None and out is not shown:
                shown = out
                if args.preview_scale != 1.0:
                    view = cv2.resize(out, None, fx=args.preview_scale, fy=args.preview_scale,
                                      interpolation=cv2.INTER_AREA)
                else:
                    view = out.copy()
                if hud:
                    ps = pipe.status
                    st = pipe.st
                    st_txt = {"ok": "FACE OK", "hold": "TRACKING LOST - HOLDING MASK",
                              "blur": "PANIC BLUR" if pipe.panic else "NO FACE - FULL BLUR"}[ps]
                    st_col = {"ok": (120, 255, 120), "hold": (80, 220, 255), "blur": (90, 90, 255)}[ps]
                    draw_hud(view, [
                        (f"{st.style.upper()}  {st.palette}  {st.describe()}   "
                         f"{eng.fps:4.1f} fps  {eng.ms:4.1f} ms", (255, 255, 255)),
                        (st_txt, st_col),
                        ("VCAM ON" if vcam is not None else "VCAM OFF (preview only)",
                         (120, 255, 120) if vcam is not None else (90, 90, 255)),
                        ("1-4 style  SPACE next  0 palette  -/= strength  ENTER panic  "
                         "m mirror  h hide  ESC quit", (200, 200, 200)),
                    ])
                cv2.imshow(WINDOW, view)
            key = cv2.waitKeyEx(10)
            st, changed = pipe.st, True
            if key == 27 or is_key(key, "qй"):
                break
            elif ord("1") <= key <= ord("0") + len(STYLES):
                st.style = STYLES[key - ord("1")]
            elif key == ord(" "):
                st.style = STYLES[(STYLES.index(st.style) + 1) % len(STYLES)]
            elif key == ord("0") or is_key(key, "cс"):
                st.palette = PALETTE_NAMES[(PALETTE_NAMES.index(st.palette) + 1)
                                           % len(PALETTE_NAMES)]
            elif key in (ord("="), ord("+")):
                st.stronger(+1)
            elif key in (ord("-"), ord("_")):
                st.stronger(-1)
            else:
                changed = False
                if key in (13, 10, 3) or is_key(key, "bи"):
                    pipe.panic = not pipe.panic
                elif is_key(key, "mь"):
                    eng.mirror = not eng.mirror
                elif is_key(key, "hр"):
                    hud = not hud
            if changed:
                st.save()
            try:
                if shown is not None and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        eng.stop.set()
        eng.join(timeout=5)
        if preview:
            cv2.destroyAllWindows()
    dt = time.monotonic() - eng.t_run
    log(f"Stopped. {eng.n_frames} frames in {dt:.0f} s = {eng.n_frames / max(dt, 1e-3):.1f} fps average, "
        f"{eng.timing()}, {eng.errors} processing errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
