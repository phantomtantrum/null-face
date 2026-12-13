#!/usr/bin/env python3
"""
facemask: the one place that decides WHERE the face is.

    masker = FaceMasker(args)
    masks = masker.update(frame)     # list of FaceMask, or None

`None` means "I cannot vouch for this frame" (no face found, or a face that
was being hidden has disappeared): the caller must blur the whole frame.
The rest of the program takes the mask only from here.

How the mask is built, per face and per frame:

  1. Landmarks (MediaPipe Face Landmarker, 478 points) on the current frame.
     The convex hull of ALL points is the base contour: it follows the jaw,
     cheeks and temples, narrows when the head turns, and includes the nose
     tip, which sticks out of the "face oval" points near profile.
  2. Segmentation (MediaPipe selfie multiclass, class "face-skin") on a crop
     around the head. It extends the contour up to the real hairline, which
     the landmarks do not reach. It is accepted only inside a narrow band
     around the landmark contour and a taller band above the forehead, so it
     cannot leak onto the neck, an ear or a hand.
  3. Time:
       - the contour is smoothed (One Euro filter), so the edge does not
         shimmer when you sit still;
       - the raw contour of the current frame is always included as well,
         so smoothing can never uncover anything;
       - when the head moves, the contour is swept along each point's own
         velocity, half a frame of motion each way: that is where motion
         blur smears the face. The sweep is zero when the head is still;
       - the video tracker can put the contour in the wrong place: for a
         frame or two during a sharp move, or for as long as a hand lies on
         the face. So a SECOND detection runs on every frame in single-image
         mode on the mirrored picture (no memory of earlier frames, hence no
         lag and no "stuck" contour) and its contour is added to the mask. Where the two
         disagree, the mask also gets a margin as large as the disagreement;
       - while the head is moving, segmentation is trusted in a wider band;
       - landmarks get less exact near profile and with the chin far up or
         down: the mask gets a margin that grows with the angle;
       - if both detections miss for a few frames, the last contour stays,
         grows a little each frame, and every face-skin pixel that
         segmentation finds around it is hidden as well.
  4. Soft edge: a few pixels of feather, entirely OUTSIDE the contour.
"""
from __future__ import annotations

import math
import os
import time
import urllib.request

import cv2
import numpy as np

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "landmarker": ("face_landmarker.task", 1_000_000,
                   "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                   "face_landmarker/float16/latest/face_landmarker.task"),
    "segmenter": ("selfie_multiclass_256x256.tflite", 5_000_000,
                  "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                  "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"),
}

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397,
             365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58,
             132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
TOP_ARC = [54, 103, 67, 109, 10, 338, 297, 332, 284]   # upper forehead points
LM_TOP, LM_CHIN, LM_SIDE_A, LM_SIDE_B = 10, 152, 234, 454
SEG_FACE_SKIN = 3            # class index in selfie_multiclass
SEG_SIZE = 256
SEG_MAX_AGE = 4              # frames a segmentation result may be reused

FOREHEAD_WITH_SEG = 0.03     # contour is pushed up by this share of face height...
FOREHEAD_NO_SEG = 0.14       # ...or by this much when segmentation is unavailable
SEG_BAND_UP = 0.38           # how far above the landmarks segmentation may add
SEG_BAND_SIDE = 0.02         # ...and how far sideways/down (share of face height)
LEAD, TRAIL = 0.5, 0.5       # motion sweep: half a frame of displacement each way (motion blur)
STILL = 0.6                  # px/frame below which the head counts as still
JUMP = 0.30                  # a move of more than this share of the face height
                             # in one frame (about 2 m/s) is a tracker jump
HOLD_GROW = 0.15             # lost frames: growth per frame, share of face height
AGITATED = 2.0               # px/frame: above this segmentation gets a wider band
AGIT_DECAY = 0.75            # ...and keeps it while this memory fades
SEG_BAND_MOTION = 0.25       # widest extra band for segmentation, share of face height
STEEP = 0.45                 # head turn / nod beyond which landmarks get less exact
STEEP_MARGIN = 0.085         # extra margin at a very steep angle, share of face height
DISAGREE_FREE = 0.015        # two detections of a still frontal face differ by about this
                             # share of the face height: no extra margin for that
DISAGREE_MAX = 0.08          # extra margin when the two detections disagree more (cap)
FEATHER = 3                  # px of soft edge, outside the contour
SHIFT = 3
SCALE = 1 << SHIFT


def log(msg):
    print(msg, flush=True)


def model_path(key):
    return os.path.join(APP_DIR, "models", MODELS[key][0])


def ensure_models():
    """Download the models on first run."""
    ctx = None
    for key, (name, min_size, url) in MODELS.items():
        path = model_path(key)
        if os.path.exists(path) and os.path.getsize(path) > min_size:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log(f"Downloading {name} (first run only)...")
        if ctx is None:
            try:
                import ssl
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                ctx = None
        tmp = path + ".part"
        with urllib.request.urlopen(url, timeout=120, context=ctx) as r, open(tmp, "wb") as f:
            f.write(r.read())
        if os.path.getsize(tmp) < min_size:
            os.remove(tmp)
            raise RuntimeError(f"download of {name} is incomplete")
        os.replace(tmp, path)


class OneEuro:
    """Strong smoothing at rest (kills jitter), almost none during fast
    motion (so the mask does not lag behind the head)."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        ad = self._alpha(dt, self.d_cutoff)
        self.dx = ad * dx + (1 - ad) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(dt, cutoff)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class FaceMask:
    """The result for one face.
      x0, y0, x1, y1  region of the frame the mask lives in
      alpha           float32 (y1-y0, x1-x0): 1 = must be hidden, 0 = untouched
      core            uint8, same size: 255 where alpha is exactly 1
      c, s            smoothed centre and scale (px) to anchor a texture to
      yaw             -1..1, 0 = frontal (sign: facing image-right is positive)
      speed           px/frame;  lost: frames since the face was last seen
    """
    __slots__ = ("x0", "y0", "x1", "y1", "alpha", "core", "c", "s", "yaw", "speed", "lost")


def _outline(pts, forehead):
    """Convex hull of the landmarks, forehead pushed up by `forehead` * H."""
    down = pts[LM_CHIN] - pts[LM_TOP]
    h = float(np.linalg.norm(down)) + 1e-6
    extra = pts[TOP_ARC] - (down / h) * (forehead * h)
    return cv2.convexHull(np.vstack([pts, extra]).astype(np.float32))[:, 0, :]


def _fx(poly, x0, y0):
    return np.round((poly - (x0, y0)) * SCALE).astype(np.int32)


def _fill(img, poly, x0, y0, grow=0.0, value=255):
    p = _fx(poly, x0, y0)
    cv2.fillConvexPoly(img, p, value, cv2.LINE_8, SHIFT)
    if grow > 0.5:
        cv2.polylines(img, [p], True, value, int(round(2 * grow)), cv2.LINE_8, SHIFT)


class _Track:
    def __init__(self, pts, yaw, pitch, t):
        self.f_pts = OneEuro(1.0, 0.05)
        self.f_size = OneEuro(0.5, 0.01)
        self.raw = pts
        self.disp = np.zeros_like(pts)
        self.speed = 0.0
        self.agit = AGITATED * 4      # a new face starts as "moving"
        self.second = None            # contour points from the second detection
        self.src = "tracker"
        self.lost = 0
        self.lost_since = None
        self.yaw = yaw
        self.pitch = pitch
        self.seg = None          # (prob 256x256, crop x0, crop y0, px per cell, ref points)
        self.seg_age = 99
        self.smooth = self.f_pts(pts, t)
        self.size = self._size(t)

    def _size(self, t):
        h = np.linalg.norm(self.smooth[LM_CHIN] - self.smooth[LM_TOP])
        return float(self.f_size([h], t)[0])

    @property
    def steep(self):
        return max(abs(self.yaw), 1.5 * abs(self.pitch))

    def update(self, pts, yaw, pitch, t, src="tracker"):
        if src != self.src:
            # points from the mirrored detection are numbered differently:
            # start smoothing and velocity afresh
            self.src = src
            self.f_pts = OneEuro(1.0, 0.05)
            self.raw = pts
            self.agit = max(self.agit, AGITATED * 4)
        self.disp = pts - self.raw
        self.speed = float(np.median(np.linalg.norm(self.disp, axis=1)))
        self.agit = max(self.speed, self.agit * AGIT_DECAY)
        if self.speed > JUMP * self.size:
            # Not motion: the tracker re-acquired the face somewhere else.
            # Sweeping the mask across that distance would cover half the frame.
            self.disp = np.zeros_like(pts)
            self.speed = 0.0
        self.raw = pts
        self.yaw = yaw
        self.pitch = pitch
        self.lost = 0
        self.lost_since = None
        self.smooth = self.f_pts(pts, t)
        self.size = self._size(t)

    def miss(self):
        """Not seen this frame by either detection. The contour drifts on
        only a little (a turn usually stops, it does not continue);
        segmentation decides where the face really is, see _build."""
        self.lost += 1
        self.agit = max(self.agit, AGITATED * 4)
        if self.lost_since is None:
            self.lost_since = time.monotonic()
        self.disp = self.disp * 0.4
        self.raw = self.raw + self.disp
        self.smooth = self.raw

    @property
    def centre(self):
        return (self.raw[LM_TOP] + self.raw[LM_CHIN]) * 0.5


class FaceMasker:
    def __init__(self, args):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        ensure_models()
        self.mp = mp
        def landmarker(mode):
            return vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_path("landmarker")),
                    running_mode=mode,
                    num_faces=args.max_faces,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5))
        self.landmarker = landmarker(vision.RunningMode.VIDEO)    # tracker: keeps lock at steep angles
        self.landmarker2 = landmarker(vision.RunningMode.IMAGE)   # second opinion: no memory, no lag
        self.segmenter = None
        self.seg_backend = "off"
        if not args.no_seg:
            for name, delegate in (("GPU", BaseOptions.Delegate.GPU), ("CPU", BaseOptions.Delegate.CPU)):
                try:
                    seg = vision.ImageSegmenter.create_from_options(
                        vision.ImageSegmenterOptions(
                            base_options=BaseOptions(model_asset_path=model_path("segmenter"),
                                                     delegate=delegate),
                            running_mode=vision.RunningMode.IMAGE,
                            output_category_mask=False, output_confidence_masks=True))
                    seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=np.zeros((SEG_SIZE, SEG_SIZE, 3), np.uint8)))
                    self.segmenter, self.seg_backend = seg, name
                    break
                except Exception as e:
                    log(f"[!] segmentation on {name} is not available: {e!r}")
        self.detect_w = args.detect_width
        self.hold = args.hold_frames
        self.grace = args.lost_blur_sec
        self.margin = max(0.0, float(args.margin))
        self.tracks = []
        self.births = []
        self.blur_until = 0.0
        self.t0 = time.monotonic()
        self.last_ts = -1
        self.ms_landmarks = 0.0
        self.ms_second = 0.0
        self.second_runs = 0
        self.frames = 0
        self.ms_seg = 0.0
        self.ms_mask = 0.0

    def close(self):
        for attr in ("landmarker", "landmarker2", "segmenter"):
            obj = getattr(self, attr)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    # ---------------------------------------------------------- landmarks
    def _images(self, frame):
        """The frame for the tracker and its mirror image for the second
        opinion: a different picture, so the second detection is not simply
        the tracker's answer again."""
        h, w = frame.shape[:2]
        if self.detect_w and w > self.detect_w:
            small = cv2.resize(frame, (self.detect_w, int(round(h * self.detect_w / w))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        mk = lambda a: self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=a)
        return mk(rgb), mk(np.ascontiguousarray(rgb[:, ::-1]))

    @staticmethod
    def _faces(res, w, h, mirrored=False):
        out = []
        for lm in res.face_landmarks or []:
            if mirrored:
                p3 = np.array([((1.0 - p.x) * w, p.y * h, p.z * w) for p in lm], dtype=np.float64)
            else:
                p3 = np.array([(p.x * w, p.y * h, p.z * w) for p in lm], dtype=np.float64)
            pts = p3[:, :2]
            if not np.all(np.isfinite(pts)) or np.linalg.norm(pts[LM_CHIN] - pts[LM_TOP]) < 8:
                continue
            # Facing direction from the 3D mesh in image space: > 0 = image-right
            down = pts[LM_CHIN] - pts[LM_TOP]
            ey = down / np.linalg.norm(down)
            ex = np.array([ey[1], -ey[0]])
            sa, sb = p3[LM_SIDE_A], p3[LM_SIDE_B]
            if np.dot(sb[:2] - sa[:2], ex) < 0:
                sa, sb = sb, sa
            n = np.cross(sb - sa, p3[LM_CHIN] - p3[LM_TOP])
            n /= (np.linalg.norm(n) + 1e-9)
            out.append((pts, float(np.dot(-n[:2], ex)), float(np.dot(-n[:2], ey))))
        return out

    def _detect(self, frame, image):
        """Tracker (video mode)."""
        ts = max(self.last_ts + 1, int((time.monotonic() - self.t0) * 1000))
        self.last_ts = ts
        return self._faces(self.landmarker.detect_for_video(image, ts), frame.shape[1], frame.shape[0])

    def _detect2(self, frame, image):
        """Second opinion (single-image mode, mirrored picture). Note: in a
        mirrored mesh the point numbers of the left and right halves are
        swapped. The contour as a whole is still right; point-by-point
        comparison with the tracker's mesh is not possible."""
        return self._faces(self.landmarker2.detect(image), frame.shape[1], frame.shape[0], True)

    # ------------------------------------------------------- segmentation
    def _segment(self, frame, tr):
        """Face-skin probability on a square crop around the head."""
        size = np.linalg.norm(tr.raw[LM_CHIN] - tr.raw[LM_TOP])
        side = 2.4 * size
        c = tr.centre
        x0, y0 = c[0] - side / 2, c[1] - side / 2
        k = side / SEG_SIZE
        m = np.array([[k, 0, x0], [0, k, y0]], dtype=np.float64)    # crop -> frame
        crop = cv2.warpAffine(frame, m, (SEG_SIZE, SEG_SIZE),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = self.segmenter.segment(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        prob = res.confidence_masks[SEG_FACE_SKIN].numpy_view().reshape(SEG_SIZE, SEG_SIZE).copy()
        tr.seg = (prob, m, tr.raw[FACE_OVAL].astype(np.float32).copy())
        tr.seg_age = 0

    # --------------------------------------------------------------- mask
    def _build(self, tr, shape):
        fh, fw = shape[:2]
        size = float(np.linalg.norm(tr.raw[LM_CHIN] - tr.raw[LM_TOP]))
        have_seg = tr.seg is not None and tr.seg_age <= SEG_MAX_AGE
        forehead = FOREHEAD_WITH_SEG if have_seg else FOREHEAD_NO_SEG
        hull_s = _outline(tr.smooth, forehead)
        hull_r = _outline(tr.raw, forehead)
        grow = self.margin
        extra = []
        if tr.lost:
            grow += (3.0 + HOLD_GROW * size) * tr.lost
        if tr.steep > STEEP:
            grow += STEEP_MARGIN * size * min(1.0, (tr.steep - STEEP) / 0.3)
        if tr.second is not None:
            # how far does each contour stick out of the other one?
            h2 = _outline(tr.second, forehead)
            gap = max(max(-cv2.pointPolygonTest(hull_r, (float(x), float(y)), True) for x, y in h2),
                      max(-cv2.pointPolygonTest(h2, (float(x), float(y)), True) for x, y in hull_r))
            gap -= DISAGREE_FREE * size
            if gap > 0:
                grow += min(float(gap), DISAGREE_MAX * size)
            extra.append(h2)
        polys = [hull_s, hull_r] + extra
        if tr.speed > STILL and not tr.lost:
            swept = np.vstack([tr.raw, tr.raw + tr.disp * LEAD, tr.raw - tr.disp * TRAIL])
            polys.append(_outline(swept, forehead))
        band = None
        if have_seg:
            band = _outline(tr.raw, SEG_BAND_UP)
            band_grow = SEG_BAND_SIDE * size + grow
            if tr.agit > AGITATED:
                band_grow += min(tr.agit, SEG_BAND_MOTION * size)
        allp = np.vstack(polys + ([band] if band is not None else []))
        pad = grow + (band_grow if band is not None else 0) + 3 * FEATHER + 3
        if tr.lost and have_seg:
            pad += 0.7 * size
        x0 = int(max(0, math.floor(allp[:, 0].min() - pad)))
        y0 = int(max(0, math.floor(allp[:, 1].min() - pad)))
        x1 = int(min(fw, math.ceil(allp[:, 0].max() + pad)))
        y1 = int(min(fh, math.ceil(allp[:, 1].max() + pad)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        rw, rh = x1 - x0, y1 - y0
        core = np.zeros((rh, rw), dtype=np.uint8)
        for poly in polys:
            _fill(core, poly, x0, y0, grow)
        if have_seg:
            prob, m, ref = tr.seg
            if tr.seg_age:   # move the older result with the face
                a, _ = cv2.estimateAffinePartial2D(ref, tr.raw[FACE_OVAL].astype(np.float32))
                if a is not None:
                    m = a @ np.vstack([m, [0, 0, 1]])
            m = m.copy()
            m[0, 2] -= x0
            m[1, 2] -= y0
            skin = cv2.warpAffine(prob, m, (rw, rh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            allowed = np.zeros((rh, rw), dtype=np.uint8)
            if tr.lost:
                # Nobody knows the contour right now: every face-skin pixel
                # around the last position is hidden (an ear may get covered
                # for these few frames).
                allowed[:] = 255
            else:
                _fill(allowed, band, x0, y0, band_grow)
            add = ((skin > 0.5) & (allowed > 0)).astype(np.uint8) * 255
            # drop thin spikes (a strand of skin between locks of hair)
            ko = max(3, int(0.035 * size) | 1)
            add = cv2.morphologyEx(cv2.bitwise_or(add, core), cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
            core = cv2.bitwise_or(core, add)
        # feather: outside the core only
        k = 2 * FEATHER + 1
        soft = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        soft = cv2.GaussianBlur(soft, (0, 0), FEATHER * 0.7).astype(np.float32) * (1.0 / 255.0)
        alpha = np.clip((soft - 0.5) * 2.0, 0.0, 1.0)
        alpha[core > 0] = 1.0
        fm = FaceMask()
        fm.x0, fm.y0, fm.x1, fm.y1 = x0, y0, x1, y1
        fm.alpha, fm.core = alpha, core
        fm.c = (tr.smooth[LM_TOP] + tr.smooth[LM_CHIN]) * 0.5
        fm.s = max(4.0, 0.39 * tr.size)
        fm.yaw, fm.speed, fm.lost = tr.yaw, tr.speed, tr.lost
        return fm

    # ------------------------------------------------------------- update
    def update(self, frame):
        now = time.monotonic()
        t = time.perf_counter()
        image, image2 = self._images(frame)
        obs = self._detect(frame, image)
        self.ms_landmarks += 0.1 * ((time.perf_counter() - t) * 1000 - self.ms_landmarks)
        self.frames += 1

        def centre(o):
            return (o[0][LM_TOP] + o[0][LM_CHIN]) * 0.5

        def take(tr, pool):
            best, best_d = None, 1.2 * tr.size
            for o in pool:
                d = float(np.linalg.norm(centre(o) - tr.centre))
                if d < best_d:
                    best, best_d = o, d
            if best is not None:
                pool[:] = [o for o in pool if o is not best]
            return best

        found = [(tr, take(tr, obs)) for tr in self.tracks]
        # Second opinion on every frame. Running it only "when something
        # moves" is not enough: with a hand on the face the tracker can sit
        # still on a contour that is too small, and nothing would trigger it.
        t = time.perf_counter()
        obs2 = self._detect2(frame, image2)
        self.second_runs += 1
        self.ms_second += 0.1 * ((time.perf_counter() - t) * 1000 - self.ms_second)
        for tr, o in found:
            # the second opinion is matched to where the tracker says the face is now
            o2 = None
            if obs2:
                ref = centre(o) if o is not None else tr.centre
                d = [float(np.linalg.norm(centre(q) - ref)) for q in obs2]
                i = int(np.argmin(d))
                if d[i] < 1.2 * tr.size:
                    o2 = obs2.pop(i)
            tr.second = None
            if o is not None:
                tr.update(o[0], o[1], o[2], now)
                tr.second = o2[0] if o2 is not None else None
            elif o2 is not None:
                tr.update(o2[0], o2[1], o2[2], now, "second")   # tracker lost it, second opinion did not
            else:
                tr.miss()
            tr.seg_age += 1
        # faces nobody is tracking yet (skip second-opinion duplicates of new tracker faces)
        for q in obs2:
            if all(np.linalg.norm(centre(q) - centre(o)) > 0.6 * np.linalg.norm(q[0][LM_CHIN] - q[0][LM_TOP])
                   for o in obs):
                obs.append(q)
        for pts, yaw, pitch in obs:
            self.tracks.append(_Track(pts, yaw, pitch, now))
            self.births.append(now)
            self.blur_until = 0.0      # the missing face is (probably) back
        alive = []
        for tr in self.tracks:
            if tr.lost > self.hold:
                # A face we were hiding is gone. If no new face showed up
                # while it was missing, we do not know where it is now.
                reborn = [b for b in self.births if b >= tr.lost_since]
                if reborn:
                    self.births.remove(reborn[0])
                else:
                    self.blur_until = now + self.grace
            else:
                alive.append(tr)
        self.tracks = alive
        self.births = [b for b in self.births if now - b < 5.0]
        if not self.tracks or now < self.blur_until:
            return None

        # one segmentation per frame; with several faces they take turns
        t = time.perf_counter()
        if self.segmenter is not None:
            tr = max(self.tracks, key=lambda q: q.seg_age)
            try:
                self._segment(frame, tr)
            except Exception as e:
                log(f"[!] segmentation failed, continuing with landmarks only: {e!r}")
                try:
                    self.segmenter.close()
                except Exception:
                    pass
                self.segmenter, self.seg_backend = None, "off"
        self.ms_seg += 0.1 * ((time.perf_counter() - t) * 1000 - self.ms_seg)

        t = time.perf_counter()
        masks = []
        for tr in self.tracks:
            fm = self._build(tr, frame.shape)
            if fm is not None:
                masks.append(fm)
        self.ms_mask += 0.1 * ((time.perf_counter() - t) * 1000 - self.ms_mask)
        return masks or None
