#!/usr/bin/env python3
"""
FaceCloak leak audit on the live camera.

Runs the real pipeline for N seconds (no virtual camera, nothing is saved).
For every frame a separate face detector (single-image mode, no tracking, no
smoothing, so it has no lag; it looks at the full-size frame turned by 8
degrees, a picture the program itself never uses) says
where the real face is in the raw frame. Then the published frame is checked:

  * uncovered share: what part of the real face contour is NOT under the
    mask (pixels in the soft edge count by their transparency);
  * depth: how far inside the real contour the deepest uncovered pixel is.
    The two detectors disagree by a pixel or two even on a still face, so a
    1-2 px rim is measurement noise; a sliver several pixels deep is real;
  * LEAK frame: more than 1 % of the face contour uncovered;
  * extra margin: how many more pixels of --margin would have covered the
    uncovered part (use it to choose --margin for yourself);
  * mask content: the same mask is painted over the real frame and over
    random noise; the pixels under the opaque part must be identical bit for
    bit (nothing from the camera takes part in the effect);
  * overreach: how much the mask sticks out beyond the real contour (this
    includes the forehead above the landmarks, so it is never zero).

Results are split by how fast the head was moving.

Limits of this check: the auditor is the same MediaPipe model the program
uses, fed a different picture. It catches lag, "stuck" contours and unstable
fits, but a mistake the model makes on every input would pass unnoticed.
With the chin far up or a hand on the face the auditor itself is often wrong.
Not covered: the forehead above the top landmarks (the auditor's contour ends
there, check it by eye in the preview) and angles where the auditor itself
cannot find the face. Because hair, ears and the head outline stay visible, a
face detector will still report "a face is here" on the published frame; that
is expected and is shown for information only.

While it runs: turn your head left/right/up/down, tilt it, move fast, cover
your face with a hand.

Usage:  .venv/bin/python audit.py [seconds] [any facecloak.py options]
"""
import collections
import sys
import time

import cv2
import numpy as np

import facecloak as fc
import facemask

BUCKETS = (("still   (< 1 px/frame)", 1.0), ("slow    (1-5)", 5.0),
           ("medium  (5-15)", 15.0), ("fast    (> 15)", 1e9))
LEAK_SHARE = 0.01


class Auditor:
    def __init__(self, width, height, max_faces=2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.W, self.H = width, height
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=facemask.model_path("landmarker")),
            running_mode=vision.RunningMode.IMAGE, num_faces=max_faces,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5))
        self.noise = np.random.default_rng(11).integers(0, 255, (height, width, 3), dtype=np.uint8)
        self.rows = []          # one dict per audited real face
        self.stat = collections.Counter()

    def close(self):
        self.det.close()

    def faces(self, img):
        # The program's own detectors see the frame reduced to 640 px, straight
        # and mirrored. The auditor looks at it at full size, turned by 8
        # degrees: a third, different picture for the model.
        m = cv2.getRotationMatrix2D((self.W / 2, self.H / 2), 8.0, 1.0)
        rot = cv2.warpAffine(img, m, (self.W, self.H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        res = self.det.detect(self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(cv2.cvtColor(rot, cv2.COLOR_BGR2RGB))))
        inv = cv2.invertAffineTransform(m)
        out = []
        for lm in res.face_landmarks:
            p = np.array([[q.x * self.W, q.y * self.H, 1.0] for q in lm])
            out.append((p @ inv.T).astype(np.float32))
        return out

    def check(self, raw, out, pipe):
        """Audit one published frame. Returns the worst uncovered share."""
        self.stat["frames"] += 1
        self.stat["status_" + pipe.status] += 1
        real = self.faces(raw)
        if pipe.status == "blur":
            self.stat["face_visible_but_full_blur(safe)"] += len(real)
            return 0.0
        alpha = np.zeros((self.H, self.W), np.float32)
        for fm in pipe.masks:
            a = alpha[fm.y0:fm.y1, fm.x0:fm.x1]
            np.maximum(a, fm.alpha, out=a)
        speed = max(fm.speed for fm in pipe.masks)
        yaw = [fm.yaw for fm in pipe.masks]
        worst = 0.0
        for pts in real:
            hull = cv2.convexHull(pts)[:, 0, :]
            x0, y0 = np.maximum(np.floor(hull.min(0)).astype(int) - 2, 0)
            x1, y1 = np.minimum(np.ceil(hull.max(0)).astype(int) + 3, (self.W, self.H))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            truth = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(truth, np.round(hull - (x0, y0)).astype(np.int32), 255)
            a = alpha[y0:y1, x0:x1]
            area = float((truth > 0).sum())
            share = float((1.0 - a)[truth > 0].sum()) / area
            open_px = (truth > 0) & (a < 0.5)
            depth = float(cv2.distanceTransform(truth, cv2.DIST_L2, 3)[open_px].max()) if open_px.any() else 0.0
            need = float(cv2.distanceTransform((a < 0.5).astype(np.uint8), cv2.DIST_L2, 3)[open_px].max()) if open_px.any() else 0.0
            same = (cv2.absdiff(out[y0:y1, x0:x1], raw[y0:y1, x0:x1]).max(axis=2) == 0) & (truth > 0)
            over = float(alpha.sum() - a[truth > 0].sum()) / area
            self.rows.append(dict(speed=speed, share=share, depth=depth, over=over, need=need,
                                  raw_px=float(same.sum()) / area, yaw=min(yaw), yaw2=max(yaw)))
            worst = max(worst, share)
        # the effect must not depend on what is behind it
        fm = pipe.masks[0]
        a, b = raw.copy(), self.noise.copy()
        t = time.monotonic()
        for img in (a, b):
            fc._grain_rng = np.random.default_rng(1)
            fc.render_face(img, fm, pipe.st, t, pipe.gain)
        self.stat["mask_content_checks"] += 1
        d = cv2.absdiff(a[fm.y0:fm.y1, fm.x0:fm.x1], b[fm.y0:fm.y1, fm.x0:fm.x1])
        if int(d[fm.core > 0].max()) != 0:
            self.stat["LEAK_mask_content_depends_on_camera"] += 1
        if self.stat["frames"] % 5 == 0 and self.faces(out):
            self.stat["detector_reports_a_face_on_output(info)"] += 1
        return worst

    def report(self):
        print("\n--- audit report ---")
        for k in sorted(self.stat):
            print(f"{k:44s} {self.stat[k]}")
        rows = self.rows
        leaks = self.stat["LEAK_mask_content_depends_on_camera"]
        if not rows:
            print("no face was audited")
            return leaks
        print(f"\n{'head speed':24s}{'faces':>7s}{'uncovered: median':>19s}{'worst':>8s}"
              f"{'deepest px':>12s}{'LEAK frames':>13s}")
        lo = 0.0
        for name, hi in BUCKETS:
            r = [x for x in rows if lo <= x["speed"] < hi]
            lo = hi
            if not r:
                print(f"{name:24s}{0:7d}")
                continue
            sh = np.array([x["share"] for x in r])
            n_leak = int((sh > LEAK_SHARE).sum())
            leaks += n_leak
            print(f"{name:24s}{len(r):7d}{np.median(sh) * 100:18.2f}%{sh.max() * 100:7.2f}%"
                  f"{max(x['depth'] for x in r):12.1f}{n_leak:13d}")
        need = np.array([x["need"] for x in rows])
        print(f"\n{'extra margin that would have covered it all':44s} "
              f"{np.percentile(need, 99):.0f} px for 99% of frames, {need.max():.0f} px for every frame")
        print(f"{'raw pixels left under the mask (worst)':44s} {max(x['raw_px'] for x in rows) * 100:.2f}% of the contour")
        print(f"{'mask beyond the contour (median)':44s} {np.median([x['over'] for x in rows]) * 100:.0f}% of the contour area")
        print(f"{'head turn seen (-1..1, 0 = frontal)':44s} {min(x['yaw'] for x in rows):+.2f} .. {max(x['yaw2'] for x in rows):+.2f}")
        print(f"{'fastest motion':44s} {max(x['speed'] for x in rows):.0f} px/frame")
        print("\nRESULT:", "NO LEAKS FOUND" if leaks == 0 else
              f"{leaks} LEAK FRAMES (more than {LEAK_SHARE:.0%} of the face contour uncovered)")
        return leaks


def main():
    argv = sys.argv[1:]
    seconds = 30.0
    if argv and not argv[0].startswith("-"):
        seconds = float(argv.pop(0))
    args = fc.parse_args(argv)
    cap = fc.pick_camera(args)
    if cap is None:
        print("no camera")
        return 2
    pipe = fc.Pipeline(args)
    W, H = args.width, args.height
    aud = Auditor(W, H, args.max_faces)
    print(f"Auditing for {seconds:.0f} s, style changes every 2 s. Move your head now.")
    t_end = time.monotonic() + seconds
    i = 0
    try:
        while time.monotonic() < t_end:
            ok, frame = cap.read()
            if not ok:
                continue
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            raw = frame.copy()
            pipe.st.style = fc.STYLES[(i // 60) % len(fc.STYLES)]
            pipe.st.palette = fc.PALETTE_NAMES[(i // (60 * len(fc.STYLES))) % len(fc.PALETTE_NAMES)]
            i += 1
            aud.check(raw, pipe.process(frame), pipe)
    finally:
        cap.release()
        pipe.close()
        leaks = aud.report()
        aud.close()
    return 0 if leaks == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
