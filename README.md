<p align="center">
  <img src="assets/banner.svg" alt="null-face" width="100%">
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/macOS-13%2B-0d1117?logo=apple&logoColor=white">
  <img alt="python" src="https://img.shields.io/badge/Python-3.10–3.13-3776AB?logo=python&logoColor=white">
  <img alt="mediapipe" src="https://img.shields.io/badge/MediaPipe-Face%20Landmarker-7c6cff">
  <img alt="obs" src="https://img.shields.io/badge/OBS-Virtual%20Camera-302E31?logo=obsstudio&logoColor=white">
  <img alt="offline" src="https://img.shields.io/badge/processing-100%25%20local-2ea043">
</p>

# null-face

A face mask for your webcam on macOS. null-face reads the physical camera,
covers your face from hairline to chin, and sends the result to **OBS Virtual
Camera**, which you can pick in Zoom, Google Meet, Telegram or a browser. Hair,
ears, clothes and background stay sharp.

> [!IMPORTANT]
> Nothing inside the mask comes from your face. An ordinary mosaic or blur
> averages real pixels, so it keeps skin tone, and a face can be partly
> recovered from many frames. Here the mosaic and the blur are generated
> textures that only look like the real effects.

- **Fails closed.** No face found, or an error: the whole frame is blurred. If
  that fails too, the frame is black.
- **Local.** Video is never uploaded or written to disk.
- **Testable.** `audit.py` looks for leaks on your own camera.

## Quick start

1. **Get the code.**

   ```bash
   git clone https://github.com/phantomtantrum/null-face.git
   ```

2. **Install [OBS Studio](https://obsproject.com) 30 or newer** and register its
   virtual camera once:
   1. Open OBS and click **Start Virtual Camera**.
   2. Allow the extension in System Settings → General → Login Items &
      Extensions → Camera Extensions.
   3. Click **Start Virtual Camera** again, then **Stop Virtual Camera**.
   4. Quit OBS. You don't need to run it again.

3. **Double-click `run.command`.** The first run takes a few minutes: it creates
   `.venv`, installs dependencies and downloads the MediaPipe models (≈20 MB).
   If macOS refuses to open the file, right-click it and choose Open.

4. **Allow camera access for Terminal** when macOS asks. You can change this
   later in System Settings → Privacy & Security → Camera.

5. **Select OBS Virtual Camera** in your call app. If it isn't listed, restart
   that app.

You need Python 3.10–3.13 on Apple Silicon, or 3.9–3.12 on Intel. If it's
missing, `run.command` offers ways to get it.

> [!WARNING]
> null-face can't help if your call app is set to the built-in camera. Check the
> selected camera before every call.

## Controls

The preview window shows what others see. Only you see the text on top of it.

| Key | Action |
|---|---|
| `1` | **mosaic**: calm, slowly drifting blocks |
| `2` | **mosaic-live**: flickering blocks with row glitches |
| `3` | **soft**: looks like a heavy blur |
| `4` | **glass**: frosted glass with light grain |
| `Space` | next style |
| `0` or `c` | palette: gray → term (green) → violet |
| `-` / `=` | weaker / stronger; changes the look, not the privacy |
| `Enter` or `b` | **panic**: blur the whole frame; press again to undo |
| `m` | mirror |
| `h` | hide the text |
| `Esc` or `q` | quit |

Keys work while the preview window is active, in both English and Ukrainian
layouts. Your style, palette and strength are saved in `settings.json`.

To run without a window, double-click `run_background.command`. Stop it with
`Ctrl+C`.

## Options

| Option | Default | What it does |
|---|---|---|
| `--style` | last used | `mosaic`, `mosaic-live`, `soft`, `glass` |
| `--palette` | last used | `gray`, `term`, `violet` |
| `--list-cameras` | | list cameras and their numbers |
| `--camera N` | first physical | camera to read |
| `--max-faces N` | 2 | how many faces to cover |
| `--margin PX` | 3 | extra pixels around the face |
| `--hold-frames N` | 6 | frames to keep the mask after the face is lost; `0` blurs at once |
| `--no-seg` | off | skip segmentation: faster, but the forehead is less exact |
| `--mirror` | off | mirror the output |
| `--no-preview` | off | no window |
| `--no-vcam` | off | preview only |

Example: `./run.command --style glass --margin 8`. For the full list, run
`./run.command --help`.

## How it works

```mermaid
flowchart LR
    cam["Physical camera"] --> det{"Face<br/>found?"}
    det -- yes --> mask["Opaque<br/>generated mask"]
    det -- no --> blur["Whole frame blurred<br/>(24×14 points)"]
    mask -. error .-> blur
    blur -. error .-> black["Black frame"]
    mask --> vcam(["OBS Virtual Camera"])
    blur --> vcam
    black --> vcam
```

**Finding the face** ([`facemask.py`](facemask.py)), on every frame:

1. MediaPipe Face Landmarker returns 478 points. Their convex hull is the base
   contour.
2. Skin segmentation extends the contour up to the real hairline. It only counts
   in a narrow band around the contour, so it doesn't spread to the neck or
   hands.
3. A second detection runs on a mirrored copy of the frame with no memory of
   earlier ones. It covers for the tracker when it lags or a hand confuses it. If
   the two disagree, the mask grows.
4. The contour is smoothed to stop jitter, but the current raw contour is always
   included, so smoothing never uncovers anything. During motion the mask
   stretches over the motion blur.

**Filling the mask** ([`facecloak.py`](facecloak.py)). The texture depends only
on time, mask position, palette and one number: room brightness measured outside
the mask.

**Losing the face.** The mask stays and grows for up to 6 frames (≈0.2 s), then
the whole frame is blurred. If one of several faces disappears, the frame is
blurred for 1.5 s.

## Test it on your camera

```bash
.venv/bin/python audit.py 60
```

This runs the real program for 60 seconds while a separate detector looks for
uncovered parts of your face. Turn your head, move fast, put a hand on your face.
The report shows the worst leaks by head speed and how many pixels to add to
`--margin` to cover them. Nothing is saved.

The auditor uses the same MediaPipe model on a different picture, so it misses
mistakes the model always makes. It also can't see the upper forehead: check that
by eye in the preview.

## Limitations

1. **Only the face is covered.** Hair, ears, face outline, clothes, room and
   voice stay. People who know you may still recognise you.
2. **Extra faces stay visible.** With the default `--max-faces 2`, a third person
   in the frame is not covered.
3. **A tight mask is not a 100% guarantee.** In a live test near profile, 1 frame
   out of 987 had 1.2% of the face contour uncovered, a strip up to 6 px deep.
   `--margin 9` would have covered it.
4. **Posters and portraits can fool the detector.** If it finds a face on the
   wall while missing yours, the frame is not blurred.
5. **The whole-frame blur uses real pixels.** It is very coarse, but a light spot
   where your head is remains visible.
6. **Fast moves and steep angles** can briefly enlarge the mask over an ear or
   hair, or blur the whole frame.
7. **Tested at 1280×720, 30 fps on Apple Silicon.** Intel Macs are untested.

## Files

| File | Purpose |
|---|---|
| [`run.command`](run.command) | launcher, sets everything up on first run |
| [`run_background.command`](run_background.command) | same, without a window |
| [`facecloak.py`](facecloak.py) | camera, effects, failsafes, preview, virtual camera |
| [`facemask.py`](facemask.py) | decides where the face is |
| [`audit.py`](audit.py) | leak test |

---

<p align="center"><sub>Built on <a href="https://ai.google.dev/edge/mediapipe/solutions/guide">MediaPipe</a>, <a href="https://opencv.org">OpenCV</a>, <a href="https://github.com/letmaik/pyvirtualcam">pyvirtualcam</a> and <a href="https://obsproject.com">OBS Studio</a>.</sub></p>
