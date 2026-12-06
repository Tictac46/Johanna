# Overlay Cleaner: Automatic Overlay Detection & Removal

> 48-hour hackathon plan for the Rafael challenge: *an automatic tool for pixel-level labeling and cleaning of data for training AI models.*

Existing tools need a human to draw a box around the watermark. **Ours finds every overlay pixel automatically**, because overlays stay still while the scene moves. And we measure how well it works.

```mermaid
flowchart LR
    A[input.mp4] --> B[detect.py]
    B --> C[mask.png]
    A --> D[remove.py]
    C --> D
    D --> E[clean.mp4]
    E --> F[evaluate.py]
    G[ground truth:<br/>clean.mp4 + mask_true.png] --> F
    F --> H[results.csv]
```

## Contents

- [Goal and scope](#goal-and-scope)
- [Roles and interfaces](#roles-and-interfaces)
- [Repo and setup](#repo-and-setup)
- [Day 1: hours 0–24](#day-1-hours-024)
- [Day 2: hours 24–48](#day-2-hours-2448)
- [Starter code](#starter-code)
- [Metrics](#metrics)
- [Optional: training a U-Net detector](#optional-training-a-u-net-detector)
- [Demo and pitch](#demo-and-pitch)
- [Risks and fallbacks](#risks-and-fallbacks)
- [Credits](#credits)

---

## Goal and scope

In 48 hours we build a tool that **automatically finds static overlays in video at the pixel level** and removes them, and we prove it works with numbers.

**In scope**

- Input: short video clips (10–30 s, 480p–720p).
- Overlays: static text, logos, timestamps and HUD-style marks, anywhere in the frame.
- Output: a pixel mask per video, a cleaned video, and scores (mask IoU, SSIM, LPIPS).

**Out of scope (roadmap slide only)**

- Moving overlays, still images, sensor/CSV data, a GUI, training big models from scratch.

**Assumptions:** a team of 3 (A, B, C), one laptop with a GPU if possible, Python 3.10+, and 48 continuous hours with sleep shifts.

## Roles and interfaces

Each person owns one module, and modules talk only through files on disk, so nobody blocks anybody.

| Person | Owns | Delivers |
| --- | --- | --- |
| A | Data + evaluation | `make_dataset.py` (synthetic overlays + true masks), `evaluate.py` (IoU, SSIM, LPIPS), the results table |
| B | Detection | `detect.py`: video → `mask.png` |
| C | Removal + pipeline | `remove.py`: video + mask → clean video; `run.py` that chains everything; the demo video |

**The contracts (agreed in hour 0, never changed without telling everyone):**

1. A video is an `.mp4` file. Frames are BGR `uint8` arrays, as OpenCV reads them.
2. A mask is one grayscale PNG the size of the frame: 255 = overlay pixel, 0 = keep.
3. Each test sample is a folder: `input.mp4`, `clean.mp4` (ground truth), `mask_true.png`.
4. `python detect.py input.mp4 mask.png` and `python remove.py input.mp4 mask.png out.mp4` work from the command line.
5. `python evaluate.py data/test/ results/<run_name>/` prints one row of scores and appends it to `results.csv`.

## Repo and setup

One git repo, set up by C in the first hour, that everyone clones.

```
overlay-cleaner/
├── data/
│   ├── raw/            # clean source clips (not in git)
│   └── test/           # generated samples: input.mp4, clean.mp4, mask_true.png
├── common.py           # shared video I/O
├── make_dataset.py     # A
├── evaluate.py         # A
├── detect.py           # B
├── remove.py           # C
├── run.py              # C: detect -> remove -> evaluate
├── results.csv         # one row per run
├── requirements.txt
└── README.md
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install opencv-python numpy pillow scikit-image lpips torch simple-lama-inpainting
sudo apt install ffmpeg
```

- Add `data/raw/` and `*.mp4` to `.gitignore`; share videos through a shared drive.
- Source clips: 10–15 clean clips from a free stock site (Pexels, Pixabay), cut to 10–20 s at 480p:
  ```bash
  ffmpeg -i in.mp4 -t 15 -vf scale=-2:480 out.mp4
  ```
  Mix moving-camera and still-camera clips.
- Run LaMa once on a test image in hour 1, so its ~100 MB model download and any install problem happen early.

## Day 1: hours 0–24

By hour 12 the whole pipeline runs end to end with a baseline score. It can be ugly, but it has to run.

| Hours | A: data + eval | B: detection | C: removal + pipeline | Checkpoint |
| --- | --- | --- | --- | --- |
| 0–1 | All together: read the card, agree on the contracts, split roles | ← | ← | Roles + contracts written in README |
| 1–4 | Collect 10–15 clips; write `make_dataset.py`: random text, logo PNG, lines, boxes burned in, with random position, size, opacity; save `mask_true.png` | Make one test video by hand (`ffmpeg -vf drawtext`); write the edge-persistence detector | Repo, venv, `requirements.txt`; LaMa smoke test; `remove.py` calling LaMa with any mask | LaMa runs on one frame |
| 4–8 | `evaluate.py`: mask IoU + SSIM; generate 20 test samples | Tune thresholds on A's samples; add morphological cleanup (open/close, remove tiny blobs) | `run.py` chaining detect → remove → evaluate; crop to the mask's bounding box + padding for speed | **H8: one sample runs end to end** |
| 8–12 | Add LPIPS; run the baseline on all 20; fill `results.csv` | Look at every failed mask; list the failure types (still camera, faint logo, overlay over flat sky) | Add temporal smoothing (borrowed from the MIT repo, credited); save before/after videos | **H12: baseline row in `results.csv`; git tag `v0.1`** |
| 12–14 | Make a harder test set: semi-transparent logos, overlays mid-frame, still cameras | Write down the plan for detection v2 | Start an overnight job: run the full pipeline on every sample | Overnight job running |
| 14–20 | Sleep | Sleep | Sleep | |
| 20–24 | Read overnight results; rank failures by how much they cost in IoU | Start detection v2 on the worst failure type | Start the hybrid fill (see `remove.py`) | **H24: agreed list of what to fix on Day 2** |

## Day 2: hours 24–48

Improve until hour 36, then freeze the code and spend the last 12 hours on the demo. No new features after the freeze.

| Hours | A: data + eval | B: detection | C: removal + pipeline | Checkpoint |
| --- | --- | --- | --- | --- |
| 24–30 | Run every change on the full test set; keep `results.csv` current | Detection v2: add a temporal-median check (pixels that match the median image in almost every frame) so still cameras and faint logos work | Hybrid fill: copy pixels from frames where the background was visible; LaMa only for pixels never visible | **H30: `v0.2` row beats `v0.1`** |
| 30–36 | Comparison against a hand-drawn rectangle mask (what the existing tool does): SSIM outside the overlay shows we keep more real pixels | Stretch, GPU only: a small U-Net trained on the synthetic masks for 1–2 hours; keep it only if IoU improves | Speed and stability; process all demo clips | **H36: code freeze, git tag `v1.0`** |
| 36–40 | Results table and charts for the slides | Mask-overlay visuals (red mask on the frame) for 3 clips | Side-by-side before/after demo video, 60–90 s | Demo assets in one folder |
| 40–43 | Rest in shifts | Rest in shifts | Rest in shifts | |
| 43–46 | Slides: problem, idea, pipeline, results, roadmap | Write the README run instructions; check a clean clone runs | Record a backup demo video in case live fails | Slides done |
| 46–48 | Rehearse the pitch twice, all together, 3–5 minutes; buffer | ← | ← | **H48: submit** |

## Starter code

Working starting points for hour 1, not final code. Each owner grows their own file from here.

### `common.py` (shared video I/O)

```python
import cv2

def read_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps

def write_video(path, frames, fps):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()
```

### `make_dataset.py` (A)

Burns random overlays onto a clean clip and saves the true mask. `clean.mp4` goes through the same encoder as `input.mp4`, so compression doesn't skew the scores.

```python
import cv2, numpy as np, random, string, os, sys
from common import read_video, write_video

def random_overlay(h, w):
    m = np.zeros((h, w), np.uint8)
    kind = random.choice(["text", "text", "box", "line"])
    if kind == "text":
        txt = "".join(random.choices(string.ascii_uppercase + string.digits + ":", k=random.randint(4, 12)))
        cv2.putText(m, txt, (random.randint(0, w // 2), random.randint(30, h - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, random.uniform(0.5, 1.5), 255, 2)
    elif kind == "box":
        x, y = random.randint(0, w - 60), random.randint(0, h - 60)
        cv2.rectangle(m, (x, y), (x + random.randint(30, 200), y + random.randint(30, 150)), 255, 2)
    else:
        y = random.randint(0, h - 1)
        cv2.line(m, (0, y), (w - 1, y), 255, 1)
    color = np.random.randint(0, 256, 3).astype(np.float32)
    opacity = random.uniform(0.4, 1.0)
    return m, color, opacity

def make_sample(src, out_dir, n_overlays=2):
    frames, fps = read_video(src)
    h, w = frames[0].shape[:2]
    overlays = [random_overlay(h, w) for _ in range(n_overlays)]
    marked = []
    for f in frames:
        g = f.astype(np.float32)
        for m, color, a in overlays:
            sel = m > 0
            g[sel] = g[sel] * (1 - a) + color * a
        marked.append(g.astype(np.uint8))
    mask_true = np.max([m for m, _, _ in overlays], axis=0)
    os.makedirs(out_dir, exist_ok=True)
    write_video(f"{out_dir}/input.mp4", marked, fps)
    write_video(f"{out_dir}/clean.mp4", frames, fps)
    cv2.imwrite(f"{out_dir}/mask_true.png", mask_true)

if __name__ == "__main__":
    make_sample(sys.argv[1], sys.argv[2])
```

Later: add logo PNGs with their own alpha channel, and semi-transparent text, for the harder test set.

### `evaluate.py` (A)

```python
import numpy as np
from skimage.metrics import structural_similarity

def mask_iou(pred, true):
    p, t = pred > 127, true > 127
    return (p & t).sum() / max((p | t).sum(), 1)

def video_ssim(out_frames, clean_frames, step=10):
    scores = [structural_similarity(a, b, channel_axis=2)
              for a, b in zip(out_frames[::step], clean_frames[::step])]
    return float(np.mean(scores))
```

Add LPIPS with the `lpips` package (see [Metrics](#metrics)). Report each score for the input too (marked vs clean), so the table shows the improvement.

### `detect.py` (B): baseline

```python
import cv2, numpy as np, sys
from common import read_video

def detect(frames, persist=0.8, min_area=20):
    sample = frames[::max(1, len(frames) // 100)]
    count = np.zeros(frames[0].shape[:2], np.float32)
    for f in sample:
        count += cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 100, 200) > 0
    mask = ((count / len(sample)) > persist).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))

if __name__ == "__main__":
    frames, _ = read_video(sys.argv[1])
    cv2.imwrite(sys.argv[2], detect(frames))
```

**v2 idea:** compute the per-pixel temporal median image. Overlay pixels are almost identical to the median in every frame, while scene pixels drift. Combine that with edge persistence (AND for precision, OR for recall) and let A's numbers decide.

### `remove.py` (C)

```python
import cv2, numpy as np, sys
from PIL import Image
from simple_lama_inpainting import SimpleLama
from common import read_video, write_video

lama = SimpleLama()

def remove(frames, mask):
    if mask.max() == 0:
        return frames
    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(mask)
    pad = max(bw, bh, 100)                      # LaMa needs context around the hole
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
    m = Image.fromarray(mask[y1:y2, x1:x2])
    out = []
    for f in frames:
        crop = Image.fromarray(cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        filled = np.array(lama(crop, m))[: y2 - y1, : x2 - x1]
        g = f.copy()
        sel = mask[y1:y2, x1:x2] > 0
        g[y1:y2, x1:x2][sel] = cv2.cvtColor(filled, cv2.COLOR_RGB2BGR)[sel]   # replace only masked pixels
        out.append(g)
    return out

if __name__ == "__main__":
    frames, fps = read_video(sys.argv[1])
    mask = cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE)
    write_video(sys.argv[3], remove(frames, mask), fps)
```

**Hybrid fill for Day 2:** align neighbouring frames with optical flow (`cv2.calcOpticalFlowFarneback`), take the median of the pixels that were visible there, and send only the pixels never visible to LaMa. This recovers the real background instead of a guess, and it is faster.

## Metrics

| Metric | Measures | Better |
| --- | --- | --- |
| Mask IoU | How well the detected mask matches the true mask | Higher (1 = perfect) |
| SSIM | Pixel-level structural similarity to the clean frame | Higher (1 = identical) |
| LPIPS | How different the result *looks to a human*, using features from a pretrained network | Lower (0 = identical) |

SSIM can reward a blurry fill that a person would notice at once; LPIPS catches that.

```python
import lpips
loss = lpips.LPIPS(net="alex")
# a, b: RGB tensors, shape (1, 3, H, W), values in [-1, 1]
d = loss(a, b).item()   # ~0.02 = barely noticeable, 0.3+ = clearly different
```

Compute SSIM and LPIPS on a **crop around the mask**, not the whole frame. Otherwise the untouched part of the image dilutes the score and every method looks almost perfect.

## Optional: training a U-Net detector

Nothing in the core plan requires training: LaMa and LPIPS are used pretrained (inference only). The one optional training step is B's Day 2 stretch goal, and only with a GPU.

- **Data:** `make_dataset.py` already produces inputs and labels (`mask_true.png`), in unlimited amounts.
- **Input:** a stack of channels: the current frame, the temporal median image, and the edge-persistence map.
- **Model:** U-Net with a pretrained encoder, e.g. `segmentation_models_pytorch` with a ResNet18 backbone.
- **Loss:** binary cross-entropy + Dice (overlay pixels are a tiny fraction of the frame).
- **Time:** about 1–2 hours at 256×256 crops.
- **Rule:** keep it only if its IoU on held-out clips beats the classical detector.

## Demo and pitch

The judges should see an overlay vanish, the mask that found it, and one table that proves it. Everything else is support.

- [ ] Side-by-side video: input / detected mask in red / cleaned output, 3 clips, 60–90 s total
- [ ] Results table: input vs `v0.1` vs `v1.0` on mask IoU, SSIM, LPIPS, averaged over the test set
- [ ] Comparison with a hand-drawn rectangle (the existing tool's approach): we repaint fewer real pixels
- [ ] One honest failure case and why it fails (moving overlays)
- [ ] Roadmap slide: moving overlays (U-Net on synthetic masks), still images, sensor data (Isolation Forest + interpolation)
- [ ] Credits slide: LaMa, the MIT-licensed repo we borrowed from
- [ ] Backup demo video saved locally, in case live runs fail

**Pitch outline (3–5 min):** the problem (dirty training data) → the idea (overlays don't move, the scene does) → the pipeline (detect → fill → measure) → the demo → the numbers → the roadmap.

## Risks and fallbacks

| Risk | Sign | Fallback |
| --- | --- | --- |
| LaMa or PyTorch won't install | Not running by hour 2 | `cv2.inpaint` plus temporal median fill; fully classical, also fits a no-AI rule |
| No GPU, LaMa too slow | More than ~1 s per frame | Inpaint only the bounding-box crop, use 480p clips, keep test clips under 15 s |
| Still-camera clips: background edges look like overlay | Low IoU on still clips | Temporal-median check in detection v2; otherwise state it as a known limit |
| Pipeline parts don't connect | Hour 8 checkpoint missed | Stop new work; everyone fixes the end-to-end run first |
| Hackathon rules ban existing code or pretrained models | Check in hour 0 | Drop LaMa and the borrowed code; the classical path above |
| Running out of time | Hour 36 arrives with work unfinished | Freeze anyway; demo what works, put the rest on the roadmap slide |

> **Open question for the organizers in hour 0:** are pretrained models and MIT-licensed code allowed with credit?

## Credits

- [LaMa](https://github.com/advimman/lama): Resolution-robust Large Mask Inpainting with Fourier Convolutions (Suvorov et al., 2021), via [`simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting).
- [Video-Watermark-Remover](https://github.com/AbbasiSeddique/Video-Watermark-Remover) (MIT): LaMa wrapper and temporal smoothing approach.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity) (Zhang et al., 2018).
