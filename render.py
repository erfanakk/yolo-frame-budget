"""python render.py capture | post1 | post2 | post3 | figures   -> media/  (capture first: it records the real runs)"""
import json
import subprocess
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import bench
import yolo_budget as yb

W, H, FPS = 1080, 1350, 30
BG, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#303030"
BLUE, ORANGE, AQUA, GREY = "#338ced", "#e76624", "#00a888", "#8a8a8a"  # decode, preprocess, model, baseline
MEDIA, REPLAY = yb.ROOT / "media", yb.ROOT / "results/replay.npz"
MEDIA.mkdir(exist_ok=True)
SECONDS = 42.5  # length of the clip, and of every recorded run
CREDIT = "RTX 5060 Ti · YOLO26s 640x384 · 1080p H.264 clip: vehicles-2.mp4 from Roboflow Supervision"


def font(size, bold=False, mono=False):
    return ImageFont.truetype("consola.ttf" if mono else "seguisb.ttf" if bold else "segoeui.ttf", size)


def text(d, xy, s, size=30, fill=INK, bold=False, mono=False, anchor="ls"):
    d.text(xy, s, fill=fill, font=font(size, bold, mono), anchor=anchor)


def load(name):
    return json.loads((yb.ROOT / f"results/{name}.json").read_text())


def capture():
    """Run each pipeline flat out for the length of the clip, looping it, and keep every frame's finish time."""
    out = {}
    with torch.inference_mode():
        nets = bench.networks()
        for i, name in enumerate((bench.BASE, bench.ONLY_DECODE, bench.KERNEL, bench.FULL)):
            bench.run(name, nets, 100)
            _, lat, dets = bench.run(name, nets, 10**6, SECONDS)
            first = dets[:1274]  # one pass over the clip; the first frame is spent on decoder start-up
            out |= {f"{i}_ms": np.array(lat), f"{i}_len": np.array([len(x) for x in first]), f"{i}_det": np.concatenate(first)}
            print(f"{name}: {len(lat)} frames in {sum(lat) / 1e3:.1f} s = {len(lat) / sum(lat) * 1e3:.1f} FPS")
    np.savez_compressed(REPLAY, **out)


def replay(i):
    r = np.load(REPLAY)
    return np.cumsum(r[f"{i}_ms"]) / 1e3, np.split(r[f"{i}_det"], np.cumsum(r[f"{i}_len"])[:-1])


NAMES = {0: "person", 2: "car", 5: "bus", 7: "truck"}


def annotate(rgb, dets, color=AQUA):
    im = Image.fromarray(rgb)
    for x1, y1, x2, y2 in dets[:, :4] * W / bench.SW:  # hide number plates on vehicles close enough to read
        if y2 - y1 > 34:
            box = tuple(int(v) for v in (x1, y1 + 0.4 * (y2 - y1), x2, y2 + 4))
            im.paste(im.crop(box).filter(ImageFilter.GaussianBlur(5)), box[:2])
    d = ImageDraw.Draw(im)
    taken = []
    for x1, y1, x2, y2, c, k in dets:  # highest confidence first
        x1, y1, x2, y2 = (v * W / bench.SW for v in (x1, y1, x2, y2))
        d.rectangle((x1, y1, x2, y2), outline=color, width=2)
        if y2 - y1 > 26:
            s = f"{NAMES.get(int(k), int(k))} {c:.2f}"
            w = d.textlength(s, font(17, True))
            if any(abs(x1 - a) < w + 8 and abs(y1 - b) < 22 for a, b in taken):
                continue
            taken.append((x1, y1))
            d.rectangle((x1, y1 - 22, x1 + w + 8, y1), fill="#0b0b0b")
            text(d, (x1 + 4, y1 - 5), s, 17, bold=True)
    return im


def encoder(path):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def finish(p):
    p.stdin.close()
    assert p.wait() == 0


def compare(part, title, label):
    """Simple run above, optimized run below. Playback is in step; the FPS and counters come from the recorded runs."""
    runs = [("Simple: OpenCV + PyTorch", GREY, *replay(0)), (label, AQUA, *replay(part))]
    most = len(runs[1][2])
    cap = yb.frames_cpu()
    next(cap)
    p = encoder(MEDIA / f"post{part}_comparison.mp4")
    for i, f in zip(range(min(len(r[3]) for r in runs)), cap):
        t = (i + 1) / FPS
        rgb = cv2.resize(f, (W, 608), interpolation=cv2.INTER_AREA)[..., ::-1]
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        text(d, (40, 62), title, 42, bold=True)
        for j, (name, color, done, dets) in enumerate(runs):
            y = 86 + j * 520
            n = int(np.searchsorted(done, t, "right"))
            window = min(t, 1.0)  # frames finished in the last second of the real run
            fps = (n - np.searchsorted(done, t - window, "right")) / window
            text(d, (40, y + 44), name, 30, bold=True)
            text(d, (W - 40, y + 48), f"{fps:.0f} FPS", 50, bold=True, anchor="rs")
            im.paste(annotate(rgb, dets[i], color).crop((0, 160, W, 600)), (0, y + 62))
            top = 1160 + j * 62
            text(d, (40, top + 30), ("Simple", "Optimized")[j], 27, bold=True)
            w = max(n / most * 640, 4)
            d.rounded_rectangle((200, top, 200 + w, top + 40), 4, fill=color)
            text(d, (212 + w, top + 30), f"{n:,} frames", 27, bold=True)
        text(d, (40, 1292), "Frames finished so far, each running flat out on my PC. Playback above is at normal speed.", 23, MUTED)
        text(d, (40, 1326), CREDIT, 20, MUTED)
        p.stdin.write(np.asarray(im).tobytes())
    finish(p)


def post1():
    compare(1, "One change: decode the video on the GPU", "GPU video decoding")


def post2():
    compare(2, "Next change: my own CUDA kernel", "GPU decoding + CUDA kernel")


def post3():
    compare(3, "Every change together", "+ FP16, CUDA graph, channels_last")


def bars(path, title, sub, groups, unit, digits):
    """Horizontal bars for Medium. groups: [(heading, [(label, value or [parts], colour)])]"""
    w, x0 = 1600, 620
    h = 190 + sum(70 + 62 * len(rows) for _, rows in groups) + 50
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    text(d, (50, 76), title, 46, bold=True)
    text(d, (50, 120), sub, 27, MUTED)
    top = max(np.sum(v) for _, rows in groups for _, v, _ in rows)
    y = 180
    for heading, rows in groups:
        text(d, (50, y + 24), heading, 28, MUTED, True)
        y += 48
        for name, v, color in rows:
            text(d, (50, y + 32), name, 28)
            x = x0
            for part, c in zip(np.atleast_1d(v), np.atleast_1d(color)):
                pw = max(part / top * 780, 3)
                d.rectangle((x, y, x + pw - 2, y + 44), fill=str(c))
                if np.ndim(v) and pw > 90:
                    text(d, (x + pw / 2, y + 32), f"{part:.1f}", 24, "#ffffff", True, anchor="ms")
                x += pw
            text(d, (x + 12, y + 33), f"{np.sum(v):.{digits}f} {unit}", 28, bold=True)
            y += 62
        y += 22
    text(d, (50, h - 22), "RTX 5060 Ti, YOLO26s 640x384, batch 1. Clips from Roboflow Supervision.", 21, MUTED)
    im.save(MEDIA / path)


def figures():
    names = {"1080p": "1080p clip", "4k": "4K clip"}
    st = {c: load(f"stages_{c}")["sync"] for c in names}
    bars("fig1_stages.png", "Where one frame's time goes", "Blue: decode.  Orange: resize and upload.  Green: YOLO26s and reading its boxes.  Mean ms.",
         [("Simple pipeline, OpenCV + PyTorch", [(names[c], [s["decode"]["mean"], s["preprocess"]["mean"], s["model"]["mean"] + s["results"]["mean"]],
                                                  [BLUE, ORANGE, AQUA]) for c, s in st.items()])], "ms", 1)
    rows = [("PyTorch ops, frame in RAM", "PyTorch ops, full upload", GREY), ("CUDA kernel, frame in RAM", "CUDA kernel, full upload", ORANGE),
            ("OpenCV on CPU, small upload", "OpenCV on CPU + upload small tensor", GREY),
            ("PyTorch ops, frame on GPU", "PyTorch ops, frame already on GPU (RGB)", GREY),
            ("CUDA kernel, frame on GPU", "CUDA kernel, frame already on GPU (NV12)", ORANGE)]
    bars("fig2_preprocess.png", "The same kernel, with the frame in two places", "Time to turn one video frame into YOLO's input. Median ms, lower is better.",
         [(names[c], [(n, load(f"preprocess_{c}")[k]["p50"], col) for n, k, col in rows]) for c in names], "ms", 2)
    rows = [(bench.BASE, "OpenCV + PyTorch, FP32", GREY), (bench.ONLY_DECODE, "GPU decode, PyTorch resize", AQUA), (bench.KERNEL, "GPU decode, CUDA kernel", AQUA),
            ("+ FP16", "+ FP16", AQUA), ("+ CUDA graph", "+ CUDA graph", AQUA), (bench.FULL, "+ channels_last", AQUA)]
    bars("fig3_ladder.png", "What each change is worth", "Frames per second from asking for a frame to having its boxes in host memory.",
         [(names[c], [(n, load(f"pipeline_{c}")[k]["fps_median"], col) for k, n, col in rows]) for c in names], "FPS", 0)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
