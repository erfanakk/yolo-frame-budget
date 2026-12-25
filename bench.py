"""CLIP=1080p|4k python bench.py decode | stages | preprocess | model | pipeline    -> results/<name>_<clip>.json"""
import itertools
import json
import platform
import sys
import time

import numpy as np
import torch

import yolo_budget as yb

F16, F32 = torch.float16, torch.float32
now, sync = time.perf_counter, torch.cuda.synchronize


SH, SW = next(yb.frames_cpu()).shape[:2]
G = yb.geometry(SH, SW)
SHAPE = (1, 3, G["dh"], G["dw"])


def stats(ms):
    a = np.sort(np.asarray(ms))
    return dict(n=len(a), mean=float(a.mean()), p50=float(np.median(a)), p95=float(a[int(np.ceil(0.95 * len(a))) - 1]))


def save(name, data):
    import cv2
    import ultralytics
    data["env"] = dict(gpu=torch.cuda.get_device_name(0), cpu=platform.processor(), os=platform.platform(),
                       torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__,
                       date=time.strftime("%Y-%m-%d"), clip=f"{yb.VIDEO.name} {SW}x{SH} H.264", model="yolo26s 640x384")
    p = yb.ROOT / "results" / f"{name}_{yb.CLIP}.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(data, indent=1))
    for k, v in data.items():
        if k != "env":
            print(k, json.dumps(v)[:400])


def timed(fn, n, warm=20):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(n):
        sync(); t = now(); fn(); sync()
        out.append((now() - t) * 1e3)
    return out


def stages(n=250):
    """Baseline, stage by stage: once with a sync after every stage, once with a plain wall clock (the common mistake)."""
    net, res = yb.load(), {}
    for mode in ("no_sync", "sync", "no_sync", "sync"):
        rows, it = [], yb.frames_cpu()
        for i in range(n + 20):
            s = sync if mode == "sync" else (lambda: None)
            t0 = now(); f = next(it)
            t1 = now(); x = yb.pre_cv2(f); s()
            t2 = now(); y = net(x); s()
            t3 = now(); yb.to_host(y, yb.geometry(*f.shape[:2]))
            t4 = now()
            if i >= 20:
                rows.append([(b - a) * 1e3 for a, b in zip((t0, t1, t2, t3, t0), (t1, t2, t3, t4, t4))])
        res.setdefault(mode, []).extend(rows)
    save("stages", {m: dict(zip(("decode", "preprocess", "model", "results", "total"), map(stats, np.array(r).T)))
                    for m, r in res.items()})


def decode():
    """Decoding alone, frames per second, best case for each decoder (no other work on the CPU or GPU)."""
    res = {}
    for _ in range(3):
        for k, src in {"OpenCV (CPU)": yb.frames_cpu, "NVDEC, NV12": yb.frames_gpu, "NVDEC, RGB": lambda: yb.frames_gpu(rgb=True)}.items():
            it = src(); next(it)
            t = now()
            n = sum(1 for _, _ in zip(range(500), it))
            sync()
            res.setdefault(k, []).append(n / (now() - t))
    save("decode", {k: dict(fps_runs=v, fps_median=float(np.median(v))) for k, v in res.items()})


def preprocess(n=96):
    it = yb.frames_cpu()
    pool = itertools.cycle([next(it) for _ in range(24)])  # many different frames, so no path gets a cache-warm input
    gen = yb.frames_gpu()  # keep the decoder alive while its frame is read
    nv12 = next(gen).clone()
    on_gpu = torch.from_numpy(next(pool)).cuda()
    rgb = on_gpu.flip(-1).contiguous()
    out = torch.empty((1, 3, 384, 640), dtype=F32, device="cuda")
    cases = {
        "OpenCV on CPU + upload small tensor": lambda: yb.pre_cv2(next(pool)),
        "PyTorch ops, full upload": lambda: yb.pre_torch(next(pool)),
        "CUDA kernel, full upload": lambda: yb.pre_kernel(next(pool)),
        "PyTorch ops, frame already on GPU (RGB)": lambda: yb.pre_torch(rgb),
        "CUDA kernel, frame already on GPU (NV12)": lambda: yb.pre_kernel(nv12, nv12=True, out=out),
        "(full BGR upload alone)": lambda: torch.from_numpy(next(pool)).cuda(),
        "(CUDA kernel, BGR already on GPU)": lambda: yb.pre_kernel(on_gpu, out=out),
    }
    res = {k: [] for k in cases}
    for _ in range(3):
        for k, fn in cases.items():
            res[k] += timed(fn, n)
    save("preprocess", {k: stats(v) for k, v in res.items()})


def launches(net, x):
    """How many separate kernels one forward pass launches."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        net(x); sync()
    ev = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA and "mem" not in e.name.lower()]
    return len(ev), sum(e.device_time for e in ev) / 1e3


def model(n=100):
    x = yb.pre_kernel(next(yb.frames_cpu()))
    raw = yb.load(fuse=False)
    nets = {"FP32, not fused": (raw, x), "FP32, fused (baseline)": (yb.load(), x),
            "FP32 + channels_last": (yb.load(channels_last=True), x.to(memory_format=torch.channels_last)),
            "FP16": (yb.load(F16), x.half()),
            "FP16 + channels_last": (yb.load(F16, True), x.half().to(memory_format=torch.channels_last))}
    nets["FP32 + CUDA graph"] = (yb.Graph(yb.load(), x.shape, F32), x)
    nets["FP16 + CUDA graph"] = (yb.Graph(yb.load(F16), x.shape, F16), x.half())
    nets["FP16 + channels_last + CUDA graph"] = (yb.Graph(yb.load(F16, True), x.shape, F16), x.half())
    count = {k: launches(*nets[k]) for k in ("FP32, not fused", "FP32, fused (baseline)", "FP16")}
    res = {k: [] for k in nets}
    for _ in range(3):
        for k, (net, inp) in nets.items():
            res[k] += timed(lambda: net(inp), n)
    batch = {}
    for b in (1, 2, 4, 8, 16):
        xb = x.half().expand(b, -1, -1, -1).contiguous()
        g = yb.Graph(yb.load(F16), xb.shape, F16)
        batch[b] = {**stats(timed(lambda: g(xb), n))}
        batch[b]["ms_per_frame"] = batch[b]["p50"] / b
    save("model", dict(latency={k: stats(v) for k, v in res.items()}, batch=batch,
                       kernels={k: dict(launches=c, gpu_busy_ms=b) for k, (c, b) in count.items()}))


# --- end to end ----------------------------------------------------------------------------------
def run(name, nets, n, seconds=None):
    """Wall seconds, per-frame latency and detections for n frames, or for as many as fit in `seconds` (looping the clip)."""
    dets, lat, loop = [], [], seconds is not None
    kind, overlap, path = LADDER[name]
    net, dtype = nets[kind], F32 if kind == "fp32" else F16
    if overlap:
        src = yb.prefetch([torch.empty(SHAPE, dtype=dtype, device="cuda") for _ in range(3)], n, loop=loop)
    elif path == "rgb":
        src = yb.frames_gpu(loop=loop, rgb=True)
    elif path == "gpu":
        src = yb.frames_gpu(loop=loop)
        # the kernel writes straight into the graph's own input buffer, so replay needs no copy
        slot = net.x if isinstance(net, yb.Graph) else torch.empty(SHAPE, dtype=dtype, device="cuda")
    else:
        src = yb.frames_cpu(loop=loop)
    next(src)  # decoder start-up is not steady state
    sync(); start = now()
    for _ in range(n - 1):
        t = now()
        if loop and t - start >= seconds:
            break
        f = next(src)
        if overlap:
            x = f
        elif path == "gpu":
            x = yb.pre_kernel(f, nv12=True, out=slot)
        elif path == "rgb":
            x = yb.pre_torch(f, dtype)
        else:
            x = yb.pre_kernel(f, dtype) if path == "upload" else yb.pre_cv2(f, dtype)
        dets.append(yb.to_host(net(x), G))
        lat.append((now() - t) * 1e3)
    return now() - start, lat, dets


BASE = "OpenCV decode + CPU resize, FP32"
ONLY_DECODE, KERNEL = "GPU decode + PyTorch resize", "GPU decode + CUDA kernel"
FULL = "+ channels_last"
#          name                                   model  overlap path
LADDER = {BASE: ("fp32", False, "cpu"),
          "side test: OpenCV decode + CUDA kernel": ("fp32", False, "upload"),
          ONLY_DECODE: ("fp32", False, "rgb"),
          KERNEL: ("fp32", False, "gpu"),
          "+ FP16": ("fp16", False, "gpu"),
          "+ CUDA graph": ("graph", False, "gpu"),
          FULL: ("graph_cl", False, "gpu"),
          "side test: full pipeline, PyTorch resize": ("graph_cl", False, "rgb"),
          "side test: full pipeline, decode on its own thread": ("graph_cl", True, "gpu")}


def networks():
    fp16 = yb.load(F16)
    return dict(fp32=yb.load(), fp16=fp16, graph=yb.Graph(fp16, SHAPE, F16), graph_cl=yb.Graph(yb.load(F16, True), SHAPE, F16))


def agreement(ref, got):
    """Greedy same-class matching at IoU 0.5 against the baseline's boxes. Agreement, not accuracy."""
    from torchvision.ops import box_iou
    n_ref = n_got = hit = 0
    ious, unmatched = [], []
    for a, b in zip(ref, got):
        a, b = a.copy(), b.copy()
        n_ref += len(a); n_got += len(b)
        m = box_iou(torch.tensor(a[:, :4]), torch.tensor(b[:, :4])).numpy() * (a[:, None, 5] == b[None, :, 5])
        while m.size and m.max() >= 0.5:
            i, j = np.unravel_index(m.argmax(), m.shape)
            ious.append(float(m[i, j])); hit += 1
            m[i], m[:, j] = 0, 0
            a[i, 4] = b[j, 4] = 0  # mark as matched
        unmatched += [float(c) for c in (*a[:, 4], *b[:, 4]) if c > 0]
    return dict(baseline_boxes=n_ref, boxes=n_got, matched=hit, lost=n_ref - hit, extra=n_got - hit, mean_iou=float(np.mean(ious)),
                unmatched_conf_median=float(np.median(unmatched)) if unmatched else None,
                unmatched_conf_max=max(unmatched, default=None))


def pipeline():
    """Every configuration over the whole clip, three alternating rounds."""
    nets, n = networks(), sum(1 for _ in yb.frames_cpu())
    for k in LADDER:
        run(k, nets, 40)
    fps, lat, dets = ({k: [] for k in LADDER} for _ in range(3))
    for _ in range(3):
        for k in LADDER:
            s, l, d = run(k, nets, n)
            fps[k].append((n - 1) / s); lat[k] += l; dets[k] = d
    base = dets[BASE]
    out = {}
    for k in LADDER:
        out[k] = dict(fps_median=float(np.median(fps[k])), fps_runs=fps[k], vs_baseline=agreement(base, dets[k]))
        if not LADDER[k][1]:
            out[k]["latency_ms"] = stats(lat[k])
    save("pipeline", out)


if __name__ == "__main__":
    with torch.inference_mode():
        globals()[sys.argv[1]]()
