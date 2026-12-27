"""Same clip, same YOLO26s weights, different ways of getting a frame through the GPU."""
import os
import queue
import sys
import threading
from pathlib import Path

# torch.cuda._compile_kernel wants CUDA_HOME for an include path. The kernel uses no headers, so any folder works.
os.environ.setdefault("CUDA_HOME", str(Path(__file__).parent))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / ".deps"))  # local PyNvVideoCodec install, see README
CLIP = os.environ.get("CLIP", "1080p")
VIDEO = ROOT / "data" / {"1080p": "vehicles-2.mp4", "4k": "vehicles.mp4"}[CLIP]
WEIGHTS = ROOT / "data/yolo26s.pt"
DEV, CONF, SIZE, STRIDE = "cuda", 0.25, 640, 32


def geometry(sh, sw):
    """Ultralytics' rectangular letterbox: scale to 640, pad to a multiple of 32."""
    r = min(SIZE / sh, SIZE / sw)
    nw, nh = round(sw * r), round(sh * r)
    pw, ph = ((SIZE - nw) % STRIDE) / 2, ((SIZE - nh) % STRIDE) / 2
    left, top = round(pw - 0.1), round(ph - 0.1)
    return dict(r=r, nw=nw, nh=nh, left=left, top=top,
                dw=nw + left + round(pw + 0.1), dh=nh + top + round(ph + 0.1))


# --- preprocessing: three ways to do the same job -----------------------------------------------
def pre_cv2(bgr, dtype=torch.float32):
    """The usual CPU path."""
    g = geometry(*bgr.shape[:2])
    im = cv2.resize(bgr, (g["nw"], g["nh"]), interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, g["top"], g["dh"] - g["nh"] - g["top"], g["left"], g["dw"] - g["nw"] - g["left"],
                            cv2.BORDER_CONSTANT, value=(114,) * 3)
    im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))
    return torch.from_numpy(im).to(DEV).to(dtype).div_(255)[None]


def pre_torch(frame, dtype=torch.float32):
    """Chain stock PyTorch ops on the GPU. Takes a BGR numpy frame (uploaded in full) or an RGB frame already on the GPU."""
    g, bgr = geometry(*frame.shape[:2]), isinstance(frame, np.ndarray)
    x = (torch.from_numpy(frame).to(DEV) if bgr else frame).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, (g["nh"], g["nw"]), mode="bilinear", align_corners=False)
    x = F.pad(x, (g["left"], g["dw"] - g["nw"] - g["left"], g["top"], g["dh"] - g["nh"] - g["top"]), value=114.0)
    return (x.flip(1) if bgr else x).div(255).to(dtype)


_kernel = None


def pre_kernel(frame, dtype=torch.float32, nv12=False, out=None):
    """One hand-written CUDA kernel, compiled from a string at runtime by PyTorch."""
    global _kernel
    if _kernel is None:
        _kernel = torch.cuda._compile_kernel((ROOT / "kernels.cu").read_text(), "letterbox")
    if isinstance(frame, np.ndarray):
        frame = torch.from_numpy(frame).to(DEV)
    sh, sw = (frame.shape[0] * 2 // 3, frame.shape[1]) if nv12 else frame.shape[:2]
    g = geometry(sh, sw)
    if out is None:
        out = torch.empty((1, 3, g["dh"], g["dw"]), dtype=dtype, device=DEV)
    _kernel(grid=((g["dw"] + 15) // 16, (g["dh"] + 15) // 16, 1), block=(16, 16, 1),
            args=[frame, out, sw, sh, frame.stride(0), int(nv12), g["nw"], g["nh"], g["left"], g["top"],
                  g["dw"], g["dh"], int(out.dtype == torch.float16)])
    return out


# --- decoding ------------------------------------------------------------------------------------
def frames_cpu(path=VIDEO, loop=False):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if ok:
            yield f
        elif loop:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            return


def frames_gpu(path=VIDEO, loop=False, rgb=False):
    """NV12 (or RGB) frames that never leave GPU memory. A frame is only valid until the next one is requested."""
    import PyNvVideoCodec as nvc
    dec = nvc.SimpleDecoder(str(path), gpu_id=0, use_device_memory=True,
                            output_color_type=nvc.OutputColorType.RGB if rgb else nvc.OutputColorType.NATIVE)
    while True:
        for _ in range(len(dec)):
            got = dec.get_batch_frames(1)
            if not got:
                break
            yield torch.from_dlpack(got[0])
        if not loop:
            return
        dec.seek_to_index(0)


# --- model ---------------------------------------------------------------------------------------
def _topk(self, scores, max_det):
    """Same result as Ultralytics' Detect.get_topk_index, without its CPU-side arange (graphs need pure GPU work)."""
    nc = scores.shape[-1]
    ori = scores.amax(-1).topk(max_det)[1].unsqueeze(-1)
    s, i = scores.gather(1, ori.expand(-1, -1, nc)).flatten(1).topk(max_det)
    return s[..., None], (i % nc)[..., None].float(), ori.gather(1, (i // nc)[..., None])


def load(dtype=torch.float32, channels_last=False, fuse=True, patch_topk=True):
    from ultralytics import YOLO
    m = YOLO(str(WEIGHTS)).model.eval()
    if fuse:
        m.fuse(verbose=False)
    m = m.to(DEV, dtype)
    if channels_last:
        m = m.to(memory_format=torch.channels_last)
    if patch_topk:
        m.model[-1].get_topk_index = _topk.__get__(m.model[-1])
    return lambda x: m(x)[0]


class Graph:
    """Record the forward pass once as a CUDA graph, then replay it with a single launch."""

    def __init__(self, net, shape, dtype):
        self.net = net  # the graph replays on raw GPU addresses, so the weights must stay alive
        self.x = torch.zeros(shape, dtype=dtype, device=DEV)
        for _ in range(5):  # let cuDNN pick kernels and Detect cache its anchors before capture
            net(self.x)
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.y = net(self.x)

    def __call__(self, x):
        if x is not self.x:
            self.x.copy_(x)
        self.g.replay()
        return self.y


def to_host(y, g):
    """Copy to host, filter by confidence, map boxes back to source pixels."""
    d = y[0].float().cpu().numpy()
    d = d[d[:, 4] > CONF]
    d[:, [0, 2]] = (d[:, [0, 2]] - g["left"]) / g["r"]
    d[:, [1, 3]] = (d[:, [1, 3]] - g["top"]) / g["r"]
    return d


def prefetch(slots, n_frames, path=VIDEO, loop=False):
    """Decode and letterbox on a second thread and stream while the main thread runs the model."""
    ready, free = queue.Queue(), queue.Queue()
    for s in slots:
        free.put(s)

    def work():
        try:
            stream = torch.cuda.Stream()
            with torch.inference_mode(), torch.cuda.stream(stream):
                for i, f in enumerate(frames_gpu(path, loop)):
                    if i == n_frames:
                        break
                    s = free.get()
                    pre_kernel(f, nv12=True, out=s)
                    stream.synchronize()  # the decoder may reuse f after this
                    ready.put(s)
        except Exception as e:  # surface worker failures instead of hanging the consumer
            ready.put(e)
        ready.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (s := ready.get()) is not None:
        if isinstance(s, Exception):
            raise s
        yield s
        free.put(s)
