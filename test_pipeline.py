"""Correctness before speed. Run: python -m pytest -q  (or python test_pipeline.py)"""
import torch

import yolo_budget as yb


@torch.inference_mode()
def test_kernel_matches_cv2():
    f = next(yb.frames_cpu())
    ref = yb.pre_cv2(f)
    for name, x in dict(torch=yb.pre_torch(f), kernel=yb.pre_kernel(f), kernel_fp16=yb.pre_kernel(f, torch.float16)).items():
        err = (x.float() - ref).abs() * 255
        print(f"{name:12s} max {err.max():.3f}  mean {err.mean():.3f} grey levels")
        assert x.shape == ref.shape and err.max() < 1.01


@torch.inference_mode()
def test_gpu_frames_match_cv2():
    """Different colour conversions, so close rather than equal. Also catches a wrong surface height or pitch."""
    cpu, nv12, rgb = yb.frames_cpu(), yb.frames_gpu(), yb.frames_gpu(rgb=True)
    for _ in range(5):
        ref = yb.pre_cv2(next(cpu))
        for name, x in dict(kernel_nv12=yb.pre_kernel(next(nv12), nv12=True), torch_rgb=yb.pre_torch(next(rgb))).items():
            err = (x - ref).abs() * 255
            print(f"{name:12s} max {err.max():.2f}  mean {err.mean():.2f} grey levels")
            assert err.mean() < 2


@torch.inference_mode()
def test_half_conversion():
    f = next(yb.frames_cpu())
    assert torch.equal(yb.pre_kernel(f, torch.float16), yb.pre_kernel(f).half())


@torch.inference_mode()
def test_topk_patch_and_graph_are_identical():
    x = yb.pre_kernel(next(yb.frames_cpu()))
    ref = yb.load(patch_topk=False)(x)
    net = yb.load()
    assert torch.equal(net(x), ref)
    err = (yb.Graph(net, x.shape, x.dtype)(x)[ref[..., 4] > yb.CONF] - ref[ref[..., 4] > yb.CONF]).abs().max()
    print("graph vs eager, max abs diff on kept boxes:", err.item())
    assert err < 0.05


@torch.inference_mode()
def test_graph_keeps_its_weights():
    x = yb.pre_kernel(next(yb.frames_cpu()))
    g = yb.Graph(yb.load(), x.shape, x.dtype)  # nothing else holds the model
    ref = g(x).clone()
    junk = [torch.full((1 << 20,), 7.0, device="cuda") for _ in range(40)]  # reuses any freed weights
    assert torch.equal(g(x), ref), len(junk)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
