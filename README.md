# yolo-frame-budget

Speed up YOLO inference on video in plain Python and PyTorch, one measured change at a time. No TensorRT, no C++ build, no CUDA toolkit.

**81 to 505 FPS on a 1080p clip, 39 to 483 FPS on a 4K clip**, with the same YOLO26s weights on one RTX 5060 Ti.

Full write-up: [How to Speed Up YOLO Inference in PyTorch: 81 to 505 FPS](https://medium.com/@akbarnezhad1380/how-to-speed-up-yolo-inference-in-pytorch-81-to-505-fps-122a0f75c520)

![Frames per second after each change](media/fig3_ladder.png)

Side-by-side videos, simple run above and optimized run below: [1. GPU decoding](media/post1_comparison.mp4), [2. CUDA kernel](media/post2_comparison.mp4), [3. everything](media/post3_comparison.mp4)

## Three modifications, one repo

| | What changes | Where to look |
|---|---|---|
| 1 | Decode video on the GPU (NVDEC) and keep the frame there | `frames_gpu` in `yolo_budget.py` |
| 2 | One fused CUDA kernel for resize, padding, colour, scaling and layout | `kernels.cu`, `pre_kernel` |
| 3 | FP16, a CUDA graph and `channels_last` for the model | `load`, `Graph` |

## Results

Measured from asking for a frame to having its boxes in host memory. Batch 1, median of 3 alternating runs over each full clip.

| Step (each row adds to the one above) | 1080p FPS | p50 / p95 ms | 4K FPS | p50 / p95 ms |
|---|---:|---:|---:|---:|
| OpenCV decode, CPU resize, FP32 | 81 | 11.7 / 15.9 | 39 | 26.5 / 31.9 |
| GPU decode, PyTorch resize | 141 | 6.4 / 10.6 | 136 | 6.7 / 11.1 |
| GPU decode, CUDA kernel | 142 | 6.4 / 10.6 | 142 | 6.4 / 10.7 |
| + FP16 | 151 | 6.2 / 8.5 | 153 | 6.2 / 8.4 |
| + CUDA graph | 428 | 2.2 / 2.9 | 419 | 2.3 / 2.8 |
| **+ channels_last** | **505** | **1.9 / 2.5** | **483** | **1.9 / 2.4** |

Side tests:

| | 1080p FPS | 4K FPS |
|---|---:|---:|
| Baseline with the CUDA kernel, uploading every full frame | 82 | 33 |
| Full pipeline, but with the PyTorch resize | 498 | 391 |
| Full pipeline, decoding on its own thread | 496 | 484 |

### Where the time goes

![Time per frame by stage](media/fig1_stages.png)

### Preprocessing

![Preprocessing time](media/fig2_preprocess.png)

### Model on its own

Median ms for one forward pass:

| | plain | with a CUDA graph |
|---|---:|---:|
| FP32 | 6.3 | 3.4 |
| FP16 | 6.5 | 1.9 |
| FP16 + channels_last | 5.3 | 1.6 |

A forward pass launches about 600 kernels. They keep the GPU busy for 3.2 ms in FP32 and 1.7 ms in FP16, so sending them is the limit until the graph removes that cost.

### Detections

Matched against the simple pipeline (same class, IoU of at least 0.5):

| | matched | lost | extra |
|---|---:|---:|---:|
| 1080p | 31,715 of 33,168 | 1,453 | 626 |
| 4K | 2,162 of 2,182 | 20 | 29 |

On the 1080p clip, 1,147 boxes are already lost when only the decoder changes, because NVDEC and OpenCV produce slightly different colours. Unmatched boxes have a median confidence of 0.26, and the cutoff is 0.25. This is agreement with the simple pipeline, not accuracy: the clips have no labels.

## Run it

You need an NVIDIA GPU with a hardware video decoder. Tested on Windows 11 with Python 3.12.

```bash
pip install -r requirements.txt
mkdir data
curl -L -o data/vehicles-2.mp4 https://media.roboflow.com/supervision/video-examples/vehicles-2.mp4
curl -L -o data/vehicles.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4
curl -L -o data/yolo26s.pt https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26s.pt

python test_pipeline.py       # kernel matches OpenCV, graph matches eager
python bench.py pipeline      # also: decode, stages, preprocess, model
python render.py capture      # then: post1, post2, post3, figures (needs Windows fonts and ffmpeg)
```

The 1080p clip is the default. Set the environment variable `CLIP=4k` for the 4K one. `figures` needs the results for both.

## Files

- `kernels.cu`: the CUDA kernel, from BGR or NV12 to YOLO's input.
- `yolo_budget.py`: decoding, preprocessing, the model and the CUDA graph.
- `bench.py`: every number in the tables. Output is in `results/`.
- `render.py`: charts and videos.
- `test_pipeline.py`: correctness checks.

## Limits

- Two clips, one GPU, one model size.
- `torch.cuda._compile_kernel` is a private PyTorch function and may change.
- A CUDA graph needs a fixed input size, and its output is overwritten by the next replay.
- The kernel assumes BT.709 limited-range colour, which is how both clips are tagged.
- In the videos, playback is at normal speed. The FPS and frame counters come from recorded runs of 42.5 seconds.

## Related work

- [vision-rt](https://github.com/mann-uofg/vision-rt) and [realtime-sports-tracking](https://github.com/eduvedras/realtime-sports-tracking): the same ideas in C++ with TensorRT
- [cuda-yolo-preprocess](https://github.com/AselaMViraj/cuda-yolo-preprocess) and [GPUOpt](https://github.com/tismajain/GPUOpt): fused preprocessing kernels
- [PyGraph](https://arxiv.org/abs/2503.19779): compiler support for CUDA graphs
- [Smol](https://arxiv.org/abs/2007.13005): preprocessing as the bottleneck in visual analytics

## Credits and licence

The clips are from [Roboflow Supervision's video assets](https://supervision.roboflow.com/latest/assets/). The originals are not stored here, their authors are not documented there, and number plates are blurred in the rendered videos. YOLO26 is by [Ultralytics](https://github.com/ultralytics/ultralytics). The code is AGPL-3.0, like Ultralytics.
