# Vehicle segmentation

A Python demo that adds masks and tracking IDs to cars, buses and trucks in a video. It uses a pretrained YOLO11n model, ByteTrack and OpenCV.

I started with [chrisoh-zip's project](https://github.com/chrisoh-zip/instance-segmentation) while learning how segmentation works. I rewrote it with smaller functions and settings at the top of the file so I could follow each step.

[![Vehicle masks and tracking IDs on a Singapore street](demo-preview.jpg)](vehicle-segmentation-footage.mp4)

[Watch or download the demo](vehicle-segmentation-footage.mp4)

The video is just the processed footage, played at the source frame rate. Traffic footage is from Pexels.

## Changes

- Separate functions for reading video, tracking vehicles, drawing masks and exporting.
- GPU selection and FP16 inference when supported, with a CPU fallback.
- Mask drawing limited to each vehicle's bounds.
- Immediate preview, with cached playback still available.
- MP4 exports that keep the original audio when there is any.

## Performance notes

I compared helper-thread settings on an RTX 5070 Laptop GPU, using YOLO11n, a 640-pixel model input and a 720-wide video:

| CPU helper threads | Processing rate |
| --- | --- |
| Default thread settings | 13.97 FPS |
| 4 threads | 19.15 FPS |

Each run timed 120 frames after three warm-up runs. This includes reading, resizing, inference and drawing. Loading the model, displaying frames and encoding video are excluded. Shorter reruns gave different figures, so these numbers are a sample rather than a full-video FPS claim. The results are saved in [benchmark-results.json](benchmark-results.json).

Run `python benchmark.py` to repeat the comparison with a local clip.

## Setup

Python 3.12 is recommended. In the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3` to create the environment and `.venv/bin/python` for the remaining commands.

## Run

Put a local video next to `segmentation.py` and set `VIDEO_PATH` to its filename. A full path works too. A webpage link is not a video file.

```python
VIDEO_PATH = "traffic.mp4"
OUTPUT_PATH = ""
SHOW_PREVIEW = True
SMOOTH_PLAYBACK = False
```

```powershell
.\.venv\Scripts\python.exe segmentation.py
```

The model weights download on the first run. No training is needed. The video appears after the first frame is processed, then updates as each frame is ready. The defaults use the smaller YOLO11n model for faster playback. Small vehicles can be missed more often than with YOLO11m. Preview playback is silent. Press Q or Escape in the window to stop, or press Ctrl+C in the terminal.

Set `SMOOTH_PLAYBACK = True` to process the whole clip first and then play it at normal speed. This can take several minutes. Matching runs reuse the saved preview in `.cache/previews`.

## Save a video

```python
OUTPUT_PATH = "exports/vehicles.mp4"
SHOW_PREVIEW = False
SHOW_TITLE = False
```

The export keeps the source audio when there is any. Existing output files are not overwritten. Paths are relative to the script's folder unless they are full paths. I keep footage, weights, exports and caches out of this repository.

## Settings

| Variable | Default | Use |
| --- | --- | --- |
| `VIDEO_PATH` | `"traffic.mp4"` | Local input video |
| `OUTPUT_PATH` | `""` | Empty for preview only; set an MP4 filename to export |
| `SHOW_PREVIEW` | `True` | Set to `False` to run without a window |
| `SMOOTH_PLAYBACK` | `False` | Set to `True` to prepare a cached clip before playback; applies when no export path is set |
| `SHOW_TITLE` | `True` | Show the title above the vehicles |
| `OUTPUT_WIDTH` | `720` | Use `0` to keep the source resolution |
| `ROAD_TOP` | `0.0` | Fraction of the top to exclude from detection |
| `MODEL_PATH` | `"models/yolo11n-seg.pt"` | Smaller segmentation model; use YOLO11m for more detailed detection at a lower speed |
| `DEVICE` | `"auto"` | Use a supported GPU automatically, otherwise CPU. Use `"cpu"`, `"0"` or `"mps"` to choose explicitly |
| `HALF_PRECISION` | `True` | Use faster half-precision calculations on the GPU; ignored on CPU and Apple Silicon |
| `GPU_CPU_THREADS` | `4` | Limit CPU helper threads when using a GPU |
| `IMAGE_SIZE` | `640` | Increase to `960` for more detail at a lower speed |
| `MAX_FRAMES` | `0` | Use `30` for a short check; `0` uses the whole clip |
| `DECODER` | `"auto"` | Try OpenCV first, or set `"ffmpeg"` |

If `SHOW_PREVIEW` is `False` and `OUTPUT_PATH` is empty, the script processes the clip without displaying or saving it. Set an output path to keep the result.

For an NVIDIA GPU, PyTorch needs a CUDA-enabled build. A CPU-only installation cannot use the GPU even when the laptop has one. Use the command for the installed driver from [PyTorch's installer](https://pytorch.org/get-started/locally/), then keep `DEVICE = "auto"`.

A 4K source still takes time to decode even when the output is smaller. Use a 720p or 1080p input when possible.

Tracking IDs can change, and the six colors repeat. Small or hidden vehicles can be missed. This demo does not blur number plates or provide reliable traffic counts.
