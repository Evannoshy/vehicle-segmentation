# Vehicle segmentation

I use a pretrained YOLO11 model to segment and track cars, buses and trucks in a video. OpenCV draws the masks, outlines and labels. ByteTrack keeps track of vehicles between frames.

This is my rewrite of [chrisoh-zip's instance-segmentation project](https://github.com/chrisoh-zip/instance-segmentation). I split the work into functions and put the settings at the top of the file so I can follow and change each step.

<img src="demo-preview.jpg" alt="Before-and-after view of a tracked vehicle on a Singapore street" width="520">

## What I worked on

- Split video reading, tracking, drawing, playback and export into small functions.
- Added automatic GPU selection and FP16 inference, with CPU fallback.
- Reduced mask drawing to each vehicle's bounding area instead of scanning the whole image for every vehicle.
- Compared CPU helper-thread settings after GPU acceleration was working.
- Kept smooth cached playback, immediate preview and exports with source audio.

## Performance notes

One local comparison used the same YOLO11n model, 640-pixel model input, 720-wide video, GPU and precision settings:

| CPU helper threads | Processing rate |
| --- | --- |
| Default thread settings | 13.97 FPS |
| 4 threads | 19.15 FPS |

These are warmed measurements of 120 frames on an RTX 5070 Laptop GPU, after three warm-up runs. They include reading, resizing, inference and drawing, but exclude model loading, display pacing and video encoding. They are not an accuracy score or a sustained full-video FPS claim. Results vary by hardware, footage and system load; shorter reruns gave different figures. The recorded results are in [benchmark-results.json](benchmark-results.json).

Run `python benchmark.py` to compare the two thread settings on a local clip. The LinkedIn demo uses recorded model output played at the source video's 24 FPS.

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
