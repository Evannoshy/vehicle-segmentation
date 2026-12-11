# Vehicle segmentation

I use a pretrained YOLO11 model to segment and track cars, buses and trucks in a video. OpenCV draws the masks, outlines and labels. ByteTrack keeps track of vehicles between frames.

This is my rewrite of [chrisoh-zip's instance-segmentation project](https://github.com/chrisoh-zip/instance-segmentation). I split the work into functions and put the settings at the top of the file so I can follow and change each step.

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

The model weights download on the first run. No training is needed. The video appears after the first frame is processed, then updates as each frame is ready. Playback can be slower than the original clip, especially on the CPU. Preview playback is silent. Press Q or Escape in the window to stop, or press Ctrl+C in the terminal.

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
| `OUTPUT_WIDTH` | `1080` | Use `0` to keep the source resolution |
| `ROAD_TOP` | `0.0` | Fraction of the top to exclude from detection |
| `MODEL_PATH` | `"models/yolo11m-seg.pt"` | Segmentation model weights |
| `DEVICE` | `"cpu"` | Use `"0"` for a supported CUDA GPU or `"mps"` for Apple Silicon |
| `IMAGE_SIZE` | `960` | Try `640` for faster processing |
| `MAX_FRAMES` | `0` | Use `30` for a short check; `0` uses the whole clip |
| `DECODER` | `"auto"` | Try OpenCV first, or set `"ffmpeg"` |

If `SHOW_PREVIEW` is `False` and `OUTPUT_PATH` is empty, the script processes the clip without displaying or saving it. Set an output path to keep the result.

Tracking IDs can change, and the six colors repeat. Small or hidden vehicles can be missed. This demo does not blur number plates or provide reliable traffic counts.
