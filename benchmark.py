import json
import time

import cv2
import torch

from segmentation import (
    choose_device,
    close_video_reader,
    get_settings,
    load_model,
    open_video_reader,
    read_video_frame,
    resize_frame,
    track_vehicles,
    validate_settings,
)


WARMUP_RUNS = 3
MEASURED_FRAMES = 120
COMPARE_THREADS = 4


def synchronize_device(device):
    if device not in ["cpu", "mps"]:
        torch.cuda.synchronize()


def measure_profile(settings, torch_threads, opencv_threads):
    torch.set_num_threads(torch_threads)
    cv2.setNumThreads(opencv_threads)
    model = load_model(settings["model"])
    reader = open_video_reader(settings["source"], settings["decoder"])
    try:
        ok, frame = read_video_frame(reader)
        if not ok:
            raise RuntimeError("No readable video frames.")
        frame = resize_frame(frame, settings["width"])

        # warm up on the first frame before timing the next frames.
        for run in range(WARMUP_RUNS):
            track_vehicles(model, frame, settings)

        synchronize_device(settings["device"])
        started = time.perf_counter()
        frame_count = 0
        for index in range(MEASURED_FRAMES):
            ok, frame = read_video_frame(reader)
            if not ok:
                break
            frame = resize_frame(frame, settings["width"])
            track_vehicles(model, frame, settings)
            frame_count = frame_count + 1
        synchronize_device(settings["device"])
        elapsed = time.perf_counter() - started
        if frame_count == 0:
            raise RuntimeError("The video needs more than one frame for this comparison.")

        result = {
            "torch_threads": torch_threads,
            "opencv_threads": opencv_threads,
            "frames": frame_count,
            "seconds": round(elapsed, 3),
            "fps": round(frame_count / elapsed, 2),
        }
        return result
    finally:
        close_video_reader(reader)


def main():
    settings = get_settings()
    settings["output"] = None
    settings["show_preview"] = False
    settings["show_title"] = False
    validate_settings(settings)
    settings["device"] = choose_device(settings["device"])
    original_torch_threads = torch.get_num_threads()
    original_opencv_threads = cv2.getNumThreads()

    try:
        default_result = measure_profile(settings, original_torch_threads, original_opencv_threads)
        limited_result = measure_profile(settings, COMPARE_THREADS, COMPARE_THREADS)
    finally:
        torch.set_num_threads(original_torch_threads)
        cv2.setNumThreads(original_opencv_threads)

    report = {
        "device": settings["device"],
        "model": settings["model"].name,
        "image_size": settings["image_size"],
        "output_width": settings["width"],
        "warmup_runs": WARMUP_RUNS,
        "includes": "reading, resizing, inference and drawing",
        "excludes": "model loading, display pacing and encoding",
        "default_threads": default_result,
        "limited_threads": limited_result,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
