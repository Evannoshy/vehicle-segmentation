from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import traceback

import cv2
import imageio_ffmpeg
import numpy as np


# change these settings before running the file.
# keep relative paths next to this script, or use a full path to another folder.
VIDEO_PATH = "traffic.mp4"
OUTPUT_PATH = ""
SHOW_PREVIEW = True
SMOOTH_PLAYBACK = False
SHOW_TITLE = True
OUTPUT_WIDTH = 720
ROAD_TOP = 0.0
MODEL_PATH = "models/yolo11n-seg.pt"
DEVICE = "auto"
HALF_PRECISION = True
GPU_CPU_THREADS = 4
IMAGE_SIZE = 640
MAX_FRAMES = 0
DECODER = "auto"

# leave output_path empty for preview only, or set it to an mp4 filename.
# turn show_preview off to process without a window.
# turn smooth_playback on to prepare the whole clip before playing it at normal speed.
# use zero for output_width to keep the original size, or max_frames to use the whole clip.
# set road_top to 0.375 to ignore the top 37.5 percent during detection.
# leave device on "auto" to use a supported gpu, or fall back to the cpu.
# use "0" for device to select the first nvidia gpu explicitly.
# use "mps" for apple silicon, or "ffmpeg" for decoder if opencv cannot read the clip.
# half_precision uses faster gpu calculations and stays off on the cpu or apple silicon.
# gpu_cpu_threads limits helper threads so cpu work does not hold up the gpu.

COLORS = [
    (255, 190, 40),
    (70, 235, 100),
    (190, 65, 255),
    (40, 195, 255),
    (255, 100, 160),
    (220, 240, 45),
]
WINDOW_NAME = "Car segmentation - Q / Esc to quit"

script_file = Path(__file__)
SCRIPT_PATH = script_file.resolve()
PROJECT_FOLDER = SCRIPT_PATH.parent
config_folder = PROJECT_FOLDER / ".cache" / "ultralytics"
os.environ.setdefault("YOLO_CONFIG_DIR", str(config_folder))


def get_settings():
    source_path = Path(VIDEO_PATH).expanduser()
    if not source_path.is_absolute():
        source_path = PROJECT_FOLDER / source_path

    output_path = None
    if OUTPUT_PATH:
        output_path = Path(OUTPUT_PATH).expanduser()
        if not output_path.is_absolute():
            output_path = PROJECT_FOLDER / output_path

    model_path = Path(MODEL_PATH).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_FOLDER / model_path

    settings = {
        "source": source_path,
        "output": output_path,
        "show_preview": SHOW_PREVIEW,
        "smooth_playback": SMOOTH_PLAYBACK,
        "show_title": SHOW_TITLE,
        "width": OUTPUT_WIDTH,
        "road_top": ROAD_TOP,
        "model": model_path,
        "device": DEVICE,
        "half_precision": HALF_PRECISION,
        "gpu_cpu_threads": GPU_CPU_THREADS,
        "image_size": IMAGE_SIZE,
        "max_frames": MAX_FRAMES,
        "decoder": DECODER,
    }
    return settings


def validate_settings(settings):
    if not settings["source"].is_file():
        raise ValueError("Video not found: " + str(settings["source"]))

    output_path = settings["output"]
    if output_path is not None:
        if output_path.exists():
            raise ValueError("Output already exists: " + str(output_path))
        if output_path.suffix.lower() != ".mp4":
            raise ValueError("OUTPUT_PATH must end in .mp4.")

    if not np.isfinite(settings["road_top"]):
        raise ValueError("ROAD_TOP must be a number from 0 up to, but not including, 1.")
    if settings["road_top"] < 0 or settings["road_top"] >= 1:
        raise ValueError("ROAD_TOP must be from 0 up to, but not including, 1.")

    width = settings["width"]
    if type(width) is not int or width < 0 or width == 1:
        raise ValueError("OUTPUT_WIDTH must be zero or an integer of at least 2.")

    max_frames = settings["max_frames"]
    if type(max_frames) is not int or max_frames < 0:
        raise ValueError("MAX_FRAMES must be a nonnegative integer.")

    image_size = settings["image_size"]
    if type(image_size) is not int or image_size <= 0:
        raise ValueError("IMAGE_SIZE must be a positive integer.")

    if settings["decoder"] not in ["auto", "ffmpeg"]:
        raise ValueError('DECODER must be "auto" or "ffmpeg".')
    gpu_cpu_threads = settings["gpu_cpu_threads"]
    if type(gpu_cpu_threads) is not int or gpu_cpu_threads <= 0:
        raise ValueError("GPU_CPU_THREADS must be a positive integer.")


def read_ffmpeg_frame(reader):
    frame_data = next(reader["frames"], None)
    if frame_data is None:
        return None

    width, height = reader["size"]
    pixel_values = np.frombuffer(frame_data, dtype=np.uint8)
    frame = pixel_values.reshape(height, width, 3)
    return frame.copy()


def close_video_reader(reader):
    if reader["capture"] is not None:
        reader["capture"].release()
        reader["capture"] = None
    if reader["frames"] is not None:
        reader["frames"].close()
        reader["frames"] = None


def open_video_reader(source_path, decoder):
    reader = {
        "capture": None,
        "frames": None,
        "first_frame": None,
        "fps": None,
        "size": None,
    }

    # try the first frame now to allow a fallback before processing starts.
    if decoder == "auto":
        capture = cv2.VideoCapture(str(source_path))
        try:
            ok, frame = capture.read()
            fps = capture.get(cv2.CAP_PROP_FPS)
            if ok and fps > 0 and np.isfinite(fps):
                reader["capture"] = capture
                reader["first_frame"] = frame
                reader["fps"] = fps
                return reader
        except cv2.error:
            pass
        capture.release()
        print("OpenCV could not decode the video; trying FFmpeg.", flush=True)

    try:
        frames = imageio_ffmpeg.read_frames(str(source_path), pix_fmt="bgr24")
        reader["frames"] = frames
        metadata = next(frames)
        reader["size"] = metadata["size"]
        reader["fps"] = metadata["fps"]
        reader["first_frame"] = read_ffmpeg_frame(reader)

        fps = reader["fps"]
        if reader["first_frame"] is None or not fps or not np.isfinite(fps) or fps <= 0:
            raise RuntimeError("No readable frames or valid frame rate.")
        return reader
    except Exception as error:
        close_video_reader(reader)
        message = "Cannot decode video: " + str(error)
        message = message + ". Check the file and install requirements.txt."
        raise RuntimeError(message) from error


def read_video_frame(reader):
    # return the frame saved during the initial check before reading another one.
    if reader["first_frame"] is not None:
        frame = reader["first_frame"]
        reader["first_frame"] = None
        return True, frame

    if reader["capture"] is not None:
        ok, frame = reader["capture"].read()
        return ok, frame

    frame = read_ffmpeg_frame(reader)
    if frame is None:
        return False, None
    return True, frame


def resize_frame(frame, output_width):
    if output_width == 0:
        return frame

    original_height = frame.shape[0]
    original_width = frame.shape[1]
    scaled_height = original_height * output_width / original_width

    # keep both dimensions even because the video encoder needs them.
    new_height = round(scaled_height / 2) * 2
    new_height = max(2, new_height)
    new_width = output_width // 2 * 2
    resized_frame = cv2.resize(frame, (new_width, new_height))
    return resized_frame


def get_drawing_polygon(vehicle_polygon, y_offset):
    # move the outline back onto the full frame after detecting on a crop.
    position_offset = [0, y_offset]
    shifted_polygon = vehicle_polygon + position_offset
    rounded_polygon = np.rint(shifted_polygon)
    drawing_polygon = rounded_polygon.astype(np.int32)
    return drawing_polygon


def draw_vehicle_mask(output_frame, polygon, color):
    frame_height = output_frame.shape[0]
    frame_width = output_frame.shape[1]
    left, top, width, height = cv2.boundingRect(polygon)
    right = min(frame_width, left + width)
    bottom = min(frame_height, top + height)
    left = max(0, left)
    top = max(0, top)
    if left >= right or top >= bottom:
        return

    # draw only inside this vehicle's bounds instead of scanning the whole frame.
    vehicle_region = output_frame[top:bottom, left:right]
    region_height = bottom - top
    region_width = right - left
    mask = np.zeros((region_height, region_width), dtype=np.uint8)
    local_polygon = polygon - [left, top]
    local_polygon = local_polygon.astype(np.int32)
    cv2.fillPoly(mask, [local_polygon], 255)
    vehicle_pixels = mask > 0

    # mix the existing pixels with the mask color to keep the vehicle visible.
    original_pixels = vehicle_region[vehicle_pixels]
    overlay_color = np.array(color)
    blended_pixels = original_pixels * 0.58 + overlay_color * 0.42
    vehicle_region[vehicle_pixels] = blended_pixels.astype(np.uint8)
    cv2.polylines(output_frame, [polygon], True, color, 2, cv2.LINE_AA)


def draw_vehicle_label(output_frame, box, class_names, identity, color, y_offset):
    # move the coordinates off the gpu before converting them to a numpy array.
    box_coordinates = box.xyxy[0]
    top_left_coordinates = box_coordinates[:2]
    cpu_coordinates = top_left_coordinates.cpu()
    numpy_coordinates = cpu_coordinates.numpy()
    rounded_coordinates = np.rint(numpy_coordinates)
    label_coordinates = rounded_coordinates.astype(int)
    label_x = max(0, label_coordinates[0])
    label_y = max(18, label_coordinates[1] + y_offset - 8)

    class_number = int(box.cls.item())
    vehicle_type = class_names[class_number]
    confidence = box.conf.item()
    label = f"{vehicle_type} {confidence:.0%}"
    if box.id is not None:
        label = f"#{identity} " + label

    cv2.putText(
        output_frame, label, (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA,
    )


def render_vehicles(frame, result, y_offset):
    output_frame = frame.copy()
    if result is None:
        return output_frame

    polygons = []
    if result.masks is not None:
        polygons = result.masks.xy

    for index, box in enumerate(result.boxes):
        if box.id is not None:
            identity = int(box.id.item())
        else:
            identity = index + 1

        # wrap the color index around the palette when the ids get larger.
        color_index = (identity - 1) % len(COLORS)
        color = COLORS[color_index]

        if index < len(polygons):
            polygon = get_drawing_polygon(polygons[index], y_offset)
            if len(polygon) < 3:
                continue
            draw_vehicle_mask(output_frame, polygon, color)

        draw_vehicle_label(output_frame, box, result.names, identity, color, y_offset)
    return output_frame


def draw_title(frame):
    title_right = min(frame.shape[1] - 12, 460)
    cv2.rectangle(frame, (12, 12), (title_right, 65), (23, 23, 23), -1)
    cv2.putText(
        frame, "Vehicle segmentation", (24, 46),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA,
    )


def show_video_frame(frame):
    display_scale = min(1, 960 / frame.shape[0])
    display_frame = cv2.resize(frame, None, fx=display_scale, fy=display_scale)
    cv2.imshow(WINDOW_NAME, display_frame)


def exit_requested(delay=15):
    delay = max(1, delay)
    key = cv2.waitKey(delay)
    key = key & 255
    if key in [ord("q"), ord("Q"), 27]:
        return True
    try:
        visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        return visible < 1
    except cv2.error:
        return True


def load_model(model_path):
    from ultralytics import YOLO

    default_model_path = PROJECT_FOLDER / "models" / "yolo11n-seg.pt"
    model_source = str(model_path)
    if model_path == default_model_path and not model_path.exists():
        # let ultralytics download the default weights on the first run.
        model_source = "yolo11n-seg.pt"

    model = YOLO(model_source)
    return model


def choose_device(requested_device):
    if requested_device != "auto":
        return requested_device

    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_cpu_threads(device, thread_count):
    if device in ["cpu", "mps"]:
        return

    import torch

    torch.set_num_threads(thread_count)
    cv2.setNumThreads(thread_count)


def track_vehicles(model, frame, settings):
    crop_start = int(frame.shape[0] * settings["road_top"])
    road_frame = frame[crop_start:]
    gpu_selected = settings["device"] not in ["cpu", "mps"]
    use_half_precision = settings["half_precision"] and gpu_selected
    precision = 32
    if use_half_precision:
        precision = 16

    results = model.track(
        road_frame,
        classes=[2, 5, 7],
        conf=0.35,
        iou=0.65,
        imgsz=settings["image_size"],
        device=settings["device"],
        quantize=precision,
        verbose=False,
        retina_masks=True,
        persist=True,
        tracker="bytetrack.yaml",
    )
    result = results[0]
    output_frame = render_vehicles(frame, result, crop_start)
    if settings["show_title"]:
        draw_title(output_frame)
    return output_frame


def get_process_flags():
    if os.name == "nt":
        return subprocess.CREATE_NO_WINDOW
    return 0


def start_video_encoder(video_path, frame, fps):
    width = frame.shape[1]
    height = frame.shape[0]
    frame_size = str(width) + "x" + str(height)
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg_path, "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", frame_size, "-r", str(fps), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "fast",
        "-crf", "18", "-pix_fmt", "yuv420p", str(video_path),
    ]
    process_flags = get_process_flags()
    encoder = subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=sys.stderr,
        creationflags=process_flags,
    )
    return encoder


def finish_video_encoder(encoder):
    encoder.stdin.close()
    return_code = encoder.wait()
    if return_code != 0:
        raise RuntimeError("Video encoding failed.")


def stop_video_encoder(encoder):
    if encoder.poll() is None:
        encoder.kill()
        encoder.wait()
    if encoder.stdin is not None and not encoder.stdin.closed:
        try:
            encoder.stdin.close()
        except BrokenPipeError:
            pass


def export_with_audio(silent_path, source_path, output_path, frame_count, fps):
    if output_path.exists():
        raise FileExistsError("Output already exists: " + str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = frame_count / fps
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    # copy the processed video and take audio from the source if it has any.
    # use -n so an existing output cannot be overwritten, even after validation.
    command = [
        ffmpeg_path, "-v", "error", "-n",
        "-i", str(silent_path), "-i", str(source_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac",
        "-t", str(duration), "-movflags", "+faststart", str(output_path),
    ]
    process_flags = get_process_flags()
    subprocess.run(command, check=True, stderr=sys.stderr, creationflags=process_flags)


def cancellation_requested(cancel_event):
    if cancel_event is None:
        return False
    return cancel_event.is_set()


def process_video(settings, cancel_event=None):
    settings = settings.copy()
    reader = None
    encoder = None
    temporary_folder = None
    frame_count = 0
    try:
        if cancellation_requested(cancel_event):
            return
        reader = open_video_reader(settings["source"], settings["decoder"])
        fps = reader["fps"]
        settings["device"] = choose_device(settings["device"])
        set_cpu_threads(settings["device"], settings["gpu_cpu_threads"])
        if settings["show_preview"]:
            print("Using device: " + str(settings["device"]), flush=True)
            print("Loading the model. The video will appear after the first frame is processed.", flush=True)
        model = load_model(settings["model"])

        temporary_folder = tempfile.TemporaryDirectory()
        silent_path = Path(temporary_folder.name) / "video.mp4"
        while True:
            if cancellation_requested(cancel_event):
                return
            frame_started = time.monotonic()
            ok, frame = read_video_frame(reader)
            if not ok:
                break

            frame = resize_frame(frame, settings["width"])
            output_frame = track_vehicles(model, frame, settings)
            if cancellation_requested(cancel_event):
                return

            if settings["output"] is not None:
                if encoder is None:
                    encoder = start_video_encoder(silent_path, output_frame, fps)
                frame_bytes = output_frame.tobytes()
                encoder.stdin.write(frame_bytes)

            frame_count = frame_count + 1
            if settings["show_preview"]:
                show_video_frame(output_frame)
                elapsed_seconds = time.monotonic() - frame_started
                frame_milliseconds = 1000 / fps
                delay = round(frame_milliseconds - elapsed_seconds * 1000)
                if exit_requested(delay):
                    break
                if frame_count == 1:
                    print("Preview started. Press Q or Esc in the video window to stop.", flush=True)

            max_frames = settings["max_frames"]
            if max_frames > 0 and frame_count >= max_frames:
                break
            if frame_count % 60 == 0:
                print(f"Processed {frame_count} frames", flush=True)

        if frame_count == 0:
            raise RuntimeError("Video contains no readable frames.")
        if encoder is not None:
            finish_video_encoder(encoder)
            if cancellation_requested(cancel_event):
                return
            export_with_audio(
                silent_path, settings["source"], settings["output"], frame_count, fps,
            )

        message = f"Processed {frame_count} frames. Source frame rate: {fps:.3f} FPS"
        if settings["output"] is not None:
            message = message + " -> " + str(settings["output"])
        print(message, flush=True)
    finally:
        # close the encoder before removing the reader or closing any windows.
        if encoder is not None:
            stop_video_encoder(encoder)
        if reader is not None:
            close_video_reader(reader)
        if temporary_folder is not None:
            temporary_folder.cleanup()
        if settings["show_preview"]:
            cv2.destroyAllWindows()


def get_preview_path(settings):
    source_path = settings["source"].resolve()
    source_details = source_path.stat()
    model_path = settings["model"].resolve()
    model_modified = None
    if model_path.exists():
        model_modified = model_path.stat().st_mtime_ns

    # include the file details, settings and code so changed runs get a fresh preview.
    signature = {
        "source": str(source_path),
        "size": source_details.st_size,
        "modified": source_details.st_mtime_ns,
        "width": settings["width"],
        "road_top": settings["road_top"],
        "model": str(model_path),
        "model_modified": model_modified,
        "device": settings["device"],
        "image_size": settings["image_size"],
        "half_precision": settings["half_precision"],
        "show_title": settings["show_title"],
        "max_frames": settings["max_frames"],
        "decoder": settings["decoder"],
        "code": SCRIPT_PATH.read_text(encoding="utf-8"),
    }
    signature_text = json.dumps(signature, sort_keys=True)
    signature_bytes = signature_text.encode("utf-8")
    signature_hash = hashlib.sha256(signature_bytes)
    preview_id = signature_hash.hexdigest()[:20]

    cache_folder = PROJECT_FOLDER / ".cache" / "previews"
    cache_folder.mkdir(parents=True, exist_ok=True)
    preview_path = cache_folder / ("tracking_" + preview_id + ".mp4")
    return preview_path


def prepare_preview_worker(settings, log_path, cancel_event):
    # keep processing in this child process and leave windows in the main one.
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        with redirect_stdout(log_file), redirect_stderr(log_file):
            try:
                process_video(settings, cancel_event)
            except Exception:
                traceback.print_exc()
                raise SystemExit(1)


def stop_preview_worker(worker, cancel_event):
    if worker.is_alive():
        cancel_event.set()
        worker.join(timeout=3)
    if worker.is_alive():
        worker.terminate()
        worker.join(timeout=3)
    if worker.is_alive():
        worker.kill()
        worker.join()


def show_preparation_card(started):
    card = np.full((240, 720, 3), 23, dtype=np.uint8)
    elapsed_seconds = time.monotonic() - started
    messages = [
        "Preparing tracked segmentation",
        f"{elapsed_seconds:.0f}s elapsed - playback starts when ready",
        "Q / Esc or close window to cancel",
    ]
    for row, message in enumerate(messages):
        position = (24, 65 + row * 55)
        cv2.putText(
            card, message, position, cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (240, 240, 240), 1, cv2.LINE_AA,
        )
    cv2.imshow(WINDOW_NAME, card)


def prepare_preview(settings, preview_path):
    if preview_path.exists():
        return True

    print("Preparing smooth playback. Press Q or Esc in the window to cancel.", flush=True)
    with tempfile.TemporaryDirectory(dir=preview_path.parent) as temporary_folder:
        temporary_path = Path(temporary_folder)
        pending_path = temporary_path / "preview.mp4"
        log_path = temporary_path / "worker.log"
        preview_settings = settings.copy()
        preview_settings["show_preview"] = False
        preview_settings["output"] = pending_path

        # use spawn on every platform so the child starts without a copy of the window.
        context = multiprocessing.get_context("spawn")
        cancel_event = context.Event()
        worker = context.Process(
            target=prepare_preview_worker,
            args=(preview_settings, log_path, cancel_event),
        )
        worker.start()
        try:
            started = time.monotonic()
            while worker.is_alive():
                show_preparation_card(started)
                if exit_requested():
                    return False
            worker.join()
            if worker.exitcode != 0:
                worker_log = log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError("Preview preparation failed:\n" + worker_log[-6000:])
            if not pending_path.is_file():
                raise RuntimeError("Preview preparation did not produce a video.")
            pending_path.replace(preview_path)
            return True
        finally:
            stop_preview_worker(worker, cancel_event)
            worker.close()


def play_preview(preview_path, decoder):
    reader = open_video_reader(preview_path, decoder)
    try:
        started = time.monotonic()
        frame_index = 0
        while True:
            ok, frame = read_video_frame(reader)
            if not ok:
                break

            deadline = started + (frame_index + 1) / reader["fps"]
            frame_index = frame_index + 1
            if time.monotonic() > deadline:
                if exit_requested(1):
                    break
                continue

            show_video_frame(frame)
            remaining_seconds = deadline - time.monotonic()
            delay = round(remaining_seconds * 1000)
            if exit_requested(delay):
                break
    finally:
        close_video_reader(reader)


def preview_video(settings):
    preview_path = get_preview_path(settings)
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        ready = prepare_preview(settings, preview_path)
        if ready:
            play_preview(preview_path, settings["decoder"])
    finally:
        cv2.destroyAllWindows()


def main():
    settings = get_settings()
    validate_settings(settings)
    use_cached_preview = (
        settings["show_preview"]
        and settings["smooth_playback"]
        and settings["output"] is None
    )
    if use_cached_preview:
        preview_video(settings)
    else:
        process_video(settings)


if __name__ == "__main__":
    # this guard prevents a spawned preview process from starting the app again.
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print("Error: " + str(error), file=sys.stderr)
        sys.exit(1)
