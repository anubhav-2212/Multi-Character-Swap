"""Run a cast swap and preserve the source audio bitstream."""

import argparse
from contextvars import copy_context
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path


def run(command, *, cwd=None, capture=False):
    result = subprocess.run(
        [str(item) for item in command], cwd=cwd, check=True,
        text=True, stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout


def probe(path):
    data = json.loads(run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path,
    ], capture=True))
    video = next((stream for stream in data["streams"] if stream["codec_type"] == "video"
                  and not stream.get("disposition", {}).get("attached_pic")), None)
    audio = [stream for stream in data["streams"] if stream["codec_type"] == "audio"]
    if video is None:
        raise ValueError(f"No video stream in {path}.")
    duration = video.get("duration")
    if duration in (None, "N/A"):
        duration = data["format"].get("duration", 0)
    fps = float(Fraction(video["avg_frame_rate"]))
    if not fps or not float(duration):
        raise ValueError(f"Could not determine video duration and frame rate for {path}.")
    return {"duration": float(duration), "fps": fps, "width": video["width"],
            "height": video["height"], "audio_streams": len(audio)}


def valid_file(path, formats):
    if path.suffix.lower() not in formats or not path.is_file():
        raise ValueError(f"Expected an existing {' / '.join(sorted(formats))} file at {path}.")
    return path


def load_plan(config, info):
    plan = json.loads(config.read_text(encoding="utf-8"))
    cast = plan["cast"]
    if not isinstance(cast, list) or not 3 <= len(cast) <= 5:
        raise ValueError("The cast must contain 3 to 5 people.")
    names, anchors, photos, speech = set(), set(), set(), []
    for person in cast:
        name = person["name"]
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ValueError("Each person must have a distinct name.")
        names.add(name.strip())
        frame, position = person["anchor_frame"], person["face_position"]
        if type(frame) is not int or not 0 <= frame < math.ceil(info["duration"] * info["fps"]):
            raise ValueError(f"{name}: anchor_frame is outside the video.")
        if type(position) is not int or position < 0 or (frame, position) in anchors:
            raise ValueError(f"{name}: face_position must identify a unique face in the anchor frame.")
        anchors.add((frame, position))
        photo = valid_file((config.parent / person["reference"]).resolve(), {".jpg", ".jpeg", ".png", ".webp"})
        if photo in photos:
            raise ValueError(f"{name}: provide a separate reference image for each person.")
        photos.add(photo)
        person["reference"] = str(photo)
        person["speaks"] = person.get("speaks", [])
        for interval in person["speaks"]:
            if not isinstance(interval, list) or len(interval) != 2:
                raise ValueError(f"{name}: speech intervals must be [start, end] pairs.")
            start, end = interval
            if not all(type(value) in (int, float) and math.isfinite(value) for value in interval):
                raise ValueError(f"{name}: speech timestamps must be finite seconds.")
            if not 0 <= start < end <= info["duration"]:
                raise ValueError(f"{name}: speech interval is outside the video.")
            speech.append((start, end, name))
    speech.sort()
    if not speech:
        raise ValueError("Mark at least one dialogue interval in the cast manifest.")
    for previous, current in zip(speech, speech[1:]):
        if current[0] < previous[1]:
            raise ValueError("Dialogue intervals overlap. Use non-overlapping dialogue from the mixed audio.")
    for key, default, upper in (("match_threshold", 0.28, 1.0), ("tracker_score", 0.2, 0.5)):
        value = plan.get(key, default)
        if type(value) not in (float, int) or not 0 < value <= upper:
            raise ValueError(f"{key} must be greater than zero and at most {upper}.")
        plan[key] = value
    plan["fps"] = info["fps"]
    return plan


def audio_hash(path):
    return run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", path,
        "-map", "0:a", "-c:a", "copy", "-f", "streamhash", "-",
    ], capture=True)


def finish_video(rendered, source, output, vertical, draft=False, vertical_mode="fit"):
    label = "AI-GENERATED DRAFT" if draft else "AI-GENERATED"
    draw = (
        f"drawtext=text={label}:x=24:y=h-th-24:fontsize=max(14\\,h/40):"
        "fontcolor=white:box=1:boxcolor=black@0.68:boxborderw=8"
    )
    if vertical and vertical_mode == "hd-blur":
        graph = (
            "[0:v]split=2[bg_src][fg_src];"
            "[bg_src]scale=1080:1920:force_original_aspect_ratio=increase:force_divisible_by=2,"
            "crop=1080:1920,boxblur=25:5[bg];"
            "[fg_src]scale=1080:-2:force_divisible_by=2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,{draw}[v]"
        )
        filter_args = ["-filter_complex", graph, "-map", "[v]", "-map", "1:a"]
    else:
        filters = []
        if vertical:
            if vertical_mode == "crop":
                filters += [
                    "scale=1080:1920:force_original_aspect_ratio=increase:force_divisible_by=2",
                    "crop=1080:1920",
                ]
            else:
                filters += [
                    "scale=720:1280:force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "pad=720:1280:(ow-iw)/2:(oh-ih)/2",
                ]
        filters += ["setsar=1", draw]
        filter_args = ["-map", "0:v:0", "-map", "1:a", "-vf", ",".join(filters)]

    run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", rendered, "-i", source,
        *filter_args,
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart",
        "-metadata", "comment=AI-generated character swaps", output,
    ])


def publish(staged, output, staged_report, report):
    created = []
    try:
        for source, destination in ((staged, output), (staged_report, report)):
            with source.open("rb") as original, destination.open("xb") as target:
                created.append(destination)
                shutil.copyfileobj(original, target, length=1024 * 1024)
    except (OSError, KeyboardInterrupt):
        for destination in created:
            destination.unlink(missing_ok=True)
        raise


def run_with_progress(command, *, cwd, progress_file, total_frames, callback, started):
    """Run backend, polling its progress JSON; callback(processed,total,elapsed)."""
    process = subprocess.Popen([str(item) for item in command], cwd=cwd)
    def poll():
        processed = 0
        while process.poll() is None:
            try:
                processed = int(json.loads(
                    Path(progress_file).read_text(encoding="utf-8"))["processed_frames"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
            try:
                callback(processed, total_frames, time.monotonic() - started)
            except Exception:
                pass
            time.sleep(1)
    thread = threading.Thread(target=copy_context().run, args=(poll,), daemon=True)
    thread.start()
    return_code = process.wait()
    thread.join(timeout=2)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def render(args, progress_callback=None):
    source = valid_file(args.video.resolve(), {".mp4", ".mov"})
    output = args.output.resolve()
    if output.suffix.lower() not in {".mp4", ".mov"}:
        raise ValueError("Output must use the .mp4 or .mov extension.")
    report = output.with_suffix(".report.json")
    if output == source or output.exists() or report.exists():
        raise ValueError("Choose a fresh output path. Existing files will not be replaced.")
    info = probe(source)
    if not info["audio_streams"]:
        raise ValueError("The source must have an audio stream.")
    plan = load_plan(args.cast.resolve(), info)
    draft = getattr(args, "draft", False)
    quality = getattr(args, "quality", "hd")
    vertical_mode = getattr(args, "vertical_mode", "fit")
    plan["draft"] = draft
    plan["quality"] = "fast" if draft else quality
    plan["cpu_mode"] = args.provider == "cpu"
    engine_options = []
    if draft:
        plan["fps"] = min(info["fps"], 8)
        engine_options.extend(["--output-video-scale", "0.5", "--target-frame-amount", "1"])
        if info["fps"] > 8:
            engine_options.extend(["--output-video-fps", "8"])
    if draft or quality == "fast":
        processors = ["face_swapper", "lip_syncer"]
        processor_options = [
            "--face-swapper-model", "hyperswap_1a_256",
            "--face-swapper-pixel-boost", "256x256",
            "--lip-syncer-model", "edtalk_256",
        ]
    else:
        processors = ["face_swapper", "expression_restorer", "lip_syncer", "face_enhancer"]
        processor_options = [
            "--face-swapper-model", "hyperswap_1a_256",
            "--face-swapper-pixel-boost", "512x512",
            "--expression-restorer-model", "live_portrait",
            "--expression-restorer-factor", "80",
            "--expression-restorer-areas", "upper-face", "lower-face",
            "--lip-syncer-model", "edtalk_256",
            "--lip-syncer-weight", "0.65",
            "--face-enhancer-model", "gfpgan_1.4",
            "--face-enhancer-blend", "75",
        ]

    if args.check:
        print(json.dumps({"input": info, "cast": [person["name"] for person in plan["cast"]]}, indent=2))
        return
    if args.facefusion is None or not (args.facefusion / "facefusion.py").is_file():
        raise ValueError("Set --facefusion to a FaceFusion 3.10.1 checkout.")

    started = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="character-swap-") as temp:
        directory = Path(temp)
        wav = directory / "dialogue.wav"
        rendered = directory / f"rendered{source.suffix.lower()}"
        staged = directory / f"result{output.suffix.lower()}"
        plan_path = directory / "cast.json"
        tracking = directory / "tracking.json"
        plan["tracking_report"] = str(tracking)
        progress_file = output.with_suffix(".progress.json")
        plan["progress_report"] = str(progress_file)
        plan["total_frames"] = max(1, int(round(info["duration"] * plan["fps"])))
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", source, "-map", "0:a:0",
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav,
        ])
        checkout = args.facefusion.resolve()
        providers = [args.provider] if args.provider == "cpu" else [args.provider, "cpu"]
        backend_command = [
            sys.executable, Path(__file__).with_name("backend.py"), plan_path, checkout,
            "headless-run", "--target-path", source, "--output-path", rendered,
            "--source-paths", *(person["reference"] for person in plan["cast"]), wav,
            "--temp-path", directory / "frames", "--jobs-path", directory / "jobs",
            "--processors", *processors,
            "--face-mask-types", "box", "occlusion",
            *processor_options,
            "--execution-providers", *providers, "--execution-thread-count", args.threads,
            "--output-video-quality", "98", "--output-audio-volume", "0", *engine_options,
        ]
        if progress_callback is None:
            run(backend_command, cwd=checkout)
        else:
            run_with_progress(backend_command, cwd=checkout,
                              progress_file=progress_file,
                              total_frames=plan["total_frames"],
                              callback=progress_callback, started=started)
        if progress_callback is not None:
            progress_callback(plan["total_frames"], plan["total_frames"], time.monotonic() - started)
        counts = json.loads(tracking.read_text(encoding="utf-8"))
        for person, diagnostic in zip(plan["cast"], counts["cast"]):
            if not diagnostic["matched_frames"] or (person["speaks"] and not diagnostic["lip_sync_frames"]):
                raise ValueError(f'{person["name"]}: no matching or lip-synced frames. Check the anchors and speech intervals.')
        finish_video(rendered, source, staged, args.vertical, draft, vertical_mode)
        actual = probe(staged)
        if abs(actual["duration"] - info["duration"]) > 1.5 / plan["fps"]:
            raise ValueError(f"Output duration {actual['duration']} differs from source {info['duration']}.")
        if audio_hash(staged) != audio_hash(source):
            raise ValueError("Encoded audio packet hashes differ after muxing.")
        summary = {
            "engine": "FaceFusion 3.10.1",
            "execution_provider_requested": args.provider,
            "mode": "draft" if draft else "full",
            "quality": plan["quality"],
            "aspect_ratio_mode": f"vertical-{vertical_mode}" if args.vertical else "source",
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "input": info, "output": actual, "audio_packets_match": True, **counts,
        }
        staged_report = directory / "report.json"
        staged_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        publish(staged, output, staged_report, report)
    print(f"Wrote {output} and {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--cast", type=Path, required=True, help="JSON cast and speaking intervals")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--facefusion", type=Path)
    parser.add_argument("--provider", choices=["cuda", "coreml", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2, metavar="1–8")
    parser.add_argument("--vertical", action="store_true", help="Export in 9:16 vertical framing")
    parser.add_argument("--vertical-mode", choices=["fit", "hd-blur", "crop"], default="fit",
                        help="Vertical framing style when --vertical is set")
    parser.add_argument("--quality", choices=["fast", "hd"], default="hd",
                        help="hd enables 512px swap, LivePortrait expression restore, EDTalk 256, and GFPGAN 1.4")
    parser.add_argument("--draft", action="store_true", help="Render at up to 8 fps and half resolution")
    parser.add_argument("--check", action="store_true", help="Validate source and manifest without models")
    args = parser.parse_args()
    for program in ("ffmpeg", "ffprobe"):
        if not shutil.which(program):
            parser.exit(2, f"error: {program} must be on PATH\n")
    try:
        render(args)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
