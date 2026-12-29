"""Local upload interface for the character-swap pipeline."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from io import BytesIO
from pathlib import Path

import gradio as gr
from PIL import Image

from automap import auto_map
from swap import render


PROJECT = Path(__file__).resolve().parent
SAMPLE = PROJECT / "sample"

ASPECT_OPTIONS = {
    "Original ratio (HD)": (False, "fit"),
    "Vertical 9:16 — Full width (1080×1920 blur bg)": (True, "hd-blur"),
    "Vertical 9:16 — Fill crop (1080×1920)": (True, "crop"),
    "Vertical 9:16 — Compact (720×1280)": (True, "fit"),
}


def parse_intervals(value):
    intervals = []
    for field in value.split(","):
        if not field.strip():
            continue
        try:
            start, end = field.split("-")
            intervals.append([float(start), float(end)])
        except ValueError as error:
            raise ValueError("Enter speaking intervals like 0.5-2, 3-4.5.") from error
    return intervals


def preview_frame(video, frame):
    if not video:
        raise gr.Error("Upload a source video first.")
    if frame is None or frame < 0:
        raise gr.Error("Enter a frame number starting from 0.")
    try:
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", video,
            "-vf", f"select=eq(n\\,{int(frame)}),scale=960:-2:force_original_aspect_ratio=decrease",
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
        ], capture_output=True, check=True)
        if result.stdout:
            with Image.open(BytesIO(result.stdout)) as image:
                return image.copy()
    except (OSError, subprocess.CalledProcessError) as error:
        raise gr.Error("Could not read a frame from this video.") from error
    raise gr.Error("This frame is outside the video. Try a smaller number.")


def load_sample(sample_dir=SAMPLE):
    sample = json.loads((sample_dir / "cast.json").read_text(encoding="utf-8"))
    cast = sample["cast"]
    fields = []
    for person in cast:
        intervals = ", ".join(f"{start}-{end}" for start, end in person["speaks"])
        fields.extend([
            str(sample_dir / person["reference"]), person["anchor_frame"],
            person["face_position"], intervals,
        ])
    for index in range(len(cast), 5):
        fields.extend([None, 0, index, ""])
    return str(sample_dir / "source.mp4"), len(cast), sample.get("aspect_ratio", "Original ratio (HD)"), *fields


PROVIDER_OPTIONS = {
    "CoreML — fast (Apple GPU + Neural Engine)": "coreml",
    "CUDA — NVIDIA GPU": "cuda",
    "CPU — slow (fallback)": "cpu",
}


def build_app(facefusion, provider, threads, results_directory, sample_dir=SAMPLE):
    default_provider = next(label for label, key in PROVIDER_OPTIONS.items() if key == provider)

    def show_sample():
        if not (sample_dir / "source.mp4").is_file() or not (sample_dir / "cast.json").is_file():
            raise gr.Error("Sample files are missing. Upload your own video or start the app with --sample-dir.")
        video, size, ratio, *fields = load_sample(sample_dir)
        return (video, size, ratio, *fields,
                *(gr.update(visible=index < size) for index in range(3, 5)),
                None, None, "Sample inputs loaded. Select Render video to generate the output.")

    def swap_video(video, cast_size, aspect_choice, mode, speed_choice, *fields, progress=gr.Progress()):
        chosen_provider = PROVIDER_OPTIONS.get(speed_choice, provider)
        if not video:
            raise gr.Error("Upload a source video.")
        job_root = Path(tempfile.mkdtemp(prefix="swap-", dir=results_directory))
        try:
            cast = []
            for index in range(int(cast_size)):
                reference, anchor_frame, face_position, speaking = fields[index * 4:index * 4 + 4]
                name = f"Person {index + 1}"
                if not reference:
                    raise ValueError(f"{name}: upload a reference image.")
                if anchor_frame is None or face_position is None:
                    raise ValueError(f"{name}: enter an anchor frame and face position.")
                cast.append({
                    "name": name,
                    "reference": str(Path(reference).resolve()),
                    "anchor_frame": int(anchor_frame),
                    "face_position": int(face_position),
                    "speaks": parse_intervals(speaking),
                })

            source = Path(video).resolve()
            manifest = job_root / "cast.json"
            manifest.write_text(json.dumps({"cast": cast}), encoding="utf-8")
            draft = mode == "Fast draft"
            fast_full = mode.startswith("Full speed")
            vertical, vertical_mode = ASPECT_OPTIONS.get(aspect_choice, (False, "fit"))
            filename = "swapped-draft" if draft else ("swapped-fast" if fast_full else "swapped")
            output = job_root / f"{filename}{source.suffix.lower()}"
            progress(0, desc="Starting render…")
            def on_progress(processed, total, elapsed):
                fraction = processed / max(1, total)
                if processed >= total:
                    desc = f"Finalizing video and checking audio · {elapsed:.0f}s elapsed"
                elif fraction >= 0.05:
                    estimated_total = round(elapsed / fraction)
                    desc = (f"Rendering {processed}/{total} frames · "
                            f"{elapsed:.0f}s / ~{estimated_total}s estimated")
                else:
                    desc = (f"Preparing render · {elapsed:.0f}s elapsed · estimating total"
                            if not processed else f"Rendering {processed}/{total} frames · "
                            f"{elapsed:.0f}s elapsed · estimating total")
                progress(min(0.99, fraction), desc=desc)

            render(argparse.Namespace(
                video=source, cast=manifest, output=output, facefusion=facefusion,
                provider=chosen_provider, threads=threads, vertical=vertical,
                vertical_mode=vertical_mode, quality="fast" if (draft or fast_full) else "hd",
                draft=draft, check=False,
            ), progress_callback=on_progress)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            shutil.rmtree(job_root, ignore_errors=True)
            if isinstance(error, subprocess.CalledProcessError):
                raise gr.Error("A render step failed. Check the Terminal output for details.") from error
            raise gr.Error(str(error)) from error

        report = output.with_suffix(".report.json")
        details = json.loads(report.read_text(encoding="utf-8"))
        elapsed = details["elapsed_seconds"]
        return str(output), str(report), (
            f"{mode} rendered in {elapsed:.1f} seconds using {chosen_provider.upper()}. "
            "Original audio verified."
        )

    def auto_fill(video, cast_size):
        if not video:
            raise gr.Error("Upload a source video first, then auto-fill.")
        try:
            mapped = auto_map(video, int(cast_size), facefusion)
        except ValueError as error:
            raise gr.Error(str(error)) from error
        updates = []
        for index in range(5):
            if index < len(mapped):
                person = mapped[index]
                intervals = ", ".join(f"{a}-{b}" for a, b in person["speaks"])
                updates.extend([person["anchor_frame"], person["face_position"], intervals])
            else:
                updates.extend([gr.update(), gr.update(), gr.update()])
        return updates

    with gr.Blocks(title="Character Swap", theme=gr.themes.Base(primary_hue="orange"),
                   css=(PROJECT / "studio.css").read_text(encoding="utf-8"),
                   analytics_enabled=False, delete_cache=(3600, 86400)) as app:
        gr.Markdown("# Character Swap Studio", elem_id="studio-title")
        sample = gr.Button("Load sample")
        gr.Markdown("Upload the original video with sound. The reference uploads are photos of the replacement faces.")
        with gr.Row(elem_id="source-panel"):
            video = gr.File(label="Source video", file_types=[".mp4", ".mov"], elem_classes="studio-file")
            with gr.Column():
                cast_size = gr.Radio([3, 4, 5], value=3, label="People to swap")
                aspect_choice = gr.Dropdown(
                    list(ASPECT_OPTIONS), value="Original ratio (HD)", label="Output aspect ratio",
                )
                mode = gr.Radio(
                    ["Fast draft", "Full speed (recommended)", "Full quality"], value="Full speed (recommended)", label="Render mode",
                    info="Draft = 8fps check. Full speed = full fps/resolution, light models, much faster. Full quality = 512px swap + LivePortrait + GFPGAN, very slow locally.",
                )
                speed = gr.Radio(
                    list(PROVIDER_OPTIONS),
                    value=default_provider,
                    label="Render speed",
                    info="Choose CoreML on Apple Silicon, CUDA with compatible NVIDIA libraries, or CPU.",
                )

        with gr.Accordion("Preview a frame for mapping", open=False):
            with gr.Row():
                preview_number = gr.Number(label="Frame to preview", value=0, minimum=0, precision=0)
                preview_button = gr.Button("Show frame")
            frame_image = gr.Image(label="Source frame", interactive=False, height=320)
        preview_button.click(preview_frame, inputs=[video, preview_number],
                             outputs=frame_image, api_name="preview_frame")

        gr.Markdown(
            "### How Auto-fill works\n"
            "Choose the number of people to swap, then click **Auto-fill anchors + speaking**. "
            "Add one replacement portrait per target row. Auto-fill estimates the mapping fields "
            "and leaves your uploaded photos in place.\n\n"
            "- **Anchor frame** — for new clips the app samples frames about twice per second "
            "and groups face embeddings by identity. It uses the largest detected face in each "
            "selected group as that person's anchor.\n"
            "- **Face position** — the face's zero-based index, counted left to right in that "
            "specific anchor frame. Use **Show frame** to confirm it.\n"
            "- **Speaking intervals** — audio energy finds likely speech regions. Mouth "
            "movement and face visibility help assign each region to a person. Edit the "
            "estimates for cuts or overlapping dialogue, and leave silent rows blank.\n\n"
            "**Load sample** fills a reviewed cast mapping. Keep those values for the sample "
            "render. Try Auto-fill on a new clip to see the estimates."
        )

        gr.Markdown("## Cast mapping")
        rows = []
        fields = []
        for index in range(5):
            with gr.Group(visible=index < 3) as row:
                with gr.Row():
                    fields.append(gr.File(label=f"Person {index + 1} reference", file_types=["image"], elem_classes="studio-file"))
                    fields.append(gr.Number(label="Anchor frame (clearest frame of this person)", value=0, minimum=0, precision=0))
                    fields.append(gr.Number(label="Face position (0 = leftmost in that frame)", value=index, minimum=0, precision=0))
                    fields.append(gr.Textbox(label="Speaking intervals in seconds (blank = silent)", placeholder="0.5-2, 3-4.5"))
            rows.append(row)
        cast_size.change(
            lambda size: [gr.Group(visible=index < size) for index in range(3, 5)],
            inputs=cast_size, outputs=rows[3:], queue=False, api_name=False,
        )

        auto_button = gr.Button("Auto-fill anchors + speaking", variant="secondary")
        auto_outputs = []
        for index in range(5):
            auto_outputs.extend(fields[index * 4 + 1:index * 4 + 4])
        auto_button.click(auto_fill, inputs=[video, cast_size],
                          outputs=auto_outputs, api_name="auto_fill")
        gr.Markdown("## Export")
        submit = gr.Button("Render video", variant="primary")
        status = gr.Textbox(label="Render status", interactive=False)
        with gr.Row():
            result = gr.File(label="Download swapped video", elem_classes="studio-file")
            report = gr.File(label="Download render report", elem_classes="studio-file")
        sample.click(show_sample, outputs=[video, cast_size, aspect_choice, *fields, *rows[3:],
                                           result, report, status], api_name="load_sample")
        submit.click(lambda: (None, None, "Waiting to render…"),
                     outputs=[result, report, status], queue=False, api_name=False).then(
            swap_video, inputs=[video, cast_size, aspect_choice, mode, speed, *fields],
            outputs=[result, report, status], api_name="render", concurrency_limit=1,
        )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facefusion", required=True, type=Path)
    parser.add_argument("--provider", choices=["cpu", "coreml", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2, metavar="1–8")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--listen-host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "renders")
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE, help="Folder containing sample source, cast, and optional output.")
    parser.add_argument("--share", action="store_true", help="Create a temporary reviewer link.")
    args = parser.parse_args()
    password = os.environ.get("CHARACTER_SWAP_REVIEW_PASSWORD")
    require_login = args.share or args.listen_host == "0.0.0.0"
    if require_login and not password:
        parser.error("Public sharing or binding requires CHARACTER_SWAP_REVIEW_PASSWORD.")
    if not (args.facefusion / "facefusion.py").is_file():
        parser.error("--facefusion must point to the FaceFusion 3.10.1 checkout.")
    for program in ("ffmpeg", "ffprobe"):
        if not shutil.which(program):
            parser.error(f"{program} must be on PATH.")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    sample_dir = args.sample_dir.resolve()
    app = build_app(args.facefusion.resolve(), args.provider, args.threads, directory, sample_dir)
    app.queue().launch(server_name=args.listen_host, server_port=args.port, share=args.share,
                       auth=("reviewer", password) if require_login else None,
                       allowed_paths=[str(directory), str(sample_dir)])


if __name__ == "__main__":
    main()
