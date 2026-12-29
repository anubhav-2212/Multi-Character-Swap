# Multi-character video swap

The CLI processes one MP4 or MOV and three to five reference portraits. Each cast member is mapped to an anchor face in the source video. The pipeline matches each visible face to at most one cast member, swaps their face in place, and applies lip sync during that person's dialogue intervals. The export includes a visible AI-generated label and the original encoded audio.

## Run locally

The project includes a local upload page, a CLI, and a Jupyter notebook. Set up FaceFusion first, then use whichever entry point fits your workflow.

## Local upload page

```bash
python app.py --facefusion facefusion --provider cpu --port 7862
```

Open [Character Swap](http://127.0.0.1:7862). In the prepared Mac workspace, you can also double-click `Start Character Swap.command` in Finder. Keep Terminal open while using the page. Click **Load sample** to try a working example, or upload an MP4/MOV with its original audio and one portrait per person. Use **Preview a frame for mapping** to find a clear source frame. Set each person's anchor frame and left-to-right face position, then enter any speaking intervals in seconds. For example, `0.5-2, 3-4.5` marks two intervals. Download the finished video and report from the page. A copy of each job is saved under `renders/swap-…/`. The upload page listens on the local machine only. **Fast draft** processes the full clip at up to 8 fps and half the source dimensions for quicker mapping checks. Draft lip sync uses the mixed audio and skips voice separation. Choose **Full quality** for the submission render. The command-line equivalent is `--draft`.

## Local setup

Use Python 3.12 or newer and FFmpeg with FFprobe, libx264, and drawtext. The example uses Conda and NVIDIA CUDA 12 on Linux. Install the [FaceFusion accelerator prerequisites](https://docs.facefusion.io/installation/accelerator/linux) if the CUDA libraries are missing. For a CPU run, install FaceFusion with `python install.py default` and use `--provider cpu`.

```bash
conda create --name character-swap python=3.12 pip -y
conda activate character-swap
git clone --depth 1 --branch 3.10.1 https://github.com/facefusion/facefusion.git
cd facefusion
python install.py cuda@12
cd ..
```

The first render downloads the model weights. The selected models are HyperSwap 1a 256 and Wav2Lip GAN 96, served through FaceFusion. Review the [upstream license and model notices](https://github.com/facefusion/facefusion/tree/3.10.1) before redistribution. The project archive includes application code and configuration only.

## Prepare a clip

1. Use a 15–30 second clip with three to five people and original dialogue audio. For the assignment demos, use Hindi clips of at least 20 seconds. Use footage and reference photos you have permission to process.
2. Copy `cast.example.json`. For each person, choose a source frame that clearly shows their face. Count detected faces from left to right, starting at zero. When people are obscured or overlap, choose another anchor frame. Portrait paths are relative to the manifest.
3. Enter each speaker's start and end times in seconds. Use `[]` for a silent person. The dialogue intervals tell the system which mouth to animate. Use a source where speakers take turns.

```bash
python swap.py --video media/scene.mp4 --cast media/cast.json \
  --output renders/scene.mp4 --check

python swap.py --video media/scene.mp4 --cast media/cast.json \
  --output renders/scene.mp4 --facefusion facefusion --provider cuda --vertical
```

`--vertical` exports 720×1280 with padding to preserve the full frame. Omit it to keep the source framing and dimensions. Each run produces an MP4 or MOV and a JSON report with render time, per-person frame counts, and audio verification. For MOV sources with an audio codec that cannot be copied into MP4, choose a MOV output.

## Reproduce the included sample

The two-second sample uses generated portraits of fictional people and synthesized Hindi speech. It verifies the full render path on local CPU. It is shorter and simpler than an assignment demo.

```bash
python swap.py --video sample/source.mp4 --cast sample/cast.json \
  --output renders/sample.mp4 --facefusion facefusion --provider cpu --vertical
```

The package includes a three-person example in `sample/` and a five-person example with slight camera motion in `sample-five/`. Each includes the input, reference portraits, labeled output, and machine-generated report. The three-person report includes first-run model downloads. The five-person render took 42.86 seconds locally with cached weights.

## Verify the results

Place the five clips in `media/scene-01` through `media/scene-05`, with a source video named `source.mp4` or `source.mov` and a `cast.json` in each folder. Run:

```bash
python batch.py media --facefusion facefusion --provider cpu
```

Use `--provider cuda` on a supported NVIDIA host. Review each video around cuts, overlaps, profile views, and dialogue boundaries. Check that identities stay stable, silent faces preserve their expressions, and the original audio stays aligned. The report counts frames where the models ran. Visual review is required to measure quality.

This version swaps facial appearance. Hair, clothing, and full-body replacement are outside its current scope. It uses manually marked speaker timings and a mixed audio track, so choose clips without simultaneous dialogue. Long occlusions, profile views, and heavy cuts can cause missed or incorrect matches. A lower match threshold is stricter. Use standard constant-frame-rate clips for reliable timing.

## Automated tests

```bash
python -m unittest discover -s tests -v
```

The media regression test requires FFmpeg and FFprobe. It uses synthetic pixels and a test tone to verify output labeling, dimensions, duration, and original audio packets without any dependency on model weights.
