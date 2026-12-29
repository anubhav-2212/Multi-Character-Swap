# Multi-Character Video Swap

Swap 3-5 characters in a short Hindi video clip, preserve motion, background,
lighting and the original audio, and lip-sync every speaker to the original
dialogue. Outputs are labelled AI-generated and are for identity-transfer
testing only.

[Open the project page](https://anubhav-2212.github.io/Multi-Character-Swap/) and select **Open hosted demo** to play the completed synthetic sample without a running backend. The same section links to the optional **Open live renderer** for the Panchayat sample, which runs on the host Mac. Local setup instructions are below.

## What it does

- Input: one MP4/MOV clip (15-30s, 3-5 people, with speech) plus one clear
  reference portrait per character.
- Detects and tracks every face, maps each cast member to an anchor face,
  swaps identities in place, and applies lip sync only during that person's
  speaking intervals. Non-speakers keep natural expressions.
- Output: same duration as input, at least 720p (1080x1920 for 9:16 demos),
  original audio preserved byte-for-byte at packet level, AI-generated label
  burned in, plus a JSON render report (matched frames, lip-sync frames,
  elapsed time, audio match).

## Tech stack

| Layer | Technology |
|---|---|
| Face swap engine | FaceFusion 3.10.1 (pinned) |
| Swap model | HyperSwap (256px fast / 512px HD) |
| Lip sync | EDTalk 256, driven by the original audio |
| Expression / enhancement (HD) | LivePortrait expression restorer, GFPGAN face enhancer |
| Detection / tracking / embeddings | FaceFusion detector + tracker, normalised face embeddings |
| Identity assignment | Global optimisation over embedding distances (`matching.py`) |
| UI | Gradio local upload page (`app.py`, loopback only) |
| CLI / batch | `swap.py`, `batch.py` |
| Notebook | `Character_Swap.ipynb` (Colab, CUDA) |
| Homepage | Static Three.js 3D page in `docs/`, hosted on GitHub Pages |
| Local acceleration | Apple CoreML (GPU + Neural Engine) on Mac, CUDA on Colab, CPU fallback |

## Architecture

```
Source clip + reference portraits
        |
        v
automap.py  -- samples frames, clusters face embeddings, picks anchor frame
        |      and face position per person, estimates speaking intervals
        |      from audio energy + mouth movement (manual presets for known
        |      clips bypass detection)
        v
swap.py     -- validates the cast manifest, builds the render plan
        |
        v
backend.py  -- per-frame: track faces -> embedding distance to each anchor
        |      -> global assignment -> swap -> lip sync if speaking ->
        |      optional expression restore + enhancement -> progress report
        v
Output video + report.json (audio packets verified against the source)
```

### Identity matching and the head-turn flicker fix

Every frame, each detected face embedding is compared with every cast
anchor (cosine distance). `matching.py` solves the assignment globally so
two people never claim the same face, and a match must be under the
threshold (default 0.28) to swap.

When a speaker turns their head left/right, the embedding distance spikes
for a few frames, the match drops, and the original face flashes through.
`backend.py` therefore applies **temporal hysteresis**: it remembers each
identity's last face position, and if an unmatched face is still near that
position and only slightly over threshold (+0.18), the swap continues.
The memory expires after 15 frames so a wrong identity cannot stick.

### Auto-fill anchors and speaking intervals

Choose the cast size and click **Auto-fill anchors + speaking**. Auto-fill fills mapping fields and keeps any reference photos you uploaded.

1. **Anchor frame.** For a new clip, `automap.py` samples frames about twice per second and groups detected face embeddings. It selects the most frequently detected groups, breaking ties by face size, and takes each group's largest detection as the anchor.
2. **Face position.** Targets are ordered by their median horizontal position across sampled frames. A target's face position is its zero-based left-to-right index within its own anchor frame. Use **Preview a frame for mapping** and **Show frame** to confirm it.
3. **Speaking intervals.** Audio energy estimates likely speech regions. Mouth movement assigns regions to likely speakers, with face visibility as a fallback. This is a heuristic, so check overlapping dialogue and cuts, edit any incorrect ranges, and leave silent people blank.

**Load sample** fills the prepared cast for a configured demo. Recognized source filenames can use presets in Auto-fill. For a local demo package, pass `--sample-dir path/to/sample`. The folder should contain `source.mp4`, `cast.json`, and the reference images named in that manifest. Click **Render video** to generate the output and report. While the job runs, the app shows elapsed time and an estimated total once enough frames have been processed.

### Reference portraits

One portrait per character, exactly one clearly visible face, front-facing
and neutral works best. Side-angle or heavily bearded references transfer
those traits and break matching sooner on head turns. Anchor sanity checks
reject two anchors that appear to be the same person.

### Speaking intervals

Lip sync runs only inside each person's speaking intervals. Auto-fill
estimates them from audio energy and mouth-patch movement; presets for the
demo clips were checked manually against frames and silence gaps.

## Render modes

| Mode | What | Typical time (25s clip, Mac CoreML) |
|---|---|---|
| Fast draft | 8fps, light models, for checking mapping | ~1.5 min |
| Full speed (recommended) | Full fps/resolution, light processors | ~3.5 min |
| Full quality (HD) | 512px swap + LivePortrait + EDTalk 256 + GFPGAN | ~88 min locally |

## Run on your own laptop

Start at the [project page](https://anubhav-2212.github.io/Multi-Character-Swap/). The hosted reviewer demo is optional. The local app runs on your computer and needs no reviewer login or connection to the host Mac.

Prerequisites: Git, Python 3.13 (tested), and FFmpeg/FFprobe on your PATH. FFmpeg must include the `drawtext` filter and `libx264`.

```bash
git clone https://github.com/anubhav-2212/Multi-Character-Swap
cd Multi-Character-Swap
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the pinned engine:

```bash
git clone --depth 1 --branch 3.10.1 https://github.com/facefusion/facefusion.git
cd facefusion
python install.py default --skip-conda
cd ..
```

On Windows/Linux with NVIDIA, replace `default` with `cuda@12` or `cuda@13` matching your CUDA and cuDNN setup. Use `default` for Core ML on Apple Silicon and for CPU.

```bash
# Apple Silicon
python app.py --facefusion facefusion --provider coreml --port 7862

# NVIDIA (Windows/Linux with compatible CUDA runtime)
python app.py --facefusion facefusion --provider cuda --port 7862

# CPU fallback, including Linux or Windows without NVIDIA
python app.py --facefusion facefusion --provider cpu --port 7862
```

Open [the local app](http://127.0.0.1:7862/) after launching it. Choose a source video and one reference portrait per person, run **Auto-fill anchors + speaking**, review the mapping, then click **Render video**. Keep the terminal running on your laptop during the render.

To use the Panchayat sample, download the local sample ZIP from the assignment’s **Application Demo** folder, extract it, and add `--sample-dir PATH_TO_EXTRACTED_FOLDER` to your launch command. The folder you pass must directly contain `source.mp4`, `cast.json`, and `references/`. Select **Load sample** inside the app.

CLI alternative:

```bash
python swap.py --facefusion facefusion --video clip.mp4 --cast cast.json --output swapped.mp4 --quality fast --provider coreml
```

See `cast.example.json` for the manifest format and `SUBMISSION.md` for the assignment deliverables.

## Run on a rented GPU (optional)

Use this route if you want the live renderer to start automatically on a GPU Pod you rent. A provider account and a paid Pod are required.

1. Choose a Runpod PyTorch GPU template with CUDA 12 and matching cuDNN. In [Set overrides](https://docs.runpod.io/get-started), expose HTTP port `7860` and set `CHARACTER_SWAP_REVIEW_PASSWORD` to a password stored in your own [Runpod secrets](https://docs.runpod.io/pods/templates/environment-variables). For a matching CUDA 13 template, also set `CHARACTER_SWAP_CUDA_RUNTIME=cuda@13`.
2. In the container start command override, paste the following. Review the provider’s pricing before deploying the Pod.

    ```bash
    bash -lc 'set -e; cd /workspace; if [ ! -d character-swap-review/.git ]; then git clone https://github.com/anubhav-2212/Multi-Character-Swap character-swap-review; fi; exec bash character-swap-review/deploy/runpod-start.sh'
    ```

3. After deployment, the startup script installs the app and starts Gradio automatically. Check the Pod logs until Gradio is listening. Open the **7860 HTTP service** from the Pod’s **Connect** panel. Sign in as `reviewer` with the password you set.
4. Upload your clip and reference photos in the app. To enable **Load sample**, upload the extracted sample folder to the Pod and set `CHARACTER_SWAP_SAMPLE_DIR` to its absolute path before starting the Pod.
5. Download all results before terminating the Pod. Review any retained storage in your provider account. [Runpod Pod management](https://docs.runpod.io/pods/manage-pods)

The startup script is included in this repo. A paid GPU Pod has not been provisioned or tested for this assignment.

## Limitations

- Identity can flicker on fast head turns, occlusion, sunglasses, or very
  small faces in wide shots (hysteresis reduces, not eliminates, this).
- Speaking-interval auto-detection is heuristic, not diarisation.
- Variable frame rate and rotated inputs are not handled.
- Celebrity/cricketer reference images are used only for identity-transfer
  testing; outputs must not be published or misused. No political,
  defamatory, sexual or harmful content.
