# Multi-Character Video Swap

Swap 3-5 characters in a short Hindi video clip, preserve motion, background,
lighting and the original audio, and lip-sync every speaker to the original
dialogue. Outputs are labelled AI-generated and are for identity-transfer
testing only.

[Open the project page](https://anubhav-2212.github.io/Multi-Character-Swap/) and select **Open hosted demo** to try the Panchayat sample. The temporary reviewer demo renders on the host Mac. Local setup instructions are below.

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

## Hosting / deployment

- **Homepage:** static site in `docs/`, deployed free on **GitHub Pages**
  (Settings -> Pages -> main branch, `/docs` folder):
  https://anubhav-2212.github.io/Multi-Character-Swap/
  It includes a demo login/register (browser-local, showcase only).
- **Render app:** runs **locally on each user's own laptop** via the Gradio
  UI (`app.py`, http://127.0.0.1:7862) or the CLI. `127.0.0.1` is
  localhost: it always points to the visitor's own machine, never to a
  shared server. So every user who clicks through from the homepage tests
  the app on **their own GPU** (CoreML on Mac, CUDA on NVIDIA, CPU
  fallback), with no account, no permission to grant, and their video
  never leaves their laptop. The only step is starting the local app once
  (`python app.py --provider coreml --port 7862`); after that the upload
  page opens directly from the homepage button. Free cloud GPU was
  evaluated: Colab free tier disconnected the runtime for this workload,
  and free CPU spaces are far too slow for video rendering, so local GPU
  is the supported route. The Colab notebook is included for anyone with
  GPU quota.
- **Demo videos:** hosted in the submission Google Drive folder with view
  access, each demo bundling source clip, reference images and output.

## Run it (step by step)

Prerequisites: Python 3.10+, git, ffmpeg.

**Step 1 - Clone this repo** (same on Mac and Windows):

```bash
git clone https://github.com/anubhav-2212/Multi-Character-Swap
cd Multi-Character-Swap
```

**Step 2 - Install the FaceFusion engine** (one time):

```bash
git clone --depth 1 --branch 3.10.1 https://github.com/facefusion/facefusion.git
cd facefusion
```

Mac (Apple Silicon, GPU + Neural Engine):

```bash
python install.py coreml --skip-conda
cd ..
python app.py --provider coreml --port 7862
```

Windows (NVIDIA GPU):

```bash
python install.py cuda --skip-conda
cd ..
python app.py --provider cuda --port 7862
```

No GPU: replace the provider with `cpu` (works, just slower).

**Step 3 - Open the upload page:** http://127.0.0.1:7862
`127.0.0.1` is your own laptop, so the app renders on your GPU and your
video never leaves your machine. Upload the clip, add one reference photo
per person in left-to-right order, press **Auto-fill anchors + speaking**,
then **Render**.

CLI alternative:

```bash
python swap.py --source clip.mp4 --cast cast.json --quality fast --provider coreml
```

See `cast.example.json` for the manifest format and `SUBMISSION.md` for the
assignment deliverables.

## Limitations

- Identity can flicker on fast head turns, occlusion, sunglasses, or very
  small faces in wide shots (hysteresis reduces, not eliminates, this).
- Speaking-interval auto-detection is heuristic, not diarisation.
- Variable frame rate and rotated inputs are not handled.
- Celebrity/cricketer reference images are used only for identity-transfer
  testing; outputs must not be published or misused. No political,
  defamatory, sexual or harmful content.
