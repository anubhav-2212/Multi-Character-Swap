# Multi-character video swap

**Status:** Implementation and local CPU verification complete. The five Hindi assignment demos and the GPU benchmark are pending.

**Approach:** Map three to five source faces to reference portraits using per-person anchor frames. Track detections across nearby frames and assign each detection to at most one identity. Apply the swap and lip-sync models in a single render pass, with lip sync limited to the marked speaker intervals. Add a visible AI-generated label and copy the original encoded audio into the output. Verify the audio packet hashes and check the video duration before publishing the output.

**Tools:** Python, FaceFusion 3.10.1, HyperSwap 1a 256, Wav2Lip GAN 96, ONNX Runtime, FFmpeg, and Codex. The project includes a CLI and a private Jupyter notebook.

**Verification:** Ten automated tests cover identity assignment, input and batch validation, and media export. A real Apple Silicon CPU run processed a two-second synthetic dialogue clip. All three identities were matched in every frame, the marked speaker received lip sync on 18 frames, and the original audio packet hashes matched. The FaceFusion processing stage took 35.51 seconds, apart from initial model downloads. A second two-second run matched five identities in all 20 frames, applied lip sync only to the marked speaker, and preserved the original audio packet hashes. It took 42.86 seconds with cached weights. Paid cloud cost so far is zero.

**Limitations:** This version replaces facial appearance and preserves the original hair and wardrobe. It uses manually marked speaker intervals, works best with non-overlapping dialogue, and can miss faces during long occlusions, strong profiles, or cuts. To improve it, add speaker diarization and active-speaker detection, support multiple anchor views per cast member, and evaluate identity consistency against annotated footage.
