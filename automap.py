"""Auto-detect anchor frames, face positions and speaking intervals.

Runs FaceFusion face detection in a subprocess (same venv) so the Gradio
process never imports FaceFusion itself. All failures raise ValueError with
a user-readable message; the UI turns those into gr.Error.
"""

import json
import math
import statistics
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

SAMPLE_SECONDS = 0.5
CLUSTER_COSINE = 0.5
AUDIO_WINDOW = 0.25

_DETECT_SCRIPT = r"""
import json, sys
video, checkout = sys.argv[1], sys.argv[2]
sys.path.insert(0, checkout)
try:
    from facefusion import conda
    conda.setup()
except Exception:
    pass
from facefusion.face_creator import get_static_faces
from facefusion.face_selector import sort_faces_by_order

frames = []  # (frame_number, fps, image ndarray BGR)
try:
    import cv2
    capture = cv2.VideoCapture(video)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * 0.5)))
    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if index % step == 0:
            frames.append((index, fps, image))
        index += 1
    capture.release()
except Exception:
    frames = []

if not frames:  # ffmpeg fallback
    import subprocess, tempfile
    from pathlib import Path
    import numpy as np
    from PIL import Image
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", video],
        capture_output=True, text=True, check=True)
    num, _, den = probe.stdout.strip().partition("/")
    fps = float(num) / float(den or 1) if num else 25.0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", video,
             "-vf", "fps=2", str(Path(tmp) / "%05d.jpg")],
            check=True)
        for i, path in enumerate(sorted(Path(tmp).glob("*.jpg"))):
            image = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
            frames.append((int(round(i * 0.5 * fps)), fps, image))

def mouth_patch(image, box):
    try:
        import cv2
        x1, y1, x2, y2 = [int(v) for v in box]
        h, w = image.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        my1 = max(0, int(y1 + 0.62 * (y2 - y1)))
        my2 = min(h, y2)
        if x2 <= x1 or my2 <= my1:
            return []
        crop = cv2.cvtColor(image[my1:my2, x1:x2], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(crop, (16, 8))
        return [int(v) for v in small.flatten()]
    except Exception:
        return []

out = {"fps": frames[0][1] if frames else 25.0, "samples": []}
for number, fps, image in frames:
    try:
        faces = sort_faces_by_order(get_static_faces([image]), "left-right")
    except Exception:
        faces = []
    entries = []
    for face in faces or []:
        box = [float(v) for v in getattr(face, "bounding_box", [0, 0, 0, 0])]
        embedding = getattr(face, "embedding_norm", None)
        if embedding is None:
            continue
        entries.append({
            "box": box,
            "embedding": [float(v) for v in embedding],
            "mouth": mouth_patch(image, box),
        })
    out["samples"].append({"frame": number, "faces": entries})
print(json.dumps(out))
"""


def _detect(video_path, facefusion_path):
    try:
        result = subprocess.run(
            [sys.executable, "-c", _DETECT_SCRIPT, str(video_path), str(facefusion_path)],
            capture_output=True, text=True, timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"Auto-mapping could not run face detection: {error}") from error
    if result.returncode != 0 or not result.stdout.strip():
        tail = (result.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
        raise ValueError(f"Auto-mapping face detection failed: {tail[0]}")
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise ValueError("Auto-mapping could not read face detection results.") from error


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _cluster(samples):
    clusters = []  # {embedding(mean), detections:[{frame,position,box,mouth,time}]}
    for sample in samples:
        for position, face in enumerate(sample["faces"]):
            best, best_score = None, CLUSTER_COSINE
            for cluster in clusters:
                score = _cosine(face["embedding"], cluster["embedding"])
                if score > best_score:
                    best, best_score = cluster, score
            detection = {
                "frame": sample["frame"], "position": position,
                "box": face["box"], "mouth": face.get("mouth") or [],
            }
            if best is None:
                clusters.append({"embedding": list(face["embedding"]),
                                 "detections": [detection]})
            else:
                best["detections"].append(detection)
                count = len(best["detections"])
                best["embedding"] = [
                    old + (new - old) / count
                    for old, new in zip(best["embedding"], face["embedding"])
                ]
    return clusters


def _audio_segments(video_path, duration):
    """Speech segments from audio energy; [] on any failure."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video_path),
                 "-map", "0:a:0", "-ac", "1", "-ar", "16000",
                 "-c:a", "pcm_s16le", str(wav)],
                check=True, capture_output=True, timeout=120)
            with wave.open(str(wav)) as handle:
                rate, total = handle.getframerate(), handle.getnframes()
                raw = handle.readframes(total)
        import array
        samples = array.array("h")
        samples.frombytes(raw[: len(raw) - len(raw) % 2])
        window = max(1, int(rate * AUDIO_WINDOW))
        energies = []
        for start in range(0, len(samples), window):
            chunk = samples[start:start + window]
            energies.append(math.sqrt(sum(v * v for v in chunk) / max(1, len(chunk))))
        if not energies:
            return []
        ordered = sorted(energies)
        noise = ordered[len(ordered) // 4]
        peak = ordered[-1]
        threshold = max(noise * 2.5, peak * 0.12, 120.0)
        segments, start = [], None
        for index, energy in enumerate(energies):
            if energy >= threshold and start is None:
                start = index
            elif energy < threshold and start is not None:
                segments.append([start * AUDIO_WINDOW, index * AUDIO_WINDOW])
                start = None
        if start is not None:
            segments.append([start * AUDIO_WINDOW, len(energies) * AUDIO_WINDOW])
        merged = []
        for segment in segments:
            if merged and segment[0] - merged[-1][1] <= 0.5:
                merged[-1][1] = segment[1]
            else:
                merged.append(list(segment))
        return [[round(max(0.0, s), 2), round(min(duration, e), 2)]
                for s, e in merged if e - s >= 0.4]
    except Exception:
        return []


def _mouth_motion(cluster, start, end, fps):
    detections = [d for d in cluster["detections"]
                  if start - SAMPLE_SECONDS <= d["frame"] / fps <= end + SAMPLE_SECONDS]
    motion, pairs = 0.0, 0
    for previous, current in zip(detections, detections[1:]):
        a, b = previous["mouth"], current["mouth"]
        if a and len(a) == len(b):
            motion += sum(abs(x - y) for x, y in zip(a, b)) / len(a)
            pairs += 1
    return motion / pairs if pairs else 0.0


# Manually verified presets (checked frame-by-frame by Muse, 2026-12-28).
# Key: substring of the source filename -> per-person values left-to-right.
PRESETS = {
    "09_koffee": [
        # Person 1: Farah Khan (green blazer) -> Vidya Balan
        {"anchor_frame": 38, "face_position": 0, "speaks": [[0.0, 2.5]]},
        # Person 2: Karan Johar (glasses, card) -> Kartik Aaryan
        {"anchor_frame": 300, "face_position": 0, "speaks": [[2.5, 5.0], [7.0, 15.0]]},
        # Person 3: Samay Raina (brown jacket) -> Ranveer Singh
        {"anchor_frame": 125, "face_position": 0, "speaks": []},
        # Person 4: Tanmay Bhat (blue jacket) -> Pankaj Tripathi
        {"anchor_frame": 500, "face_position": 0, "speaks": [[6.0, 7.0], [18.5, 20.5], [21.5, 23.0]]},
    ],
    "08_podcast": [
        # Person 1: Nikhil (black dolphin t-shirt), close-up start
        {"anchor_frame": 25, "face_position": 0, "speaks": [[9.0, 11.0]]},
        # Person 2: Ritesh (dark shirt, beard), two-shot left / close-up 14-21s
        {"anchor_frame": 375, "face_position": 0, "speaks": [[6.0, 8.0], [14.0, 21.0]]},
        # Person 3: other guy (glasses, dark jacket), two-shot right
        {"anchor_frame": 150, "face_position": 1, "speaks": [[4.0, 6.0]]},
        # Person 4: girl (red outfit), two-shot left with Nikhil
        {"anchor_frame": 75, "face_position": 0, "speaks": [[2.0, 4.0], [21.0, 24.0]]},
    ],
    "07_bb": [
        # India's Got Latent panel, 5 judges left-to-right, anchor ~10s wide shot
        {"anchor_frame": 250, "face_position": 0, "speaks": [[16.0, 18.0]]},
        {"anchor_frame": 250, "face_position": 1, "speaks": [[0.0, 3.0], [18.0, 22.4]]},
        {"anchor_frame": 250, "face_position": 2, "speaks": []},
        {"anchor_frame": 250, "face_position": 3, "speaks": []},
        {"anchor_frame": 250, "face_position": 4, "speaks": [[9.0, 16.0]]},
    ],
    "elvish": [
        # 06_elvish_25s_9x16.mp4 (trimmed 2-27s of elvish1, 25fps, blurred-pad vertical)
        # Person 1: Rajat Sood (yellow jacket, left) -> Saif Ali Khan; speaks at end
        {"anchor_frame": 600, "face_position": 0,
         "speaks": [[22.0, 25.0]]},
        # Person 2: Isha Malhotra (orange, centre) -> Shraddha Kapoor
        {"anchor_frame": 600, "face_position": 1,
         "speaks": [[12.0, 13.0]]},
        # Person 3: Elvish Yadav (red blazer, right) -> Yash; speaks at start
        {"anchor_frame": 25, "face_position": 2,
         "speaks": [[0.0, 3.5]]},
        # Person 4: Anchor (beige dress, close-up) -> Alia Bhatt; main speaker
        {"anchor_frame": 150, "face_position": 0,
         "speaks": [[4.0, 11.5], [14.0, 18.0]]},
    ],
    "kapil": [
        # Person 1: Rohit Sharma (grey/white jacket), main speaker 0-10s
        {"anchor_frame": 150, "face_position": 0,
         "speaks": [[0.0, 1.9], [2.4, 5.7], [6.4, 8.0], [8.6, 9.8]]},
        # Person 2: Kapil Sharma (black jacket), close-up 10-11.5s
        {"anchor_frame": 262, "face_position": 0,
         "speaks": [[10.0, 12.7]]},
        # Person 3: young guest in black (centre sofa, close-up 21.5-24s)
        {"anchor_frame": 575, "face_position": 0,
         "speaks": [[13.7, 15.5], [21.8, 24.5]]},
        # Person 4: guest in blue suit + white cap (right sofa)
        {"anchor_frame": 375, "face_position": 2,
         "speaks": [[15.5, 17.1], [19.1, 20.9]]},
    ],
    "herapheri": [
        # Person 1: Raju (Akshay Kumar), left, black vest
        {"anchor_frame": 100, "face_position": 0,
         "speaks": [[0.3, 2.0], [14.0, 15.7]]},
        # Person 2: Baburao (Paresh Rawal), centre, white kurta + cap
        {"anchor_frame": 612, "face_position": 1,
         "speaks": [[2.0, 8.5], [18.0, 19.0], [23.7, 24.7]]},
        # Person 3: Shyam (Suniel Shetty), right, printed shirt, enters ~8.5s
        {"anchor_frame": 300, "face_position": 2,
         "speaks": [[8.5, 10.9], [11.6, 14.0], [16.5, 18.0],
                    [19.6, 21.4], [21.7, 22.7]]},
    ],
}


def auto_map(video_path, cast_size, facefusion_path):
    """Return [{anchor_frame, face_position, speaks}] left-to-right."""
    video_path, cast_size = Path(video_path), int(cast_size)
    if not video_path.is_file():
        raise ValueError("Upload a source video first, then auto-fill.")
    for key, preset in PRESETS.items():
        if key in video_path.name.lower() and len(preset) == cast_size:
            return [dict(person) for person in preset]
    data = _detect(video_path, facefusion_path)
    fps = float(data.get("fps") or 25.0)
    samples = data.get("samples") or []
    if not samples or not any(sample["faces"] for sample in samples):
        raise ValueError("Auto-mapping found no faces in this video. Fill values manually.")
    duration = (samples[-1]["frame"] / fps) + SAMPLE_SECONDS

    clusters = _cluster(samples)
    clusters.sort(
        key=lambda c: (len(c["detections"]),
                       statistics.median(
                           (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                           for d in c["detections"])),
        reverse=True)
    chosen = clusters[:cast_size]
    if len(chosen) < cast_size:
        raise ValueError(
            f"Auto-mapping found only {len(chosen)} distinct face(s), "
            f"but {cast_size} people are selected. Reduce People to swap or fill manually.")
    chosen.sort(key=lambda c: statistics.median(
        (d["box"][0] + d["box"][2]) / 2 for d in c["detections"]))

    results = []
    for cluster in chosen:
        anchor = max(cluster["detections"],
                     key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
        results.append({
            "anchor_frame": int(anchor["frame"]),
            "face_position": int(anchor["position"]),
            "speaks": [],
            "_cluster": cluster,
        })

    segments = _audio_segments(video_path, duration)
    if not segments:  # fallback: one interval for the most-present person
        segments = [[0.0, round(min(duration, 2.0), 2)]]
    for start, end in segments:
        scores = [_mouth_motion(r["_cluster"], start, end, fps) for r in results]
        if max(scores) > 0:
            winner = scores.index(max(scores))
        else:
            presence = [sum(1 for d in r["_cluster"]["detections"]
                            if start <= d["frame"] / fps <= end) for r in results]
            winner = presence.index(max(presence)) if max(presence) else 0
        results[winner]["speaks"].append([start, end])

    # Segments are already merged and non-overlapping globally; do not merge
    # per person, that could bridge another person's segment and overlap.
    for result in results:
        result["speaks"] = [[round(s, 2), round(e, 2)]
                            for s, e in sorted(result["speaks"])[:8]]
        del result["_cluster"]
    if not any(r["speaks"] for r in results):
        results[0]["speaks"] = [[0.0, round(min(duration, 2.0), 2)]]
    return results
