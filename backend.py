"""Single-pass multi-identity adapter for FaceFusion 3.10.1."""

import json
import os
import sys
from functools import cached_property, partial
from pathlib import Path
from threading import Lock

from matching import assign_faces

os.environ.setdefault("OMP_NUM_THREADS", "1")


def main():
    plan_path, checkout, *upstream_args = sys.argv[1:]
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    sys.path.insert(0, checkout)

    import numpy as np
    from facefusion import conda, core, inference_manager, metadata, state_manager
    from onnxruntime import SessionOptions

    from facefusion.common_helper import get_middle
    from facefusion.face_creator import get_static_faces, scale_face
    from facefusion.face_selector import sort_faces_by_order
    from facefusion.face_tracker import track_faces
    from facefusion.processors.modules.expression_restorer import core as expression_restorer
    from facefusion.processors.modules.face_enhancer import core as face_enhancer
    from facefusion.processors.modules.face_swapper import core as swapper
    from facefusion.processors.modules.lip_syncer import core as lip_syncer
    from facefusion.vision import read_static_image, read_static_video_frame
    from facefusion.workflows import to_video
    from facefusion.workflows.core import (
        conditional_get_source_audio_frame,
        conditional_get_source_voice_frame,
    )

    conda.setup()
    sys.argv = [str(Path(checkout) / "facefusion.py"), *upstream_args]
    if metadata.get("version") != "3.10.1":
        raise SystemExit("This adapter requires FaceFusion 3.10.1.")

    if plan["cpu_mode"]:
        options = SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        inference_manager.InferenceSession = partial(inference_manager.InferenceSession,
                                                     sess_options=options)

    get_speech_frame = (
        conditional_get_source_audio_frame if plan["draft"] else conditional_get_source_voice_frame
    )

    class Cast:
        def __init__(self):
            self.lock = Lock()
            self.audio_lock = Lock()
            self.counters = [
                {"name": actor["name"], "matched_frames": 0, "lip_sync_frames": 0}
                for actor in plan["cast"]
            ]
            self.frames = 0

        @cached_property
        def identities(self):
            identities = []
            for actor in plan["cast"]:
                frame = read_static_video_frame(
                    state_manager.get_item("target_path"), actor["anchor_frame"]
                )
                if frame is None:
                    raise ValueError(f'Unable to read anchor frame for {actor["name"]}.')
                faces = sort_faces_by_order(get_static_faces([frame]), "left-right")
                position = actor["face_position"]
                if position >= len(faces):
                    raise ValueError(
                        f'{actor["name"]}: anchor frame {actor["anchor_frame"]} has '
                        f"{len(faces)} detected face(s), position {position} requested."
                    )
                portrait = read_static_image(actor["reference"])
                source_faces = get_static_faces([portrait]) if portrait is not None else []
                if len(source_faces) != 1:
                    raise ValueError(
                        f'{actor["name"]}: reference image must have exactly one detected face.'
                    )
                identities.append((faces[position], source_faces[0], portrait))

            for index, (anchor, _, _) in enumerate(identities):
                for other_anchor, _, _ in identities[:index]:
                    if np.dot(anchor.embedding_norm, other_anchor.embedding_norm) > 0.82:
                        raise ValueError("Two target anchors appear to identify the same person.")
            return identities

        def render(self, target_frames, temp_frame, frame_number):
            with self.lock:
                identities = self.identities
                self.frames += 1
                processed = self.frames
            if plan.get("progress_report") and processed % 10 == 0:
                try:
                    Path(plan["progress_report"]).write_text(
                        json.dumps({"processed_frames": processed,
                                    "total_frames": plan.get("total_frames")}),
                        encoding="utf-8")
                except OSError:
                    pass

            original = get_middle(target_frames)
            detected = track_faces(target_frames, plan["tracker_score"])
            if not detected:
                return temp_frame
            anchors = np.stack([anchor.embedding_norm for anchor, _, _ in identities])
            embeddings = np.stack([face.embedding_norm for face in detected])
            distances = np.clip((1.0 - embeddings @ anchors.T) / 2.0, 0.0, 1.0)

            # Temporal hysteresis: when a head turns, the embedding distance
            # spikes for a few frames and the swap drops, flashing the
            # original face. Keep the previous identity for a face that is
            # still near its last position and only slightly over threshold.
            assignments = list(assign_faces(distances, plan["match_threshold"]))
            assigned_faces = {f for f, _ in assignments}
            assigned_ids = {i for _, i in assignments}
            with self.lock:
                last = dict(getattr(self, "last_assignments", {}))
            for face_index, face in enumerate(detected):
                if face_index in assigned_faces:
                    continue
                cx = (face.bounding_box[0] + face.bounding_box[2]) / 2.0
                cy = (face.bounding_box[1] + face.bounding_box[3]) / 2.0
                for identity_index, (lx, ly, age) in last.items():
                    if identity_index in assigned_ids or age > 15:
                        continue
                    if abs(cx - lx) < 120 and abs(cy - ly) < 120 and \
                            distances[face_index][identity_index] < plan["match_threshold"] + 0.18:
                        assignments.append((face_index, identity_index))
                        assigned_faces.add(face_index)
                        assigned_ids.add(identity_index)
                        break
            with self.lock:
                new_last = {i: (v[0], v[1], v[2] + 1) for i, v in last.items() if v[2] < 15}
                for face_index, identity_index in assignments:
                    bb = detected[face_index].bounding_box
                    new_last[identity_index] = ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0, 0)
                self.last_assignments = new_last

            active_processors = set(state_manager.get_item("processors") or ())
            output = temp_frame[:, :, :3]
            unswapped = output.copy() if "expression_restorer" in active_processors else None
            for face_index, identity_index in assignments:
                _, source_face, portrait = identities[identity_index]
                target_face = scale_face(detected[face_index], original, output)
                output = swapper.swap_face(source_face, target_face, portrait, output)

                if unswapped is not None:
                    output = expression_restorer.restore_expression(target_face, unswapped, output)

                actor = plan["cast"][identity_index]
                timestamp = frame_number / plan["fps"]
                speaking = any(start <= timestamp < end for start, end in actor["speaks"])
                synced = False
                if speaking:
                    # Warm the shared audio cache once, even when several workers start together.
                    with self.audio_lock:
                        voice_frame = get_speech_frame(frame_number)
                    if np.any(voice_frame):
                        output = lip_syncer.sync_lip(target_face, voice_frame, output)
                        synced = True

                if "face_enhancer" in active_processors:
                    output = face_enhancer.enhance_face(target_face, output)

                with self.lock:
                    self.counters[identity_index]["matched_frames"] += 1
                    self.counters[identity_index]["lip_sync_frames"] += int(synced)
            return output

    cast = Cast()
    to_video.process_temp_frame = cast.render
    try:
        core.cli()
    finally:
        Path(plan["tracking_report"]).write_text(
            json.dumps({"processed_frames": cast.frames, "cast": cast.counters}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
