import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from matching import assign_faces
from swap import audio_hash, load_plan, probe


class IdentityTests(unittest.TestCase):
    def test_global_assignment_prevents_two_people_getting_same_identity(self):
        pairs = assign_faces([[0.09, 0.11], [0.10, 0.40]], 0.28)
        self.assertEqual(pairs, ((0, 1), (1, 0)))

    def test_unrecognized_faces_pass_through(self):
        self.assertEqual(assign_faces([[0.35, 0.50], [0.34, 0.40]], 0.28), ())
        self.assertEqual(assign_faces([], 0.28), ())

    def test_left_right_changes_preserve_identity(self):
        self.assertEqual(
            assign_faces([[0.45, 0.46, 0.03], [0.04, 0.42, 0.40]], 0.28),
            ((0, 2), (1, 0)),
        )


def make_cast(folder):
    people = []
    for index in range(3):
        photo = folder / f"person-{index}.png"
        photo.touch()
        people.append({
            "name": f"Person {index}", "reference": photo.name, "anchor_frame": 0,
            "face_position": index, "speaks": [[0.1, 0.7]] if index == 0 else [],
        })
    return {"cast": people}


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.config = self.folder / "cast.json"
        self.plan = make_cast(self.folder)

    def load(self):
        self.config.write_text(json.dumps(self.plan), encoding="utf-8")
        return load_plan(self.config, {"duration": 1, "fps": 24})

    def test_relative_paths(self):
        self.assertEqual(self.load()["cast"][0]["reference"], str((self.folder / "person-0.png").resolve()))

    def test_rejects_duplicate_anchor(self):
        self.plan["cast"][2]["face_position"] = 0
        with self.assertRaisesRegex(ValueError, "unique face"):
            self.load()

    def test_rejects_overlapping_dialogue(self):
        self.plan["cast"][1]["speaks"] = [[0.5, 1]]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load()

    def test_rejects_out_of_range_anchor(self):
        self.plan["cast"][1]["anchor_frame"] = 24
        with self.assertRaisesRegex(ValueError, "outside"):
            self.load()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg and FFprobe")
class MediaTests(unittest.TestCase):
    def test_cli_media_pipeline_with_stubbed_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24:d=1",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264",
                "-c:a", "aac", source,
            ], check=True)
            config = folder / "cast.json"
            config.write_text(json.dumps(make_cast(folder)), encoding="utf-8")
            app = folder / "app"
            app.mkdir()
            shutil.copy(Path(__file__).resolve().parents[1] / "swap.py", app)
            (app / "facefusion.py").touch()
            (app / "backend.py").write_text(
                "import json, shutil, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv\n"
                "plan = json.loads(Path(args[1]).read_text())\n"
                "shutil.copyfile(args[args.index('--target-path') + 1], args[args.index('--output-path') + 1])\n"
                "cast = [dict(name=p['name'], matched_frames=24, lip_sync_frames=12 if p['speaks'] else 0) "
                "for p in plan['cast']]\n"
                "Path(plan['tracking_report']).write_text(json.dumps(dict(processed_frames=24, cast=cast)))\n",
                encoding="utf-8",
            )
            output = folder / "export.mp4"
            command = [
                sys.executable, app / "swap.py", "--video", source, "--cast", config,
                "--output", output, "--facefusion", app, "--provider", "cpu", "--vertical",
            ]
            checked = subprocess.run([*command, "--check"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(checked.stdout)["cast"], ["Person 0", "Person 1", "Person 2"])
            subprocess.run(command, check=True)
            info = probe(output)
            self.assertEqual((info["width"], info["height"]), (720, 1280))
            self.assertAlmostEqual(info["duration"], probe(source)["duration"], places=2)
            self.assertEqual(audio_hash(output), audio_hash(source))
            report = json.loads(output.with_suffix(".report.json").read_text())
            self.assertTrue(report["audio_packets_match"])
            self.assertEqual(report["cast"][1]["lip_sync_frames"], 0)
            pixels = subprocess.run([
                "ffmpeg", "-v", "error", "-i", output, "-vf",
                "crop=200:70:12:1190,format=gray", "-frames:v", "1", "-f", "rawvideo", "-",
            ], capture_output=True, check=True).stdout
            self.assertGreater(sum(pixel > 200 for pixel in pixels), 100)
            before = os.stat(output).st_mtime_ns
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(os.stat(output).st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()
