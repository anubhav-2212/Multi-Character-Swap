import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.media = Path(folder.name)
        self.argv = ["batch.py", str(self.media), "--facefusion", "engine"]
        for number in range(1, 6):
            scene = self.media / f"scene-{number:02d}"
            scene.mkdir()
            (scene / "source.mp4").touch()

    def test_preflights_all_five_before_rendering(self):
        with patch("sys.argv", self.argv), patch("batch.probe", return_value={"duration": 20}), (
            patch("batch.subprocess.run")
        ) as run:
            batch.main()
        self.assertEqual(run.call_count, 10)
        self.assertTrue(all(call.args[0][-1] == "--check" for call in run.call_args_list[:5]))
        self.assertTrue(all(call.args[0][-1] == "--vertical" for call in run.call_args_list[5:]))

    def test_short_fifth_clip_does_not_start_any_render(self):
        durations = [{"duration": 20}] * 4 + [{"duration": 19.9}]
        with patch("sys.argv", self.argv), patch("batch.probe", side_effect=durations), (
            patch("batch.subprocess.run")
        ) as run:
            with self.assertRaises(SystemExit):
                batch.main()
        self.assertEqual(run.call_count, 4)
        self.assertTrue(all(call.args[0][-1] == "--check" for call in run.call_args_list))
