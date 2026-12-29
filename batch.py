"""Validate and render the five assignment demos in order."""

import argparse
import subprocess
import sys
from pathlib import Path

from swap import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path, help="Contains scene-01 through scene-05")
    parser.add_argument("--facefusion", type=Path, required=True)
    parser.add_argument("--provider", choices=["cpu", "coreml", "cuda"], default="cpu")
    args = parser.parse_args()
    jobs = []
    for number in range(1, 6):
        scene = args.media / f"scene-{number:02d}"
        sources = [path for path in (scene / "source.mp4", scene / "source.mov") if path.is_file()]
        if len(sources) != 1:
            parser.exit(2, f"{scene}: expected exactly one source.mp4 or source.mov\n")
        source = sources[0]
        if probe(source)["duration"] < 20:
            parser.exit(2, f"{source}: demo must be at least 20 seconds\n")
        output = scene / f"{number:02d}_character_swap{source.suffix}"
        command = [
            sys.executable, Path(__file__).with_name("swap.py"), "--video", source,
            "--cast", scene / "cast.json", "--output", output, "--facefusion", args.facefusion,
            "--provider", args.provider, "--quality", "hd", "--vertical-mode", "hd-blur",
            "--vertical",
        ]
        already_rendered = output.exists() and output.with_suffix(".report.json").exists()
        if already_rendered:
            print(f"Skipping previously rendered {output}", flush=True)
            continue
        subprocess.run([*command, "--check"], check=True)
        jobs.append(command)
    for command in jobs:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
