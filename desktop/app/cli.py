from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyzer import analyse_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="MelodyMap local CPU music analysis")
    parser.add_argument("audio", type=Path, help="Audio file to analyse")
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument(
        "--mode",
        choices=("music", "speech"),
        default="music",
        help="Analyse music structure or continuous speech prosody",
    )
    parser.add_argument("--skip-beat", action="store_true", help="Skip Beat This! inference")
    parser.add_argument(
        "--separate-vocals",
        action="store_true",
        help="Run Demucs vocal/instrumental separation before melody analysis",
    )
    args = parser.parse_args()
    payload = analyse_audio(
        args.audio,
        output_dir=args.output,
        include_beats=not args.skip_beat,
        separate_vocals=args.separate_vocals,
        analysis_mode=args.mode,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

