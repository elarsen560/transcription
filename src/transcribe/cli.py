from __future__ import annotations

import argparse
from pathlib import Path

from transcribe.pipeline import infer_defaults, transcribe_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe an audio file with WhisperX diarization.",
    )
    parser.add_argument(
        "audio_path",
        type=Path,
        help="Path to an audio file such as .m4a or .wav",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Base directory for generated output files.",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper model name to load.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Execution device. Defaults to auto-detection.",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="Override Whisper compute type. Defaults depend on device.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Whisper transcription batch size.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads passed to faster-whisper.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code such as 'nl' or 'en'.",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Skip alignment to reduce runtime.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Expected number of speakers for diarization.",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers for diarization.",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers for diarization.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.audio_path.exists():
        parser.error(f"Audio file does not exist: {args.audio_path}")

    device, compute_type = infer_defaults(args.device, args.compute_type)
    output_path = transcribe_file(
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        model_name=args.model,
        device=device,
        compute_type=compute_type,
        batch_size=args.batch_size,
        threads=args.threads,
        language=args.language,
        align=not args.no_align,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )
    print(output_path)


if __name__ == "__main__":
    main()
