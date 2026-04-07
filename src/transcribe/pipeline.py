from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SegmentLine:
    speaker: str
    start: float | None
    text: str


def infer_defaults(device: str, compute_type: str | None) -> tuple[str, str]:
    import torch

    resolved_device = device
    if resolved_device == "auto":
        if torch.cuda.is_available():
            resolved_device = "cuda"
        else:
            resolved_device = "cpu"

    if resolved_device == "mps":
        raise RuntimeError(
            "The pinned WhisperX/faster-whisper stack in this repo does not support device='mps'. "
            "Use --device cpu or --device cuda."
        )

    if compute_type is not None:
        return resolved_device, compute_type

    if resolved_device == "cuda":
        return resolved_device, "float16"
    if resolved_device == "mps":
        return resolved_device, "float32"
    return resolved_device, "int8"


def transcribe_file(
    audio_path: Path,
    output_dir: Path,
    model_name: str,
    device: str,
    compute_type: str,
    batch_size: int,
    threads: int,
    language: str | None,
    align: bool,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
) -> Path:
    import whisperx

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "Diarization requires a Hugging Face token. Set HF_TOKEN or HUGGINGFACE_TOKEN."
        )

    audio = whisperx.load_audio(str(audio_path))

    model = whisperx.load_model(
        model_name,
        device,
        compute_type=compute_type,
        language=language,
        threads=threads,
    )
    result = model.transcribe(audio, batch_size=batch_size, language=language)

    if align:
        align_model, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device,
        )
        aligned_result = whisperx.align(
            result["segments"],
            align_model,
            metadata,
            audio,
            device,
            return_char_alignments=False,
        )
    else:
        aligned_result = result

    diarize_model = whisperx.DiarizationPipeline(
        use_auth_token=hf_token,
        device=device,
    )
    diarize_segments = diarize_model(
        audio,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    diarized_result = whisperx.assign_word_speakers(diarize_segments, aligned_result)

    lines = build_segment_lines(diarized_result.get("segments", []))
    markdown = render_markdown(audio_path, lines)

    target_dir = output_dir / audio_path.stem
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{audio_path.stem}.md"
    output_path.write_text(markdown, encoding="utf-8")
    return output_path


def build_segment_lines(segments: list[dict]) -> list[SegmentLine]:
    lines: list[SegmentLine] = []
    for segment in segments:
        text = (segment.get("text") or "").strip()
        if not text:
            continue

        speaker = segment.get("speaker") or infer_speaker_from_words(segment) or "UNKNOWN"
        start = segment.get("start")
        lines.append(SegmentLine(speaker=speaker, start=start, text=text))
    return lines


def infer_speaker_from_words(segment: dict) -> str | None:
    words = segment.get("words") or []
    for word in words:
        speaker = word.get("speaker")
        if speaker:
            return speaker
    return None


def render_markdown(audio_path: Path, lines: list[SegmentLine]) -> str:
    body = [
        "# Transcript",
        "",
        f"Source: `{audio_path.name}`",
        "",
        "## Speaker Transcript",
        "",
    ]

    for line in lines:
        timestamp = format_timestamp(line.start)
        body.append(f"**{line.speaker}** [{timestamp}]")
        body.append(line.text)
        body.append("")

    if not lines:
        body.append("_No transcript segments were produced._")
        body.append("")

    return "\n".join(body)


def format_timestamp(seconds: float | None) -> str:
    if seconds is None:
        return "00:00:00"

    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
