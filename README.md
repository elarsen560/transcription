# transcribe

Minimal local CLI for transcribing audio files such as `.m4a` and `.wav` with
WhisperX diarization and Markdown output.

## Status

The basic pipeline is working end to end:

- audio input works for `.m4a` and `.wav`
- transcription works
- Markdown output is written under `outputs/<source-stem>/`

Current limitation:

- diarization works, but speaker labeling quality still needs improvement and
  may not reliably separate speakers in longer real-world recordings

## Requirements

- Python 3.11+
- `uv`
- a working `ffmpeg` installation
- a Hugging Face token with access to the diarization model

## Setup

```bash
uv sync
```

Set a token in one of these environment variables before running:

- `HF_TOKEN`
- `HUGGINGFACE_TOKEN`

## Compatibility Notes

- This repo pins an older WhisperX stack for Intel macOS compatibility:
  `whisperx==3.3.1`, `torch==2.2.2`, `torchaudio==2.2.2`,
  `ctranslate2==4.3.1`, `onnxruntime==1.16.3`, `numpy==1.26.4`,
  `transformers<5`.
- With this pinned stack, use `cpu` or `cuda`. `mps` is not supported by the
  underlying faster-whisper backend used here.
- WhisperX / pyannote may emit checkpoint and version mismatch warnings during
  runtime. Those are currently expected with this compatibility stack.

## Defaults

Current CLI defaults are:

- model: `small`
- device: `auto` (`cuda` if available, otherwise `cpu`)
- compute type: `float16` on `cuda`, `int8` on `cpu`
- batch size: `4`
- threads: `4`
- alignment: enabled unless `--no-align` is passed
- diarization: always enabled

## Usage

Basic:

```bash
uv run transcribe path/to/recording.m4a
uv run transcribe path/to/recording.wav
```

Useful CPU-oriented examples:

```bash
uv run transcribe path/to/recording.wav --language nl --device cpu
uv run transcribe path/to/recording.wav --language nl --device cpu --no-align
uv run transcribe path/to/recording.wav --language nl --device cpu --threads 4
uv run transcribe path/to/recording.wav --language nl --device cpu --min-speakers 3 --max-speakers 3
uv run transcribe path/to/recording.wav --language nl --device cpu --num-speakers 3
```

Speaker constraints:

- `--num-speakers N` sets a fixed expected speaker count
- `--min-speakers N --max-speakers M` sets a bounded range for diarization

Language handling:

- omit `--language` to let WhisperX detect it
- pass `--language nl` for Dutch, `--language en` for English, etc.
- do not force the wrong language if you want reliable transcription quality

## Output

The generated Markdown file is written to:

```text
outputs/<source-stem>/<source-stem>.md
```

Example:

```text
outputs/meeting/meeting.md
```
