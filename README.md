# transcribe

Minimal local CLI for transcribing audio files such as `.m4a` and `.wav` with
WhisperX diarization and writing the result to Markdown.

## Requirements

- Python 3.11+
- `uv`
- A working `ffmpeg` installation
- A Hugging Face token with access to the diarization model

## Setup

```bash
uv sync
```

Pinned compatibility note:

- This repo pins an older WhisperX stack intended for Intel macOS:
  `whisperx==3.3.1`, `torch==2.2.2`, `torchaudio==2.2.2`,
  `numpy==1.26.4`, `transformers<5`.
- With this pinned stack, run on `cpu` or `cuda`. `mps` is not supported by
  the underlying faster-whisper backend used here.

Set a token in one of these environment variables before running diarization:

- `HF_TOKEN`
- `HUGGINGFACE_TOKEN`

## Usage

```bash
uv run transcribe path/to/recording.m4a
```

`.wav` works as well:

```bash
uv run transcribe path/to/recording.wav
```

Optional speaker constraint:

```bash
uv run transcribe path/to/recording.m4a --num-speakers 2
```

Useful CPU-oriented options:

```bash
uv run transcribe path/to/recording.wav --language nl --device cpu
uv run transcribe path/to/recording.wav --language nl --device cpu --no-align
uv run transcribe path/to/recording.wav --language nl --device cpu --min-speakers 2 --max-speakers 8
uv run transcribe path/to/recording.wav --language nl --device cpu --threads 4
```

The generated Markdown file is written under `outputs/<source-stem>/`.
