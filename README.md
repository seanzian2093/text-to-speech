# Local Text-to-Speech

Rust CLI for synthesizing speech locally with Qwen3-TTS. Rust communicates with a small Python worker because Qwen3-TTS's supported inference package is Python/PyTorch. The worker binds only to `127.0.0.1`; audio and requests remain local.

## Prerequisites

- Rust and Cargo
- Python environment with `qwen-tts` installed
- Qwen3-TTS Base model available locally
- On Apple Silicon, PyTorch with MPS support

Install the Python dependency in the project environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

By default, the worker loads `./models/Qwen3-TTS-12Hz-1.7B-Base` on MPS using `float16`. Override these defaults with `--model` and `--device` when starting it.

## Run

Start the Qwen worker in one terminal. It loads the model once and stays running:

```bash
cargo run -- serve
```

In another terminal, synthesize a short Mandarin test:

```bash
cargo run -- synthesize \
  --text "你好，这是一句用于测试克隆声音的短句。" \
  --language Chinese \
  --ref-audio data/reference.wav \
  --ref-text "替换为 reference.wav 中实际说出的完整普通话转录" \
  --output data/generated.wav
```

`--ref-text` must be the accurate transcript of the reference recording, not the text to synthesize. The CLI writes a WAV file and creates its output directory if needed. Run `cargo run -- --help`, `cargo run -- serve --help`, or `cargo run -- synthesize --help` for options.

## Worker API

The local worker exposes:

- `GET http://127.0.0.1:8765/health`
- `POST http://127.0.0.1:8765/synthesize` with JSON fields `text`, `language`, `ref_audio`, and `ref_text`

The synthesis endpoint returns a PCM WAV response. Rust validates and saves that response to the requested output path.
