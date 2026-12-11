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

List available local Ollama models with `ollama list`. Refine a text file into a separate draft for review:

```bash
cargo run -- refine \
  --input data/speech.txt \
  --model gemma4:31b\
  --output generated_texts/refined.txt
```

The command calls Ollama's local `/api/chat` endpoint at `http://127.0.0.1:11434`, keeps the input file unchanged, and saves only the model's suggested revision. It does not automatically pass the draft to TTS; review or edit the output first.

For development and repeated synthesis, start the Qwen worker in one terminal. It loads the model once and stays running:

```bash
cargo run -- serve
```

In another terminal, synthesize a short Mandarin test:

```bash
cargo run -- synthesize \
  --text "你好，我是安如强，这是我的克隆声音。" \
  --language Chinese \
  --ref-audio data/reference.wav \
  --ref-text "直接挑战了他们的生意也好，或者是，他们的这个, 这个这个这个， 你断人钱财等于是要杀人父母" \
  --output generated_waves/test1.wav
```

`--ref-text` must be the accurate transcript of the reference recording, not the text to synthesize. The CLI writes a WAV file and creates its output directory if needed. Run `cargo run -- --help`, `cargo run -- serve --help`, or `cargo run -- synthesize --help` for options.

For occasional use, run the one-shot pipeline instead. It launches Python, loads the model, writes one WAV, and exits without requiring a separately running worker:

```bash
cargo run -- generate \
  --text "你好，我是安如强，这是我的克隆声音。" \
  --language Chinese \
  --ref-audio data/reference.wav \
  --ref-text "直接挑战了他们的生意也好，或者是，他们的这个, 这个这个这个， 你断人钱财等于是要杀人父母" \
  --output generated_waves/test2.wav
```

Both modes use the same local model, Python environment, and MPS/float16 defaults. Override `--python`, `--worker-script`, `--model`, or `--device` on `serve` or `generate` if needed.

## Worker API

The local worker exposes:

- `GET http://127.0.0.1:8765/health`
- `POST http://127.0.0.1:8765/synthesize` with JSON fields `text`, `language`, `ref_audio`, and `ref_text`

The synthesis endpoint returns a PCM WAV response. Rust validates and saves that response to the requested output path.
