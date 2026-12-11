#!/usr/bin/env python3
import argparse
import io
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

LOGGER = logging.getLogger("qwen_tts_worker")
MAX_REQUEST_BYTES = 16 * 1024 * 1024
SUPPORTED_LANGUAGES = {
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
}


class RequestError(ValueError):
    pass


def parse_synthesis_request(payload: Any) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise RequestError("Request body must be a JSON object.")

    values: dict[str, str] = {}
    for field in ("text", "language", "ref_audio", "ref_text"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise RequestError(f"'{field}' must be a non-empty string.")
        values[field] = value.strip()

    if values["language"] not in SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise RequestError(f"Unsupported language. Choose one of: {supported}.")

    try:
        reference_audio = Path(values["ref_audio"]).expanduser().resolve(strict=True)
    except OSError as error:
        raise RequestError(f"Reference audio does not exist: {values['ref_audio']}") from error
    if not reference_audio.is_file():
        raise RequestError(f"Reference audio is not a file: {reference_audio}")
    values["ref_audio"] = str(reference_audio)
    return values


def synthesize_wav(model: Qwen3TTSModel, request: dict[str, str]) -> tuple[bytes, int]:
    with torch.inference_mode():
        waveforms, sample_rate = model.generate_voice_clone(
            text=request["text"],
            language=request["language"],
            ref_audio=request["ref_audio"],
            ref_text=request["ref_text"],
        )
    if not waveforms:
        raise RuntimeError("The model returned no audio.")

    audio_buffer = io.BytesIO()
    sf.write(
        audio_buffer,
        waveforms[0],
        sample_rate,
        format="WAV",
        subtype="PCM_16",
    )
    return audio_buffer.getvalue(), sample_rate


def make_handler(model: Qwen3TTSModel, model_path: str, device: str) -> type[BaseHTTPRequestHandler]:
    generation_lock = threading.Lock()

    class WorkerHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, str]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send_json(404, {"error": "Not found."})
                return
            self._send_json(
                200,
                {"status": "ready", "model": model_path, "device": device},
            )

        def do_POST(self) -> None:
            if self.path != "/synthesize":
                self._send_json(404, {"error": "Not found."})
                return

            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "A valid Content-Length header is required."})
                return
            if content_length <= 0:
                self._send_json(400, {"error": "Request body cannot be empty."})
                return
            if content_length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request body is too large."})
                return

            try:
                request_body = self.rfile.read(content_length)
                if len(request_body) != content_length:
                    self._send_json(400, {"error": "Request body ended before Content-Length."})
                    return
                payload = json.loads(request_body)
                request = parse_synthesis_request(payload)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                self._send_json(400, {"error": f"Invalid JSON request: {error}"})
                return
            except RequestError as error:
                self._send_json(400, {"error": str(error)})
                return

            try:
                with generation_lock:
                    audio, sample_rate = synthesize_wav(model, request)
            except Exception as error:
                LOGGER.exception("Speech generation failed")
                self._send_json(500, {"error": f"Speech generation failed: {error}"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(audio)))
            self.send_header("X-Sample-Rate", str(sample_rate))
            self.end_headers()
            try:
                self.wfile.write(audio)
            except BrokenPipeError:
                LOGGER.info("Client disconnected before audio response was delivered")

        def log_message(self, format_string: str, *args: Any) -> None:
            LOGGER.info("%s - %s", self.address_string(), format_string % args)

    return WorkerHandler


def create_server(
    model: Qwen3TTSModel,
    model_path: str,
    device: str,
    port: int,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(
        ("127.0.0.1", port),
        make_handler(model, model_path, device),
    )
    server.daemon_threads = True
    return server


def load_model(model_path: str, device: str) -> Qwen3TTSModel:
    LOGGER.info("Loading %s on %s using float16", model_path, device)
    return Qwen3TTSModel.from_pretrained(
        model_path,
        device_map=device,
        dtype=torch.float16,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Qwen3-TTS HTTP worker.")
    parser.add_argument(
        "--model",
        default="./models/Qwen3-TTS-12Hz-1.7B-Base",
        help="Local model directory or Hugging Face model ID.",
    )
    parser.add_argument("--device", default="mps", help="PyTorch inference device.")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port.")
    parser.add_argument(
        "--once-output",
        type=Path,
        help="Generate one WAV from a JSON request on stdin, then exit.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.once_output is not None:
        try:
            request_bytes = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
            if len(request_bytes) > MAX_REQUEST_BYTES:
                raise RequestError("Request body is too large.")
            try:
                payload = json.loads(request_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise RequestError(f"Invalid JSON request: {error}") from error
            request = parse_synthesis_request(payload)
        except RequestError as error:
            parser.error(str(error))

        model = load_model(args.model, args.device)
        audio, sample_rate = synthesize_wav(model, request)
        args.once_output.parent.mkdir(parents=True, exist_ok=True)
        args.once_output.write_bytes(audio)
        LOGGER.info("Wrote %s (%s Hz)", args.once_output, sample_rate)
        return

    model = load_model(args.model, args.device)
    server = create_server(model, args.model, args.device, args.port)
    LOGGER.info("Qwen worker ready at http://127.0.0.1:%s", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down Qwen worker")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
