import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from scripts.qwen_tts_worker import (
    create_server,
    parse_synthesis_request,
    synthesize_wav,
)


class FakeModel:
    def generate_voice_clone(self, **kwargs):
        return [np.zeros(2400, dtype=np.float32)], 24000


class FailingModel:
    def generate_voice_clone(self, **kwargs):
        raise RuntimeError("model inference failed")


class WorkerTests(unittest.TestCase):
    def test_synthesize_wav_returns_pcm_wav(self):
        request = {
            "text": "你好。",
            "language": "Chinese",
            "ref_audio": "reference.wav",
            "ref_text": "你好。",
        }

        audio, sample_rate = synthesize_wav(FakeModel(), request)

        self.assertEqual(sample_rate, 24000)
        self.assertEqual(audio[:4], b"RIFF")
        self.assertEqual(audio[8:12], b"WAVE")

    def test_request_requires_reference_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.wav"
            reference.write_bytes(b"test")

            with self.assertRaisesRegex(ValueError, "ref_text"):
                parse_synthesis_request(
                    {
                        "text": "你好。",
                        "language": "Chinese",
                        "ref_audio": str(reference),
                        "ref_text": " ",
                    }
                )

    def test_worker_returns_wav_for_valid_request(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.wav"
            reference.write_bytes(b"test")
            server = create_server(FakeModel(), "test-model", "cpu", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                with urllib.request.urlopen(f"{base_url}/health") as response:
                    health = json.loads(response.read())
                    self.assertEqual(health["status"], "ready")

                request = urllib.request.Request(
                    f"{base_url}/synthesize",
                    data=json.dumps(
                        {
                            "text": "你好。",
                            "language": "Chinese",
                            "ref_audio": str(reference),
                            "ref_text": "你好。",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request) as response:
                    audio = response.read()
                    self.assertEqual(response.headers["Content-Type"], "audio/wav")
                    self.assertEqual(response.headers["X-Sample-Rate"], "24000")
                    self.assertEqual(audio[:4], b"RIFF")
                    self.assertEqual(audio[8:12], b"WAVE")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_worker_reports_invalid_request(self):
        server = create_server(FakeModel(), "test-model", "cpu", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/synthesize",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(request)
            self.assertEqual(raised.exception.code, 400)
            body = json.loads(raised.exception.read())
            self.assertIn("text", body["error"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_worker_returns_model_failure_instead_of_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.wav"
            reference.write_bytes(b"test")
            server = create_server(FailingModel(), "test-model", "cpu", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                request = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/synthesize",
                    data=json.dumps(
                        {
                            "text": "你好。",
                            "language": "Chinese",
                            "ref_audio": str(reference),
                            "ref_text": "你好。",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    urllib.request.urlopen(request)
                self.assertEqual(raised.exception.code, 500)
                body = json.loads(raised.exception.read())
                self.assertIn("model inference failed", body["error"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
