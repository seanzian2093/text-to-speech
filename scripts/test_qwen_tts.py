import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "./models/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="mps",
    dtype=torch.float16,
)

wavs, sr = model.generate_voice_clone(
    text="你好，这是一句用于测试克隆声音的短句。",
    language="Chinese",
    ref_audio="./data/reference.wav",
    ref_text="直接挑战了他们的生意也好，或者是，他们的这个, 这个这个这个， 你断人钱财等于是要杀人父母",
)

sf.write("data/smoke-test.wav", wavs[0], sr)