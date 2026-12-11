use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn generate_runs_worker_once_and_saves_wav() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "text-to-speech-one-shot-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&directory).expect("create test directory");

    run_one_shot_test(&directory);
    let cleanup = fs::remove_dir_all(&directory);
    cleanup.expect("remove test directory");
}

fn run_one_shot_test(directory: &std::path::Path) {
    let reference = directory.join("reference.wav");
    fs::write(&reference, b"fake reference").expect("write reference fixture");

    let worker_script = directory.join("fake_worker.py");
    fs::write(
        &worker_script,
        r#"
import argparse
import json
import pathlib
import sys
import wave

parser = argparse.ArgumentParser()
parser.add_argument("--model")
parser.add_argument("--device")
parser.add_argument("--once-output", type=pathlib.Path)
args = parser.parse_args()
request = json.load(sys.stdin)
assert request["text"] == "你好。"
assert request["language"] == "Chinese"
assert request["ref_text"] == "参考音频转录"
args.once_output.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(args.once_output), "wb") as output:
    output.setnchannels(1)
    output.setsampwidth(2)
    output.setframerate(24000)
    output.writeframes(b"\0\0" * 10)
"#,
    )
    .expect("write fake worker");

    let output = directory.join("nested/generated.wav");
    let python = if PathBuf::from(".venv/bin/python").is_file() {
        ".venv/bin/python"
    } else {
        "python3"
    };
    let result = Command::new(env!("CARGO_BIN_EXE_text-to-speech"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "generate",
            "--text",
            "你好。",
            "--language",
            "Chinese",
            "--ref-audio",
            reference.to_str().expect("UTF-8 test path"),
            "--ref-text",
            "参考音频转录",
            "--output",
            output.to_str().expect("UTF-8 test path"),
            "--python",
            python,
            "--worker-script",
            worker_script.to_str().expect("UTF-8 test path"),
            "--model",
            "test-model",
            "--device",
            "cpu",
        ])
        .output()
        .expect("run CLI");

    assert!(
        result.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let wav = fs::read(output).expect("read generated WAV");
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
}
