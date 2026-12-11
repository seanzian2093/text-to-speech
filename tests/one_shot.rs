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

#[test]
fn generate_timeout_preserves_existing_output_and_removes_temporary_file() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "text-to-speech-timeout-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&directory).expect("create test directory");

    let reference = directory.join("reference.wav");
    fs::write(&reference, b"fake reference").expect("write reference fixture");
    let worker_script = directory.join("slow_worker.py");
    fs::write(
        &worker_script,
        r#"
import argparse
import pathlib
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--model")
parser.add_argument("--device")
parser.add_argument("--once-output", type=pathlib.Path)
args = parser.parse_args()
sys.stdin.read()
time.sleep(10)
args.once_output.write_bytes(b"partial output")
"#,
    )
    .expect("write slow worker");
    let output = directory.join("generated.wav");
    fs::write(&output, b"previous output").expect("write prior output");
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
            "--timeout-seconds",
            "1",
        ])
        .output()
        .expect("run timed synthesis");

    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("exceeded the 1 second timeout"));
    assert_eq!(
        fs::read(&output).expect("read prior output"),
        b"previous output"
    );
    let leftover_temporary_files: Vec<_> = fs::read_dir(&directory)
        .expect("read test directory")
        .map(|entry| entry.expect("directory entry").file_name())
        .filter(|name| name.to_string_lossy().contains(".generated.wav."))
        .collect();
    assert!(leftover_temporary_files.is_empty());

    fs::remove_dir_all(directory).expect("remove test directory");
}

#[test]
fn generate_rejects_unreadable_wav_without_replacing_existing_output() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "text-to-speech-invalid-wav-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&directory).expect("create test directory");

    let reference = directory.join("reference.wav");
    fs::write(&reference, b"fake reference").expect("write reference fixture");
    let worker_script = directory.join("invalid_worker.py");
    fs::write(
        &worker_script,
        r#"
import argparse
import pathlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--model")
parser.add_argument("--device")
parser.add_argument("--once-output", type=pathlib.Path)
args = parser.parse_args()
sys.stdin.read()
args.once_output.write_bytes(b"not a wav")
"#,
    )
    .expect("write invalid worker");
    let output = directory.join("generated.wav");
    fs::write(&output, b"previous output").expect("write prior output");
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
        .expect("run invalid synthesis");

    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("invalid WAV"));
    assert_eq!(
        fs::read(&output).expect("read prior output"),
        b"previous output"
    );

    fs::remove_dir_all(directory).expect("remove test directory");
}

#[test]
fn generate_interrupt_stops_worker_and_preserves_existing_output() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "text-to-speech-interrupt-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&directory).expect("create test directory");

    let reference = directory.join("reference.wav");
    fs::write(&reference, b"fake reference").expect("write reference fixture");
    let worker_script = directory.join("interrupt_worker.py");
    fs::write(
        &worker_script,
        r#"
import argparse
import os
import pathlib
import signal
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--model")
parser.add_argument("--device")
parser.add_argument("--once-output", type=pathlib.Path)
args = parser.parse_args()
sys.stdin.read()
time.sleep(0.3)
os.kill(os.getppid(), signal.SIGINT)
time.sleep(10)
args.once_output.write_bytes(b"partial output")
"#,
    )
    .expect("write interrupt worker");
    let output = directory.join("generated.wav");
    fs::write(&output, b"previous output").expect("write prior output");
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
        .expect("run interrupted synthesis");

    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Synthesis interrupted"));
    assert_eq!(
        fs::read(&output).expect("read prior output"),
        b"previous output"
    );
    let leftover_temporary_files: Vec<_> = fs::read_dir(&directory)
        .expect("read test directory")
        .map(|entry| entry.expect("directory entry").file_name())
        .filter(|name| name.to_string_lossy().contains(".generated.wav."))
        .collect();
    assert!(leftover_temporary_files.is_empty());

    fs::remove_dir_all(directory).expect("remove test directory");
}

fn run_one_shot_test(directory: &std::path::Path) {
    let reference = directory.join("reference.wav");
    fs::write(&reference, b"fake reference").expect("write reference fixture");
    let text_file = directory.join("speech.txt");
    fs::write(&text_file, "你好。\n今天也很好。").expect("write text fixture");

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
assert request["text"] == "你好。\n今天也很好。"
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
            "--text-file",
            text_file.to_str().expect("UTF-8 test path"),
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
