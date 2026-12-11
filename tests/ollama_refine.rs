use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

fn read_request_body(stream: &mut TcpStream) -> Vec<u8> {
    let mut request = Vec::new();
    let mut chunk = [0; 4096];
    let (header_end, content_length) = loop {
        let bytes_read = stream.read(&mut chunk).expect("read HTTP request");
        assert_ne!(
            bytes_read, 0,
            "client closed before sending request headers"
        );
        request.extend_from_slice(&chunk[..bytes_read]);

        if let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            let headers = std::str::from_utf8(&request[..header_end]).expect("HTTP headers");
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().expect("content length"))
                })
                .expect("Content-Length header");
            break (header_end, content_length);
        }
    };

    let request_end = header_end + 4 + content_length;
    while request.len() < request_end {
        let bytes_read = stream.read(&mut chunk).expect("read HTTP request body");
        assert_ne!(bytes_read, 0, "client closed before sending request body");
        request.extend_from_slice(&chunk[..bytes_read]);
    }

    request[header_end + 4..request_end].to_vec()
}

fn serve_ollama_once(listener: TcpListener, status: &str, response_body: Value) -> Value {
    let (mut stream, _) = listener.accept().expect("accept Ollama request");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("set server timeout");
    let body = read_request_body(&mut stream);
    let response_body = serde_json::to_vec(&response_body).expect("serialize fake response");
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response_body.len()
    )
    .expect("write HTTP response headers");
    stream
        .write_all(&response_body)
        .expect("write HTTP response body");
    serde_json::from_slice(&body).expect("parse Ollama chat request")
}

#[test]
fn refine_sends_local_chat_request_and_saves_separate_draft() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "text-to-speech-ollama-refine-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&directory).expect("create test directory");
    let input = directory.join("original.txt");
    let output = directory.join("draft.txt");
    fs::write(&input, "原始演讲稿。").expect("write input text");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake Ollama");
    let address = listener.local_addr().expect("read fake Ollama address");
    let server = thread::spawn(move || {
        serve_ollama_once(
            listener,
            "200 OK",
            json!({
                "message": {
                    "role": "assistant",
                    "content": "整理后的演讲稿。"
                },
                "done": true
            }),
        )
    });
    let result = Command::new(env!("CARGO_BIN_EXE_text-to-speech"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "refine",
            "--input",
            input.to_str().expect("UTF-8 input path"),
            "--output",
            output.to_str().expect("UTF-8 output path"),
            "--model",
            "test-model",
            "--ollama-url",
            &format!("http://{address}"),
        ])
        .output()
        .expect("run refine command");
    let request = server.join().expect("join fake Ollama server");

    assert!(
        result.status.success(),
        "refine failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        fs::read_to_string(&input).expect("read original"),
        "原始演讲稿。"
    );
    assert_eq!(
        fs::read_to_string(&output).expect("read refined draft"),
        "整理后的演讲稿。"
    );
    assert_eq!(request["model"], "test-model");
    assert_eq!(request["stream"], false);
    assert_eq!(request["messages"][1]["content"], "原始演讲稿。");
    assert!(
        request["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("Do not add information")
    );

    fs::remove_dir_all(directory).expect("remove test directory");
}

#[test]
fn refine_surfaces_ollama_errors_without_overwriting_existing_draft() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "text-to-speech-ollama-error-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&directory).expect("create test directory");
    let input = directory.join("original.txt");
    let output = directory.join("draft.txt");
    fs::write(&input, "原始演讲稿。").expect("write input text");
    fs::write(&output, "existing draft").expect("write existing draft");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake Ollama");
    let address = listener.local_addr().expect("read fake Ollama address");
    let server = thread::spawn(move || {
        serve_ollama_once(
            listener,
            "500 Internal Server Error",
            json!({"error": "model not found"}),
        )
    });
    let result = Command::new(env!("CARGO_BIN_EXE_text-to-speech"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "refine",
            "--input",
            input.to_str().expect("UTF-8 input path"),
            "--output",
            output.to_str().expect("UTF-8 output path"),
            "--model",
            "missing-model",
            "--ollama-url",
            &format!("http://{address}"),
        ])
        .output()
        .expect("run refine command");
    let _request = server.join().expect("join fake Ollama server");

    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("model not found"));
    assert_eq!(
        fs::read_to_string(&output).expect("read existing draft"),
        "existing draft"
    );

    fs::remove_dir_all(directory).expect("remove test directory");
}
