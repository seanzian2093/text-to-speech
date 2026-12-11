use std::error::Error;
use std::fs;
use std::io;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Args, Parser, Subcommand};
use reqwest::blocking::Client;
use reqwest::header::CONTENT_TYPE;
use serde_json::json;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[derive(Parser)]
#[command(version, about = "Local text-to-speech with Qwen3-TTS")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Refine text with a local Ollama model and save a reviewable draft.
    Refine(RefineArgs),
    /// Start the local Qwen3-TTS worker.
    Serve(ServeArgs),
    /// Synthesize a WAV using the running local worker.
    Synthesize(SynthesizeArgs),
    /// Load Qwen3-TTS, synthesize one WAV, then exit.
    Generate(GenerateArgs),
}

#[derive(Args)]
struct RefineArgs {
    /// Text file to refine.
    #[arg(long)]
    input: PathBuf,
    /// Ollama model name as shown by `ollama list`.
    #[arg(long)]
    model: String,
    /// Destination for the suggested revision; the input file is preserved.
    #[arg(long, default_value = "data/refined.txt")]
    output: PathBuf,
    /// Local Ollama base URL (loopback only).
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,
    /// Maximum time to wait for Ollama, in seconds.
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
}

#[derive(Args)]
struct ServeArgs {
    /// Python executable containing qwen-tts.
    #[arg(long, default_value = ".venv/bin/python")]
    python: PathBuf,
    /// Path to the Python worker script.
    #[arg(long, default_value = "scripts/qwen_tts_worker.py")]
    worker_script: PathBuf,
    /// Local model directory or Hugging Face model ID.
    #[arg(long, default_value = "./models/Qwen3-TTS-12Hz-1.7B-Base")]
    model: String,
    /// PyTorch device for inference.
    #[arg(long, default_value = "mps")]
    device: String,
    /// Local worker port.
    #[arg(long, default_value_t = 8765)]
    port: u16,
}

#[derive(Args)]
struct SynthesizeArgs {
    #[command(flatten)]
    synthesis: SynthesisArgs,
    /// Port of the local worker.
    #[arg(long, default_value_t = 8765)]
    port: u16,
}

#[derive(Args)]
struct GenerateArgs {
    #[command(flatten)]
    synthesis: SynthesisArgs,
    /// Python executable containing qwen-tts.
    #[arg(long, default_value = ".venv/bin/python")]
    python: PathBuf,
    /// Path to the Python worker script.
    #[arg(long, default_value = "scripts/qwen_tts_worker.py")]
    worker_script: PathBuf,
    /// Local model directory or Hugging Face model ID.
    #[arg(long, default_value = "./models/Qwen3-TTS-12Hz-1.7B-Base")]
    model: String,
    /// PyTorch device for inference.
    #[arg(long, default_value = "mps")]
    device: String,
}

#[derive(Args)]
struct SynthesisArgs {
    /// Text to synthesize (mutually exclusive with --text-file).
    #[arg(
        long,
        conflicts_with = "text_file",
        required_unless_present = "text_file"
    )]
    text: Option<String>,
    /// Read UTF-8 text to synthesize from a file (mutually exclusive with --text).
    #[arg(long, conflicts_with = "text", required_unless_present = "text")]
    text_file: Option<PathBuf>,
    /// Language of the generated speech.
    #[arg(long, default_value = "Chinese")]
    language: String,
    /// Reference voice recording.
    #[arg(long)]
    ref_audio: PathBuf,
    /// Exact transcript of the reference recording.
    #[arg(long)]
    ref_text: String,
    /// Destination WAV path.
    #[arg(long, default_value = "data/generated.wav")]
    output: PathBuf,
    /// Maximum total time for synthesis, in seconds.
    #[arg(long, default_value_t = 1800, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Commands::Refine(args) => refine(args),
        Commands::Serve(args) => serve(args),
        Commands::Synthesize(args) => synthesize(args),
        Commands::Generate(args) => generate(args),
    }
}

fn refine(args: RefineArgs) -> Result<(), Box<dyn Error>> {
    if args.model.trim().is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--model cannot be empty").into());
    }

    let input_path = args.input.canonicalize()?;
    if !input_path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Input is not a file: {}", input_path.display()),
        )
        .into());
    }
    ensure_distinct_output(
        &input_path,
        &args.output,
        "input file; the original is preserved",
    )?;

    let original_text = fs::read_to_string(&input_path)?;
    if original_text.trim().is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Input text is empty").into());
    }

    let endpoint = ollama_chat_endpoint(&args.ollama_url)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(args.timeout_seconds))
        .build()?;
    let response = client
        .post(endpoint)
        .json(&json!({
            "model": args.model,
            "stream": false,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful speech editor. Improve grammar, clarity, and flow for spoken delivery while preserving the original meaning, facts, names, and tone. Do not add information. Keep the text in its original language. Return only the revised text, without quotes, commentary, or markdown."
                },
                {
                    "role": "user",
                    "content": original_text
                }
            ]
        }))
        .send()
        .map_err(|error| {
            let kind = if error.is_timeout() {
                io::ErrorKind::TimedOut
            } else {
                io::ErrorKind::ConnectionRefused
            };
            io::Error::new(
                kind,
                format!(
                    "Ollama request to {} failed. Check that Ollama is running and the requested model is available. ({error})",
                    args.ollama_url
                ),
            )
        })?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text()?;
        return Err(io::Error::other(format!("Ollama returned HTTP {status}: {body}")).into());
    }

    let payload: serde_json::Value = response.json()?;
    if let Some(error) = payload.get("error").and_then(serde_json::Value::as_str) {
        return Err(io::Error::other(format!("Ollama error: {error}")).into());
    }
    let refined_text = payload
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| io::Error::other("Ollama response did not contain message.content"))?;
    if refined_text.trim().is_empty() {
        return Err(io::Error::other("Ollama returned an empty text revision").into());
    }

    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    save_bytes_atomically(&args.output, refined_text.as_bytes())?;
    println!(
        "Saved suggested revision to {}. Review it before synthesis.",
        args.output.display()
    );
    Ok(())
}

fn ollama_chat_endpoint(base_url: &str) -> Result<reqwest::Url, Box<dyn Error>> {
    let mut url = reqwest::Url::parse(base_url)?;
    let is_loopback = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "::1"));
    if url.scheme() != "http"
        || !is_loopback
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !matches!(url.path(), "" | "/")
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--ollama-url must be a plain HTTP loopback URL such as http://127.0.0.1:11434",
        )
        .into());
    }
    url.set_path("/api/chat");
    Ok(url)
}

fn serve(args: ServeArgs) -> Result<(), Box<dyn Error>> {
    if !args.worker_script.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Worker script not found: {}", args.worker_script.display()),
        )
        .into());
    }

    let status = Command::new(&args.python)
        .arg(&args.worker_script)
        .arg("--model")
        .arg(&args.model)
        .arg("--device")
        .arg(&args.device)
        .arg("--port")
        .arg(args.port.to_string())
        .status()?;

    if !status.success() {
        return Err(io::Error::other(format!("Qwen worker exited with status {status}")).into());
    }

    Ok(())
}

fn synthesize(args: SynthesizeArgs) -> Result<(), Box<dyn Error>> {
    let synthesis = validate_synthesis(&args.synthesis)?;
    let base_url = format!("http://127.0.0.1:{}", args.port);
    let client = Client::builder()
        .timeout(Duration::from_secs(args.synthesis.timeout_seconds))
        .build()?;

    let health_url = format!("{base_url}/health");
    let health_response = client
        .get(&health_url)
        .timeout(Duration::from_secs(3))
        .send()
        .map_err(|error| {
            let kind = if error.is_timeout() {
                io::ErrorKind::TimedOut
            } else {
                io::ErrorKind::ConnectionRefused
            };
            io::Error::new(
                kind,
                format!(
                    "Cannot reach the Qwen worker at {base_url}. Start it with `cargo run -- serve`. ({error})"
                ),
            )
        })?;
    if !health_response.status().is_success() {
        return Err(io::Error::other(format!(
            "Qwen worker health check failed: HTTP {}",
            health_response.status()
        ))
        .into());
    }

    let request = synthesis_request(&args.synthesis, synthesis);
    let response = client
        .post(format!("{base_url}/synthesize"))
        .header(CONTENT_TYPE, "application/json")
        .json(&request)
        .send()
        .map_err(|error| {
            let kind = if error.is_timeout() {
                io::ErrorKind::TimedOut
            } else {
                io::ErrorKind::ConnectionRefused
            };
            io::Error::new(kind, format!("Qwen synthesis request failed: {error}"))
        })?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text()?;
        return Err(io::Error::other(format!("Qwen worker returned HTTP {status}: {body}")).into());
    }

    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| io::Error::other("Qwen worker response has no content type"))?;
    if !content_type.starts_with("audio/wav") {
        return Err(io::Error::other(format!(
            "Expected audio/wav from Qwen worker, received {content_type}"
        ))
        .into());
    }

    let response_sample_rate = response
        .headers()
        .get("x-sample-rate")
        .ok_or_else(|| io::Error::other("Qwen worker response has no sample rate"))?
        .to_str()?
        .to_owned();
    let audio = response.bytes()?;
    let sample_rate = validate_wav(&audio)?;
    if response_sample_rate.parse::<u32>()? != sample_rate {
        return Err(
            io::Error::other("Worker sample-rate header does not match the WAV data").into(),
        );
    }
    save_bytes_atomically(&args.synthesis.output, &audio)?;
    println!(
        "Wrote {} (sample rate: {sample_rate} Hz)",
        args.synthesis.output.display()
    );

    Ok(())
}

fn generate(args: GenerateArgs) -> Result<(), Box<dyn Error>> {
    let synthesis = validate_synthesis(&args.synthesis)?;
    if !args.worker_script.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Worker script not found: {}", args.worker_script.display()),
        )
        .into());
    }

    let parent = args
        .synthesis
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    fs::create_dir_all(parent)?;
    let request = synthesis_request(&args.synthesis, synthesis);
    let request_bytes = serde_json::to_vec(&request)?;
    let temporary_output = temporary_output_path(&args.synthesis.output)?;

    INTERRUPTED.store(false, Ordering::SeqCst);
    ctrlc::set_handler(|| {
        INTERRUPTED.store(true, Ordering::SeqCst);
    })?;

    let mut child = Command::new(&args.python)
        .arg(&args.worker_script)
        .arg("--model")
        .arg(&args.model)
        .arg("--device")
        .arg(&args.device)
        .arg("--once-output")
        .arg(&temporary_output)
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;

    let result = (|| -> Result<(), Box<dyn Error>> {
        let Some(mut stdin) = child.stdin.take() else {
            return Err(io::Error::other("Could not open Python worker stdin").into());
        };
        stdin.write_all(&request_bytes)?;
        drop(stdin);

        let status = wait_for_child(
            &mut child,
            Duration::from_secs(args.synthesis.timeout_seconds),
        )?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "One-shot Qwen worker exited with status {status}"
            ))
            .into());
        }

        let audio = fs::read(&temporary_output)?;
        let sample_rate = validate_wav(&audio)?;
        fs::rename(&temporary_output, &args.synthesis.output)?;
        let saved_audio = fs::read(&args.synthesis.output)?;
        validate_wav(&saved_audio)?;
        println!(
            "Wrote {} (sample rate: {sample_rate} Hz)",
            args.synthesis.output.display()
        );
        Ok(())
    })();

    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_file(&temporary_output);
    }
    result
}

struct ValidatedSynthesis {
    text: String,
    reference_audio: PathBuf,
}

fn validate_synthesis(args: &SynthesisArgs) -> Result<ValidatedSynthesis, Box<dyn Error>> {
    let (text, text_source) = match (&args.text, &args.text_file) {
        (Some(text), None) => (text.clone(), None),
        (None, Some(path)) => {
            let path = path.canonicalize()?;
            if !path.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Text input is not a file: {}", path.display()),
                )
                .into());
            }
            (fs::read_to_string(&path)?, Some(path))
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Provide exactly one of --text or --text-file.",
            )
            .into());
        }
    };
    if text.trim().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Synthesis text cannot be empty.",
        )
        .into());
    }
    if args.ref_text.trim().is_empty() {
        return Err(
            io::Error::new(io::ErrorKind::InvalidInput, "--ref-text cannot be empty").into(),
        );
    }

    let reference_audio = args.ref_audio.canonicalize()?;
    if !reference_audio.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Reference audio is not a file: {}",
                reference_audio.display()
            ),
        )
        .into());
    }
    ensure_distinct_output(
        &reference_audio,
        &args.output,
        "reference audio; the source recording is preserved",
    )?;
    if let Some(text_source) = text_source {
        ensure_distinct_output(
            &text_source,
            &args.output,
            "text input; the source file is preserved",
        )?;
    }
    Ok(ValidatedSynthesis {
        text,
        reference_audio,
    })
}

fn ensure_distinct_output(
    source: &std::path::Path,
    output: &std::path::Path,
    description: &str,
) -> Result<(), Box<dyn Error>> {
    if output.exists() && output.canonicalize()? == source {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Output must not overwrite the {description}."),
        )
        .into());
    }
    Ok(())
}

fn synthesis_request(args: &SynthesisArgs, synthesis: ValidatedSynthesis) -> serde_json::Value {
    json!({
        "text": synthesis.text,
        "language": args.language,
        "ref_audio": synthesis.reference_audio,
        "ref_text": args.ref_text,
    })
}

fn wait_for_child(
    child: &mut std::process::Child,
    timeout: Duration,
) -> Result<std::process::ExitStatus, Box<dyn Error>> {
    let started = Instant::now();
    loop {
        if INTERRUPTED.load(Ordering::SeqCst) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Synthesis interrupted; the temporary output was discarded.",
            )
            .into());
        }
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        if started.elapsed() >= timeout {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "Synthesis exceeded the {} second timeout; the worker was stopped.",
                    timeout.as_secs()
                ),
            )
            .into());
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn temporary_output_path(output: &std::path::Path) -> Result<PathBuf, Box<dyn Error>> {
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let file_name = output
        .file_name()
        .ok_or_else(|| io::Error::other("Output path must include a file name"))?
        .to_string_lossy();
    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    Ok(parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        timestamp
    )))
}

fn save_bytes_atomically(output: &std::path::Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = temporary_output_path(output)?;
    let result = (|| -> Result<(), Box<dyn Error>> {
        fs::write(&temporary, bytes)?;
        let saved_bytes = fs::read(&temporary)?;
        if saved_bytes != bytes {
            return Err(io::Error::other("Saved output did not match generated content").into());
        }
        fs::rename(&temporary, output)?;
        let output_bytes = fs::read(output)?;
        if output_bytes != bytes {
            return Err(io::Error::other("Final output did not match generated content").into());
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn validate_wav(audio: &[u8]) -> Result<u32, Box<dyn Error>> {
    if audio.len() < 12 || &audio[..4] != b"RIFF" || &audio[8..12] != b"WAVE" {
        return Err(io::Error::other("Worker returned an invalid WAV file").into());
    }
    let declared_size = u32::from_le_bytes(audio[4..8].try_into()?) as usize;
    if declared_size.checked_add(8) != Some(audio.len()) {
        return Err(io::Error::other("WAV RIFF size does not match the file length").into());
    }

    let mut format = None;
    let mut data_size = None;
    let mut position = 12usize;
    while position + 8 <= audio.len() {
        let chunk_id = &audio[position..position + 4];
        let chunk_size = u32::from_le_bytes(audio[position + 4..position + 8].try_into()?) as usize;
        let chunk_start = position + 8;
        let chunk_end = chunk_start
            .checked_add(chunk_size)
            .filter(|end| *end <= audio.len())
            .ok_or_else(|| io::Error::other("WAV chunk exceeds file length"))?;

        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(io::Error::other("WAV format chunk is too short").into());
            }
            format = Some((
                u16::from_le_bytes(audio[chunk_start..chunk_start + 2].try_into()?),
                u16::from_le_bytes(audio[chunk_start + 2..chunk_start + 4].try_into()?),
                u32::from_le_bytes(audio[chunk_start + 4..chunk_start + 8].try_into()?),
                u16::from_le_bytes(audio[chunk_start + 12..chunk_start + 14].try_into()?),
                u16::from_le_bytes(audio[chunk_start + 14..chunk_start + 16].try_into()?),
            ));
        } else if chunk_id == b"data" {
            data_size = Some(chunk_size);
        }

        position = chunk_end
            .checked_add(chunk_size % 2)
            .ok_or_else(|| io::Error::other("Invalid WAV chunk padding"))?;
    }
    if position != audio.len() {
        return Err(io::Error::other("WAV has an incomplete chunk header").into());
    }

    let (encoding, channels, sample_rate, block_align, bits_per_sample) =
        format.ok_or_else(|| io::Error::other("WAV format chunk is missing"))?;
    let data_size = data_size.ok_or_else(|| io::Error::other("WAV audio data is missing"))?;
    if encoding != 1
        || channels == 0
        || sample_rate == 0
        || bits_per_sample != 16
        || channels.checked_mul(2) != Some(block_align)
        || data_size == 0
        || data_size % usize::from(block_align) != 0
    {
        return Err(io::Error::other("WAV audio format or data is invalid").into());
    }
    Ok(sample_rate)
}
