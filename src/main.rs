use std::error::Error;
use std::fs;
use std::io;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use reqwest::blocking::Client;
use reqwest::header::CONTENT_TYPE;
use serde_json::json;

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
    /// Text to synthesize.
    #[arg(long)]
    text: String,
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
    if args.output.exists() && args.output.canonicalize()? == input_path {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Output must be different from the input file; the original is preserved.",
        )
        .into());
    }

    let original_text = fs::read_to_string(&input_path)?;
    if original_text.trim().is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Input text is empty").into());
    }

    let endpoint = ollama_chat_endpoint(&args.ollama_url)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(10 * 60))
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
            io::Error::new(
                io::ErrorKind::ConnectionRefused,
                format!(
                    "Cannot connect to local Ollama at {}. Ensure Ollama is running and the requested model is available. ({error})",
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

    fs::write(&args.output, refined_text)?;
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
    let reference_audio = validate_synthesis(&args.synthesis)?;
    let base_url = format!("http://127.0.0.1:{}", args.port);
    let client = Client::builder()
        .timeout(Duration::from_secs(30 * 60))
        .build()?;

    let health_url = format!("{base_url}/health");
    let health_response = client
        .get(&health_url)
        .timeout(Duration::from_secs(3))
        .send()
        .map_err(|error| {
            io::Error::new(
                io::ErrorKind::ConnectionRefused,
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

    let request = synthesis_request(&args.synthesis, reference_audio);
    let response = client
        .post(format!("{base_url}/synthesize"))
        .header(CONTENT_TYPE, "application/json")
        .json(&request)
        .send()?;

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

    let sample_rate = response
        .headers()
        .get("x-sample-rate")
        .ok_or_else(|| io::Error::other("Qwen worker response has no sample rate"))?
        .to_str()?
        .to_owned();
    let audio = response.bytes()?;
    validate_wav(&audio)?;

    if let Some(parent) = args.synthesis.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    fs::write(&args.synthesis.output, audio)?;
    println!(
        "Wrote {} (sample rate: {sample_rate} Hz)",
        args.synthesis.output.display()
    );

    Ok(())
}

fn generate(args: GenerateArgs) -> Result<(), Box<dyn Error>> {
    let reference_audio = validate_synthesis(&args.synthesis)?;
    if !args.worker_script.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Worker script not found: {}", args.worker_script.display()),
        )
        .into());
    }

    if let Some(parent) = args.synthesis.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let request = synthesis_request(&args.synthesis, reference_audio);
    let request_bytes = serde_json::to_vec(&request)?;
    let mut child = Command::new(&args.python)
        .arg(&args.worker_script)
        .arg("--model")
        .arg(&args.model)
        .arg("--device")
        .arg(&args.device)
        .arg("--once-output")
        .arg(&args.synthesis.output)
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;

    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(io::Error::other("Could not open Python worker stdin").into());
    };
    let write_result = stdin.write_all(&request_bytes);
    drop(stdin);
    if let Err(error) = write_result {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error.into());
    }

    let status = child.wait()?;
    if !status.success() {
        return Err(
            io::Error::other(format!("One-shot Qwen worker exited with status {status}")).into(),
        );
    }

    let audio = fs::read(&args.synthesis.output)?;
    validate_wav(&audio)?;
    println!("Wrote {}", args.synthesis.output.display());
    Ok(())
}

fn validate_synthesis(args: &SynthesisArgs) -> Result<PathBuf, Box<dyn Error>> {
    if args.text.trim().is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--text cannot be empty").into());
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
    Ok(reference_audio)
}

fn synthesis_request(args: &SynthesisArgs, reference_audio: PathBuf) -> serde_json::Value {
    json!({
        "text": args.text,
        "language": args.language,
        "ref_audio": reference_audio,
        "ref_text": args.ref_text,
    })
}

fn validate_wav(audio: &[u8]) -> Result<(), Box<dyn Error>> {
    if audio.len() < 12 || &audio[..4] != b"RIFF" || &audio[8..12] != b"WAVE" {
        return Err(io::Error::other("Worker returned an invalid WAV file").into());
    }
    Ok(())
}
