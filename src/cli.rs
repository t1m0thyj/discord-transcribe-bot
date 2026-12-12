use std::fs::OpenOptions;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};

use anyhow::Context as _;

use crate::ai::AiClient;
use crate::asr::{resolve_model_dir, validate_model_layout};
use crate::config::{self, AppConfig};

const ENV_TEMPLATE: &str = include_str!("../.env.example");
const CONFIG_TEMPLATE: &str = include_str!("../config.example.toml");

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Command {
    Run,
    Init,
    Doctor,
    Download { repo_id: String },
    Help,
}

pub(crate) fn command_from_env() -> anyhow::Result<Command> {
    parse_command(std::env::args().skip(1))
}

fn parse_command(arguments: impl IntoIterator<Item = String>) -> anyhow::Result<Command> {
    let arguments: Vec<_> = arguments.into_iter().collect();
    match arguments.as_slice() {
        [] => Ok(Command::Run),
        [command] if command == "init" => Ok(Command::Init),
        [command] if command == "doctor" => Ok(Command::Doctor),
        [command, repo_id] if command == "download" => Ok(Command::Download {
            repo_id: repo_id.clone(),
        }),
        [command] if command == "--help" || command == "-h" || command == "help" => {
            println!("Usage: transcribe-bot [init|doctor|download <owner/repo>]");
            Ok(Command::Help)
        }
        _ => anyhow::bail!("usage: transcribe-bot [init|doctor|download <owner/repo>]"),
    }
}

pub(crate) fn initialize_current_directory() -> anyhow::Result<()> {
    let config_path = config::resolve_config_path();
    let env_path = PathBuf::from(".env");
    let config_created = write_template_if_missing(&config_path, CONFIG_TEMPLATE)?;
    let env_created = write_template_if_missing(&env_path, ENV_TEMPLATE)?;

    if config_created {
        println!("Created {}.", config_path.display());
    } else {
        println!("Kept existing {}.", config_path.display());
    }
    if env_created {
        println!("Created {}.", env_path.display());
    } else {
        println!("Kept existing {}.", env_path.display());
    }

    println!("\nNext steps:");
    println!("1. Set DISCORD_TOKEN in .env.");
    println!(
        "2. Configure Gemini, OpenRouter, or an OpenAI-compatible API in {}.",
        config_path.display()
    );
    println!("3. Set [asr].model_dir and download that ASR model.");
    println!("4. Run transcribe-bot doctor, then transcribe-bot.");
    Ok(())
}

fn write_template_if_missing(path: &Path, template: &str) -> anyhow::Result<bool> {
    match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(mut file) => {
            file.write_all(template.as_bytes())
                .with_context(|| format!("failed to write {}", path.display()))?;
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error).with_context(|| format!("failed to create {}", path.display())),
    }
}

pub(crate) fn download_model(repo_id: &str) -> anyhow::Result<()> {
    let (_, repository) = parse_repo_id(repo_id)?;
    let destination = model_destination(&repository);
    let hf = find_hf_cli_in_path().ok_or_else(|| {
        println!("Hugging Face CLI: missing from PATH");
        println!("Install it with: python -m pip install --upgrade \"huggingface_hub[cli]\"");
        anyhow::anyhow!("Hugging Face CLI is required to download models")
    })?;

    println!("Hugging Face CLI: {}", hf.display());
    let info = hf_model_info(&hf, repo_id).context("checking Hugging Face model")?;
    println!("{}", info.trim_end());

    let skipped = match repository_files(&info) {
        Some(files) => redundant_full_precision_files(&files),
        None => {
            println!("\nCould not read the repository file list; downloading every file.");
            Vec::new()
        }
    };
    if !skipped.is_empty() {
        println!(
            "\nSkipping full-precision files that have int8 versions: {}",
            skipped.join(", ")
        );
    }

    println!("\nDownload {repo_id} to {}? [Y/n]", destination.display());
    if !confirm_download()? {
        println!("Download cancelled.");
        return Ok(());
    }

    let mut arguments = vec![
        "download".to_string(),
        repo_id.to_string(),
        "--local-dir".to_string(),
        destination.to_string_lossy().into_owned(),
    ];
    arguments.extend(skipped.iter().map(|file| format!("--exclude={file}")));
    run_hf(&hf, arguments.iter().map(String::as_str)).context("downloading Hugging Face model")?;
    check_downloaded_model(&destination)?;
    println!("\nAdd this to the [asr] section of config.toml:");
    println!("model_dir = \"models/{repository}\"");
    println!("\nSome models need other [asr] settings; see Suggested Models in USAGE.md.");

    Ok(())
}

fn hf_model_info(hf: &Path, repo_id: &str) -> anyhow::Result<String> {
    let output = ProcessCommand::new(hf)
        .args(["models", "info", repo_id])
        .stderr(Stdio::inherit())
        .output()
        .with_context(|| format!("failed to start {}", hf.display()))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        anyhow::bail!("Hugging Face CLI exited with {}", output.status)
    }
}

fn repository_files(info: &str) -> Option<Vec<String>> {
    let info: serde_json::Value = serde_json::from_str(info).ok()?;
    info.get("siblings")?
        .as_array()?
        .iter()
        .map(|file| Some(file.get("rfilename")?.as_str()?.to_string()))
        .collect()
}

/// Model loading prefers int8 files, so their full-precision counterparts are never used.
fn redundant_full_precision_files(files: &[String]) -> Vec<String> {
    files
        .iter()
        .filter(|file| {
            file.strip_suffix(".onnx")
                .or_else(|| file.strip_suffix(".weights"))
                .is_some_and(|stem| files.contains(&format!("{stem}.int8.onnx")))
        })
        .cloned()
        .collect()
}

fn run_hf<'a>(hf: &Path, arguments: impl IntoIterator<Item = &'a str>) -> anyhow::Result<()> {
    let status = ProcessCommand::new(hf)
        .args(arguments)
        .status()
        .with_context(|| format!("failed to start {}", hf.display()))?;
    if status.success() {
        Ok(())
    } else {
        anyhow::bail!("Hugging Face CLI exited with {status}")
    }
}

fn confirm_download() -> anyhow::Result<bool> {
    print!("> ");
    io::stdout().flush().context("flushing download prompt")?;
    let mut answer = String::new();
    io::stdin()
        .read_line(&mut answer)
        .context("reading download confirmation")?;
    Ok(is_download_confirmation(&answer))
}

fn is_download_confirmation(answer: &str) -> bool {
    !matches!(answer.trim().to_ascii_lowercase().as_str(), "n" | "no")
}

fn check_downloaded_model(destination: &Path) -> anyhow::Result<()> {
    println!("\nLocal model: {}", destination.display());
    if !destination.is_dir() {
        anyhow::bail!("download did not create the model directory")
    }

    match validate_model_layout(destination, None) {
        Ok(family) => {
            println!("ok: detected {family} model");
            Ok(())
        }
        Err(error) => Err(error).context("downloaded model layout is not recognized"),
    }
}

fn find_hf_cli_in_path() -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| find_hf_cli_in_paths(std::env::split_paths(&paths)))
}

fn find_hf_cli_in_paths(paths: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    let executable_names: &[&str] = if cfg!(windows) { &["hf.exe"] } else { &["hf"] };
    paths.into_iter().find_map(|directory| {
        executable_names
            .iter()
            .map(|name| directory.join(name))
            .find(|path| path.is_file())
    })
}

fn parse_repo_id(repo_id: &str) -> anyhow::Result<(String, String)> {
    let mut components = repo_id.split('/');
    let owner = components.next().unwrap_or_default();
    let repository = components.next().unwrap_or_default();

    if components.next().is_some() || !is_safe_component(owner) || !is_safe_component(repository) {
        anyhow::bail!("model repository must be in owner/repo form")
    }

    Ok((owner.to_string(), repository.to_string()))
}

fn is_safe_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.chars().any(|character| {
            character.is_control()
                || matches!(character, '<' | '>' | ':' | '"' | '\\' | '|' | '?' | '*')
        })
}

fn model_destination(repository: &str) -> PathBuf {
    PathBuf::from("models").join(repository)
}

pub(crate) async fn run_doctor() -> anyhow::Result<()> {
    let mut failures = Vec::new();
    let config_path = config::resolve_config_path();
    check(
        config_path.is_file(),
        format!("configuration: {}", config_path.display()),
        &mut failures,
    );

    let cfg = match AppConfig::from_env() {
        Ok(cfg) => {
            println!("ok: configuration values are valid");
            Some(cfg)
        }
        Err(error) => {
            println!("error: configuration values are invalid: {error:#}");
            failures.push("configuration values".to_string());
            None
        }
    };

    if let Some(cfg) = cfg {
        check_model(&cfg, &mut failures);
        check_ai_provider(&cfg, &mut failures).await;
    }

    if failures.is_empty() {
        println!("\nDoctor found no problems.");
        Ok(())
    } else {
        anyhow::bail!("doctor found problems: {}", failures.join(", "))
    }
}

fn check_model(cfg: &AppConfig, failures: &mut Vec<String>) {
    let path = match resolve_model_dir(&cfg.asr.model_dir) {
        Ok(path) => path,
        Err(error) => {
            println!("error: ASR model path: {error:#}");
            failures.push("ASR model path".to_string());
            return;
        }
    };
    if !path.is_dir() {
        println!(
            "error: ASR model directory does not exist: {}",
            path.display()
        );
        failures.push("ASR model directory".to_string());
        return;
    }

    match validate_model_layout(&path, cfg.asr.model_family.as_deref()) {
        Ok(family) => println!("ok: ASR model: {family} ({})", path.display()),
        Err(error) => {
            println!("error: ASR model layout: {error:#}");
            failures.push("ASR model layout".to_string());
        }
    }
}

async fn check_ai_provider(cfg: &AppConfig, failures: &mut Vec<String>) {
    let authentication = if cfg.ai.provider.api_key.is_some() {
        "with an API key"
    } else {
        "without an API key"
    };
    let client = match AiClient::new(cfg.ai.provider.clone(), cfg.ai.request_timeout) {
        Ok(client) => client,
        Err(error) => {
            println!("error: OpenAI-compatible API client: {error:#}");
            failures.push("AI API client".to_string());
            return;
        }
    };

    match client.check_model_available().await {
        Ok(()) => println!(
            "ok: OpenAI-compatible API model {} is listed at {} {authentication}",
            cfg.ai.provider.model, cfg.ai.provider.base_url
        ),
        Err(error) => {
            println!("error: OpenAI-compatible API model check: {error:#}");
            println!(
                "note: doctor checks GET /models; a non-standard server may still support chat completions"
            );
            failures.push("AI API model".to_string());
        }
    }
}

fn check(condition: bool, label: String, failures: &mut Vec<String>) {
    if condition {
        println!("ok: {label}");
    } else {
        println!("error: missing {label}");
        failures.push(label);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{
        find_hf_cli_in_paths, is_download_confirmation, model_destination, parse_command,
        parse_repo_id, redundant_full_precision_files, repository_files, write_template_if_missing,
        Command,
    };

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let unique = format!(
                "transcribe-bot-cli-{name}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("valid clock")
                    .as_nanos()
            );
            let path = std::env::temp_dir().join(unique);
            fs::create_dir_all(&path).expect("create temp directory");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn parser_recognizes_operational_commands() {
        assert_eq!(parse_command(Vec::<String>::new()).unwrap(), Command::Run);
        assert_eq!(
            parse_command(vec!["init".to_string()]).unwrap(),
            Command::Init
        );
        assert_eq!(
            parse_command(vec!["doctor".to_string()]).unwrap(),
            Command::Doctor
        );
        assert_eq!(
            parse_command(vec![
                "download".to_string(),
                "sherpa-onnx/sherpa-onnx-moonshine-base-en-int8".to_string(),
            ])
            .unwrap(),
            Command::Download {
                repo_id: "sherpa-onnx/sherpa-onnx-moonshine-base-en-int8".to_string(),
            }
        );
        assert_eq!(
            parse_command(vec!["--help".to_string()]).unwrap(),
            Command::Help
        );
        assert!(parse_command(vec!["unknown".to_string()]).is_err());
    }

    #[test]
    fn template_writer_creates_once_without_overwriting() {
        let directory = TempDir::new("template");
        let path = directory.0.join("config.toml");

        assert!(write_template_if_missing(&path, "first").unwrap());
        assert_eq!(fs::read_to_string(&path).unwrap(), "first");
        assert!(!write_template_if_missing(&path, "second").unwrap());
        assert_eq!(fs::read_to_string(&path).unwrap(), "first");
    }

    #[test]
    fn repository_id_requires_two_safe_components() {
        let (owner, repository) =
            parse_repo_id("sherpa-onnx/sherpa-onnx-moonshine-base-en-int8").unwrap();
        assert_eq!(owner, "sherpa-onnx");
        assert_eq!(repository, "sherpa-onnx-moonshine-base-en-int8");
        assert_eq!(
            model_destination(&repository),
            PathBuf::from("models").join("sherpa-onnx-moonshine-base-en-int8")
        );
        for invalid in [
            "",
            "model",
            "/model",
            "owner/",
            "a/b/c",
            "../model",
            "owner/model\\name",
        ] {
            assert!(
                parse_repo_id(invalid).is_err(),
                "{invalid} should be rejected"
            );
        }
    }

    #[test]
    fn finds_hf_cli_on_a_supplied_path() {
        let directory = TempDir::new("hf-cli");
        let name = if cfg!(windows) { "hf.exe" } else { "hf" };
        let executable = directory.0.join(name);
        fs::write(&executable, "").unwrap();

        assert_eq!(
            find_hf_cli_in_paths(vec![directory.0.clone()]),
            Some(executable)
        );
    }

    #[test]
    fn download_skips_only_full_precision_files_with_int8_versions() {
        let info = r#"{"siblings": [
            {"rfilename": "encoder.int8.onnx"},
            {"rfilename": "encoder.onnx"},
            {"rfilename": "encoder.weights"},
            {"rfilename": "preprocess.onnx"},
            {"rfilename": "tokens.txt"}
        ]}"#;
        assert_eq!(
            redundant_full_precision_files(&repository_files(info).unwrap()),
            ["encoder.onnx", "encoder.weights"]
        );

        let full_precision_only = ["encoder.onnx", "encoder.weights"].map(String::from);
        assert!(redundant_full_precision_files(&full_precision_only).is_empty());
        assert_eq!(repository_files("not JSON"), None);
    }

    #[test]
    fn download_confirmation_defaults_to_yes() {
        assert!(is_download_confirmation("y"));
        assert!(is_download_confirmation(" YES\n"));
        assert!(is_download_confirmation(""));
        assert!(is_download_confirmation("unexpected input"));
        assert!(!is_download_confirmation("no"));
        assert!(!is_download_confirmation("N"));
    }
}
