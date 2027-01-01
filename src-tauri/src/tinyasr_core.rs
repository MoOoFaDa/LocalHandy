//! Shared TinyASR model loading and batch transcription core.
//!
//! This file is included directly by the app and the standalone CI smoke crate.
//! Keep it independent of Tauri, HTTP clients, and app-specific state.

use anyhow::{anyhow, Context, Result};
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub struct TinyAsrCore {
    models: tinyasr::Models,
    languages: Vec<String>,
}

impl TinyAsrCore {
    /// Load either a `.tzf` or `.tzf.gz` ASR file with an uncompressed Silero
    /// VAD ONNX file. The ASR bytes are temporary; the imported model is not
    /// modified and is not retained through an open file handle.
    pub fn load(model_path: &Path, vad_path: &Path) -> Result<Self> {
        validate_import(model_path)?;
        let asr_bytes = read_asr_bytes(model_path)?;
        let vad_bytes = std::fs::read(vad_path)
            .with_context(|| format!("reading TinyASR VAD model '{}'", vad_path.display()))?;
        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr_bytes,
            vad: &vad_bytes,
        })
        .map_err(|error| {
            anyhow!(
                "TinyASR could not load ASR model '{}' with VAD '{}': {}",
                model_path.display(),
                vad_path.display(),
                error
            )
        })?;
        models.set_threads(
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .min(4),
        );
        let languages = models
            .langs()
            .into_iter()
            .map(|language| language.to_string())
            .collect();
        Ok(Self { models, languages })
    }

    pub fn languages(&self) -> &[String] {
        &self.languages
    }

    /// Transcribe 16 kHz mono float PCM with TinyASR's finished-recording,
    /// full-context decoder.
    pub fn transcribe_pcm(&self, pcm: &[f32], language: &str) -> Result<String> {
        let mut transcription = tinyasr::Transcription::new(
            &self.models,
            language,
            tinyasr::DEFAULT_BEAM,
        )
        .map_err(|error| anyhow!("TinyASR cannot transcribe language '{}': {}", language, error))?;
        transcription.push(pcm);
        transcription.finish();

        let mut text = String::new();
        for words in transcription {
            for word in words {
                if !word.join && !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(&word.text);
            }
        }
        Ok(text)
    }
}

pub fn is_tinyasr_model_name(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.ends_with(".tzf") || lower.ends_with(".tzf.gz")
}

/// Check a local import before it is copied into Handy's model directory.
pub fn validate_import(path: &Path) -> Result<()> {
    if !is_tinyasr_model_name(
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default(),
    ) {
        return Err(anyhow!("TinyASR imports must end in .tzf or .tzf.gz"));
    }
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut magic = [0u8; 4];
    if path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .ends_with(".tzf.gz")
    {
        GzDecoder::new(file)
            .read_exact(&mut magic)
            .with_context(|| format!("reading compressed TinyASR model {}", path.display()))?;
    } else {
        let mut file = file;
        file.read_exact(&mut magic)
            .with_context(|| format!("reading TinyASR model {}", path.display()))?;
    }
    if !is_tzf_magic(&magic) {
        return Err(anyhow!(
            "{} does not contain a supported TinyASR TZF model (TZF1–TZF7)",
            path.display()
        ));
    }
    Ok(())
}

fn is_tzf_magic(magic: &[u8; 4]) -> bool {
    matches!(magic, b"TZF1" | b"TZF2" | b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7")
}

fn read_asr_bytes(model_path: &Path) -> Result<Vec<u8>> {
    let input = File::open(model_path)
        .with_context(|| format!("opening TinyASR model {}", model_path.display()))?;
    let compressed = model_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .ends_with(".tzf.gz");
    let mut bytes = Vec::new();
    if compressed {
        GzDecoder::new(input)
            .read_to_end(&mut bytes)
            .with_context(|| format!("decompressing TinyASR model {}", model_path.display()))?;
    } else {
        let mut input = input;
        input
            .read_to_end(&mut bytes)
            .with_context(|| format!("reading TinyASR model {}", model_path.display()))?;
    }
    if bytes.len() < 4 {
        return Err(anyhow!("TinyASR model '{}' is truncated", model_path.display()));
    }
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&bytes[..4]);
    if !is_tzf_magic(&magic) {
        return Err(anyhow!(
            "{} does not contain a supported TinyASR TZF model (TZF1–TZF7)",
            model_path.display()
        ));
    }
    Ok(bytes)
}
