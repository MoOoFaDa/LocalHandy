//! App-only wrapper for TinyASR's shared core and pinned VAD download.

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;

pub use crate::tinyasr_core::{is_tinyasr_model_name, validate_import};
use crate::tinyasr_core::TinyAsrCore;

const VAD_FILE: &str = "silero_vad.onnx.gz";
const VAD_SHA256: &str = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13";
// Keep this on the same immutable Hugging Face model revision used in CI.
const VAD_URL: &str = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/silero_vad.onnx.gz";

pub struct TinyAsrEngine {
    core: TinyAsrCore,
}

impl TinyAsrEngine {
    /// Load an imported model, fetching the revision-pinned TinyASR VAD file
    /// into Handy's app data only if it is not already cached.
    pub fn load_for_app(model_path: &Path, models_dir: &Path) -> Result<Self> {
        let cache_dir = models_dir.join(".tinyasr-cache");
        fs::create_dir_all(&cache_dir).context("creating TinyASR cache directory")?;
        let vad_path = ensure_vad(&cache_dir)?;
        Ok(Self {
            core: TinyAsrCore::load(model_path, &vad_path)?,
        })
    }

    pub fn languages(&self) -> &[String] {
        self.core.languages()
    }

    pub fn transcribe_pcm(&self, pcm: &[f32], language: &str) -> Result<String> {
        self.core.transcribe_pcm(pcm, language)
    }
}

fn ensure_vad(cache_dir: &Path) -> Result<PathBuf> {
    let vad_path = cache_dir.join("silero_vad.onnx");
    if vad_path.is_file() {
        return Ok(vad_path);
    }

    let cache_dir = cache_dir.to_path_buf();
    thread::Builder::new()
        .name("tinyasr-vad-download".to_string())
        .spawn(move || download_and_unpack_vad(&cache_dir))
        .context("starting TinyASR VAD download")?
        .join()
        .map_err(|_| anyhow::anyhow!("TinyASR VAD download thread panicked"))??;
    Ok(vad_path)
}

fn download_and_unpack_vad(cache_dir: &Path) -> Result<()> {
    let compressed_path = cache_dir.join(VAD_FILE);
    let compressed_partial = cache_dir.join(format!("{VAD_FILE}.partial"));
    let vad_path = cache_dir.join("silero_vad.onnx");
    let vad_partial = cache_dir.join("silero_vad.onnx.partial");

    let result = (|| -> Result<()> {
        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(600))
            .build()
            .context("creating TinyASR model download client")?;
        let response = tauri::async_runtime::block_on(async {
            client
                .get(VAD_URL)
                .send()
                .await?
                .error_for_status()?
                .bytes()
                .await
        })
        .context("downloading TinyASR Silero VAD from its pinned Hugging Face revision")?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&compressed_partial)
            .context("creating TinyASR VAD download file")?;
        file.write_all(response.as_ref())
            .context("saving TinyASR VAD download")?;
        file.flush().context("flushing TinyASR VAD download")?;
        drop(file);
        let actual_sha = sha256_file(&compressed_partial)?;
        if actual_sha != VAD_SHA256 {
            anyhow::bail!(
                "TinyASR VAD SHA-256 mismatch: expected {}, got {}",
                VAD_SHA256,
                actual_sha
            );
        }
        fs::rename(&compressed_partial, &compressed_path)
            .context("publishing verified TinyASR VAD download")?;

        let input = File::open(&compressed_path).context("opening verified TinyASR VAD gzip")?;
        let mut decoder = GzDecoder::new(input);
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&vad_partial)
            .context("creating TinyASR VAD cache file")?;
        io::copy(&mut decoder, &mut output).context("decompressing TinyASR VAD model")?;
        output.flush().context("flushing TinyASR VAD cache file")?;
        drop(output);
        fs::rename(&vad_partial, &vad_path).context("publishing TinyASR VAD model")?;
        let _ = fs::remove_file(&compressed_path);
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&compressed_partial);
        let _ = fs::remove_file(&vad_partial);
        let _ = fs::remove_file(&compressed_path);
    }
    result
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .with_context(|| format!("reading {}", path.display()))?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
