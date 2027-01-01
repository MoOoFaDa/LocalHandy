use localhandy_tinyasr_smoke::tinyasr_core::TinyAsrCore;
use std::path::PathBuf;

const MAX_WER: f64 = 0.50;

#[test]
fn pinned_tinyasr_models_load_and_transcribe_persian_fleurs_audio() {
    let root = PathBuf::from(
        std::env::var_os("TINYASR_CI_DATA_DIR")
            .expect("TINYASR_CI_DATA_DIR must point to the CI-downloaded smoke assets"),
    );
    let models = root.join("models");
    let audio = root.join("audio");
    let vad = models.join("silero_vad.onnx");

    let cases = [
        (
            "en-fa.tzf",
            "en-fa-persian.wav",
            "دین اصلی مردم مولداوی مسیحیت ارتدکس است",
        ),
        (
            "fa.tzf",
            "fa-persian.wav",
            "برایم معنی نداشت مسلماً عادلانه نبود",
        ),
    ];

    for (model_file, clip_file, reference) in cases {
        let model_path = models.join(model_file);
        let clip_path = audio.join(clip_file);
        let engine = TinyAsrCore::load(&model_path, &vad)
            .unwrap_or_else(|error| panic!("TinyASR failed to load '{}': {error:#}", model_path.display()));
        assert!(
            engine.languages().iter().any(|language| language == "fa"),
            "TinyASR model '{}' loaded but does not advertise Persian (fa): {:?}",
            model_path.display(),
            engine.languages()
        );

        let mut reader = hound::WavReader::open(&clip_path)
            .unwrap_or_else(|error| panic!("Could not open pinned FLEURS clip '{}': {error}", clip_path.display()));
        let spec = reader.spec();
        assert_eq!(spec.channels, 1, "FLEURS smoke audio must be mono");
        assert_eq!(spec.sample_rate, 16_000, "FLEURS smoke audio must be 16 kHz");
        let pcm = match spec.sample_format {
            hound::SampleFormat::Int if spec.bits_per_sample <= 16 => {
                let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
                reader
                    .samples::<i16>()
                    .map(|sample| sample.map(|value| value as f32 / scale))
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap_or_else(|error| panic!("Could not decode FLEURS PCM: {error}"))
            }
            hound::SampleFormat::Int => {
                let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
                reader
                    .samples::<i32>()
                    .map(|sample| sample.map(|value| value as f32 / scale))
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap_or_else(|error| panic!("Could not decode FLEURS PCM: {error}"))
            }
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|error| panic!("Could not decode FLEURS PCM: {error}")),
        };
        assert!(!pcm.is_empty(), "Pinned FLEURS clip '{}' is empty", clip_path.display());

        let output = engine
            .transcribe_pcm(&pcm, "fa")
            .unwrap_or_else(|error| panic!("TinyASR failed to transcribe '{}': {error:#}", clip_path.display()));
        let wer = word_error_rate(reference, &output);
        println!(
            "TinyASR/FLEURS {}\nReference: {}\nOutput:    {}\nNormalized WER: {:.3} (maximum {:.2})",
            model_file, reference, output, wer, MAX_WER
        );
        assert!(
            wer <= MAX_WER,
            "TinyASR '{}' transcription exceeded the lenient FLEURS WER threshold: {:.3} > {:.2}; reference='{}'; output='{}'",
            model_file,
            wer,
            MAX_WER,
            reference,
            output
        );
        drop(engine);
    }
}

fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let reference = normalized_words(reference);
    let hypothesis = normalized_words(hypothesis);
    if reference.is_empty() {
        return if hypothesis.is_empty() { 0.0 } else { 1.0 };
    }
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    for (row, reference_word) in reference.iter().enumerate() {
        let mut current = vec![row + 1; hypothesis.len() + 1];
        for (column, hypothesis_word) in hypothesis.iter().enumerate() {
            let substitution = previous[column] + usize::from(reference_word != hypothesis_word);
            let insertion = current[column] + 1;
            let deletion = previous[column + 1] + 1;
            current[column + 1] = substitution.min(insertion).min(deletion);
        }
        previous = current;
    }
    previous[hypothesis.len()] as f64 / reference.len() as f64
}

fn normalized_words(text: &str) -> Vec<String> {
    let mut normalized = String::new();
    for character in text.chars() {
        let character = match character {
            '\u{064A}' | '\u{0649}' => '\u{06CC}', // Arabic yeh/alef maksura -> Persian yeh
            '\u{0643}' => '\u{06A9}',             // Arabic kaf -> Persian kaf
            '\u{0622}' | '\u{0623}' | '\u{0625}' => '\u{0627}',
            '\u{200C}' | '\u{200D}' | '\u{0640}' => continue, // ZWNJ/ZWJ/tatweel
            '\u{0660}'..='\u{0669}' => {
                char::from_u32('0' as u32 + character as u32 - 0x0660).unwrap_or(character)
            }
            '\u{06F0}'..='\u{06F9}' => {
                char::from_u32('0' as u32 + character as u32 - 0x06F0).unwrap_or(character)
            }
            _ => character,
        };
        if is_arabic_mark(character) {
            continue;
        }
        if character.is_alphanumeric() || character.is_whitespace() {
            normalized.push(character);
        } else {
            normalized.push(' ');
        }
    }
    normalized
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn is_arabic_mark(character: char) -> bool {
    matches!(character as u32, 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED)
}
