// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! TinyASR: the light Persian and English recognizer, carried in the app.
//!
//! VoxaLocal's TinyASR Zipformer2 model (`en-fa`, about 60 million
//! parameters) and Silero VAD are compiled into the build gzipped, so
//! there is nothing to download: about 32 MB in the binary. It hears
//! Persian, English, or whichever of the two each sentence is in.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use concat_core::Halt;

use crate::JobStage;
use crate::transcribe::{Segment, TranscribeRequest};
use crate::words::{Layout, Word, captions};

/// The model id in the settings and captions lists.
pub const ID: &str = "tinyasr-en-fa";
/// The name the model row shows.
pub const LABEL: &str = "TinyASR (Persian & English)";
/// One line on what the model is.
pub const BLURB: &str =
    "Lightweight and built in: no download, quick on the phone; Persian and English.";

/// `assets/tinyasr/en-fa.tzf.gz`: the Persian/English recognizer.
const ASR_GZ: &[u8] = include_bytes!("../assets/tinyasr/en-fa.tzf.gz");
/// `assets/tinyasr/silero_vad.onnx.gz`: the voice-activity model beside it.
const VAD_GZ: &[u8] = include_bytes!("../assets/tinyasr/silero_vad.onnx.gz");

/// Beam width the full-context pass decodes with (VoxaLocal's BEAM).
const BEAM: usize = 4;

/// Seconds of sound a decoding pass at most runs over: TinyASR cuts its
/// pieces at 20 s, which is what the progress bar counts.
const PIECE_SECONDS: f32 = 20.0;

/// The model kept loaded between runs: loading parses about 60 MB of
/// weights, which is the slow part of a short clip.
static LOADED: OnceLock<Mutex<Option<tinyasr::Models>>> = OnceLock::new();

fn gunzip(bytes: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_end(&mut out)
        .map_err(|error| format!("{name}: {error}"))?;
    Ok(out)
}

/// The loaded model, loading it (and decompressing the embedded copy)
/// first when there is none yet.
fn models(threads: usize) -> Result<&'static Mutex<Option<tinyasr::Models>>, String> {
    let lock = LOADED.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| "TinyASR model lock is poisoned".to_owned())?;
    if guard.is_none() {
        let asr = gunzip(ASR_GZ, "en-fa.tzf.gz")?;
        let vad = gunzip(VAD_GZ, "silero_vad.onnx.gz")?;
        let mut loaded = tinyasr::Models::load(tinyasr::Files {
            asr: &asr,
            vad: &vad,
        })
        .map_err(|error| format!("TinyASR model could not be loaded: {error}"))?;
        if threads > 1 {
            loaded.set_threads(threads);
        }
        *guard = Some(loaded);
    }
    drop(guard);
    Ok(lock)
}

/// Transcribes one clip's window with TinyASR. Blocks for the whole run:
/// call it on a worker. Timestamps come back relative to the window, the
/// same as the whisper engine's.
pub fn run(
    request: &TranscribeRequest,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(JobStage),
) -> Result<Vec<Segment>, Halt> {
    if request.window.is_nan() || request.window <= 0.0 {
        return Err("nothing to transcribe: the clip covers no time".into());
    }
    let asked = request.language.as_deref().map(str::trim).unwrap_or_default();
    let langs: &[&str] = match asked.to_ascii_lowercase().as_str() {
        "" | "auto" => &["fa", "en"],
        "fa" => &["fa"],
        "en" => &["en"],
        other => {
            return Err(format!("TinyASR hears Persian and English, not {other:?}").into());
        }
    };

    progress(JobStage::Reading);
    let samples = crate::transcribe::read_16k(
        &request.path,
        request.source_start,
        Some(request.window),
        request.audio_stream,
    )?;
    if samples.is_empty() {
        return Err("nothing to transcribe: the clip has no audio".into());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(Halt::Cancelled);
    }

    progress(JobStage::Loading);
    let threads = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .clamp(1, 4);
    let lock = models(threads)?;
    let guard = lock
        .lock()
        .map_err(|_| "TinyASR model lock is poisoned".to_owned())?;
    let model = guard
        .as_ref()
        .ok_or_else(|| "TinyASR model is not loaded".to_owned())?;

    let total = samples.len() as f32 / 16_000.0;
    let mut words: Vec<tinyasr::Word> = Vec::new();
    let mut pieces = tinyasr::Transcription::new(model, &samples, langs, BEAM);
    while let Some(piece) = pieces.next() {
        if cancel.load(Ordering::Relaxed) {
            return Err(Halt::Cancelled);
        }
        words.extend(piece);
        let done = (pieces.position() / total.max(f32::EPSILON)).clamp(0.0, 0.95);
        let next = (done + PIECE_SECONDS / total.max(PIECE_SECONDS)).min(1.0);
        progress(JobStage::Working { done, next });
        if cancel.load(Ordering::Relaxed) {
            return Err(Halt::Cancelled);
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(Halt::Cancelled);
    }
    progress(JobStage::Working {
        done: 1.0,
        next: 1.0,
    });
    drop(guard);

    let words: Vec<Word> = merged(&words);
    Ok(captions(&words, Layout::default()))
}

/// TinyASR's timed words as the caption layout's: a word flagged `join` is
/// written on to the word before it, without a space (punctuation TinyASR
/// splits off), and its time stretches to cover both.
fn merged(heard: &[tinyasr::Word]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    for word in heard {
        let start = f64::from(word.start);
        let end = f64::from(word.end.max(word.start));
        if word.join {
            if let Some(last) = out.last_mut() {
                last.text.push_str(&word.text);
                last.end = last.end.max(end);
                continue;
            }
        }
        if word.text.trim().is_empty() {
            continue;
        }
        out.push(Word {
            start,
            end,
            text: word.text.clone(),
            confidence: 1.0,
            keyword: false,
        });
    }
    out
}
