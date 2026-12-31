// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer and Concat contributors

//! The VoxaLocal engine of the captions sheet.
//!
//! The sheet's first engine is whisper.cpp; the second is Gemini, over the
//! network. This third one is VoxaLocal's TinyASR, in-process, through
//! `concat_voxa`: Persian and English captions from the models VoxaLocal
//! unpacked on this machine, with nothing leaving the computer. All it
//! keeps between runs is the language row and the cancel flag of the run
//! under way; the run itself is laid out like the Gemini one.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// The VoxaLocal half of the sheet's state.
#[derive(Default)]
pub struct VoxaState {
    /// Row in `concat_voxa::LANGUAGES`: Persian, English, or both.
    pub language: usize,
    /// Set to stop the run in progress.
    pub cancel: Option<Arc<AtomicBool>>,
}

/// Where Concat looks for a hand-placed copy of the VoxaLocal models: a
/// `voxa-models` folder beside the other downloaded models.
pub fn model_dirs(data: &Path) -> Vec<PathBuf> {
    vec![data.join("voxa-models")]
}

/// Whether TinyASR can run on this machine: either the models are embedded
/// in this build (`bundled-models`, the phone) or a copy can be found on disk.
pub fn ready(data: &Path) -> bool {
    concat_voxa::BUNDLED || concat_voxa::find_models(&model_dirs(data)).is_some()
}
