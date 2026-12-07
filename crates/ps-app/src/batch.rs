//! A series of images processed and exported into a folder with the same settings: every file
//! is opened, analysed (subject from the name, the log or the pixels), given the settings and
//! saved, one after the other in the background, with progress and a way to stop.

use crate::export_info::Shot;
use eframe::egui;
use ps_core::develop::{self, Opened};
use ps_core::equipment::Setup;
use ps_core::pipeline::Pipeline;
use ps_core::preset::AutoStrength;
use ps_core::wavelet::ScaleMode;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

/// What every image of the series gets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// The pre-processed settings, worked out for each image.
    Preprocessed,
    /// The settings of the image open now, as «Copia impostazioni» takes them
    /// (`develop::copyable`: drawn masks and strokes stay out, they belong to it).
    Current,
    /// The settings copied with «Copia impostazioni», from another image.
    Copied,
}

pub struct Job {
    pub files: Vec<PathBuf>,
    pub dir: PathBuf,
    pub extension: String,
    pub suffix: String,
    /// TIFF a 32 bit, nome WinJUPOS e osservatore, come nell'esportazione rapida.
    pub float_tiff: bool,
    pub winjupos: bool,
    pub observer: String,
    pub mode: Mode,
    pub strength: AutoStrength,
    pub scales: ScaleMode,
    pub setup: Setup,
    /// What `Current` or `Copied` apply, already through `develop::copyable`.
    pub current: Pipeline,
}

enum Step {
    Started(String),
    Done(PathBuf),
    Failed(String),
    Finished,
}

/// A series being processed.
pub struct Run {
    pub total: usize,
    pub done: usize,
    pub failed: Vec<String>,
    pub current: String,
    pub last: Option<PathBuf>,
    pub finished: bool,
    pub cancelled: bool,
    dir: PathBuf,
    rx: Receiver<Step>,
    cancel: Arc<AtomicBool>,
}

pub use ps_core::develop::free_name;

/// One image through the job's settings.
fn process(path: &Path, job: &Job, cancel: &AtomicBool) -> Result<Option<PathBuf>, String> {
    let image = ps_io::load(path).map_err(|e| e.to_string())?;
    let opened = Opened::new(path, image, &job.setup, None);
    let stop = || cancel.load(Ordering::Relaxed);
    let made = match job.mode {
        Mode::Preprocessed => develop::run(Arc::clone(&opened.image), &opened.preprocessed(job.strength, job.scales), None, &stop).map(|out| out.image),
        // As `ps-cli process --settings`: modules that make no sense for this image are left
        // off, the subject's references and the time are its own; the channels' shift is measured on it.
        Mode::Current | Mode::Copied => {
            let settings = develop::Settings::Fixed(Box::new(develop::pasted(&job.current, &opened.analysis)));
            develop::develop(&opened, &settings, None, &stop).map(|out| out.image)
        }
    };
    let Some(image) = made else { return Ok(None) };
    let Opened { capture, setup, .. } = opened;
    let shot = Shot { capture: &capture, setup: &setup, chosen_time: None, chosen_body: None, mono: image.is_mono() };
    let target = match shot.winjupos_name(&job.observer).filter(|_| job.winjupos) {
        Some(name) => free_name(&job.dir, &name, "", &job.extension),
        None => free_name(&job.dir, path.file_stem().and_then(|s| s.to_str()).unwrap_or("image"), &job.suffix, &job.extension),
    };
    let options = ps_io::SaveOptions { float_tiff: job.float_tiff, metadata: Some(shot.metadata(&job.observer)) };
    ps_io::save_with(&target, &image, &options).map_err(|e| e.to_string())?;
    Ok(Some(target))
}

impl Run {
    pub fn start(ctx: &egui::Context, job: Job) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let run = Self { total: job.files.len(), done: 0, failed: Vec::new(), current: String::new(), last: None, finished: false, cancelled: false, dir: job.dir.clone(), rx, cancel: Arc::clone(&cancel) };
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for path in &job.files {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                tx.send(Step::Started(name.clone())).ok();
                ctx.request_repaint();
                let step = match process(path, &job, &cancel) {
                    Ok(Some(target)) => Step::Done(target),
                    Ok(None) => break,
                    Err(why) => Step::Failed(format!("{name}: {why}")),
                };
                tx.send(step).ok();
                ctx.request_repaint();
            }
            tx.send(Step::Finished).ok();
            ctx.request_repaint();
        });
        run
    }

    /// Take what the thread reported since the last call.
    pub fn poll(&mut self) {
        while let Ok(step) = self.rx.try_recv() {
            match step {
                Step::Started(name) => self.current = name,
                Step::Done(path) => {
                    self.done += 1;
                    self.last = Some(path);
                }
                Step::Failed(why) => {
                    self.done += 1;
                    self.failed.push(why);
                }
                Step::Finished => {
                    self.finished = true;
                    self.cancelled = self.cancel.load(Ordering::Relaxed);
                }
            }
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disk() -> ps_core::Image {
        let side = 120;
        let plane: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f32 - 60.0, (i / side) as f32 - 60.0);
                if x.hypot(y) < 40.0 { 0.5 + 0.1 * (y * 0.4).sin() } else { 0.02 }
            })
            .collect();
        ps_core::Image::new(side, side, vec![plane.clone(), plane.iter().map(|v| v * 0.9).collect(), plane.iter().map(|v| v * 0.8).collect()], 16)
    }

    /// «Applica a…» with copied settings: every file is processed with them and saved.
    #[test]
    fn copied_settings_are_applied_to_the_chosen_files() {
        let dir = std::env::temp_dir().join(format!("ps-apply-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files: Vec<PathBuf> = ["a.tif", "b.tif"].iter().map(|n| dir.join(n)).collect();
        for f in &files {
            ps_io::save(f, &disk()).unwrap();
        }
        let mut settings = Pipeline::default();
        settings.tone.params.current.white = 0.5;
        let (copied, _) = develop::copyable(&settings);
        let job = Job {
            files: files.clone(),
            dir: dir.join("elaborate"),
            extension: "tif".into(),
            suffix: "_ps".into(),
            float_tiff: false,
            winjupos: false,
            observer: String::new(),
            mode: Mode::Copied,
            strength: AutoStrength::Normal,
            scales: develop::DEFAULT_SCALES,
            setup: Setup::default(),
            current: copied,
        };
        std::fs::create_dir_all(&job.dir).unwrap();
        let ctx = egui::Context::default();
        let mut run = Run::start(&ctx, job);
        let start = std::time::Instant::now();
        while !run.finished && start.elapsed().as_secs() < 120 {
            run.poll();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(run.failed.is_empty(), "{:?}", run.failed);
        assert_eq!(run.done, 2);
        let out = ps_io::load(&dir.join("elaborate").join("a_ps.tif")).unwrap();
        // The levels' white point at 0.5 lifts the disk.
        let source = disk();
        let centre = 60 * 120 + 60;
        assert!(out.channels()[0][centre] > source.channels()[0][centre] + 0.1);
        std::fs::remove_dir_all(&dir).ok();
    }
}
