//! Finestre di sistema per aprire e salvare file, al riparo dalla chiusura dell'app.
//!
//! I dialoghi di `rfd` sono modali e sincroni: girano dentro il ciclo di eventi di winit, mentre
//! winit sta già gestendo un evento. Se in quel momento l'utente chiude l'app (Cmd+Q, menu,
//! Dock), macOS chiama `applicationWillTerminate:` sul delegato di winit, che prova a gestire un
//! secondo evento dentro il primo e va in panico dentro una callback Objective-C: l'app abortisce
//! (rapporto di crash con `panic_cannot_unwind` in `app_will_terminate`).
//!
//! Qui, finché un dialogo è aperto, `terminate:` di NSApplication (Cmd+Q, menu, Dock, spegnimento)
//! è sostituito: chiude il dialogo come annullato e segna la richiesta; al frame successivo l'app
//! si chiude normalmente ([`take_quit_request`]), salvando le preferenze come sempre.
//!
//! Il delegato dell'app resta quello di winit: un delegato provvisorio al suo posto (come nelle
//! versioni fino alla 1.1.1) faceva andare winit in panico a ogni evento che arrivava all'app
//! durante il dialogo (`ApplicationDelegate::get` in `sendEvent:`, «tried to get a delegate that
//! was not the one Winit has registered»): un clic sulla finestra dietro il dialogo chiudeva l'app.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static QUIT_REQUESTED: AtomicBool = AtomicBool::new(false);

/// `true` (una volta sola) se l'utente ha chiesto di chiudere l'app mentre un dialogo era aperto.
pub fn take_quit_request() -> bool {
    QUIT_REQUESTED.swap(false, Ordering::SeqCst)
}

/// Same builder as [`rfd::FileDialog`], with every dialog run under the quit guard.
#[derive(Default)]
pub struct FileDialog(rfd::FileDialog);

impl FileDialog {
    pub fn new() -> Self {
        Self(rfd::FileDialog::new())
    }
    pub fn set_title(self, title: impl Into<String>) -> Self {
        Self(self.0.set_title(title))
    }
    pub fn add_filter(self, name: impl Into<String>, extensions: &[impl ToString]) -> Self {
        Self(self.0.add_filter(name, extensions))
    }
    pub fn set_file_name(self, name: impl Into<String>) -> Self {
        Self(self.0.set_file_name(name))
    }
    pub fn set_directory<P: AsRef<Path>>(self, path: P) -> Self {
        Self(self.0.set_directory(path))
    }
    pub fn pick_file(self) -> Option<PathBuf> {
        guarded(|| self.0.pick_file())
    }
    pub fn pick_files(self) -> Option<Vec<PathBuf>> {
        guarded(|| self.0.pick_files())
    }
    pub fn pick_folder(self) -> Option<PathBuf> {
        guarded(|| self.0.pick_folder())
    }
    pub fn save_file(self) -> Option<PathBuf> {
        guarded(|| self.0.save_file())
    }
}

#[cfg(not(target_os = "macos"))]
fn guarded<T>(run: impl FnOnce() -> Option<T>) -> Option<T> {
    run()
}

#[cfg(target_os = "macos")]
fn guarded<T>(run: impl FnOnce() -> Option<T>) -> Option<T> {
    let Some(mtm) = objc2::MainThreadMarker::new() else {
        return run();
    };
    let guard = mac::QuitGuard::install(mtm);
    let result = run();
    drop(guard);
    if QUIT_REQUESTED.load(Ordering::SeqCst) { None } else { result }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::QUIT_REQUESTED;
    use objc2::runtime::{AnyObject, Imp, Method, Sel};
    use objc2::{MainThreadMarker, sel};
    use objc2_app_kit::NSApplication;
    use std::sync::atomic::Ordering;

    type Terminate = extern "C-unwind" fn(&NSApplication, Sel, *mut AnyObject);

    /// In place of `terminate:` while a dialog runs: close the dialog as cancelled, quit after.
    extern "C-unwind" fn terminate(app: &NSApplication, _sel: Sel, _sender: *mut AnyObject) {
        QUIT_REQUESTED.store(true, Ordering::SeqCst);
        app.abortModal();
    }

    /// `terminate:` replaced until dropped (then the original is back).
    pub struct QuitGuard {
        method: &'static Method,
        original: Imp,
    }

    impl QuitGuard {
        pub fn install(mtm: MainThreadMarker) -> Option<QuitGuard> {
            let app = NSApplication::sharedApplication(mtm);
            let method: &'static Method = app.class().instance_method(sel!(terminate:))?;
            // SAFETY: same signature as `terminate:` (void, one object argument), main thread
            // only, and no unwinding out of it (it cannot panic).
            let ours = unsafe { std::mem::transmute::<Terminate, Imp>(terminate) };
            let original = unsafe { method.set_implementation(ours) };
            Some(QuitGuard { method, original })
        }
    }

    impl Drop for QuitGuard {
        fn drop(&mut self) {
            // SAFETY: the implementation that was there before.
            unsafe { self.method.set_implementation(self.original) };
        }
    }
}
