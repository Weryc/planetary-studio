//! `ps-cli`: elaborare immagini senza la finestra, con la stessa logica dell'applicazione
//! ([`ps_core::develop`]). L'elaborazione va su CPU: non serve né una finestra né una GPU.

mod args;
mod info;
mod process;

use std::process::ExitCode;

fn main() -> ExitCode {
    ps_core::gpu::set_enabled(false);
    match args::parse(std::env::args_os().skip(1)) {
        Ok(args::Command::Help) => {
            print!("{}", args::HELP);
            ExitCode::SUCCESS
        }
        Ok(args::Command::Version) => {
            println!("ps-cli {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(args::Command::Process(a)) => process::process(&a),
        Ok(args::Command::Info(files)) => info::info(&files),
        Err(why) => {
            eprintln!("ps-cli: {why}\nAiuto: ps-cli --help");
            ExitCode::from(2)
        }
    }
}
