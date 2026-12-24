//! Checks Moonlet system IR files, and splits them into device programs.
//!
//! ```text
//! moonlet check [--memory] <system file> …
//! moonlet show <folder or system file> [--device <number>] [--width <columns>]
//! moonlet why <system file> <instruction> [--place <placement>] [--width <columns>]
//! moonlet topo <.topo.moonlet file> …
//! moonlet logical [--format] <logical file>
//! moonlet compile <placement> [-o <new system file>] [--print-after <pass>|all] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]
//! moonlet compile --check <placement>
//! moonlet compile --list-passes
//! moonlet same <placement> <system file> [--assume <instruction>] …
//! moonlet follow <system file> <folder with logs> [--inputs <folder>]
//! moonlet split <system file> -o <new folder>
//! moonlet join <folder>
//! moonlet build <folder> -o <new folder> [--moonlet <folder>]
//! moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
//! moonlet run <folder> --inputs <folder> --results <folder> --device <number> (--join <address> | --replay <recording>) …
//! moonlet compare <reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
//! moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]
//! ```
//!
//! check: tests that the text prints back unchanged, and applies the rules of `SPEC.md`. The last line is JSON.
//! show: prints what every device does: shapes, bytes, memory, and with whom it communicates; with `--device`, step by step for one.
//! why: says of one line of communication, such as `bus:ar1`, what the value is like before it, what made it so, and who needs it to be different.
//! With `--place`, also in which line of the placement the split was asked for.
//! topo: prints the canonical form, the levels and the binaries of each `.topo` file.
//! logical: checks a logical file and prints it with one computation per line; with `--format`, prints it in canonical form.
//! compile: makes a system file from a placement and the logical file and topology that it names.
//! With `--check`, it only prints how every axis is divided. `--print-after` shows the program on the way, on standard error;
//! `--stop-after` gives it as the result. The system is compared with the model as `moonlet same` does: if it computes something
//! else, it is not written, and if that cannot be told, there is a warning. `--no-same` leaves this out.
//! same: says without running anything whether a system file computes what the model of a placement says: `same`, `different` or
//! `unclear`, with the reason. Exit code 0 only if it is the same. `--assume` takes the result of an instruction that the model does not
//! have for the value of the model with the same name, and prints what the instruction must compute for that.
//! follow: says whether a run in PyTorch did what a system file says: `matches`, `different` or `unclear`, and which rank does something
//! else at which line of its source. The logs are written by `moonlet.torch` of the Python package. Exit code 0 only if it matches without a condition, which needs `--inputs`.
//! --inputs: also compares the cells of the inputs with the files of the whole inputs.
//! split: writes one program per device, equal ones once, with a copy of the system file and a plan of who runs what.
//! join: checks such a folder and prints the system text put together from the programs.
//! build: turns each program of such a folder into Rust source and builds an executable from it. Needs cargo and the source of Moonlet.
//! run: starts one process per device of such a folder on this computer; with `--device`, is one of these processes.
//! With `--built`, the processes are the executables of `moonlet build`; these take the same options as `moonlet run --device`.
//! `--device-program` names another program to start for the devices of one kind; see [`moonlet_device::interpret`].
//! compare: runs two systems with the same inputs and compares the results. Exit code 0 only if they are the same. The last line is JSON.
//! time: runs a system several times and says how long every instruction takes on every device. The last line is JSON.
//!
//! Exit code 1 if a rule is broken or a text cannot be read; 2 for wrong usage or file errors. It is the same if the reader of the
//! output closes it early, as `head -1` does.

// in all modules, output that nobody reads any more is no error; see `moonlet_device::output`
#[macro_use(print, println, eprintln)]
extern crate moonlet_device;

mod command;
mod error;
mod model;
mod show;
mod text;
mod trial;
mod why;

use command::{check, compile, explain, folder, follow, logical, measure, run, same};
use crate::error::Error;
use moonlet_cpu::Cpu;
use std::path::Path;

const USAGE: &str = "usage:
  moonlet check <system file> …
  moonlet show <folder or system file> [--device <number>] [--width <columns>]
  moonlet why <system file> <instruction> [--place <placement>] [--width <columns>]
  moonlet topo <.topo.moonlet file> …
  moonlet logical [--format] <logical file>
  moonlet compile <placement> [-o <new system file>] [--print-after <pass>|all] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]
  moonlet compile --check <placement>
  moonlet compile --list-passes
  moonlet same <placement> <system file> [--assume <instruction>] …
  moonlet follow <system file> <folder with logs> [--inputs <folder>]
  moonlet split <system file> -o <new folder>
  moonlet join <folder>
  moonlet build <folder> -o <new folder> [--moonlet <folder>]
  moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
  moonlet run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
  moonlet run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>
  moonlet compare <reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
  moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]";

fn read(p: impl AsRef<Path>) -> Result<String, Error> {
    std::fs::read_to_string(&p).map_err(Error::io(p.as_ref()))
}

/// A mistake in the content is printed and gives exit code 1.
fn or_print<T>(r: Result<T, Error>) -> Option<T> {
    r.map_err(|e| eprintln!("{e}")).ok()
}

fn main() -> std::process::ExitCode {
    // a program that keeps its devices gives them their inputs itself, and nothing is written
    if std::env::args().nth(1).as_deref() == Some("run") && std::env::args().any(|a| a == moonlet_device::CALLER) {
        return moonlet_device::interpret(&Cpu);
    }
    let r = match std::env::args().nth(1).as_deref() {
        Some("compile") => compile::run(),
        Some("same") => same::run(),
        Some("follow") => follow::run(),
        Some("split") => folder::split(),
        Some("join") => folder::join(),
        Some("build") => folder::build(),
        Some("run") => run::run(),
        Some("compare") => measure::compare(),
        Some("time") => measure::time(),
        Some("check") => check::check(),
        Some("show") => explain::show(),
        Some("why") => explain::why(),
        Some("topo") => check::topo(),
        Some("logical") => logical::run(),
        _ => Err(Error::Usage),
    };
    match r {
        Ok(clean) => std::process::exit(!clean as i32),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
