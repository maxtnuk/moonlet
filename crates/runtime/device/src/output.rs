//! `print!`, `println!` and `eprintln!` for this crate and the command-line tool, in the place of those of the standard library.
//!
//! Those panic if whoever reads the output has closed it, as in `moonlet compile … | head -1`. These go on without output: the
//! files of a run are still written, and the exit code says what it always says. Any other failure, such as a full disk, is still
//! a panic, which ends the program with an error.

use crate::all::whole_file;
use crate::{Error, Folders, Parts, Planned, Start};
use moonlet::Name;
use moonlet_runtime::Device;
use std::collections::BTreeSet;
use std::fmt::Arguments;
use std::io::{self, ErrorKind, Write};

fn checked(done: io::Result<()>, to: &str) {
    match done {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => panic!("failed printing to {to}: {e}"),
        _ => {}
    }
}

pub fn out(text: Arguments) {
    checked(std::io::stdout().write_fmt(text), "stdout");
}

/// Written at once: standard error has no buffer, so the parts of a text would mix with those of other devices.
pub fn err(text: Arguments) {
    checked(std::io::stderr().write_all(text.to_string().as_bytes()), "stderr");
}

/// Runs all devices and prints what `moonlet run` prints: the numbers of the processes, and where the results are.
pub fn run_all(parts: &Parts, dir: &str, folders: &Folders, backend: &dyn Device, start: impl Fn(&Planned) -> Start) -> Result<(), Error> {
    parts.run_all_with(dir, folders, backend, start, |ids| {
        crate::println!("{} devices, one process each: {}", ids.len(), ids.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" "));
    })?;
    let sizes = parts.sizes(&folders.inputs)?;
    for v in &parts.returns {
        crate::println!("{} : {} → {}", v.name, sizes.ty(&v.ty)?, whole_file(folders, v).display());
    }
    Ok(())
}

/// Says once, on the standard error, which memories are only imitated. Nothing if no value is in one.
pub fn say_imitated<'a>(devices: impl IntoIterator<Item = &'a Planned>) {
    if let Some(line) = imitated(&memories(devices)) {
        crate::eprintln!("{line}");
    }
}

/// The memories that values of these devices are in, without the default one.
fn memories<'a>(devices: impl IntoIterator<Item = &'a Planned>) -> BTreeSet<&'a Name> {
    let values = devices.into_iter().flat_map(|d| d.program.instrs()).flat_map(|i| i.outs());
    values.filter_map(|v| v.ty.memory.as_ref()).collect()
}

fn imitated(names: &BTreeSet<&Name>) -> Option<String> {
    let all: Vec<_> = names.iter().map(|n| n.as_str()).collect();
    (!all.is_empty()).then(|| format!("note: ordinary memory stands for {}: the values are right, but sizes are not enforced and times are not real", all.join(", ")))
}

#[doc(hidden)]
#[macro_export]
macro_rules! print {
    ($($t:tt)*) => { $crate::output::out(format_args!($($t)*)) };
}

#[doc(hidden)]
#[macro_export]
macro_rules! println {
    () => { $crate::output::out(format_args!("\n")) };
    ($($t:tt)*) => { $crate::output::out(format_args!("{}\n", format_args!($($t)*))) };
}

#[doc(hidden)]
#[macro_export]
macro_rules! eprintln {
    ($($t:tt)*) => { $crate::output::err(format_args!("{}\n", format_args!($($t)*))) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[] => None; "nothing to say")]
    #[test_case(&["scratch", "l1", "scratch"] => Some("note: ordinary memory stands for l1, scratch: the values are right, but sizes are not enforced and times are not real".to_string()); "each once")]
    fn what_is_said(names: &[&str]) -> Option<String> {
        let names: Vec<_> = names.iter().map(|n| Name::new(n).unwrap()).collect();
        imitated(&names.iter().collect())
    }
}
