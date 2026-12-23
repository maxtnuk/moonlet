//! The commands. Each reads its arguments, calls what does the work, and prints the answer: `true` if the exit code is 0.

use crate::error::Error;
use crate::show;
use crate::trial::Inputs;
use moonlet::verify::verify_system;
use moonlet::System;
use std::collections::BTreeMap;

pub mod check;
pub mod compile;
pub mod explain;
pub mod folder;
pub mod follow;
pub mod logical;
pub mod measure;
pub mod run;
pub mod same;

/// A command has at most one of these.
const REPEATED: [&str; 2] = ["--device-program", "--assume"];

/// Named arguments, and the rest.
struct Args {
    named: BTreeMap<String, String>,
    /// The values of an option that can be given several times.
    repeated: Vec<String>,
    rest: Vec<String>,
}

impl Args {
    /// Those of this call. An option that is not in `allowed` is wrong usage.
    fn read(allowed: &[&str]) -> Result<Args, Error> {
        let mut a = Args { named: BTreeMap::new(), repeated: vec![], rest: vec![] };
        let mut it = std::env::args().skip(2);
        while let Some(x) = it.next() {
            if !x.starts_with('-') {
                a.rest.push(x);
            } else if !allowed.contains(&x.as_str()) {
                return Err(Error::Usage);
            } else {
                let v = it.next().ok_or(Error::Usage)?;
                if REPEATED.contains(&x.as_str()) {
                    a.repeated.push(v);
                } else {
                    a.named.insert(x, v);
                }
            }
        }
        Ok(a)
    }

    /// How wide a text for people may be.
    fn width(&self) -> Result<usize, Error> {
        self.named.get("--width").map_or(Ok(show::WIDTH), |n| n.parse().map_err(|_| Error::Width { given: n.clone() }))
    }

    /// Either the folder of `--inputs` or the seeds of `--random`.
    fn inputs(&self) -> Result<Inputs, Error> {
        match (self.named.get("--inputs"), self.named.get("--random")) {
            (Some(folder), None) => Ok(Inputs::Folder(folder.into())),
            (None, Some(s)) => Inputs::seeds(s),
            _ => Err(Error::Usage),
        }
    }
}

/// Whether a system keeps the rules. If not, nobody can say what it computes, and that is printed.
fn sound(file: &str, system: &System) -> Result<bool, Error> {
    let broken = verify_system(system)?.violations;
    if let Some(first) = broken.first() {
        println!("unclear\n{file}: {} violations, so its types say nothing. The first is {first}", broken.len());
    }
    Ok(broken.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("a:4" => true; "the types fit")]
    #[test_case("a:5" => false; "a type is wrong")]
    fn a_sound_system(ty: &str) -> bool {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:4}} f32 ^\n  chip:e1: silu x[a] → y : {{{ty}}} f32 ^  after(chip:ld1)\n  return y\n");
        sound("x", &System::parse("x", &text).unwrap()).unwrap()
    }
}
