//! The options of a device.

use super::run::{Folders, Others};
use crate::OptionsError;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

/// The options that `moonlet run` and generated executables share.
pub const DEVICE: [&str; 7] = ["--inputs", "--results", "--device", "--join", "--replay", "--record", "--timeout"];
/// Where the program listens that starts a device and gives it its inputs. Only [`Parts::start`](crate::Parts::start) uses it, with a key that goes over the
/// standard input.
pub const CALLER: &str = "--caller";
/// Only for generated executables: the fingerprint of the system that the caller expects.
pub const SOURCE: &str = "--source";

/// Reads names and values from a command line. If a name is not in `allowed` or has no value, the error is `usage`.
pub(crate) fn named(mut args: impl Iterator<Item = String>, allowed: &[&str], usage: &str) -> Result<BTreeMap<String, String>, OptionsError> {
    let mut named = BTreeMap::new();
    while let Some(k) = args.next() {
        if !allowed.contains(&k.as_str()) {
            return Err(OptionsError::Usage(usage.to_string()));
        }
        named.insert(k, args.next().ok_or_else(|| OptionsError::Usage(usage.to_string()))?);
    }
    Ok(named)
}

/// How the process of a device ended. The outer error is wrong usage, the inner one a run that failed.
pub(crate) type Ended = Result<Result<(), String>, OptionsError>;

/// The end of every `main` function: says what is wrong. The exit code is 1 if the run failed and 2 for wrong usage.
pub(crate) fn exit(ended: Ended) -> ExitCode {
    ExitCode::from(code(ended))
}

pub(crate) fn code(ended: Ended) -> u8 {
    let Some((code, fault)) = fault(ended) else { return 0 };
    eprintln!("{fault}");
    code
}

fn fault(ended: Ended) -> Option<(u8, String)> {
    match ended {
        Err(wrong_usage) => Some((2, wrong_usage.to_string())),
        Ok(Err(e)) => Some((1, e)),
        Ok(Ok(())) => None,
    }
}

/// What the options say.
pub struct Options {
    pub folders: Folders,
    /// The device to be, and where it gets the values of the others from. `None` stands for all devices.
    pub device: Option<(usize, Others)>,
}

impl Options {
    /// Reads options, given as name and value. If they do not fit together, the error is `usage`.
    pub fn read(named: &BTreeMap<String, String>, usage: &str) -> Result<Options, OptionsError> {
        let get = |k: &str| named.get(k);
        let (Some(inputs), Some(results)) = (get("--inputs"), get("--results")) else { return Err(OptionsError::Usage(usage.to_string())) };
        let timeout = get("--timeout").map_or("30", |t| t);
        let seconds = timeout.parse().ok().filter(|t| *t > 0).ok_or_else(|| OptionsError::Timeout { text: timeout.to_string() })?;
        let folders = Folders { inputs: inputs.into(), results: results.into(), record: get("--record").map(PathBuf::from), limit: Duration::from_secs(seconds) };
        let from = match (get("--join"), get("--replay")) {
            (None, None) => None,
            (Some(at), None) => Some(Others::Join(at.parse().map_err(|_| OptionsError::Address { text: at.clone() })?)),
            (None, Some(recording)) if get("--record").or(get("--timeout")).is_none() => Some(Others::Replay(recording.into())),
            _ => return Err(OptionsError::Usage(usage.to_string())),
        };
        let device = match (get("--device"), from) {
            (None, None) => None,
            (Some(d), Some(from)) => Some((d.parse().map_err(|_| OptionsError::Device { text: d.clone() })?, from)),
            _ => return Err(OptionsError::Usage(usage.to_string())),
        };
        Ok(Options { folders, device })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_usage_is_not_a_run_that_failed() {
        assert_eq!(fault(Err(OptionsError::Usage("usage: …".to_string()))), Some((2, "usage: …".to_string())));
        assert_eq!(fault(Ok(Err("device 1: …".to_string()))), Some((1, "device 1: …".to_string())));
        assert_eq!(fault(Ok(Ok(()))), None);
    }
}
