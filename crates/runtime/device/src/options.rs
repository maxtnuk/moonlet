//! The options of a device.

use crate::{Folders, OptionsError, Others};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

/// The options that `moonlet run` and generated executables share.
pub const DEVICE: [&str; 7] = ["--inputs", "--results", "--device", "--join", "--replay", "--record", "--timeout"];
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

/// What the options say.
pub struct Options {
    pub folders: Folders,
    /// The device to be, and where it gets the values of the others from. `None` stands for all devices.
    pub device: Option<(usize, Others)>,
}

/// Reads options, given as name and value. If they do not fit together, the error is `usage`.
pub fn options(named: &BTreeMap<String, String>, usage: &str) -> Result<Options, OptionsError> {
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
