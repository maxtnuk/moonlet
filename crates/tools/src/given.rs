//! What `moonlet compare` and `moonlet time` share: systems from files, inputs from a seed, a folder to work in, and JSON.

use moonlet::Type;
use moonlet_device::{Folders, Parts};
use moonlet_runtime::{loads, npy, whole_shape, Tensor};
use moonlet_split::{split, Files};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long the devices may take to meet.
const LIMIT: Duration = Duration::from_secs(30);

/// A system, split into a folder of its own.
pub struct Given {
    pub parts: Parts,
    /// The folder of the device programs.
    pub dir: String,
    /// The inputs that it reads, by name.
    pub inputs: BTreeMap<String, Type>,
}

impl Given {
    /// Splits the text of a system file into the new folder `dir`. `name` is for errors.
    pub fn split(name: &str, text: &str, dir: &Path) -> Result<Given, String> {
        let files = split(text).map_err(|e| format!("{name}: {e}"))?;
        std::fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for (file, text) in &files {
            std::fs::write(dir.join(file), text).map_err(|e| format!("{}: {e}", dir.join(file).display()))?;
        }
        Given::read(name, &files, dir)
    }

    /// The same from files that are already in the folder `dir`.
    pub fn read(name: &str, files: &Files, dir: &Path) -> Result<Given, String> {
        let parts = Parts::read(name, files)?;
        let mut inputs: BTreeMap<String, Type> = BTreeMap::new();
        for (_, input, ty) in parts.devices.iter().flat_map(|d| loads(&d.program)) {
            let first = inputs.entry(input.clone()).or_insert_with(|| ty.clone());
            if shape(first)? != shape(ty)? {
                return Err(format!("{name}: the input {input} is loaded as {} and as {}", shape(first)?, shape(ty)?));
            }
        }
        Ok(Given { parts, dir: dir.to_str().ok_or("the name of the folder is not Unicode")?.to_string(), inputs })
    }

    /// Writes random inputs, equally distributed between −1 and 1, to the new folder `to`. The same seed gives the same inputs
    /// to every system that reads the same ones.
    pub fn random(&self, seed: u64, to: &Path) -> Result<(), String> {
        let mut random = Random(seed);
        for (name, ty) in &self.inputs {
            let shape = whole_shape(ty)?;
            let x = Tensor::new(shape.clone(), (0..shape.iter().product()).map(|_| random.number()).collect());
            let file = moonlet_runtime::input(to, name);
            let folder = file.parent().unwrap_or(to);
            std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
            npy::write(&file, &x)?;
        }
        Ok(())
    }
}

/// Names and whole sizes of the axes: `{tok:8, hidden:4}`.
pub fn shape(ty: &Type) -> Result<String, String> {
    let axes: Vec<_> = ty.axes.iter().zip(whole_shape(ty)?).map(|(a, n)| format!("{}:{n}", a.name)).collect();
    Ok(format!("{{{}}}", axes.join(", ")))
}

pub fn folders(inputs: &Path, results: PathBuf) -> Folders {
    Folders { inputs: inputs.to_path_buf(), results, record: None, limit: LIMIT }
}

/// Pseudo-random numbers (splitmix64).
struct Random(u64);

impl Random {
    fn number(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// A new folder in that of the system for temporary files (`TMPDIR`). It is removed when this is dropped.
pub struct Work(PathBuf);

impl Work {
    pub fn new(name: &str) -> Result<Work, String> {
        let path = std::env::temp_dir().join(format!("moonlet-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Work(path))
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A JSON string.
pub fn text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}

/// A JSON number, or a string for `NaN` and infinity, which JSON does not have.
pub fn number(x: f64) -> String {
    if x.is_finite() { format!("{x:?}") } else { format!("\"{x}\"") }
}

pub fn list(items: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", items.into_iter().collect::<Vec<_>>().join(", "))
}
