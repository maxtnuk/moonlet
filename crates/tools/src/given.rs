//! What `moonlet compare` and `moonlet time` share: systems from files, inputs from a seed, a folder to work in, and JSON.

use moonlet::ops::Kind;
use moonlet::dtype::Precision;
use moonlet::{Name, Size, Type, ValueName};
use moonlet_device::{Folders, Parts};
use moonlet_runtime::{input_name, loads, npy, standard_codec, whole_shape, Format, Tensor};
use moonlet_split::{split, DeviceProgram, Files};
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
    /// See [`ids`].
    pub ids: BTreeMap<String, usize>,
}

/// The inputs that are the `ids` of a `lookup`, and the number of rows of the table, without padding. If there are several
/// tables, that of the smallest one: a smaller number is a row of all of them.
///
/// An input can be padded, renamed, converted, gathered and sent on the way. If anything else is computed from it, the numbers that arrive
/// at the `lookup` are not those of the input, and nothing is known about them here.
fn ids<'a>(programs: impl Iterator<Item = &'a DeviceProgram> + Clone) -> BTreeMap<String, usize> {
    type Key<'a> = (Option<&'a Name>, &'a ValueName);
    enum From<'a> {
        Input(String),
        Value(Key<'a>),
    }
    // the same line is in the programs of several devices, and says the same in all of them
    let mut from: BTreeMap<Key, From> = BTreeMap::new();
    for (p, s) in programs.clone().flat_map(|p| p.steps.iter().map(move |s| (p, s))) {
        let (section, i) = (s.section.as_ref(), &s.placed.instr);
        let source = match i.op.kind() {
            // the sender of a move has lines of other programs, but no loads of them
            Kind::Load { source, .. } => From::Input(input_name(p, source)),
            Kind::Send { x, .. } => From::Value((section, x)),
            Kind::Move { x, from } => From::Value((Some(from), x)),
            _ if matches!(i.op.mnemonic(), "pad" | "trim" | "rename" | "unflatten" | "flatten" | "select" | "convert" | "all_gather") => From::Value((section, &i.op.operands()[0].value)),
            _ => continue,
        };
        from.insert((section, &i.out.name), source);
    }
    let input = |mut key: Key<'a>| {
        // a longer way would be a circle
        for _ in 0..=from.len() {
            match from.get(&key)? {
                From::Input(name) => return Some(name.clone()),
                From::Value(k) => key = *k,
            }
        }
        None
    };
    let mut all: BTreeMap<String, usize> = BTreeMap::new();
    for (p, s) in programs.flat_map(|p| p.steps.iter().map(move |s| (p, s))) {
        let Some(op) = s.placed.instr.op.computes("lookup") else { continue };
        let (Ok(axis), [table, ids]) = (op.axis("axis"), op.operands()) else { continue };
        let size = p.type_of(&table.value).and_then(|t| t.axes.iter().find(|a| a.name == *axis)).map(|a| a.size);
        let (Some(Size::Exact(rows) | Size::Padded { actual: rows, .. }), Some(name)) = (size, input((s.section.as_ref(), &ids.value))) else { continue };
        all.entry(name).and_modify(|n| *n = rows.min(*n)).or_insert(rows);
    }
    all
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
        let parts = Parts::read(name, files).map_err(|e| e.to_string())?;
        let mut inputs: BTreeMap<String, Type> = BTreeMap::new();
        for (_, input, ty) in parts.devices.iter().flat_map(|d| loads(&d.program)) {
            let first = inputs.entry(input.clone()).or_insert_with(|| ty.clone());
            if whole(first)? != whole(ty)? {
                return Err(format!("{name}: the input {input} is loaded as {} and as {}", whole(first)?, whole(ty)?));
            }
        }
        let ids = ids(parts.devices.iter().map(|d| &d.program));
        Ok(Given { ids, parts, dir: dir.to_str().ok_or("the name of the folder is not Unicode")?.to_string(), inputs })
    }

    /// Writes random inputs to the new folder `to`: equally distributed between −1 and 1 and then rounded to the element type, whole
    /// numbers from −128 to 127 for a type that has no others, or numbers of rows for the inputs in `ids`, normally those of this system. The same seed gives the same inputs to every system that reads the same ones, and
    /// what is in `ids` changes no other input.
    pub fn random(&self, seed: u64, ids: &BTreeMap<String, usize>, to: &Path) -> Result<(), String> {
        let mut random = Random(seed);
        for (name, ty) in &self.inputs {
            let shape = whole_shape(ty).map_err(|e| e.to_string())?;
            let rows = ids.get(name).map(|n| *n as f64);
            let integer = ty.elem.dtype.precision() == Precision::Whole;
            let mut cell = || {
                let x = random.number();
                // the largest number below 1 can be rounded up to the number of rows
                rows.map_or(if integer { (x * 128.0).floor() } else { x }, |n| ((x + 1.0) / 2.0 * n).floor().min(n - 1.0))
            };
            let format = format(ty)?;
            let x = format.round(Tensor::new(shape.clone(), (0..shape.iter().product()).map(|_| cell()).collect())).map_err(|e| e.to_string())?;
            let file = moonlet_runtime::input(to, name);
            let folder = file.parent().unwrap_or(to);
            std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
            npy::write(&file, &x, &format).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// How the values of a type are stored.
pub fn format(ty: &Type) -> Result<Format<'_>, String> {
    Ok(Format::new(ty, standard_codec(&*ty.elem.dtype).map_err(|e| e.to_string())?))
}

/// The type of the whole value: `{tok:8, hidden:4} bf16`.
pub fn whole(ty: &Type) -> Result<String, String> {
    Ok(format!("{} {}", shape(ty)?, ty.elem))
}

/// Names and whole sizes of the axes: `{tok:8, hidden:4}`.
pub fn shape(ty: &Type) -> Result<String, String> {
    let axes: Vec<_> = ty.axes.iter().zip(whole_shape(ty).map_err(|e| e.to_string())?).map(|(a, n)| format!("{}:{n}", a.name)).collect();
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

#[cfg(test)]
mod tests {
    use super::*;

    const TOP: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n";

    fn given(test: &str, text: &str) -> (Work, Given) {
        let work = Work::new(&format!("test-{test}")).unwrap();
        let g = Given::split(test, text, &work.path("parts")).unwrap_or_else(|e| panic!("{e}\n{text}"));
        (work, g)
    }

    fn found(test: &str, lines: &str) -> Vec<(String, usize)> {
        given(test, &format!("{TOP}{lines}")).1.ids.into_iter().collect()
    }

    #[test]
    fn ids_are_found_through_padding_renaming_and_gathering() {
        let lines = "  chip:ld1: load E ← ext → E : {row:5, h:4} f64 ^
  chip:ld2: load i ← ext → i : {t:3} i64 ^
  chip:pd1: pad E axis=row 5→6 value=0 → E.pd : {row:5▹6{0}/chip, h:4} f64  after(chip:ld1)
  chip:pd2: pad i axis=t 3→4 value=0 → i.pd : {t:3▹4{0}/chip} i64  after(chip:ld2)
  chip:e1: rename i.pd[t/chip] t→q → r : {q:3▹4{0}/chip} i64  after(chip:pd2)
  nvswitch:ag1: all_gather r group=chip axis=q order=[0 1] → r.g : {q:3▹4{0}} i64 ^  after(chip:e1)
  chip:tr1: trim r.g axis=q → r.t : {q:3} i64 ^  after(nvswitch:ag1)
  chip:c1: convert r.t[q] → n : {q:3} i32 ^  after(chip:tr1)
  chip:e2: lookup E.pd[row/chip, h], n[q] axis=row → y.p : {q:3, h:4} f64 +chip  after(chip:pd1, chip:c1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {q:3, h:4} f64 ^  after(chip:e2)
  return y
";
        // 5 rows, not the 6 of the padded table
        assert_eq!(found("path", lines), [("i".to_string(), 5)]);
    }

    #[test]
    fn ids_of_two_tables_and_of_a_computation() {
        let head = "  chip:ld1: load A ← ext → A : {row:7, h:4} f64 ^\n  chip:ld2: load B ← ext → B : {line:3, h:4} f64 ^\n  chip:ld3: load i ← ext → i : {t:5} i32 ^\n";
        let two = "  chip:e1: lookup A[row, h], i[t] axis=row → a : {t:5, h:4} f64 ^  after(chip:ld1, chip:ld3)
  chip:e2: lookup B[line, h], i[t] axis=line → b : {t:5, h:4} f64 ^  after(chip:ld2, chip:ld3)
  chip:e3: add a[t, h], b[t, h] → c : {t:5, h:4} f64 ^  after(chip:e1, chip:e2)
  chip:e4: convert i[t] → n : {t:5} f64 ^  after(chip:ld3)
  chip:e5: mul c[t, h], n[t] → y : {t:5, h:4} f64 ^  after(chip:e3, chip:e4)
  return y
";
        assert_eq!(found("two", &format!("{head}{two}")), [("i".to_string(), 3)]);
        // the sums are not the numbers of the input
        let sum = "  chip:e1: add i[t], i[t] → j : {t:5} i32 ^  after(chip:ld3)
  chip:e2: lookup A[row, h], j[t] axis=row → a : {t:5, h:4} f64 ^  after(chip:ld1, chip:e1)
  chip:e3: mul a[t, h], B[line, h] → y : {t:5, h:4, line:3} f64 ^  after(chip:e2, chip:ld2)
  return y
";
        assert_eq!(found("sum", &format!("{head}{sum}")), []);
    }

    /// The other inputs are what they were before there were ids: one row of random numbers, cut in the order of the names.
    #[test]
    fn only_ids_change() {
        let lines = "  chip:ld1: load A ← ext → A : {row:7, h:4} f64 ^
  chip:ld2: load i ← ext → i : {t:500} i32 ^
  chip:ld3: load w ← ext → w : {h:4} f64 ^
  chip:e1: lookup A[row, h], i[t] axis=row → a : {t:500, h:4} f64 ^  after(chip:ld1, chip:ld2)
  chip:e2: mul a[t, h], w[h] → y : {t:500, h:4} f64 ^  after(chip:e1, chip:ld3)
  return y
";
        let (work, g) = given("only", &format!("{TOP}{lines}"));
        g.random(7, &g.ids, &work.path("inputs")).unwrap();
        let read = |name: &str, shape: &[usize]| npy::read(&moonlet_runtime::input(&work.path("inputs"), name), shape, &Format::f64()).unwrap();
        let old = moonlet_runtime::random(&[28 + 500 + 4], 7);
        assert_eq!(read("A", &[7, 4]).data(), &old.data()[..28]);
        assert_eq!(read("w", &[4]).data(), &old.data()[528..]);
        let i = read("i", &[500]);
        assert!(i.data().iter().all(|x| x.fract() == 0.0 && (0.0..7.0).contains(x)));
        assert!((0..7).all(|row| i.data().contains(&(row as f64))), "every row is drawn");
    }
}
