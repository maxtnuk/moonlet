//! What `moonlet compare` and `moonlet time` share: systems from files, inputs from a seed, and a folder to work in.

use crate::error::Error;
use moonlet::ops::Kind;
use moonlet::dtype::Precision;
use moonlet::{Instr, InstrId, Layer, Name, Rounds, Type, ValueName};
use moonlet_device::{write_folder, Folders, Parts};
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
    pub ids: BTreeMap<String, Ids>,
}

/// What the numbers in an input can be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ids {
    /// The number of rows of the table, without padding.
    pub rows: usize,
    /// No number is there twice, because `update` writes the rows.
    pub once: bool,
}

impl Ids {
    /// Those that are right for two tables: a smaller number is a row of both.
    pub fn and(self, other: Ids) -> Ids {
        Ids { rows: self.rows.min(other.rows), once: self.once || other.once }
    }
}

/// The inputs that are the `ids` of a `lookup` or an `update`, and what they can be for all tables that they are used for.
///
/// An input can be padded, renamed, converted, gathered and sent on the way
/// ([`cells_of`](moonlet::ops::ForTools::cells_of)). If anything else is computed from it, the numbers that arrive
/// at the instruction are not those of the input, and nothing is known about them here.
fn ids<'a>(programs: impl Iterator<Item = &'a DeviceProgram> + Clone) -> BTreeMap<String, Ids> {
    // the same line is in the programs of several devices, and says the same in all of them
    let mut origins = Origins::default();
    for (p, s) in programs.clone().flat_map(|p| p.steps.iter().map(move |s| (p, s))) {
        origins.add(p, s.section.as_ref(), &mut vec![], &s.placed.instr);
    }
    let mut all: BTreeMap<String, Ids> = BTreeMap::new();
    for (table, ids, axis, once) in &origins.tables {
        let size = origins.types.get(&origins.find(table)).and_then(|t| t.axes.iter().find(|a| a.name == **axis)).and_then(|a| a.size.actual());
        for (rows, name) in size.into_iter().flat_map(|n| origins.inputs(ids).iter().map(move |name| (n, name))) {
            let one = Ids { rows, once: *once };
            all.entry(name.clone()).and_modify(|n| *n = n.and(one)).or_insert(one);
        }
    }
    all
}

/// A value: its program, the lines of the loops that it is in, and its name. Two loops can use the same names.
type Key<'a> = (Option<&'a Name>, Vec<&'a InstrId>, &'a ValueName);

/// Where the cells of values come from.
#[derive(Default)]
struct Origins<'a> {
    from: BTreeMap<Key<'a>, Origin<'a>>,
    types: BTreeMap<Key<'a>, &'a Type>,
    /// The table, the numbers, and the axis of every `lookup` and `update`, and whether it is an `update`.
    tables: Vec<(Key<'a>, Key<'a>, &'a Name, bool)>,
}

enum Origin<'a> {
    /// Several if every round of a loop loads another one.
    Inputs(Vec<String>),
    Value(Key<'a>),
}

impl<'a> Origins<'a> {
    fn add(&mut self, p: &DeviceProgram, section: Option<&'a Name>, loops: &mut Vec<(&'a InstrId, &'a Rounds)>, i: &'a Instr) {
        let path = |loops: &[(&'a InstrId, &'a Rounds)]| loops.iter().map(|l| l.0).collect::<Vec<_>>();
        let here = |v: &'a ValueName| (section, path(loops), v);
        self.types.extend(i.outs().map(|o| (here(&o.name), &o.ty)));
        for (name, once) in [("lookup", false), ("update", true)] {
            if let Some(op) = i.op.computes(name) && let (Ok(axis), [table, ids, ..]) = (op.axis("axis"), op.operands()) {
                self.tables.push((here(&table.value), here(&ids.value), axis, once));
            }
        }
        let source = match i.op.kind() {
            // the sender of a move has lines of other programs, but no loads of them
            Kind::Load { source, .. } => {
                let of = loops.iter().find(|l| matches!(&source.layer, Some(Layer::Loop(n)) if *n == l.1.name)).map(|l| l.1);
                let each = of.map(|r| (r.first..r.first + r.count).map(|n| ValueName { layer: Some(n.into()), ..source.clone() }).collect());
                Origin::Inputs(each.unwrap_or_else(|| vec![source.clone()]).iter().map(|v| input_name(p, v)).collect())
            }
            Kind::Send { x, .. } => Origin::Value(here(x)),
            Kind::Move { x, from } => Origin::Value((Some(from), vec![], x)),
            Kind::Loop { rounds, carry } => {
                let Some(body) = i.bodies.first() else { return };
                let firsts: Vec<_> = carry.iter().map(|c| (&c.name, here(&c.first))).collect();
                let results: Vec<_> = i.outs().map(|o| here(&o.name)).collect();
                loops.push((&i.id, rounds));
                self.from.extend(firsts.into_iter().map(|(v, first)| ((section, path(loops), v), Origin::Value(first))));
                self.types.extend(carry.iter().zip(i.outs()).map(|(c, o)| ((section, path(loops), &c.name), &o.ty)));
                body.lines.iter().for_each(|l| self.add(p, section, loops, &l.instr));
                self.from.extend(results.into_iter().zip(&body.yields).map(|(r, v)| (r, Origin::Value((section, path(loops), v)))));
                loops.pop();
                return;
            }
            _ => match i.op.def().for_tools().cells_of.and_then(|k| i.op.operands().get(k)) {
                Some(x) => Origin::Value(here(&x.value)),
                None => return,
            },
        };
        self.from.insert(here(&i.out.name), source);
    }

    /// The value that a line reads: it can be from outside of the loop that the line is in.
    fn find(&self, v: &Key<'a>) -> Key<'a> {
        let mut key = v.clone();
        while !self.types.contains_key(&key) && key.1.pop().is_some() {}
        key
    }

    /// The inputs whose cells a value has. None if anything was computed from them.
    fn inputs(&self, v: &Key<'a>) -> &[String] {
        let mut key = self.find(v);
        // a longer way would be a circle
        for _ in 0..=self.from.len() {
            match self.from.get(&key) {
                Some(Origin::Inputs(names)) => return names,
                Some(Origin::Value(k)) => key = self.find(k),
                None => return &[],
            }
        }
        &[]
    }
}

impl Given {
    /// Splits the text of a system file into the new folder `dir`. `name` is for errors.
    pub fn split(name: &str, text: &str, dir: &Path) -> Result<Given, Error> {
        let files = split(text).map_err(Error::file(name))?;
        write_folder(dir, &files)?;
        Given::read(name, &files, dir)
    }

    /// The same from files that are already in the folder `dir`.
    pub fn read(name: &str, files: &Files, dir: &Path) -> Result<Given, Error> {
        let parts = Parts::read(name, files)?;
        let mut inputs: BTreeMap<String, Type> = BTreeMap::new();
        for (_, input, ty) in parts.devices.iter().flat_map(|d| loads(&d.program)) {
            let first = inputs.entry(input.clone()).or_insert_with(|| ty.clone());
            if whole(first)? != whole(ty)? {
                return Err(Error::TwoTypes { name: name.to_string(), one: whole(first)?, other: whole(ty)?, input });
            }
        }
        let ids = ids(parts.devices.iter().map(|d| &d.program));
        Ok(Given { ids, parts, dir: dir.to_str().ok_or(Error::FolderName)?.to_string(), inputs })
    }

    /// Writes random inputs to the new folder `to`: equally distributed between −1 and 1 and then rounded to the element type, whole
    /// numbers from −128 to 127 for a type that has no others, or numbers of rows for the inputs in `ids`, normally those of this system. The same seed gives the same inputs to every system that reads the same ones, and
    /// what is in `ids` changes no other input.
    pub fn random(&self, seed: u64, ids: &BTreeMap<String, Ids>, to: &Path) -> Result<(), Error> {
        let mut random = Random(seed);
        for (name, ty) in &self.inputs {
            let shape = whole_shape(ty)?;
            let integer = ty.elem.dtype.precision() == Precision::Whole;
            let drawn: Vec<f64> = (0..shape.iter().product()).map(|_| random.number()).collect();
            let cells = match ids.get(name) {
                Some(ids) => numbers(&drawn, *ids),
                None => drawn.into_iter().map(|x| if integer { (x * 128.0).floor() } else { x }).collect(),
            };
            let format = format(ty)?;
            let x = format.round(Tensor::new(shape, cells))?;
            let file = moonlet_runtime::input(to, name);
            let folder = file.parent().unwrap_or(to);
            std::fs::create_dir_all(folder).map_err(Error::io(folder))?;
            npy::write(&file, &x, &format)?;
        }
        Ok(())
    }
}

/// A number of a row for every number between −1 and 1. If they must differ but there are more of them than rows, they begin again.
fn numbers(drawn: &[f64], ids: Ids) -> Vec<f64> {
    // the largest number below 1 can be rounded up to n
    let below = |x: f64, n: usize| ((x + 1.0) / 2.0 * n as f64).floor().min(n as f64 - 1.0) as usize;
    if !ids.once {
        return drawn.iter().map(|x| below(*x, ids.rows) as f64).collect();
    }
    let mut left: Vec<usize> = vec![];
    let one = |x: &f64| {
        if left.is_empty() {
            left.extend(0..ids.rows);
        }
        left.swap_remove(below(*x, left.len())) as f64
    };
    drawn.iter().map(one).collect()
}

/// How the values of a type are stored.
pub fn format(ty: &Type) -> Result<Format<'_>, Error> {
    Ok(Format::new(ty, standard_codec(&*ty.elem.dtype)?))
}

/// The type of the whole value: `{tok:8, hidden:4} bf16`.
pub fn whole(ty: &Type) -> Result<String, Error> {
    Ok(format!("{} {}", shape(ty)?, ty.elem))
}

/// Names and whole sizes of the axes: `{tok:8, hidden:4}`.
pub fn shape(ty: &Type) -> Result<String, Error> {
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
    pub fn new(name: &str) -> Result<Work, Error> {
        let path = std::env::temp_dir().join(format!("moonlet-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).map_err(Error::io(&path))?;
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
        given(test, &format!("{TOP}{lines}")).1.ids.into_iter().map(|(name, ids)| (name, ids.rows)).collect()
    }

    #[test]
    fn ids_are_found_through_padding_renaming_and_gathering() {
        let lines = "  chip:ld1: load E ← ext → E : {row:5, h:4} f64 ^
  chip:ld2: load i ← ext → i : {t:3} i64 ^
  chip:pd1: pad E axis=row 5→6 → E.pd : {row:5▹6/chip, h:4} f64  after(chip:ld1)
  chip:pd2: pad i axis=t 3→4 → i.pd : {t:3▹4/chip} i64  after(chip:ld2)
  chip:e1: rename i.pd[t/chip] t→q → r : {q:3▹4/chip} i64  after(chip:pd2)
  nvswitch:ag1: all_gather r group=chip axis=q order=[0 1] → r.g : {q:3▹4} i64 ^  after(chip:e1)
  chip:tr1: trim r.g axis=q → r.t : {q:3} i64 ^  after(nvswitch:ag1)
  chip:c1: convert r.t[q] → n : {q:3} i32 ^  after(chip:tr1)
  chip:e2: lookup E.pd[row/chip, h], n[q] axis=row → y.p : {q:3, h:4} f64 +chip  after(chip:pd1, chip:c1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {q:3, h:4} f64 ^  after(chip:e2)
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

    /// `update` cannot write a row twice, and the same numbers can be used to read another table.
    #[test]
    fn ids_of_an_update() {
        let lines = "  chip:ld1: load A ← ext → A : {row:7, h:4} f64 ^\n  chip:ld2: load B ← ext → B : {line:5, h:4} f64 ^\n  chip:ld3: load i ← ext → i : {t:4} i32 ^
  chip:e1: lookup B[line, h], i[t] axis=line → b : {t:4, h:4} f64 ^  after(chip:ld2, chip:ld3)
  chip:e2: update A[row, h], i[t], b[t, h] axis=row → y : {row:7, h:4} f64 ^  after(chip:ld1, chip:ld3, chip:e1)
  return y
";
        let (_, g) = given("update", &format!("{TOP}{lines}"));
        assert_eq!(g.ids, BTreeMap::from([("i".to_string(), Ids { rows: 5, once: true })]));
    }

    #[test]
    fn numbers_that_differ() {
        let drawn = [-1.0, 0.9999999999999999, 0.0, -0.5, 0.5, -1.0, -1.0];
        let all = |once, n: usize| numbers(&drawn[..n], Ids { rows: 5, once });
        assert_eq!(all(false, 4), [0.0, 4.0, 2.0, 1.0]);
        let mut five = all(true, 5);
        five.sort_by(f64::total_cmp);
        assert_eq!(five, [0.0, 1.0, 2.0, 3.0, 4.0]);
        // more numbers than rows
        assert!(all(true, 7).iter().all(|x| (0.0..5.0).contains(x)));
    }

    /// The two loops use the same names for other values, and in one of them every round loads other numbers.
    #[test]
    fn ids_in_loops() {
        let lines = "  chip:ld1: load A ← ext → A : {row:7, h:4} f64 ^
  chip:ld2: load B ← ext → B : {line:4, h:4} f64 ^
  chip:ld3: load i ← ext → i : {t:4} i32 ^
  chip:lp1: loop k:2 → a : {t:4, h:4} f64 ^  after(chip:ld1, chip:ld3)
    chip:e1: convert i[t/k] → n : {t:4/k} i64 ^chip
    chip:e2: lookup A[row, h], n[t/k] axis=row → p : {t:4/k, h:4} f64 ^chip  after(chip:e1)
    yield p
  chip:lp2: loop k:2 carry s=a → b : {t:4, h:4} f64 ^, c : {h:4} f64 ^  after(chip:ld2, chip:lp1)
    chip:ld4@k: load j@k ← ext → j@k : {t:4} i32 ^
    chip:e2: lookup B[line, h], j@k[t] axis=line → p : {t:4, h:4} f64 ^  after(chip:ld4@k)
    chip:e3: sumsq B[line/k, h] over=line → q : {h:4} f64 ^chip +k
    yield p, q
  chip:e4: mul b[t, h], c[h] → y : {t:4, h:4} f64 ^  after(chip:lp2)
  return y
";
        assert_eq!(found("loops", lines), [("i".to_string(), 7), ("j@0".to_string(), 4), ("j@1".to_string(), 4)]);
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
