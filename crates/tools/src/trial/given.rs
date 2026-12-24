//! A system that is to be run, and random inputs for it.

use crate::error::Error;
use super::{format, whole};
use super::ids::{Ids, Origins};
use moonlet::Type;
use moonlet::dtype::Precision;
use moonlet_device::{write_folder, Parts};
use moonlet_runtime::{npy, whole_shape, Tensor};
use moonlet_split::{split, Files};
use std::collections::BTreeMap;
use std::path::Path;

/// A system, split into a folder of its own.
pub struct Given {
    pub parts: Parts,
    /// The folder of the device programs.
    pub dir: String,
    /// The inputs that it reads, by name.
    pub inputs: BTreeMap<String, Type>,
    /// See [`Origins::ids`].
    pub ids: BTreeMap<String, Ids>,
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
        for (_, input, ty) in parts.devices.iter().flat_map(|d| d.program.loads()) {
            let first = inputs.entry(input.clone()).or_insert_with(|| ty.clone());
            if whole(first)? != whole(ty)? {
                return Err(Error::TwoTypes { name: name.to_string(), one: whole(first)?, other: whole(ty)?, input });
            }
        }
        let ids = Origins::of(parts.devices.iter().map(|d| &d.program)).ids();
        Ok(Given { ids, parts, dir: dir.to_str().ok_or(Error::FolderName)?.to_string(), inputs })
    }

    /// The shape of an input with the padding that the system gives it, if it does.
    pub fn padded(&self, input: &str) -> Result<Option<Vec<usize>>, Error> {
        let programs = self.parts.devices.iter().map(|d| &d.program);
        let mut all = programs.flat_map(|p| p.loads().into_iter().filter(|(_, name, _)| name == input).filter_map(|(k, ..)| p.padded(k).last().map(|v| &v.ty)));
        Ok(all.next().map(whole_shape).transpose()?)
    }

    /// Writes random inputs to the new folder `to`: equally distributed between −1 and 1 and then rounded to the element type, whole
    /// numbers from −128 to 127 for a type that has no others, or numbers of rows for the inputs in `ids`, normally those of this system. The same seed gives the same inputs to every system that reads the same ones, and
    /// what is in `ids` changes no other input.
    pub fn random(&self, seed: u64, ids: &BTreeMap<String, Ids>, to: &Path) -> Result<(), Error> {
        let mut state = seed;
        for (name, ty) in &self.inputs {
            let shape = whole_shape(ty)?;
            let integer = ty.elem.dtype.precision() == Precision::Whole;
            let drawn = Tensor::drawn(&shape, &mut state);
            let cells = match ids.get(name) {
                Some(ids) => ids.numbers(drawn.data()),
                None => drawn.data().iter().map(|&x| if integer { (x * 128.0).floor() } else { x }).collect(),
            };
            let format = format(ty)?;
            let x = format.round(Tensor::new(shape, cells))?;
            let file = moonlet_runtime::Inputs::file(to, name);
            let folder = file.parent().unwrap_or(to);
            std::fs::create_dir_all(folder).map_err(Error::io(folder))?;
            npy::write(&file, &x, &format)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::Work;
    use moonlet_runtime::Format;
    use std::collections::BTreeMap;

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
        let all = |once, n: usize| Ids { rows: 5, once }.numbers(&drawn[..n]);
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
        let read = |name: &str, shape: &[usize]| npy::read(&moonlet_runtime::Inputs::file(&work.path("inputs"), name), shape, &Format::f64()).unwrap();
        let old = moonlet_runtime::Tensor::random(&[28 + 500 + 4], 7);
        assert_eq!(read("A", &[7, 4]).data(), &old.data()[..28]);
        assert_eq!(read("w", &[4]).data(), &old.data()[528..]);
        let i = read("i", &[500]);
        assert!(i.data().iter().all(|x| x.fract() == 0.0 && (0.0..7.0).contains(x)));
        assert!((0..7).all(|row| i.data().contains(&(row as f64))), "every row is drawn");
    }
}
