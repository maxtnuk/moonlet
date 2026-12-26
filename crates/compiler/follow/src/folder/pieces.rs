//! Ranks that have the piece of another rank, said once for all inputs.
//!
//! ```text
//! rank 1: 128 of 128 cells of wq are not those of the whole wq: at [hidden 0, head 2] …
//! rank 1: 128 of 128 cells of wk are not those of the whole wk: at [hidden 0, head 2] …
//!
//! rank 1: has the piece of rank 0 in all 2 inputs that are divided …
//! ```
//!
//! That is only said if every cell is the one of the other rank. An input with other cells keeps its own line.

use super::cells::{Differs, Whole};
use super::Error;
use crate::{Finding, Input};
use std::collections::BTreeMap;

const NAMED: usize = 5;

/// What several ranks do in the same way: whose piece they have, in which inputs, and whether these are all that are divided.
type Same<'a> = (usize, Vec<&'a str>, bool);

fn same_input(a: &Input, b: &Input) -> bool {
    a.name == b.name && a.entry == b.entry && a.ty == b.ty
}

/// The ranks that should have these cells, the first of several with one piece.
fn owners(d: &Differs, inputs: &[Input], whole: &Whole) -> Result<Vec<usize>, Error> {
    let mut seen: Vec<&Input> = vec![];
    let mut found = vec![];
    for other in inputs.iter().filter(|j| same_input(d.input, j) && j.block != d.input.block) {
        if seen.iter().any(|s| s.block == other.block) {
            continue;
        }
        seen.push(other);
        let sizes = |i: &Input| i.block.iter().map(|r| r.len()).collect::<Vec<_>>();
        if sizes(other) == sizes(d.input) && whole.piece(other)?.data().iter().zip(&d.had).all(|(a, b)| a == b || a.is_nan() && b.is_nan()) {
            found.push(other.rank);
        }
    }
    Ok(found)
}

pub(super) fn together(all: Vec<Differs>, inputs: &[Input], whole: &Whole) -> Result<Vec<Finding>, Error> {
    let owners = all.iter().map(|d| owners(d, inputs, whole)).collect::<Result<Vec<_>, _>>()?;
    let mut of_rank: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    all.iter().enumerate().for_each(|(k, d)| of_rank.entry(d.input.rank).or_default().push(k));
    let mut same: Vec<(Same, Vec<usize>, usize)> = vec![];
    let mut alone: Vec<usize> = vec![];
    for (rank, own) in &of_rank {
        let most = own.iter().flat_map(|k| &owners[*k]).copied().max_by_key(|q| (own.iter().filter(|k| owners[**k].contains(q)).count(), std::cmp::Reverse(*q)));
        let (here, other): (Vec<usize>, Vec<usize>) = own.iter().partition(|k| most.is_some_and(|q| owners[**k].contains(&q)));
        alone.extend(other);
        let (Some(q), Some(first)) = (most, here.first()) else { continue };
        let names: Vec<&str> = here.iter().map(|k| all[*k].input.name.as_str()).collect();
        let divided = inputs.iter().filter(|i| i.rank == *rank && inputs.iter().any(|j| same_input(i, j) && i.block != j.block)).count();
        let key = (q, names, divided == here.len());
        match same.iter_mut().find(|s| s.0 == key) {
            Some(s) => s.1.push(*rank),
            None => same.push((key, vec![*rank], *first)),
        }
    }
    let mut found: Vec<Finding> = same.into_iter().map(|((q, names, every), ranks, first)| {
        let (d, n) = (&all[first], names.len());
        let more = if n > NAMED { format!(" and {} more", n - NAMED) } else { String::new() };
        let which = if every && n > 1 { format!("all {n} inputs that are divided") } else { format!("{}{more}", names[..n.min(NAMED)].join(", ")) };
        let (i, theirs) = (d.input, inputs.iter().find(|j| j.rank == q && same_input(d.input, j)).expect("it is one of these"));
        let own: Vec<String> = i.block.iter().zip(&theirs.block).zip(&i.ty.axes).filter(|((a, b), _)| a != b).map(|((a, _), axis)| format!("{} {}:{}", axis.name, a.start, a.end)).collect();
        Finding {
            sure: true,
            ranks,
            place: String::new(),
            text: format!("has the piece of rank {q}, and not its own, in {which}: rank {} has {} at {} of {}, and not {}", i.rank, d.is, d.at, i.name, d.should),
            help: Some(format!("let each rank take its own piece. For rank {} that is {} of {}", i.rank, own.join(", "), i.name)),
        }
    }).collect();
    found.extend(alone.into_iter().map(|k| all[k].finding.clone()));
    Ok(found)
}

#[cfg(test)]
mod tests {
    use crate::folder::{compare, Given};
    use moonlet_runtime::Tensor;
    use std::collections::BTreeMap;
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 3  nvswitch bw=900

program
  chip:ld1: load v ← ext → v : {t:6/chip} f32
  chip:ld2: load w ← ext → w : {t:6/chip} f32
  chip:ld3: load u ← ext → u : {t:6/chip} f32
  chip:e1: add v[t/chip], w[t/chip] → y : {t:6/chip} f32  after(chip:ld1, chip:ld2)
  chip:e2: add y[t/chip], u[t/chip] → z : {t:6/chip} f32  after(chip:e1, chip:ld3)
  return z
";

    /// `v` is 0 … 5, `w` 10 … 15 and `u` 20 … 25. Rank k begins them at these cells, and `None` is a piece of `v` with a cell that nobody has.
    #[test_case([Some([0, 0, 0]), Some([2, 2, 2]), Some([4, 4, 4])] => Vec::<String>::new(); "all right")]
    #[test_case([Some([0, 0, 0]), Some([0, 0, 0]), Some([0, 0, 0])] => vec!["rank 1 2: has the piece of rank 0, and not its own, in all 3 inputs that are divided: rank 1 has 0 at [t 2] of v, and not 2. Help: let each rank take its own piece. For rank 1 that is t 2:4 of v"]; "all have the first piece")]
    #[test_case([Some([0, 0, 0]), Some([2, 4, 2]), Some([4, 4, 4])] => vec!["rank 1: has the piece of rank 2, and not its own, in w: rank 1 has 14 at [t 2] of w, and not 12. Help: let each rank take its own piece. For rank 1 that is t 2:4 of w"]; "one of three inputs")]
    #[test_case([Some([0, 0, 0]), Some([4, 4, 2]), Some([4, 4, 4])] => vec!["rank 1: has the piece of rank 2, and not its own, in v, w: rank 1 has 4 at [t 2] of v, and not 2. Help: let each rank take its own piece. For rank 1 that is t 2:4 of v"]; "two of three inputs")]
    #[test_case([Some([0, 0, 0]), Some([1, 2, 2]), Some([4, 4, 4])] => vec!["rank 1: 2 of 2 cells of v are not those of the whole v: at [t 2] 1 and not 2"]; "a piece of no rank")]
    #[test_case([Some([0, 0, 0]), None, Some([4, 4, 4])] => vec!["rank 1: has the piece of rank 0, and not its own, in w: rank 1 has 10 at [t 2] of w, and not 12. Help: let each rank take its own piece. For rank 1 that is t 2:4 of w", "rank 1: 2 of 2 cells of v are not those of the whole v: at [t 2] 0 and not 2"]; "one cell is of nobody")]
    fn pieces_of_other_ranks(begins: [Option<[usize; 3]>; 3]) -> Vec<String> {
        let folder = std::env::temp_dir().join(format!("moonlet-pieces-{}-{begins:?}", std::process::id()).replace([' ', '[', ']', ','], "_"));
        std::fs::create_dir_all(&folder).unwrap();
        for (k, begin) in begins.iter().enumerate() {
            let text = format!("moonlet log 1\nrank {k} of 3\ninput v %0:float32[2]&0\ninput w %1:float32[2]&1\ninput u %2:float32[2]&2\naten::add(self=%0, other=%1, alpha=1) -> %3:float32[2]&3 @ f.py:1\naten::add(self=%3, other=%2, alpha=1) -> %4:float32[2]&4 @ f.py:1\nresult %4 @ f.py:2\nfinished\n");
            std::fs::write(folder.join(format!("rank{k}.log")), text).unwrap();
            let two = |from: usize| [from as f32, from as f32 + 1.0];
            let [v, w, u] = begin.map_or([[0.0, 7.0], two(10), two(22)], |[v, w, u]| [two(v), two(w + 10), two(u + 20)]);
            for (name, cells) in [("v", v), ("w", w), ("u", u)] {
                let mut head = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }".to_string();
                head += &" ".repeat(127 - 10 - head.len());
                let mut bytes = b"\x93NUMPY\x01\x00\x76\x00".to_vec();
                bytes.extend(head.bytes().chain(*b"\n"));
                bytes.extend(cells.iter().flat_map(|c| c.to_le_bytes()));
                std::fs::write(folder.join(format!("rank{k}.{name}.npy")), bytes).unwrap();
            }
        }
        let whole = BTreeMap::from([("v", 0.0), ("w", 10.0), ("u", 20.0)].map(|(n, from)| (n.to_string(), Tensor::new(vec![6], (0..6).map(|k| from + f64::from(k)).collect()))));
        let said = compare(&moonlet::System::parse("s", SYSTEM).unwrap(), &folder, Some(Given::Tensors(&whole)), "inputs=").unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        said.findings.iter().map(|f| format!("{f}{}", f.help.as_ref().map_or(String::new(), |h| format!(". Help: {h}")))).collect()
    }
}
