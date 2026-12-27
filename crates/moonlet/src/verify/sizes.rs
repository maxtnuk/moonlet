//! N2: an axis has one size wherever it stands.

use super::{Rule, SystemFinding};
use crate::text::counted::counted;
use crate::types::{BinaryName, InstrId, InstrRef, Name, Size};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(super) struct Place<'a> {
    pub(super) line: usize,
    pub(super) section: Option<&'a Name>,
    pub(super) binary: &'a BinaryName,
    pub(super) id: &'a InstrId,
}

impl Place<'_> {
    fn at(&self) -> InstrRef {
        InstrRef { section: self.section.cloned(), binary: self.binary.clone(), id: self.id.clone() }
    }
}

/// One size that lines give an axis, and how many lines do.
struct Said<'a> {
    size: Size,
    lines: usize,
    /// Of the size that comes first only the first line is kept. `true`: written with padding, as `tok:6▹8`.
    at: Vec<(Place<'a>, bool)>,
}

struct Axis<'a> {
    name: &'a Name,
    /// Whether some line pads the axis.
    padded: bool,
    said: Vec<Said<'a>>,
}

#[derive(Default)]
pub(super) struct Sizes<'a> {
    /// In the order in which the axes appear.
    axes: Vec<Axis<'a>>,
    found: HashMap<&'a Name, usize>,
}

impl<'a> Sizes<'a> {
    pub(super) fn say(&mut self, axis: &'a Name, size: Size, padded: bool, at: Place<'a>) {
        let k = *self.found.entry(axis).or_insert_with(|| {
            self.axes.push(Axis { name: axis, padded: false, said: vec![] });
            self.axes.len() - 1
        });
        self.axes[k].padded |= padded;
        let all = &mut self.axes[k].said;
        let first = all.first().is_none_or(|s| s.size == size);
        match all.iter_mut().find(|s| s.size == size) {
            None => all.push(Said { size, lines: 1, at: vec![(at, padded)] }),
            Some(s) => {
                s.lines += 1;
                if !first {
                    s.at.push((at, padded));
                }
            }
        }
    }

    /// The first line is right, unless it is the only one that says so and three others agree.
    pub(super) fn differ(&self) -> Vec<SystemFinding> {
        let mut out = vec![];
        for Axis { name, padded: some, said: all } in &self.axes {
            let [first, others @ ..] = &all[..] else { continue };
            let alone = matches!(others, [o] if first.lines == 1 && o.lines >= 3);
            let (right, wrong) = if alone { (&others[0], &all[..1]) } else { (first, others) };
            let one = wrong.iter().map(|s| s.at.len()).sum::<usize>() == 1 && right.lines >= 3;
            let n = show(right.size);
            for (s, (at, padded)) in wrong.iter().flat_map(|s| s.at.iter().map(move |at| (s, at))) {
                let by = right.at[0].0;
                let (place, or) = if one {
                    (format!("the {} that have it", counted(right.lines, "other line")), String::new())
                } else {
                    (format!("`{}` (line {})", by.at(), by.line), format!(", or correct `{}` if {} is right", by.at(), show(s.size)))
                };
                let help = match (padded, some) {
                    (true, _) => Some(format!("write {n} for the size of `{name}` before its padding{or}")),
                    (false, false) => Some(format!("write `{name}:{n}`{or}")),
                    // the padding can be what is missing
                    (false, true) => None,
                };
                let detail = format!("`{name}` has the size {} here, but {n} in {place}", show(s.size));
                out.push(SystemFinding { rule: Rule::N2, line: at.line, at: Some(at.at()), detail, help });
            }
        }
        out
    }
}

fn show(s: Size) -> String {
    s.bound().map_or_else(|| s.most().unwrap_or_default().to_string(), |max| format!("..{max}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const PAD: bool = true;

    /// `said` are the sizes of `tok` on lines 1, 2, …
    #[test_case(&[(8, false), (8, false)] => ""; "one size")]
    #[test_case(&[(8, false), (4, false)] => "2: `tok` has the size 4 here, but 8 in `chip:e1` (line 1) / write `tok:8`, or correct `chip:e1` if 4 is right"; "one line against one")]
    #[test_case(&[(8, false), (4, false), (4, false)] => "2: `tok` has the size 4 here, but 8 in `chip:e1` (line 1) / write `tok:8`, or correct `chip:e1` if 4 is right; 3: `tok` has the size 4 here, but 8 in `chip:e1` (line 1) / write `tok:8`, or correct `chip:e1` if 4 is right"; "two are too few to say which is right")]
    #[test_case(&[(8, false), (4, false), (4, false), (4, false)] => "1: `tok` has the size 8 here, but 4 in the 3 other lines that have it / write `tok:4`"; "the first alone")]
    #[test_case(&[(4, false), (4, false), (4, false), (8, false)] => "4: `tok` has the size 8 here, but 4 in the 3 other lines that have it / write `tok:4`"; "the last alone")]
    #[test_case(&[(6, PAD), (5, PAD)] => "2: `tok` has the size 5 here, but 6 in `chip:e1` (line 1) / write 6 for the size of `tok` before its padding, or correct `chip:e1` if 5 is right"; "padded")]
    #[test_case(&[(6, PAD), (8, false)] => "2: `tok` has the size 8 here, but 6 in `chip:e1` (line 1)"; "the padding can be missing")]
    fn differences(said: &[(usize, bool)]) -> String {
        let (tok, binary) = (Name::new("tok").unwrap(), BinaryName::new("chip").unwrap());
        let ids: Vec<InstrId> = (1..=said.len()).map(|k| InstrId { name: Name::new(&format!("e{k}")).unwrap(), layer: None }).collect();
        let mut sizes = Sizes::default();
        for (k, (n, padded)) in said.iter().enumerate() {
            sizes.say(&tok, Size::Exact(*n), *padded, Place { line: k + 1, section: None, binary: &binary, id: &ids[k] });
        }
        let one = |f: SystemFinding| format!("{}: {}{}", f.line, f.detail, f.help.map_or(String::new(), |h| format!(" / {h}")));
        sizes.differ().into_iter().map(one).collect::<Vec<_>>().join("; ")
    }
}
