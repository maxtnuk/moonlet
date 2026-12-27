//! What to write in place of lines with the level that is all of the devices, or with an axis where a level belongs.
//!
//! ```text
//! rack: tok    →  node: tok     and also node,chip: tok, if no other line divides the same values
//! head: chip   →  chip: head
//! ```
//!
//! A line is only shown after it was tried in the placement, together with all others that are right.

use super::Binder;
use crate::placement::{LevelRef, Line, LineKind, Placement, What};
use moonlet::{code, counted, Name};
use moonlet_logical::{Help, Ident, Pos, Problem, Words};
use moonlet_utils::text::join;

/// Lines of the placement that are wrong in the same way.
struct Wrong {
    message: String,
    pos: Pos,
    /// What to divide over which levels.
    to: Vec<(What, Vec<Name>)>,
}

/// The other lines, and those in place of the wrong ones.
struct Tried {
    placement: Placement,
    problems: Vec<Problem>,
}

impl<'a> Binder<'a> {
    /// Reports such lines, and gives those that are turned. There is nothing else to say about them, but the axis of the others can be wrong too.
    pub(super) fn repair(&mut self) -> Vec<&'a Line> {
        let turned: Vec<&Line> = self.placement.lines.iter().filter(|l| self.is_turned(&l.kind)).collect();
        let whole: Vec<&Line> = self.placement.lines.iter().filter(|l| matches!(&l.kind, LineKind::Divide { levels, .. } if levels.iter().any(|l| self.is_whole(&l.name)))).collect();
        if turned.is_empty() && whole.is_empty() {
            return turned;
        }
        let right = self.placement.lines.iter().filter(|l| ![&turned, &whole].iter().any(|all| all.iter().any(|w| std::ptr::eq(*w, *l))));
        let right: Vec<Line> = right.filter(|l| self.with(vec![(*l).clone()]).problems.is_empty()).cloned().collect();
        let wrong: Vec<Wrong> = [self.turned(&turned), self.on_all(&whole)].into_iter().flatten().collect();
        let (all, found) = (self.inside(), self.choices(&wrong, &right));
        for w in &wrong {
            let help = match &found[..] {
                // it is wrong in another way too, which is said at its own place
                _ if w.to.is_empty() => vec![format!("to divide over the devices in it, write `{}` in its place", join(&all, ",")).into()],
                [] => self.why_not(w, &self.put(&wrong, &right, &all)),
                _ => found.iter().map(|over| self.write(w, over, &found, &self.put(&wrong, &right, over))).fold(vec![], |mut all, h| {
                    // lines that do not depend on the choice
                    if !all.contains(&h) {
                        all.push(h);
                    }
                    all
                }),
            };
            self.errors.push(help.into_iter().fold(Problem::error(w.pos, w.message.clone()), Problem::help));
        }
        turned
    }

    pub(super) fn is_whole(&self, name: &Name) -> bool {
        self.topology.levels.last().is_some_and(|l| l.name == *name)
    }

    /// The levels inside of the one that is all of the devices, outermost first.
    fn inside(&self) -> Vec<Name> {
        self.plan.levels.iter().map(|l| l.name.clone()).collect()
    }

    /// `head: chip`
    fn is_turned(&self, line: &LineKind) -> bool {
        let axis = |name: &str| self.axis_ids.contains_key(name);
        matches!(line, LineKind::Divide { levels, what: What::Axis(to) } if self.level(to.as_str()).is_some() && !axis(to.as_str()) && levels.iter().all(|l| axis(l.name.as_str()) && self.level(l.name.as_str()).is_none()))
    }

    /// The level with this name, also if it is all of the devices.
    fn level(&self, name: &str) -> Option<Name> {
        let whole = self.topology.levels.last().map(|l| l.name.clone());
        self.inside().into_iter().chain(whole).find(|l| l.as_str() == name)
    }

    fn turned(&self, lines: &[&'a Line]) -> Option<Wrong> {
        let (mut axes, mut to): (Vec<(&Name, Vec<&str>)>, Vec<&str>) = (vec![], vec![]);
        for line in lines {
            let LineKind::Divide { levels, what: What::Axis(level) } = &line.kind else { continue };
            to.extend(Some(level.as_str()).filter(|l| !to.contains(l)));
            for axis in levels {
                // `head: chip` and `head: node` are one line, `node,chip: head`
                match axes.iter_mut().find(|(a, _)| **a == axis.name) {
                    Some((_, levels)) => levels.push(level.as_str()),
                    None => axes.push((&axis.name, vec![level.as_str()])),
                }
            }
        }
        let LineKind::Divide { levels, .. } = &lines.first()?.kind else { return None };
        let message = format!(
            "{} {} and {} {}, so {} the wrong way round",
            join(axes.iter().map(|(a, _)| code(a)), " and "),
            if axes.len() == 1 { "is an axis" } else { "are axes" },
            join(to.iter().map(code), " and "),
            if to.len() == 1 { "is a level" } else { "are levels" },
            if lines.len() == 1 { "this line is" } else { "these lines are" },
        );
        let to = axes.into_iter().filter_map(|(a, levels)| Some((What::Axis(Ident::new(a.as_str())?), levels.into_iter().filter_map(|l| self.level(l)).collect()))).collect();
        Some(Wrong { message, pos: levels[0].pos, to })
    }

    fn on_all(&self, lines: &[&'a Line]) -> Option<Wrong> {
        let mut to = vec![];
        let mut pos = None;
        for line in lines {
            let LineKind::Divide { levels, what } = &line.kind else { continue };
            pos = pos.or(levels.iter().find(|l| self.is_whole(&l.name)));
            let others: Vec<Name> = levels.iter().map(|l| l.name.clone()).filter(|l| !self.is_whole(l)).collect();
            let alone = |over: &[Name]| self.with(vec![divide(over, what)]).problems.is_empty();
            if if others.is_empty() { self.inside().iter().any(|l| alone(std::slice::from_ref(l))) } else { alone(&others) } {
                to.push((what.clone(), if others.is_empty() { vec![levels[0].name.clone()] } else { others }));
            }
        }
        let whole = pos?;
        let all = self.plan.levels.iter().map(|l| l.count).product();
        let message = format!("`{}` is the group of all {}, so nothing can be divided over it", whole.name, counted(all, self.topology.device.as_str()));
        Some(Wrong { message, pos: whole.pos, to })
    }

    /// The levels that can stand for the whole group: the outermost one that fits, and as many as fit.
    fn choices(&self, wrong: &[Wrong], right: &[Line]) -> Vec<Vec<Name>> {
        let all = self.inside();
        let fits = |over: &[Name]| self.with(self.put(wrong, right, over)).problems.is_empty();
        let free = |over: &[Name]| fits(over) && !self.in_the_way(&self.put(wrong, right, over), right.len());
        let among = |fits: &dyn Fn(&[Name]) -> bool| -> Vec<Vec<Name>> {
            let single: Vec<Name> = all.iter().filter(|l| fits(std::slice::from_ref(l))).cloned().collect();
            let most = [all.clone(), single.clone()].into_iter().find(|over| over.len() > 1 && fits(over));
            single.first().map(|l| vec![l.clone()]).into_iter().chain(most).collect()
        };
        Some(among(&free)).filter(|all| !all.is_empty()).unwrap_or_else(|| among(&fits))
    }

    /// Whether a line from `new` on divides an axis over a level that divides another axis of the same value. That can often be compiled, but
    /// more is sent then.
    fn in_the_way(&self, lines: &[Line], new: usize) -> bool {
        let values = || self.reached.iter().flat_map(|f| f.inputs.iter().map(|i| &i.value).chain(f.steps.iter().flat_map(|s| &s.outputs)));
        let meet = |a: &Ident, b: &Ident| values().any(|v| [a, b].iter().all(|x| v.axes.iter().any(|(y, _)| y == x.as_str())));
        let clash = |a: &Line, b: &Line| match (&a.kind, &b.kind) {
            (LineKind::Divide { levels, what: What::Axis(a) }, LineKind::Divide { levels: others, what: What::Axis(b) }) => {
                levels.iter().any(|l| others.iter().any(|o| o.name == l.name)) && meet(a, b)
            }
            _ => false,
        };
        (new..lines.len()).any(|k| lines[..k].iter().any(|l| clash(l, &lines[k])))
    }

    fn with(&self, lines: Vec<Line>) -> Tried {
        let placement = Placement { lines, ..self.placement.clone() };
        let problems = placement.bind(self.flat, self.topology).err().unwrap_or_default();
        Tried { placement, problems }
    }

    /// All lines, with `over` for the level that is all of the devices.
    fn put(&self, wrong: &[Wrong], right: &[Line], over: &[Name]) -> Vec<Line> {
        let mut lines = right.to_vec();
        for (what, levels) in wrong.iter().flat_map(|w| &w.to) {
            let line = divide(&self.over(levels, over), what);
            if lines.iter().all(|l| l.kind.to_string() != line.kind.to_string()) {
                lines.push(line);
            }
        }
        lines
    }

    fn over(&self, levels: &[Name], whole: &[Name]) -> Vec<Name> {
        let named = |l: &Name| levels.contains(l) || levels.iter().any(|x| self.is_whole(x)) && whole.contains(l);
        self.inside().into_iter().filter(|l| named(l)).collect()
    }

    fn write(&self, w: &Wrong, over: &[Name], found: &[Vec<Name>], lines: &[Line]) -> Help {
        let all = self.inside();
        let why = if !w.to.iter().any(|(_, levels)| levels.iter().any(|l| self.is_whole(l))) {
            "write ".to_string()
        } else if found.len() == 1 {
            "to divide over the devices in it, write ".to_string()
        } else if over.len() == all.len() {
            format!("to divide over all {}, write ", counted(self.plan.levels.iter().map(|l| l.count).product(), self.topology.device.as_str()))
        } else {
            format!("to divide over {}{}, write ", join(over.iter().map(code), " and "), if over.len() == 1 { " only" } else { "" })
        };
        self.lines(w, over, lines).0.into_iter().fold(Help::from(why), Help::with)
    }

    /// `chip: ffn and chip: head`: with the lines that have the same levels already. In Python they are one entry, and a second one with this key would
    /// silently replace the first.
    fn lines(&self, w: &Wrong, over: &[Name], lines: &[Line]) -> Help {
        let mut keys: Vec<String> = vec![];
        for (_, levels) in &w.to {
            let key = join(self.over(levels, over), ",");
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        let same = |key: &String| lines.iter().filter(|l| matches!(&l.kind, LineKind::Divide { levels, .. } if join(levels, ",") == *key)).map(|l| Words::from(&l.kind)).collect::<Vec<_>>();
        Help(keys.iter().flat_map(same).enumerate().flat_map(|(k, l)| (k > 0).then(|| Words::from(" and ")).into_iter().chain([l])).collect())
    }

    /// Nothing fits, so the next mistake is said at once.
    fn why_not(&self, w: &Wrong, lines: &[Line]) -> Vec<Help> {
        let tried = self.with(lines.to_vec());
        let Some(p) = tried.problems.into_iter().next() else { return vec![] };
        let shown = self.lines(w, &self.inside(), &tried.placement.lines);
        let first = shown.0.into_iter().fold(Help::default(), Help::with).with(format!(" does not fit: {}", p.message));
        std::iter::once(first).chain(p.help).collect()
    }
}

fn divide(over: &[Name], what: &What) -> Line {
    let levels = over.iter().map(|l| LevelRef { name: l.clone(), pos: Pos::NONE }).collect();
    Line { comments: Default::default(), kind: LineKind::Divide { levels, what: what.clone() } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::flat;
    use moonlet::Topology;
    use test_case::test_case;

    const PODS: &str = "level chip device\nlevel node = chip × 2  nvlink bw=100\nlevel rack = node × 2  ib bw=12\n";

    fn helps(lines: &str) -> Vec<String> {
        let model = flat("f(x : {t:8, h:8}, w : {h:8, a:8}):\n  return x *[h] w\n");
        let placement = Placement::parse(&format!("place f on G:\n{lines}")).unwrap();
        placement.bind(&model, &Topology::parse("", PODS).unwrap()).unwrap_err().into_iter().flat_map(|p| p.help).map(|h| h.to_string()).collect()
    }

    #[test_case("  rack: t\n" => vec!["to divide over `node` only, write `node: t`", "to divide over all 4 chips, write `node,chip: t`"]; "nothing else is divided")]
    #[test_case("  rack: t\n  chip: h\n" => vec!["to divide over the devices in it, write `node: t`"]; "the chips are taken")]
    #[test_case("  rack: t\n  node: h\n" => vec!["to divide over the devices in it, write `chip: t`"]; "the nodes are taken")]
    #[test_case("  rack: w.a\n  chip: h\n" => vec!["to divide over the devices in it, write `node: w.a`"]; "one input")]
    #[test_case("  rack: t\n  chip: hh\n" => vec!["to divide over `node` only, write `node: t`", "to divide over all 4 chips, write `node,chip: t`", "did you mean `h`?"]; "a line that is wrong in itself takes nothing")]
    #[test_case("  h: chip\n" => vec!["write `chip: h`"]; "turned")]
    #[test_case("  h: chip\n  h: node\n" => vec!["write `node,chip: h`"]; "turned, over two levels")]
    #[test_case("  t: node\n  h: chip\n" => vec!["write `node: t` and `chip: h`"]; "two are turned")]
    #[test_case("  h: rack\n  node: t\n" => vec!["to divide over the devices in it, write `chip: h`"]; "turned, and all of the devices")]
    #[test_case("  h: chip\n  chip: h\n" => vec!["write `chip: h`"]; "the right line is there too")]
    #[test_case("  rack: t\n  rack: h\n" => vec!["`node,chip: t` and `node,chip: h` does not fit: `x` has the axes `t` and `h`, and both are divided over the same devices", "divide the devices among them, as in `node,chip: (t · h)`"]; "nothing fits")]
    fn what_is_shown(lines: &str) -> Vec<String> {
        helps(lines)
    }
}
