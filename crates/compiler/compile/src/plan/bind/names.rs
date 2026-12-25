use super::made::instead;
use super::Binder;
use crate::error::Res;
use crate::placement::{InputAxis, LevelRef, LineKind, ValueRef, What, TIME};
use crate::plan::results::called;
use crate::plan::table::{AxisId, FunctionId, LevelId, ValueId};
use moonlet::counted;
use moonlet_logical::flat::{LineName, Value};
use moonlet_logical::{near, Help, Ident, Pos, Words};
use moonlet_utils::text::join;
use std::collections::BTreeSet;

impl<'a> Binder<'a> {
    pub(super) fn find_axis(&mut self, a: &Ident) -> Res<AxisId> {
        if let Some(&id) = self.axis_ids.get(a.as_str()) {
            return Ok(id);
        }
        let function = self.placement.function.as_str();
        let made = self.reached.iter().flat_map(|f| &f.steps).flat_map(|s| &s.outputs).any(|v| v.axes.iter().any(|(x, _)| x == a.as_str()));
        if made {
            let help = instead(&self.reached, function, a.as_str(), |x| self.axis_ids.contains_key(x)).unwrap_or("computed values are divided like the inputs they are made of".to_string());
            return self.fail(a.pos, format!("no input of {function} has the axis {a}"), help);
        }
        let help = near(a.as_str(), self.axis_ids.keys().copied()).map_or(String::new(), |n| format!("did you mean {n}?"));
        self.fail(a.pos, format!("there is no axis {a} in {function}"), help)
    }

    pub(super) fn find_size(&mut self, a: AxisId, pos: Pos) -> Res<usize> {
        match self.plan.axes[a].size {
            Some(0) => {
                let name = self.plan.axes[a].name.clone();
                self.fail(pos, format!("{name} has no entries"), "")
            }
            Some(n) => Ok(n),
            None => {
                let name = self.plan.axes[a].name.clone();
                self.fail(pos, format!("the size of {name} is not known, so it cannot be divided"), format!("write dim {name}:<number> in the logical file"))
            }
        }
    }

    pub(super) fn find_level(&mut self, l: &LevelRef) -> Res<LevelId> {
        let Some(id) = self.plan.levels.ids().find(|i| self.plan.levels[*i].name == l.name) else {
            let all: Vec<_> = self.plan.levels.iter().map(|l| format!("{} ({})", l.name, l.count)).collect();
            let whole = self.topology.levels.last().is_some_and(|x| x.name == l.name);
            if whole {
                let (all, device) = (self.plan.levels.iter().map(|l| l.count).product(), &self.topology.device);
                let message = format!("{} is the group of all {}, so nothing can be divided over it", l.name, counted(all, device.as_str()));
                return self.fail(l.pos, message, self.without(l));
            }
            let help = match near(l.name.as_str(), self.plan.levels.iter().map(|l| l.name.as_str())) {
                Some(n) => format!("did you mean {n}?").into(),
                None if l.name.as_str() == TIME => Help::from("to compute an axis in pieces, one after the other, say how many: ").with(Words::line(TIME, format!("{}:8", self.divides(l).map_or("tok", |a| a.as_str())))),
                None => Help::default(),
            };
            return self.fail(l.pos, format!("the topology has no level {} to divide something over. It has {}", l.name, all.join(", ")), help);
        };
        // `level node[1] = chip × 4` changes how many chips there are
        if let Some(o) = self.topology.overrides.iter().find(|o| o.sub == l.name && o.count != self.plan.levels[id].count) {
            let (name, index) = (o.name.clone(), o.index);
            return self.fail(l.pos, format!("not every {name} has the same number of {}: {name}[{index}] is different", l.name), "nothing can be divided over such a level yet");
        }
        Ok(id)
    }

    /// The line with this level, over the devices in it instead. An axis that is wrong too is not repeated.
    fn without(&self, whole: &LevelRef) -> Help {
        let line = self.placement.lines.iter().find_map(|line| match &line.kind {
            LineKind::Divide { levels, .. } if levels.iter().any(|l| std::ptr::eq(l, whole)) => Some(levels),
            _ => None,
        });
        let Some(line) = line else { return Help::default() };
        let others: Vec<&str> = line.iter().filter(|l| l.name != whole.name).map(|l| l.name.as_str()).collect();
        let inside: Vec<&str> = self.plan.levels.iter().map(|l| l.name.as_str()).collect();
        let (before, written) = (join(if others.is_empty() { &inside } else { &others }, ","), join(line, ","));
        match self.divides(whole).filter(|a| self.axis_ids.contains_key(a.as_str())) {
            Some(a) => Help::from("to divide over the devices in it, write ").with(Words::line(before, a.as_str())),
            None => format!("to divide over the devices in it, write {before} in place of {written}").into(),
        }
    }

    /// The only axis that the line with this level divides.
    pub(super) fn divides(&self, l: &LevelRef) -> Option<&'a Ident> {
        self.placement.lines.iter().find_map(|line| match &line.kind {
            LineKind::Divide { levels, what: What::Axis(a) } if levels.iter().any(|o| std::ptr::eq(o, l)) => Some(a),
            _ => None,
        })
    }

    /// And how many devices they distinguish.
    pub(super) fn find_levels(&mut self, all: &[LevelRef]) -> Res<(Vec<LevelId>, usize)> {
        let found: Vec<Res<LevelId>> = all.iter().map(|l| self.find_level(l)).collect();
        let found: Vec<LevelId> = found.into_iter().collect::<Res<_>>()?;
        if let Some(k) = (1..found.len()).find(|k| found[k - 1] >= found[*k]) {
            let (a, b) = (&all[k - 1].name, &all[k].name);
            if a == b || found[..k].contains(&found[k]) {
                return self.fail(all[k].pos, format!("the level {b} is there twice"), "");
            }
            let order = |axis| Words::line(format!("{axis} →"), format!("({})", join(all, "·")));
            let help = self.divides(&all[k]).map_or(Help::default(), |a| Help::from("to number the pieces in another order, add a line such as ").with(order(a)));
            return self.fail(all[k].pos, format!("{b} is outside of {a}, so it has to come first"), help);
        }
        match found.iter().try_fold(1usize, |n, l| n.checked_mul(self.plan.levels[*l].count)) {
            Some(n) => Ok((found, n)),
            None => self.fail(all[0].pos, "there are too many devices", ""),
        }
    }

    /// The layers of a weight in a group have no names of their own.
    pub(super) fn inputs_called(&self, x: &InputAxis) -> (String, Vec<ValueId>) {
        let path = x.input.iter().map(|p| p.as_str()).collect::<Vec<_>>().join(".");
        let f = &self.plan.functions[FunctionId::FIRST];
        let found = f.values.ids().filter(|v| f.values[*v].path == path || f.values[*v].name == path && f.values[*v].own_file.is_none()).collect();
        (path, found)
    }

    /// `None` if it is an input.
    pub(super) fn result(&self, x: &InputAxis) -> Option<&'a Value> {
        let name = called(self.reached[0], &self.inputs_called(x).0)?;
        self.reached[0].steps.iter().flat_map(|s| &s.outputs).find(|v| v.name == name)
    }

    /// In each of the calls, and in each layer that was written out. With the function that has it.
    pub(super) fn find_value(&mut self, v: &ValueRef) -> Res<Vec<(FunctionId, &'a Value)>> {
        let (path, pos) = (v.to_string(), v.0[0].pos);
        let placed = self.placement.function.as_str();
        let (function, name) = match &v.0[..] {
            [name] => (placed, name.as_str()),
            [function, name] => (function.as_str(), name.as_str()),
            _ => ("", ""),
        };
        let inputs: Vec<(FunctionId, &Value)> = self.reached[0].inputs.iter().filter(|i| i.path == path).map(|i| (FunctionId::FIRST, &i.value)).collect();
        if let Some((_, x)) = inputs.first() {
            if x.axes.iter().any(|(a, _)| self.axis_ids.get(a.as_str()).is_some_and(|a| self.layer_axes.contains(a))) {
                return self.fail(pos, format!("not supported yet: {path} has an entry for each layer, and each layer reads its own"), "");
            }
            self.one_line(pos, &path, LineName::lines(&self.reached, function, name) + 1)?;
            return Ok(inputs);
        }
        let mut found = vec![];
        let mut others: BTreeSet<String> = BTreeSet::new();
        for (f, g) in self.plan.functions.ids().zip(&self.reached) {
            for (value, written) in g.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written)) {
                if written.0.iter().any(|n| (n.function.as_str(), n.name.as_str()) == (function, name)) {
                    found.push((f, value));
                }
                others.extend(written.0.iter().map(|n| if n.function == placed { n.name.clone() } else { format!("{}.{}", n.function, n.name) }));
            }
        }
        if !found.is_empty() && (v.0.len() == 1 || function != placed) {
            self.one_line(pos, &path, LineName::lines(&self.reached, function, name))?;
            return Ok(found);
        }
        if self.axis_ids.contains_key(path.as_str()) {
            let names: Vec<&str> = self.plan.levels.iter().map(|l| l.name.as_str()).collect();
            let inner = names[names.len() - 1];
            let help = Help::from("a line such as ").with(Words::line(inner, path.as_str())).with(" divides an axis in all values");
            let help = if let [.., outer, inner] = names[..] { help.with(", and ").with(Words::line(format!("{path} →"), format!("({inner}·{outer})"))).with(" says how its pieces are numbered") } else { help };
            return self.fail(pos, format!("{path} is an axis, and → whole or → <level>: <axis> is about a value"), help);
        }
        let last = v.0.last().map_or("", |n| n.as_str());
        let same: Vec<&str> = others.iter().map(|o| o.as_str()).filter(|o| o.rsplit('.').next() == Some(last)).collect();
        let help = match near(&path, others.iter().map(|o| o.as_str()).chain(self.reached[0].inputs.iter().map(|i| i.path.as_str()))) {
            _ if !same.is_empty() => format!("did you mean {}?", same.join(" or ")),
            Some(n) => format!("did you mean {n}?"),
            None => format!("a line can name an input of {placed}, or what a line of the model makes: k, or attention.k in a function that is called"),
        };
        self.fail(pos, format!("{placed} has no value {path}"), help)
    }

    /// A name that means different values cannot say which of them is changed.
    pub(super) fn one_line(&mut self, pos: Pos, path: &str, values: usize) -> Res<()> {
        if values < 2 {
            return Ok(());
        }
        self.fail(pos, format!("{path} is the name of {values} values, one after the other, and this does not say which"), "give the value a name of its own in the model")
    }

    pub(super) fn has_axis(&mut self, v: &ValueRef, found: &[(FunctionId, &Value)], axis: &Ident) -> Res<()> {
        let Some((_, x)) = found.iter().find(|(_, x)| !x.axes.iter().any(|(a, _)| a == axis.as_str())) else { return Ok(()) };
        let has: Vec<&str> = x.axes.iter().map(|(a, _)| a.as_str()).collect();
        self.fail(axis.pos, format!("{v} has no axis {axis}. It has {}", has.join(", ")), "")
    }
}
