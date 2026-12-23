//! Lines that divide a value in another way after it is made.

use super::{Binder, Pieces, Share};
use crate::error::Res;
use crate::placement::{LineKind, Target, ValueRef};
use crate::plan::Change;
use crate::plan::results::{new_names, result_names, NEW};
use crate::plan::table::FunctionId;
use moonlet_logical::flat::Value;
use moonlet_logical::{Pos, MAX_PROBLEMS};

impl<'a> Binder<'a> {
    pub(super) fn change_all(&mut self) {
        for line in &self.placement.lines {
            if let (LineKind::Change { values, to }, true) = (&line.kind, self.errors.len() < MAX_PROBLEMS) {
                let _ = self.change(values, to);
            }
        }
    }

    pub(super) fn change(&mut self, values: &[ValueRef], to: &Target) -> Res<()> {
        let empty = values.is_empty() || values.iter().any(|v| v.0.is_empty()) || matches!(to, Target::Over { levels, .. } if levels.is_empty());
        if empty {
            return self.fail(Pos::NONE, format!("a line was built with an empty list: → {to}"), "");
        }
        let found: Vec<Res<Vec<(FunctionId, &Value)>>> = values.iter().map(|v| self.find_value(v)).collect();
        let over = match to {
            Target::Whole => None,
            Target::Over { levels, axis } => Some((self.find_levels(levels)?, levels, axis)),
        };
        // all values have the same new pieces, so what is to say about these is said once
        let mut pieces: Option<Pieces> = None;
        for (v, found) in values.iter().zip(found) {
            let Ok(found) = found else { continue };
            let pos = v.0[0].pos;
            if let Some((_, x)) = found.iter().find(|(_, x)| matches!(over, Some((_, _, None))) && x.axes.iter().any(|(a, _)| a == "whole")) {
                return self.fail(pos, format!("{} has an axis with the name whole, so this can mean two things", x.name), "give the axis another name in the model");
            }
            if let Some(((over, devices), levels, Some(axis))) = &over {
                self.has_axis(v, &found, axis)?;
                if pieces.is_none() {
                    let size = found[0].1.axes.iter().find(|(a, _)| a == axis.as_str()).and_then(|(_, n)| *n);
                    let name = &found[0].1.axes.iter().find(|(a, _)| a == axis.as_str()).expect("it was looked for above").0;
                    let id = self.axis(name, size).or_else(|p| self.fail(axis.pos, p.message, ""))?;
                    if self.layer_axes.contains(&id) {
                        return self.fail(axis.pos, "layers cannot be divided for one value only", &format!("write a line that divides {axis} everywhere"));
                    }
                    let share = Share { axis: id, size: self.find_size(id, axis.pos)?, pieces: None, pos: axis.pos };
                    let d = self.give(vec![share], over, *devices, levels)?.remove(0);
                    self.cut(&d, levels)?;
                    pieces = Some(d);
                }
            }
            let k = self.plan.changes.len();
            let mut names = vec![];
            for (f, value) in found {
                let renamed = if f == FunctionId::FIRST { result_names(self.reached[0]).remove(value.name.as_str()) } else { None };
                names.push(renamed.map_or(value.name.clone(), |n| n.to_string()));
                if f == FunctionId::FIRST {
                    names.extend(new_names(self.reached[0]).get(value.name.as_str()).map(|n| format!("{n}.{NEW}")));
                }
                if self.plan.functions[f].changes.insert(value.name.clone(), k).is_some() {
                    return self.fail(pos, format!("{v} is changed twice"), "one line says all that becomes of a value");
                }
            }
            let levels = over.as_ref().map(|((l, _), ..)| l.clone());
            self.plan.changes.push(Change { of: v.to_string(), pos, names, line: values[0].0[0].pos, levels, to: None });
            self.changed.push(pieces.clone());
        }
        Ok(())
    }

    /// Fills in the digits of the changes.
    pub(super) fn changes_over(&mut self) {
        for (k, d) in std::mem::take(&mut self.changed).into_iter().enumerate() {
            let Some(d) = d else { continue };
            let digits = self.digits_of(&d);
            if let Some(l) = self.plan.layers.as_ref().filter(|l| l.digits.iter().any(|x| digits.contains(x))) {
                let message = format!("{} is divided over the same devices as the layers of {}", self.plan.axes[d.axis].name, self.plan.axes[l.axis].name);
                let _: Res<()> = self.fail(d.pos, message, "every layer is only on some of these devices, so they cannot hold pieces of the same value");
            }
            self.plan.changes[k].to = Some((d.axis, digits));
        }
    }
}
