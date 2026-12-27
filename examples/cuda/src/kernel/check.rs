//! A description of a kernel that does not say all that it has to is refused.

use super::{Kernel, KernelError, Of, Over, Type, Value};

impl Kernel {
    pub(super) fn error(&self, text: impl Into<String>) -> KernelError {
        KernelError::Kernel { kernel: self.name.clone(), text: text.into() }
    }

    pub(super) fn check(&self) -> Result<(), KernelError> {
        if !self.types.contains_key("y") || self.all().any(|of| !self.types.contains_key(&format!("{of:?}"))) {
            return Err(self.error("`types` needs `x0`, `x1`, … without a gap, and `y`, and then `y1`, … if there are more results"));
        }
        self.check_args()?;
        self.check_numbers()?;
        self.check_loops()
    }

    fn knows(&self, of: &Of) -> bool {
        self.all().any(|o| o == *of)
    }

    fn check_args(&self) -> Result<(), KernelError> {
        for value in self.args.iter().map(|a| &a.value).chain(self.needs.keys()) {
            if let Value::Cells(of) | Value::Step(of, _) | Value::First(of, _) | Value::Count(of, _) = value && !self.knows(of) {
                return Err(self.error(format!("there is no operand or result `{of:?}`")));
            }
        }
        for a in &self.args {
            let fits = match a.value {
                Value::Cells(_) | Value::Wrong => a.ty == Type::Ptr,
                Value::Size(_) | Value::Step(..) => matches!(a.ty, Type::I32 | Type::I64),
                Value::Attr(_) => a.ty != Type::Ptr && a.multiple == 1,
                Value::First(..) | Value::Count(..) => matches!(a.ty, Type::I32 | Type::I64) && a.multiple == 1,
                Value::Null => true,
            };
            if !fits || a.multiple == 0 {
                return Err(self.error(format!("the type or `multiple` of `{}` does not fit its value", a.name)));
            }
        }
        Ok(())
    }

    fn check_numbers(&self) -> Result<(), KernelError> {
        let inputs = self.inputs();
        if self.needs.iter().any(|(v, n)| *n < 0 || !matches!(v, Value::Step(..) | Value::Size(_))) {
            return Err(self.error("`needs` can only be about steps and sizes, and not less than 0"));
        }
        if self.block != [32 * self.warps, 1, 1] || self.warps == 0 {
            return Err(self.error("`block` is not 32 threads for each of the `warps`"));
        }
        if self.grid.is_empty() || self.grid.len() > 3 || self.grid.iter().any(|g| g.by == 0) {
            return Err(self.error("`grid` needs one to three loops, each divided by 1 or more"));
        }
        if self.keeps.iter().chain(self.rows.iter().map(|r| &r.operand)).any(|k| *k >= inputs) || self.rows.iter().any(|r| !self.knows(&r.of)) {
            return Err(self.error("`keeps` or `rows` names an operand that there is not"));
        }
        if let Some(v) = self.args.iter().map(|a| &a.value).chain(self.needs.keys()).find(|v| matches!(v, Value::Cells(of) | Value::Step(of, _) if self.is_kept(*of))) {
            return Err(self.error(format!("the result has the cells that it `keeps` already, so `{v:?}` says nothing")));
        }
        // if there are too many cells for one start, the others are started from another first cell
        let moves = |key: &String| self.grid.iter().skip(1).any(|g| self.loops.get(&g.at) == Some(&Over::Attr(key.clone())));
        if self.args.iter().any(|a| matches!(&a.value, Value::First(_, key) if moves(key))) {
            return Err(self.error("the loop of a `first` can only be the first of the `grid`"));
        }
        Ok(())
    }

    fn check_loops(&self) -> Result<(), KernelError> {
        let said = |v: &Value| self.args.iter().any(|a| a.value == *v) || self.needs.contains_key(v);
        let used = self.args.iter().map(|a| &a.value).chain(self.needs.keys()).filter_map(|v| if let Value::Size(at) | Value::Step(_, at) = v { Some(at) } else { None });
        if let Some(at) = used.chain(self.grid.iter().map(|g| &g.at)).find(|at| !self.loops.contains_key(at)) {
            return Err(self.error(format!("`loops` does not say which axes the loop `{at:?}` goes over")));
        }
        for (at, over) in &self.loops {
            if let Over::In(these) = over && (these.iter().any(|of| !self.knows(of)) || self.loops.values().filter(|o| *o == over).count() > 1) {
                return Err(self.error(format!("the axes of the loop `{at:?}` are those of an operand or a result that there is not, or also those of another loop")));
            }
            for of in self.all() {
                // the others do not have the axes
                let has = !self.is_kept(of) && if let Over::In(these) = over { these.contains(&of) } else { true };
                let step = Value::Step(of, *at);
                if has && !said(&step) {
                    return Err(self.error(format!("neither `args` nor `needs` has `step {of:?} {at:?}`, so the kernel may expect something that is not said")));
                }
            }
            if !said(&Value::Size(*at)) && !self.grid.iter().any(|g| g.at == *at && g.by == 1) {
                return Err(self.error(format!("it does not get the size of the loop `{at:?}`, and does not start once for each of its cells")));
            }
        }
        if let Some(at) = self.zeros {
            let lines = matches!(self.loops.get(&at), Some(Over::In(these)) if these.iter().all(|of| matches!(of, Of::X(_))) && these.iter().all(|of| self.inner(*of) == Some(at)));
            if !lines {
                return Err(self.error("`zeros` needs a loop `in` operands but not `y`, whose cells are lines in all of them"));
            }
        }
        if self.over.iter().any(|k| *k >= self.inputs()) {
            return Err(self.error("`over` names an operand that there is not"));
        }
        Ok(())
    }
}
