//! Code that somebody else wrote for an instruction.

use super::{strings, Emit};
use crate::numbers::Num;
use crate::source::{Emitter, Site};
use crate::Error;
use moonlet::ops::Kind;
use moonlet::{Size, Type};
use moonlet_runtime::Compute;
use moonlet_split::Step;

impl Emit<'_> {
    /// Code that somebody else wrote for an instruction. It sees only the pieces that it needs, and of the devices only the group.
    pub(super) fn given(&mut self, s: &Step, emitter: &dyn Emitter) -> Result<(), Error> {
        let c = &s.placed.instr.op;
        let collective = matches!(c.kind(), Kind::Collective(_));
        let (inputs, cuts) = self.reads(s)?;
        let outs: Vec<_> = s.placed.instr.outs().collect();
        // refused if a size is not known
        let fixed = |all: Vec<Vec<Num>>| all.iter().map(|shape| shape.iter().map(Num::fixed).collect::<Option<Vec<_>>>()).collect::<Option<Vec<_>>>().ok_or(Error::GivenSizes);
        let (inputs, outputs) = (fixed(inputs)?, fixed(self.made()?)?);
        let text = emitter.write(&Site { op: c, inputs, outputs: outputs.clone(), out: &s.placed.instr.out.ty }).map_err(|reason| Error::Line { line: s.id(), reason })?;
        let tuple = |all: Vec<String>| if let [one] = &all[..] { one.clone() } else { format!("({})", all.join(", ")) };
        let made: Vec<_> = if outs.len() == 1 { vec!["made".to_string()] } else { (0..outs.len()).map(|k| format!("made{k}")).collect() };
        let (types, id) = (tuple(vec!["Tensor".to_string(); outs.len()]), s.id());
        if collective {
            let groups = self.groups(s)?;
            let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
            self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
        }
        let call = self.function(s, &if collective { format!("Result<{types}, Reason>") } else { types }, |e| {
            e.bring(cuts)?;
            let depth = if collective { 2 } else { 1 };
            if collective {
                e.line(1, "Ok({");
            }
            text.lines().for_each(|l| e.line(depth, l));
            if collective {
                e.line(1, "})");
            }
            Ok(())
        })?;
        let failed = if collective { format!(".map_err(at(\"{id}\"))?") } else { String::new() };
        self.line(1, &format!("let {} = {call}{failed};", tuple(made.clone())));
        for (name, shape) in made.iter().zip(&outputs) {
            self.line(1, &format!("assert_eq!({name}.shape(), {shape:?});"));
        }
        for (o, (name, shape)) in outs.iter().zip(made.iter().zip(&outputs)) {
            if !collective {
                self.fill(s, &o.ty, name, shape)?;
            }
            self.rounded(s, o, name);
        }
        Ok(())
    }

    /// Writes 0 into the padded cells of a result. The code for it cannot, because it does not know the device.
    fn fill(&mut self, s: &Step, ty: &Type, y: &str, shape: &[usize]) -> Result<(), Error> {
        if !ty.axes.iter().any(|a| matches!(a.size, Size::Padded { .. })) {
            return Ok(());
        }
        let cells = self.cases(|d| Ok(Compute::with(self.program, s, d, &self.values)?.actual(ty)?))?;
        self.line(1, &format!("let {y} = {{"));
        self.choose(2, "cells", &strings(cells, |c| format!("{c:?}")));
        self.line(2, &format!("let mut y = Tensor::full(vec!{shape:?}, 0.0);"));
        self.line(2, &format!("y.put(&{:?}, &{y}.block(&cells));", vec![0; shape.len()]));
        self.line(2, "y");
        self.line(1, "};");
        Ok(())
    }
}
