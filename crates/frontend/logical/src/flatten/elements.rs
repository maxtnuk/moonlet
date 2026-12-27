use super::body::Scope;
use super::value::Tensor;
use super::{Checker, Reported, Res};
use crate::error::{some, Problem};
use crate::syntax::{Elem, Pos};
use moonlet::dtype::{self, Elem as Stored};
use moonlet::shapes::Row;
use moonlet::{near, Name};

impl<'a> Checker<'a> {
    /// No mistake if the element types are only assumed: the function can be meant for others.
    pub(super) fn unfit(&mut self, sc: &Scope, pos: Pos, message: String, help: &str) -> Reported {
        self.unlike(sc, pos, message, help, &[])
    }
    /// The same for the element types of `from`. The help names those that nobody wrote: `f32` is then in no line that the user can look for.
    pub(super) fn unlike(&mut self, sc: &Scope, pos: Pos, message: String, help: &str, from: &[&Tensor]) -> Reported {
        if self.assumed {
            return Reported;
        }
        let unsaid = from.iter().filter_map(|t| Some(format!("or write an element type for {}: it has none, so it is `{}`", t.unsaid.as_ref()?, t.stored())));
        self.report(unsaid.fold(Problem::error(pos, message).help(help), Problem::help), &sc.calls)
    }
    pub(super) fn elem(&mut self, e: &Elem, sc: &Scope) -> Res<Stored> {
        let name = e.dtype.as_str();
        let Some(dtype) = self.dtypes.find(name) else {
            let all = self.dtypes.names();
            let message = format!("there is no element type `{name}`. There are {}", some(all.iter().copied()));
            if near(name, all.iter().copied()).is_none() {
                let help = "write one of these. A new one is written in Rust, and `examples/nvfp4` in the repository of Moonlet is one";
                return Err(self.report(Problem::error(e.dtype.pos, message).help(help), &sc.calls));
            }
            return Err(self.unknown(&sc.calls, e.dtype.pos, message, name, all.into_iter()));
        };
        match (&e.along, dtype.block_size()) {
            (Some(a), 1) => return Err(self.fail(sc, a.pos, format!("every cell of `{name}` is stored by itself, so it is written without `({a})`"))),
            (None, n) if n > 1 => return Err(self.fail(sc, e.dtype.pos, format!("{n} cells of `{name}` share a scale, so it has to say along which axis: `{name}(<axis>)`"))),
            _ => {}
        }
        let along = e.along.as_ref().map(|a| Name::new(&sc.axis(a)).expect("the names of axes are names in the IR too"));
        Ok(Stored { dtype, along })
    }
    pub(super) fn can_store(&mut self, e: &Stored, axes: &[String], what: &str, pos: Pos, sc: &Scope) -> Res<()> {
        let Some(a) = e.along.as_ref().map(|a| a.as_str()) else { return Ok(()) };
        if !axes.iter().any(|x| x == a) {
            let message = format!("{what} has no axis `{a}`, along which cells of `{}` share a scale", e.dtype.name());
            return Err(self.report(Problem::shapes(pos, (message, vec![Row::new("axes", axes)])), &sc.calls));
        }
        let block = e.dtype.block_size();
        if let Some(max) = self.bounds.get(a) {
            let message = format!("{block} neighbouring cells of `{}` share a scale, but the size of `{a}` is known only when the program starts (at most {max}), so the last group can be incomplete", e.dtype.name());
            return Err(self.unfit(sc, pos, message, &format!("use another axis for the groups, or write a number in the `dim` line of `{a}`")));
        }
        match self.sizes.get(a) {
            Some(n) if !n.is_multiple_of(block) => Err(self.fail(sc, pos, format!("{block} neighbouring cells of `{}` share a scale, and the {n} entries of `{a}` do not make whole groups", e.dtype.name()))),
            _ => Ok(()),
        }
    }
    /// The element type of a result: that of the operands whose cells can be added. They must agree.
    pub(super) fn computed(&mut self, sc: &Scope, pos: Pos, from: &[&Tensor]) -> Res<Stored> {
        let mut adds = from.iter().map(|t| t.stored()).filter(|e| e.dtype.supports_addition());
        match (adds.next(), adds.next()) {
            (Some(a), Some(b)) if a != b => Err(self.unlike(sc, pos, format!("the left side is `{a}` and the right side is `{b}`"), &format!("nothing is converted by itself; write `convert(…, to={a})` or `convert(…, to={b})`"), from)),
            (Some(a), _) => Ok(a.clone()),
            (None, _) => {
                let e = from[0].stored();
                Err(self.unfit(sc, pos, format!("the values of `{e}` cannot be added, so nothing says which element type the result has"), "convert one operand first, as in `convert(…, to=f32)`"))
            }
        }
    }
    pub(super) fn positions(&mut self, sc: &Scope, pos: Pos, ids: &Tensor, axis: &str) -> Res<()> {
        let e = ids.stored();
        if e.dtype.precision() == dtype::Precision::Integer {
            return Ok(());
        }
        Err(self.unfit(sc, pos, format!("these are numbers of entries of `{axis}`, so they have to be whole numbers, but are `{e}`"), "write the element type where they come in, as in `ids : {tok} i32`"))
    }
    /// Whether one entry of `axis` can be read by itself, as each layer does.
    pub(super) fn can_divide(&mut self, sc: &Scope, pos: Pos, t: &Tensor, axis: &str) -> Res<()> {
        match &t.elem {
            Some(e) if e.along.as_ref().is_some_and(|a| a.as_str() == axis) => {
                Err(self.fail(sc, pos, format!("one entry of `{axis}` cannot be read by itself, because cells of `{}` share a scale along it", e.dtype.name())))
            }
            _ => Ok(()),
        }
    }
}
