//! The table of the backend: which loops belong to an instruction, and what is computed in them.

mod blocks;

use crate::loops::{Applied, Best, Lines, Lookup, Plan, Selected, Update};
use crate::PlanError;
use moonlet::ops;
use moonlet_runtime::{erf, maximum, minimum, Compute, Kernel, Kernels, Reason, RowError, Tensor};

/// A kernel for every instruction. Add more, and the table is a backend that knows them too.
pub fn kernels() -> Kernels {
    let mut all = Kernels::new("cpu");
    let def = |name| ops::find(name).expect("a standard instruction");
    let added = [
        all.add(def("matmul"), Loops(Plan::contracted, Plan::matmul)),
        all.add(def("mul"), Loops(Plan::two, |p, x, y| p.zip(x, y, |a, b| a * b))),
        all.add(def("add"), Loops(Plan::two, |p, x, y| p.zip(x, y, |a, b| a + b))),
        all.add(def("sub"), Loops(Plan::two, |p, x, y| p.zip(x, y, |a, b| a - b))),
        all.add(def("div"), Loops(Plan::two, |p, x, y| p.zip(x, y, |a, b| a / b))),
        all.add(def("reciprocal"), Loops(Plan::one, |p, x, y| p.map(x, y, f64::recip))),
        all.add(def("scale"), Loops(Plan::by, |(p, by), x, y| p.map(x, y, |v| v * by))),
        all.add(def("offset"), Loops(Plan::by, |(p, by), x, y| p.map(x, y, |v| v + by))),
        all.add(def("maximum"), Loops(Plan::two, |p, x, y| p.zip(x, y, maximum))),
        all.add(def("minimum"), Loops(Plan::two, |p, x, y| p.zip(x, y, minimum))),
        all.add(def("clamp_min"), Loops(Plan::by, |(p, by), x, y| p.map(x, y, |v| maximum(v, *by)))),
        all.add(def("clamp_max"), Loops(Plan::by, |(p, by), x, y| p.map(x, y, |v| minimum(v, *by)))),
        all.add(def("sqrt"), Loops(Plan::one, |p, x, y| p.map(x, y, f64::sqrt))),
        all.add(def("exp"), Loops(Plan::one, |p, x, y| p.map(x, y, f64::exp))),
        all.add(def("log"), Loops(Plan::one, |p, x, y| p.map(x, y, f64::ln))),
        all.add(def("erf"), Loops(Plan::one, |p, x, y| p.map(x, y, erf))),
        all.add(def("cos"), Loops(Plan::one, |p, x, y| p.map(x, y, f64::cos))),
        all.add(def("sin"), Loops(Plan::one, |p, x, y| p.map(x, y, f64::sin))),
        all.add(def("causal_inf"), Loops(Plan::three, |p, x, y| p.causal(x, y, f64::NEG_INFINITY))),
        all.add(def("causal_zero"), Loops(Plan::three, |p, x, y| p.causal(x, y, 0.0))),
        all.add(def("silu"), Loops(Plan::one, |p, x, y| p.map(x, y, |v| v / (1.0 + (-v).exp())))),
        all.add(def("softmax"), Loops(Lines::over, Lines::softmax)),
        all.add(def("rmsnorm"), Loops(Lines::normed, |(p, eps), x, y| p.rmsnorm(*eps, x, y))),
        all.add(def("rotate_half"), Loops(Lines::halves, Lines::rotate_half)),
        all.add(def("amax"), Loops(Lines::extreme, Lines::amax)),
        all.add(def("topk"), Largest),
        all.add(def("sum"), Loops(Plan::summed, |p, x, y| p.sum(x, y, |v| v))),
        all.add(def("sumsq"), Loops(Plan::summed, |p, x, y| p.sum(x, y, |v| v * v))),
        all.add(def("rmsnorm_apply"), Loops(Applied::of, Applied::rmsnorm_apply)),
        // the executor rounds to the element type of the result
        all.add(def("convert"), Same(Plan::one)),
        all.add(def("copy"), Same(Plan::one)),
        all.add(def("rename"), Same(Plan::renamed)),
        all.add(def("unflatten"), Same(Plan::regrouped)),
        all.add(def("flatten"), Same(Plan::regrouped)),
        all.add(def("select"), Loops(Selected::entry, Selected::select)),
        all.add(def("cut"), Loops(Selected::cut, Selected::select)),
        all.add(def("join"), Loops(Selected::joined, |parts, x, y| parts.iter().zip(x).for_each(|(p, x)| p.join(x, y)))),
        all.add(def("lookup"), Loops(Lookup::of, Lookup::lookup)),
        all.add(def("update"), Rows),
        all.add_fn(def("position"), blocks::position),
        all.add_fn(def("pad"), blocks::pad),
        all.add_fn(def("trim"), blocks::trim),
    ];
    added.into_iter().collect::<Result<(), _>>().expect("different names");
    all.imitate_memories();
    all
}

/// The first function finds the loops, or why the instruction is not possible. The second one gets the cells that every operand reads, and those of the
/// result, which are 0.
struct Loops<P, R>(fn(&Compute) -> Result<P, PlanError>, fn(&P, &[&[f64]], &mut [f64]) -> R);

impl<P, R: RowOutcome> Kernel for Loops<P, R> {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        self.0(c)?;
        Ok(())
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let plan = self.0(c)?;
        let read = (0..c.op.operands().len()).map(|k| c.read(k, inputs)).collect::<Result<Vec<_>, Reason>>()?;
        let mut y = Tensor::full(blocks::shape(c)?, 0.0);
        self.1(&plan, &read.iter().map(|x| x.data()).collect::<Vec<_>>(), y.data_mut()).into_result()?;
        Ok(vec![y])
    }
}

/// For instructions that only copy cells. If all of them stay in their places, the result shares them with the operand.
struct Same(fn(&Compute) -> Result<Plan<2>, PlanError>);

impl Same {
    fn copy(&self) -> Loops<Plan<2>, ()> {
        Loops(self.0, |p, x, y| p.map(x, y, |v| v))
    }
}

impl Kernel for Same {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        self.copy().supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let shape = blocks::shape(c)?;
        if !self.0(c)?.keeps_places(shape.iter().product()) {
            return self.copy().run(c, inputs);
        }
        Ok(vec![c.read(0, inputs)?.reshaped(shape)])
    }
}

/// `topk`, which has two results of the same shape.
struct Largest;

impl Kernel for Largest {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Best::of(c)?;
        Ok(())
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let (plan, x) = (Best::of(c)?, c.read(0, inputs)?);
        let shape = blocks::shape(c)?;
        let [mut y, mut at] = [Tensor::full(shape.clone(), 0.0), Tensor::full(shape, 0.0)];
        plan.topk(x.data(), [y.data_mut(), at.data_mut()]);
        Ok(vec![y, at])
    }
}

/// `update`. If the whole table is read, the rows are written over those of the table, which is copied only if somebody else needs it.
struct Rows;

impl Kernel for Rows {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Loops(Update::of, Update::update).supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        self.run_reusing_inputs(c, inputs.iter().map(|x| (*x).clone()).collect())
    }

    fn run_reusing_inputs(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        let plan = Update::of(c)?;
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let shape = blocks::shape(c)?;
        if inputs[0].shape() != shape || !plan.kept.keeps_places(shape.iter().product()) {
            return Loops(Update::of, Update::update).run(c, &refs);
        }
        let [ids, value] = [c.read(1, &refs)?.into_owned(), c.read(2, &refs)?.into_owned()];
        let mut table = inputs.into_iter().next().expect("the table was just read");
        plan.put(ids.data(), value.data(), table.data_mut())?;
        Ok(vec![table])
    }
}

/// Nothing, or an error if it depends on the values whether it is possible.
trait RowOutcome {
    fn into_result(self) -> Result<(), RowError>;
}

impl RowOutcome for () {
    fn into_result(self) -> Result<(), RowError> {
        Ok(())
    }
}

impl RowOutcome for Result<(), RowError> {
    fn into_result(self) -> Result<(), RowError> {
        self
    }
}
