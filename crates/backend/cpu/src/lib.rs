//! A plain CPU backend: simple loops on one thread, written to be read and not to be fast.
//!
//! It executes every compute instruction of the core form. SPEC 3.3 has the formulas. [`Backend::supports`] refuses what is
//! missing, such as a `rename` with a range condition, before a run starts. [`kernels`] has the same functions in a table to
//! which others can be added.
//!
//! - Cells are matched by the **names** of their axes. The order in which a value has its axes makes no difference.
//! - **Padded cells** are not computed with, and in every result they are 0, as its type says.

mod cells;
mod error;
mod lines;
mod lookup;
mod padding;
mod plan;
mod position;
mod regroup;
mod select;

pub use error::PlanError;
pub use moonlet_runtime::{pad_cells, trim_cells};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// The loops of every instruction on one device, or why it is not possible. `moonlet-codegen` writes its source from them, so that both add in
/// the same order.
pub mod loops {
    pub use crate::cells::{contracted, one, renamed, three, two};
    pub use crate::lines::{applied, best, extreme, halves, over, summed, Applied, Best, Lines};
    pub use crate::lookup::{rows, written, Lookup, Update};
    pub use crate::plan::{Loop, Plan};
    pub use crate::regroup::regrouped;
    pub use crate::select::{cut, joined, selected, Selected};
}

use crate::plan::Plan;
use moonlet::ops;
use moonlet_runtime::{Backend, Compute, Kernel, Kernels, Reason, RowError, Tensor};
use std::sync::LazyLock;

/// The backend. It has no state. All memories of a topology are the memory of the host here ([`Backend::imitates_memories`]).
pub struct Cpu;

static KERNELS: LazyLock<Kernels> = LazyLock::new(kernels);

impl Backend for Cpu {
    fn name(&self) -> &str {
        KERNELS.name()
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        KERNELS.supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        KERNELS.run(c, inputs)
    }

    fn run_all(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        KERNELS.run_all(c, inputs)
    }

    fn run_over(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        KERNELS.run_over(c, inputs)
    }

    fn imitates_memories(&self) -> bool {
        KERNELS.imitates_memories()
    }
}

/// The functions of this backend, one for every instruction. Add more, and the table is a backend that knows them too.
pub fn kernels() -> Kernels {
    let mut all = Kernels::new("cpu");
    let def = |name| ops::find(name).expect("a standard instruction");
    let added = [
        all.add(def("matmul"), Loops(cells::contracted, cells::matmul)),
        all.add(def("mul"), Loops(cells::two, cells::mul)),
        all.add(def("add"), Loops(cells::two, cells::add)),
        all.add(def("sub"), Loops(cells::two, cells::sub)),
        all.add(def("div"), Loops(cells::two, cells::div)),
        all.add(def("scale"), Loops(cells::by, cells::scale)),
        all.add(def("offset"), Loops(cells::by, cells::offset)),
        all.add(def("maximum"), Loops(cells::two, cells::maximum)),
        all.add(def("minimum"), Loops(cells::two, cells::minimum)),
        all.add(def("clamp_min"), Loops(cells::by, cells::clamp_min)),
        all.add(def("clamp_max"), Loops(cells::by, cells::clamp_max)),
        all.add(def("sqrt"), Loops(cells::one, cells::sqrt)),
        all.add(def("exp"), Loops(cells::one, cells::exp)),
        all.add(def("log"), Loops(cells::one, cells::log)),
        all.add(def("cos"), Loops(cells::one, cells::cos)),
        all.add(def("sin"), Loops(cells::one, cells::sin)),
        all.add(def("causal_inf"), Loops(cells::three, cells::causal_inf)),
        all.add(def("causal_zero"), Loops(cells::three, cells::causal_zero)),
        all.add(def("silu"), Loops(cells::one, cells::silu)),
        all.add(def("softmax"), Loops(lines::over, lines::softmax)),
        all.add(def("rmsnorm"), Loops(lines::normed, lines::rmsnorm)),
        all.add(def("rotate_half"), Loops(lines::halves, lines::rotate_half)),
        all.add(def("amax"), Loops(lines::extreme, lines::amax)),
        all.add(def("topk"), Largest),
        all.add(def("sum"), Loops(lines::summed, lines::sum)),
        all.add(def("sumsq"), Loops(lines::summed, lines::sumsq)),
        all.add(def("rmsnorm_apply"), Loops(lines::applied, lines::rmsnorm_apply)),
        // the executor rounds to the element type of the result
        all.add(def("convert"), Same(cells::one)),
        all.add(def("copy"), Same(cells::one)),
        all.add(def("rename"), Same(cells::renamed)),
        all.add(def("unflatten"), Same(regroup::regrouped)),
        all.add(def("flatten"), Same(regroup::regrouped)),
        all.add(def("select"), Loops(select::selected, select::select)),
        all.add(def("cut"), Loops(select::cut, select::select)),
        all.add(def("join"), Loops(select::joined, |parts: &Vec<_>, x, y| select::join(parts, x, y))),
        all.add(def("lookup"), Loops(lookup::rows, lookup::lookup)),
        all.add(def("update"), Rows),
        all.add_fn(def("position"), position::position),
        all.add_fn(def("pad"), padding::pad),
        all.add_fn(def("trim"), padding::trim),
    ];
    added.into_iter().collect::<Result<(), _>>().expect("different names");
    all.imitate_memories();
    all
}

/// An instruction with one result: what to go through, which also finds out whether that is possible, and what to compute.
/// The second function gets the cells that every operand reads, and those of the result, which are 0.
struct Loops<P, R>(fn(&Compute) -> Result<P, PlanError>, fn(&P, &[&[f64]], &mut [f64]) -> R);

impl<P, R: Outcome> Kernel for Loops<P, R> {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        self.0(c)?;
        Ok(())
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let plan = self.0(c)?;
        let read = (0..c.op.operands().len()).map(|k| c.read(k, inputs)).collect::<Result<Vec<_>, Reason>>()?;
        let mut y = Tensor::full(c.block(c.out)?.iter().map(|r| r.len()).collect(), 0.0);
        self.1(&plan, &read.iter().map(|x| x.data()).collect::<Vec<_>>(), y.data_mut()).result()?;
        Ok(vec![y])
    }
}

/// An instruction that changes no number. If all cells also stay in their places, the result shares them with the operand.
struct Same(fn(&Compute) -> Result<Plan<2>, PlanError>);

impl Kernel for Same {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Loops(self.0, cells::copy).supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let shape: Vec<usize> = c.block(c.out)?.iter().map(|r| r.len()).collect();
        if !self.0(c)?.keeps_places(shape.iter().product()) {
            return Loops(self.0, cells::copy).run(c, inputs);
        }
        Ok(vec![c.read(0, inputs)?.reshaped(shape)])
    }
}

/// `topk`, which has two results of the same shape.
struct Largest;

impl Kernel for Largest {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        lines::best(c)?;
        Ok(())
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        let (plan, x) = (lines::best(c)?, c.read(0, inputs)?);
        let shape: Vec<usize> = c.block(c.out)?.iter().map(|r| r.len()).collect();
        let [mut y, mut at] = [Tensor::full(shape.clone(), 0.0), Tensor::full(shape, 0.0)];
        lines::topk(&plan, x.data(), [y.data_mut(), at.data_mut()]);
        Ok(vec![y, at])
    }
}

/// `update`. If the whole table is read, the rows are written over those of the table, which is copied only if somebody else needs it.
struct Rows;

impl Kernel for Rows {
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Loops(lookup::written, lookup::update).supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        self.run_over(c, inputs.iter().map(|x| (*x).clone()).collect())
    }

    fn run_over(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        let plan = lookup::written(c)?;
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let shape: Vec<usize> = c.block(c.out)?.iter().map(|r| r.len()).collect();
        if inputs[0].shape() != shape || !plan.kept.keeps_places(shape.iter().product()) {
            return Loops(lookup::written, lookup::update).run(c, &refs);
        }
        let [ids, value] = [c.read(1, &refs)?.into_owned(), c.read(2, &refs)?.into_owned()];
        let mut table = inputs.into_iter().next().expect("the table was just read");
        lookup::put(&plan, ids.data(), value.data(), table.data_mut()).result()?;
        Ok(vec![table])
    }
}

/// What a computation returns: nothing, or an error if it depends on the values whether it is possible.
trait Outcome {
    fn result(self) -> Result<(), RowError>;
}

impl Outcome for () {
    fn result(self) -> Result<(), RowError> {
        Ok(())
    }
}

impl Outcome for Result<(), RowError> {
    fn result(self) -> Result<(), RowError> {
        self
    }
}
