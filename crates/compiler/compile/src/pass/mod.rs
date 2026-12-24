//! Steps from one IR to the next, and the order in which they run.
//!
//! There are three kinds of IR, and no more: [`Flat`](crate::Flat) (the model), [`Divided`](crate::Divided) (what every device has of each value) and
//! [`System`](moonlet::System) (the file). A [`Pass`] says in its type which kind it reads and which it makes, and a [`Pipeline`] accepts only
//! passes that fit together. After each pass the result is checked, and the time is measured.
//!
//! `ir` has the three kinds, and `pipeline` the order of the standard passes. The passes themselves use `jobs`, for independent work on
//! several threads, and `memory`, for instructions that cannot read what the compiler makes.
//!
//! ```
//! use moonlet_compile::{Context, Flat, Mistake, Pass, Pipeline, Problem};
//!
//! struct Count;
//! impl Pass for Count {
//!     type From = Flat;
//!     type To = Flat;
//!     fn name(&self) -> &str {
//!         "count"
//!     }
//!     fn run(&self, _: &Context, ir: Flat) -> Result<(Flat, Vec<Problem>), Vec<Mistake>> {
//!         println!("{} functions", ir.functions.len());
//!         Ok((ir, vec![]))
//!     }
//! }
//! let mut p = Pipeline::standard();
//! p.insert_before("divide", Count).unwrap();
//! assert_eq!(p.passes().iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["conditions", "count", "divide", "locate", "loops", "lower", "time"]);
//! // Count cannot read what divide makes
//! assert!(p.insert_after("divide", Count).unwrap_err().to_string().contains("reads the logical IR"));
//! ```

mod ir;
pub(crate) mod jobs;
pub(crate) mod memory;
mod pipeline;

pub use ir::{Ir, Kind, Stage};
pub use pipeline::{Done, PassInfo, Pipeline};

use crate::error::Mistake;
use crate::placement::Placement;
use moonlet::ops::Instructions;
use moonlet::Topology;
use moonlet_logical::Problem;
use std::marker::PhantomData;
use std::sync::Arc;

/// What all passes can look at. Nothing changes it.
#[derive(Debug, Clone)]
pub struct Context {
    pub placement: Placement,
    pub topology: Topology,
    /// The instructions that the model can use.
    pub instructions: Arc<Instructions>,
    /// How many threads to use. The result does not depend on it.
    pub threads: usize,
    /// Write the layers of a `repeat` as a loop, and not one by one. Those that are a [`Compute::Loop`](moonlet_logical::flat::Compute::Loop), which
    /// `flatten` makes only if it is asked to, always are one.
    pub loops: bool,
}

impl Context {
    /// With the standard instructions, one thread, and layers one by one.
    pub fn new(placement: Placement, topology: Topology) -> Context {
        Context { placement, topology, instructions: Arc::new(Instructions::standard()), threads: 1, loops: false }
    }
}

/// One step of the compiler. A crate outside of this one can add some.
///
/// It must give the same result for the same input, however many threads there are.
pub trait Pass: Send + Sync {
    type From: Stage;
    type To: Stage;

    /// Lower-case words with `-` between them.
    fn name(&self) -> &str;

    /// Makes the next IR. The second part of the result are warnings, with positions in the placement. Errors are mistakes of
    /// the user, or something that is not supported. If a step of a [`Flat`](crate::Flat) is the reason, use [`Mistake::at`] with its site.
    fn run(&self, cx: &Context, ir: Self::From) -> Result<(Self::To, Vec<Problem>), Vec<Mistake>>;
}

/// What [`Pass::run`] gives.
pub(crate) type Outcome<T> = Result<(T, Vec<Problem>), Vec<Mistake>>;

/// A pass that is only a function, with the name that the pipeline has for it.
///
/// ```
/// use moonlet_compile::{pass::from_fn, Context, Flat, Pipeline};
///
/// let count = from_fn("count", |_: &Context, ir: Flat| {
///     println!("{} functions", ir.functions.len());
///     Ok((ir, vec![]))
/// });
/// let mut p = Pipeline::standard();
/// p.insert_before("conditions", count).unwrap();
/// assert_eq!(p.passes()[0].name, "count");
/// ```
pub fn from_fn<A: Stage, B: Stage>(name: &str, run: impl Fn(&Context, A) -> Result<(B, Vec<Problem>), Vec<Mistake>> + Send + Sync) -> impl Pass<From = A, To = B> {
    Function { name: name.to_string(), run, of: PhantomData }
}

struct Function<A, B, F> {
    name: String,
    run: F,
    of: PhantomData<fn(A) -> B>,
}

impl<A: Stage, B: Stage, F: Fn(&Context, A) -> Outcome<B> + Send + Sync> Pass for Function<A, B, F> {
    type From = A;
    type To = B;

    fn name(&self) -> &str {
        &self.name
    }

    fn run(&self, cx: &Context, ir: A) -> Outcome<B> {
        (self.run)(cx, ir)
    }
}
