//! Steps from one IR to the next, and the order in which they run.
//!
//! There are three kinds of IR, and no more: [`Flat`] (the model), [`Divided`] (what every device has of each value) and
//! [`System`] (the file). A [`Pass`] says in its type which kind it reads and which it makes, and a [`Pipeline`] accepts only
//! passes that fit together. After each pass the result is checked, and the time is measured.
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
//! assert_eq!(p.passes().iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["count", "divide", "locate", "loops", "lower"]);
//! // Count cannot read what divide makes
//! assert!(p.insert_after("divide", Count).unwrap_err().to_string().contains("reads the logical IR"));
//! ```

use crate::error::{Failure, IrError, PipelineError};
use crate::passes::divided::{Divided, Gathered};
use crate::mistake::Mistake;
use crate::placement::Placement;
use crate::passes::{divide, locate, loops, lower};
use moonlet::ops::Instructions;
use moonlet::{System, Topology};
use moonlet_logical::flat::Compute;
use moonlet_logical::{Flat, Problem};
use std::collections::HashSet;
use std::fmt::{self, Display, Formatter};
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What all passes can look at. Nothing changes it.
#[derive(Debug, Clone)]
pub struct Context {
    pub placement: Placement,
    pub topology: Topology,
    /// The instructions that the model can use.
    pub instructions: Arc<Instructions>,
    /// How many threads to use. The result does not depend on it.
    pub threads: usize,
    /// Write the layers of a `repeat` as a loop, and not one by one.
    pub loops: bool,
}

impl Context {
    /// With the standard instructions, one thread, and layers one by one.
    pub fn new(placement: Placement, topology: Topology) -> Context {
        Context { placement, topology, instructions: Arc::new(Instructions::standard()), threads: 1, loops: false }
    }
}

/// The kinds of IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Logical,
    Divided,
    System,
}

impl Display for Kind {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str(match self {
            Kind::Logical => "logical IR",
            Kind::Divided => "divided IR",
            Kind::System => "system IR",
        })
    }
}

/// A program, in one of the three kinds. [`Display`] writes it for people; a system file has this text too.
#[derive(Debug, Clone, PartialEq)]
pub enum Ir {
    Logical(Flat),
    Divided(Divided),
    System(System),
}

impl Ir {
    pub fn kind(&self) -> Kind {
        match self {
            Ir::Logical(_) => Kind::Logical,
            Ir::Divided(_) => Kind::Divided,
            Ir::System(_) => Kind::System,
        }
    }
}

impl Display for Ir {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Ir::Logical(x) => x.fmt(f),
            Ir::Divided(x) => x.fmt(f),
            Ir::System(x) => x.fmt(f),
        }
    }
}

mod sealed {
    use super::{Context, Ir, Kind};
    use crate::error::IrError;

    /// Only the three kinds implement it, and it is not visible outside.
    pub trait Sealed: Sized {
        const KIND: Kind;
        fn wrap(self) -> Ir;
        fn unwrap(ir: Ir) -> Option<Self>;
        /// What is wrong with it, if a pass has a mistake.
        fn verify(&self, cx: &Context) -> Result<(), IrError>;
    }
}
use sealed::Sealed;

/// A kind of IR: [`Flat`], [`Divided`] or [`System`].
pub trait Stage: Sealed + Send + Sync + 'static {}
impl Stage for Flat {}
impl Stage for Divided {}
impl Stage for System {}

impl Sealed for Flat {
    const KIND: Kind = Kind::Logical;
    fn wrap(self) -> Ir {
        Ir::Logical(self)
    }
    fn unwrap(ir: Ir) -> Option<Flat> {
        if let Ir::Logical(x) = ir { Some(x) } else { None }
    }
    /// Names are there before they are read, and only once.
    fn verify(&self, _: &Context) -> Result<(), IrError> {
        let mut functions: HashSet<&str> = HashSet::new();
        for f in &self.functions {
            let mut known: HashSet<&str> = HashSet::new();
            for i in &f.inputs {
                if !known.insert(&i.value.name) {
                    return Err(IrError::Unfit(format!("{} has two values {}", f.name, i.value.name)));
                }
            }
            for s in &f.steps {
                if let Some(n) = reads(&s.compute).into_iter().find(|n| !known.contains(n)) {
                    return Err(IrError::Unfit(format!("{}: '{s}' reads {n}, which is not there", f.name)));
                }
                if let Compute::Repeat { function, .. } = &s.compute && !functions.contains(function.as_str()) {
                    return Err(IrError::Unfit(format!("{} repeats {function}, which has to come before it", f.name)));
                }
                for o in &s.outputs {
                    if !known.insert(&o.name) {
                        return Err(IrError::Unfit(format!("{} has two values {}", f.name, o.name)));
                    }
                }
            }
            if let Some(n) = f.returns.iter().find(|n| !known.contains(n.as_str())) {
                return Err(IrError::Unfit(format!("{} returns {n}, which is not there", f.name)));
            }
            if !functions.insert(&f.name) {
                return Err(IrError::Unfit(format!("there are two functions {}", f.name)));
            }
        }
        Ok(())
    }
}

/// The names of the values that a computation reads, in the order of its text.
pub(crate) fn reads(c: &Compute) -> Vec<&str> {
    use moonlet_logical::flat::Until;
    match c {
        Compute::Contract { left, right, .. } => vec![left, right],
        Compute::Mul(a, b) | Compute::Outer(a, b) | Compute::Add(a, b) => vec![a, b],
        Compute::Position { .. } => vec![],
        Compute::Op { inputs, .. } => inputs.iter().map(|s| s.as_str()).collect(),
        Compute::Convert { input, .. } | Compute::Unflatten { input, .. } | Compute::Flatten { input, .. } | Compute::Entry { input, .. } => vec![input],
        Compute::Rename { input, until, same, .. } => {
            let limit = until.iter().filter_map(|u| if let Until::Entry { value, .. } = u { Some(value.as_str()) } else { None });
            [input.as_str()].into_iter().chain(same.as_deref()).chain(limit).collect()
        }
        Compute::Lookup { table, ids, .. } => vec![table, ids],
        Compute::Update { table, ids, value, .. } => vec![table, ids, value],
        Compute::Repeat { first, args, .. } => [first].into_iter().chain(args).map(|s| s.as_str()).collect(),
    }
}

impl Sealed for Divided {
    const KIND: Kind = Kind::Divided;
    fn wrap(self) -> Ir {
        Ir::Divided(self)
    }
    fn unwrap(ir: Ir) -> Option<Divided> {
        if let Ir::Divided(x) = ir { Some(x) } else { None }
    }
    fn verify(&self, _: &Context) -> Result<(), IrError> {
        self.check()
    }
}

impl Sealed for System {
    const KIND: Kind = Kind::System;
    fn wrap(self) -> Ir {
        Ir::System(self)
    }
    fn unwrap(ir: Ir) -> Option<System> {
        if let Ir::System(x) = ir { Some(x) } else { None }
    }
    /// The rules of the IR, and that its text can be read.
    fn verify(&self, cx: &Context) -> Result<(), IrError> {
        let report = moonlet::verify::verify_system(self)?;
        if let Some(v) = report.violations.first() {
            return Err(IrError::Violation { first: v.clone().into(), more: report.violations.len() - 1 });
        }
        match System::parse_with("the result", &self.to_string(), &cx.instructions) {
            Ok(again) if again == *self => Ok(()),
            Ok(_) => Err(IrError::Text),
            Err(e) => Err(IrError::Parse(e.into())),
        }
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
    /// the user, or something that is not supported. If a step of a [`Flat`] is the reason, use [`Mistake::at`] with its site.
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
/// p.insert_before("divide", count).unwrap();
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

/// A [`Pass`] of any type.
trait AnyPass: Send + Sync {
    fn info(&self) -> PassInfo;
    /// `None` if it is given the wrong kind.
    fn run(&self, cx: &Context, ir: Ir) -> Option<Result<Made, Vec<Mistake>>>;
}

struct Made {
    ir: Ir,
    warnings: Vec<Problem>,
    wrong: Result<(), IrError>,
    time: Duration,
}

impl<P: Pass> AnyPass for P {
    fn info(&self) -> PassInfo {
        PassInfo { name: self.name().to_string(), from: P::From::KIND, to: P::To::KIND }
    }
    fn run(&self, cx: &Context, ir: Ir) -> Option<Result<Made, Vec<Mistake>>> {
        let ir = P::From::unwrap(ir)?;
        let start = Instant::now();
        let done = Pass::run(self, cx, ir);
        let time = start.elapsed();
        Some(done.map(|(to, warnings)| Made { wrong: to.verify(cx), ir: to.wrap(), warnings, time }))
    }
}

/// What a pass is called, and what it does to the kind of IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassInfo {
    pub name: String,
    pub from: Kind,
    pub to: Kind,
}

/// Passes in the order in which they run. Each reads what the one before it makes.
#[derive(Default)]
pub struct Pipeline {
    passes: Vec<Box<dyn AnyPass>>,
}

/// What [`Pipeline::run`] gives.
#[derive(Debug, Clone)]
pub struct Done {
    pub ir: Ir,
    pub warnings: Vec<Problem>,
    /// What the compiler gathers in the middle of the program, which the placement does not say.
    pub gathers: Vec<Gathered>,
    /// The time of every pass that ran, without checking its result.
    pub times: Vec<(String, Duration)>,
}

impl Pipeline {
    /// No passes yet.
    pub fn new() -> Pipeline {
        Pipeline::default()
    }

    /// From the logical IR to the system IR:
    ///
    /// | Pass | Reads | Makes | What it does |
    /// |---|---|---|---|
    /// | `divide` | logical IR | divided IR | Says what every device has of each value: the placement divides the inputs, and the rules of the instructions say the rest. |
    /// | `locate` | divided IR | divided IR | Says which devices have a value, and what they send, if every group of devices has its own layers. |
    /// | `loops` | divided IR | divided IR | Says which layers are written as a loop, if the context asks for loops. |
    /// | `lower` | divided IR | system IR | Writes the instructions, with their names, links and order. |
    ///
    /// A small program after every pass. The chips divide the inner axis of an mlp:
    ///
    /// ```
    /// use moonlet_compile::{Context, Pipeline};
    ///
    /// let model = "mlp(x : {tok:8, hidden:6}, up : {hidden, ffn:16}, down : {ffn, hidden}):\n  h = x *[hidden] up\n  return h *[ffn] down\n";
    /// let topology = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
    /// let flat = moonlet_logical::flatten(&model.parse().unwrap(), Default::default()).unwrap().0;
    /// let cx = Context::new("place mlp on G:\n  chip: ffn\n".parse().unwrap(), moonlet::Topology::parse("g", topology).unwrap());
    ///
    /// assert!(flat.to_string().contains("mlp = h ·[ffn] down"));
    /// let mut after = vec![];
    /// Pipeline::standard().watch(&cx, flat, None, &mut |pass, ir| after.push((pass.to_string(), ir.to_string()))).unwrap();
    /// let [(_, divided), (_, located), (_, loops), (last, system)] = &after[..] else { panic!("four passes") };
    ///
    /// // what each chip has of the result, and why
    /// assert!(divided.contains("ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip"));
    /// // there are no layers
    /// assert!(divided == located && located == loops);
    /// assert_eq!(last, "lower");
    /// assert!(system.contains("contract=ffn → mlp.p : {tok:8, hidden:6} f32 +chip"));
    /// assert!(system.contains("nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:6} f32 ^"));
    /// ```
    pub fn standard() -> Pipeline {
        let mut p = Pipeline::new();
        p.push(from_fn("divide", divide::run)).expect("it is the first");
        p.push(from_fn("locate", locate::run)).expect("it reads what divide makes");
        p.push(from_fn("loops", loops::run)).expect("it reads what locate makes");
        p.push(from_fn("lower", lower::run)).expect("it reads what loops makes");
        p
    }

    pub fn passes(&self) -> Vec<PassInfo> {
        self.passes.iter().map(|p| p.info()).collect()
    }

    /// Adds a pass at the end. An error if it does not read what the last one makes.
    pub fn push<P: Pass + 'static>(&mut self, pass: P) -> Result<(), PipelineError> {
        self.insert(self.passes.len(), pass)
    }

    /// Adds a pass directly after another one.
    pub fn insert_after<P: Pass + 'static>(&mut self, name: &str, pass: P) -> Result<(), PipelineError> {
        self.insert(self.position(name)? + 1, pass)
    }

    /// Adds a pass directly before another one.
    pub fn insert_before<P: Pass + 'static>(&mut self, name: &str, pass: P) -> Result<(), PipelineError> {
        self.insert(self.position(name)?, pass)
    }

    fn position(&self, name: &str) -> Result<usize, PipelineError> {
        let all = self.passes();
        all.iter().position(|p| p.name == name).ok_or_else(|| PipelineError::NoPass { name: name.to_string(), known: all.iter().map(|p| p.name.clone()).collect() })
    }

    fn insert<P: Pass + 'static>(&mut self, at: usize, pass: P) -> Result<(), PipelineError> {
        let (all, new) = (self.passes(), pass.info());
        if let Some(before) = at.checked_sub(1).map(|k| &all[k]).filter(|b| b.to != new.from) {
            return Err(PipelineError::Reads { pass: new.name, reads: new.from, before: before.name.clone(), makes: before.to });
        }
        if let Some(after) = all.get(at).filter(|a| a.from != new.to) {
            return Err(PipelineError::Makes { pass: new.name, makes: new.to, after: after.name.clone(), reads: after.from });
        }
        if all.iter().any(|p| p.name == new.name) {
            return Err(PipelineError::Twice { name: new.name });
        }
        self.passes.insert(at, Box::new(pass));
        Ok(())
    }

    /// Runs all passes, or those up to `last`.
    pub fn run(&self, cx: &Context, ir: impl Stage, last: Option<&str>) -> Result<Done, Failure> {
        self.watch(cx, ir, last, &mut |_, _| ())
    }

    /// Like [`Pipeline::run`]. `see` gets the name of every pass and what it made, also if that is wrong.
    pub fn watch(&self, cx: &Context, ir: impl Stage, last: Option<&str>, see: &mut dyn FnMut(&str, &Ir)) -> Result<Done, Failure> {
        let end = last.map_or(Ok(self.passes.len()), |n| self.position(n).map(|k| k + 1))?;
        ir.verify(cx).map_err(|what| Failure::Wrong { pass: "the input".to_string(), what })?;
        let mut done = Done { ir: ir.wrap(), warnings: vec![], gathers: vec![], times: vec![] };
        for p in &self.passes[..end] {
            let info = p.info();
            let kind = done.ir.kind();
            let made = p.run(cx, done.ir).ok_or_else(|| PipelineError::Given { pass: info.name.clone(), reads: info.from, given: kind })?;
            let made = made.map_err(|problems| Failure::Problems { pass: info.name.clone(), problems })?;
            see(&info.name, &made.ir);
            made.wrong.map_err(|what| Failure::Wrong { pass: info.name.clone(), what })?;
            if let Ir::Divided(d) = &made.ir {
                done.gathers = d.gathers();
            }
            done.ir = made.ir;
            done.warnings.extend(made.warnings);
            done.times.push((info.name, made.time));
        }
        Ok(done)
    }
}
