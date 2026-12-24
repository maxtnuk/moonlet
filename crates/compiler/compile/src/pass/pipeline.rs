//! The order in which passes run.

use super::ir::sealed::Sealed;
use super::{from_fn, Context, Ir, Kind, Outcome, Pass, Stage};
use crate::divided::Gathered;
use crate::error::{Failure, PipelineError};
use crate::passes::{conditions, divide, locate, loops, lower, time};
use moonlet_logical::Problem;
use std::time::{Duration, Instant};

/// A [`Pass`] of any type.
trait AnyPass: Send + Sync {
    fn info(&self) -> PassInfo;
    /// `None` if it is given the wrong kind.
    fn run(&self, cx: &Context, ir: Ir) -> Option<Outcome<Ir>>;
}

impl<P: Pass> AnyPass for P {
    fn info(&self) -> PassInfo {
        PassInfo { name: self.name().to_string(), from: P::From::KIND, to: P::To::KIND }
    }
    fn run(&self, cx: &Context, ir: Ir) -> Option<Outcome<Ir>> {
        let done = Pass::run(self, cx, P::From::unwrap(ir)?);
        Some(done.map(|(to, warnings)| (to.wrap(), warnings)))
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
    /// | `conditions` | logical IR | logical IR | Writes the condition of a rename, such as `t <= tok`, as instructions that fill the cells which are left out. |
    /// | `divide` | logical IR | divided IR | Says what every device has of each value: the placement divides the inputs, and the rules of the instructions say the rest. |
    /// | `locate` | divided IR | divided IR | Says which devices have a value, and what they send, if every group of devices has its own layers. |
    /// | `loops` | divided IR | divided IR | Says which layers are written as a loop, if the context asks for loops. |
    /// | `lower` | divided IR | plan | Writes the instructions, with their names, links and order. |
    /// | `time` | plan | plan | Computes an axis in pieces, one after the other, if the placement asks for it. |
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
    /// let [_, (_, divided), (_, located), (_, loops), (_, system), (last, same)] = &after[..] else { panic!("six passes") };
    ///
    /// // what each chip has of the result, and why
    /// assert!(divided.contains("ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip"));
    /// // there are no layers
    /// assert!(divided == located && located == loops);
    /// // and the placement does not ask for pieces one after the other
    /// assert!(last == "time" && system == same);
    /// assert!(system.contains("contract=ffn → mlp.p : {tok:8, hidden:6} f32 +chip"));
    /// assert!(system.contains("nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:6} f32 ^"));
    /// ```
    pub fn standard() -> Pipeline {
        let mut p = Pipeline::new();
        p.push(from_fn("conditions", conditions::run)).expect("it is the first");
        p.push(from_fn("divide", divide::run)).expect("it reads what conditions makes");
        p.push(from_fn("locate", locate::run)).expect("it reads what divide makes");
        p.push(from_fn("loops", loops::run)).expect("it reads what locate makes");
        p.push(from_fn("lower", lower::run)).expect("it reads what loops makes");
        p.push(from_fn("time", time::run)).expect("it reads what lower makes");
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
        ir.verify_in(cx).map_err(|what| Failure::Wrong { pass: "the input".to_string(), what })?;
        let mut done = Done { ir: ir.wrap(), warnings: vec![], gathers: vec![], times: vec![] };
        for p in &self.passes[..end] {
            let info = p.info();
            let kind = done.ir.kind();
            let start = Instant::now();
            let made = p.run(cx, done.ir).ok_or_else(|| PipelineError::Given { pass: info.name.clone(), reads: info.from, given: kind })?;
            let time = start.elapsed();
            let (ir, warnings) = made.map_err(|problems| Failure::Problems { pass: info.name.clone(), problems })?;
            see(&info.name, &ir);
            ir.verify(cx).map_err(|what| Failure::Wrong { pass: info.name.clone(), what })?;
            if let Ir::Divided(d) = &ir {
                done.gathers = d.gathers();
            }
            done.ir = ir;
            done.warnings.extend(warnings);
            done.times.push((info.name, time));
        }
        Ok(done)
    }
}
