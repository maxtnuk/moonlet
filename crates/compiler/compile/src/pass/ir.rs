//! The three kinds of IR, and whether a program keeps the rules of its kind.

use super::Context;
use crate::divided::Divided;
use crate::error::IrError;
use moonlet::verify::{Rule, SystemFinding};
use moonlet::System;
use moonlet_logical::Flat;
use std::collections::HashSet;
use std::fmt::{self, Display, Formatter};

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
            Kind::System => "plan",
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

    /// What is wrong with it, if a pass has a mistake.
    pub(super) fn verify(&self, cx: &Context) -> Result<(), IrError> {
        match self {
            Ir::Logical(x) => x.verify_in(cx),
            Ir::Divided(x) => x.verify_in(cx),
            Ir::System(x) => x.verify_in(cx),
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

pub(super) mod sealed {
    use super::{Context, Ir, Kind};
    use crate::error::IrError;

    /// Only the three kinds implement it, and it is not visible outside.
    pub trait Sealed: Sized {
        const KIND: Kind;
        fn wrap(self) -> Ir;
        fn unwrap(ir: Ir) -> Option<Self>;
        /// What is wrong with it, if a pass has a mistake.
        fn verify_in(&self, cx: &Context) -> Result<(), IrError>;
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
    fn verify_in(&self, _: &Context) -> Result<(), IrError> {
        let mut functions: HashSet<&str> = HashSet::new();
        for f in &self.functions {
            let mut known: HashSet<&str> = HashSet::new();
            for i in &f.inputs {
                if !known.insert(&i.value.name) {
                    return Err(IrError::Unfit(format!("{} has two values {}", f.name, i.value.name)));
                }
            }
            for s in &f.steps {
                if let Some(n) = s.compute.reads().into_iter().find(|n| !known.contains(n)) {
                    return Err(IrError::Unfit(format!("{}: '{s}' reads {n}, which is not there", f.name)));
                }
                if let Some((function, _)) = s.compute.repeats() && !functions.contains(function.as_str()) {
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

impl Sealed for Divided {
    const KIND: Kind = Kind::Divided;
    fn wrap(self) -> Ir {
        Ir::Divided(self)
    }
    fn unwrap(ir: Ir) -> Option<Divided> {
        if let Ir::Divided(x) = ir { Some(x) } else { None }
    }
    fn verify_in(&self, _: &Context) -> Result<(), IrError> {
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
    fn verify_in(&self, cx: &Context) -> Result<(), IrError> {
        let report = self.verify()?;
        // the pass `time` makes smaller values, so before it they need not fit, and after it the pass itself has looked
        let later = |f: &&SystemFinding| f.rule == Rule::ME4 && cx.placement.time().is_some();
        let broken: Vec<_> = report.violations.iter().filter(|f| !later(f)).collect();
        if let Some(v) = broken.first() {
            return Err(IrError::Violation { first: Box::new((*v).clone()), more: broken.len() - 1 });
        }
        match System::parse_with("the result", &self.to_string(), &cx.instructions) {
            Ok(again) if again == *self => Ok(()),
            Ok(_) => Err(IrError::Text),
            Err(e) => Err(IrError::Parse(e.into())),
        }
    }
}
