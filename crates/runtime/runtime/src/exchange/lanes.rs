//! Ways to communicate that do not wait for each other.

use super::Transport;
use crate::{Error, Reason};
use moonlet::BinaryName;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A transport that another thread can have.
pub type Lane = Box<dyn Transport + Send>;

/// A way to communicate for each binary, such as `nvswitch` and `ib`. What goes over one of them neither waits for the others nor mixes with them.
///
/// Made by [`Transport::lanes`], for [`Ready::overlapped`](crate::Ready::overlapped).
pub struct Lanes {
    each: BTreeMap<BinaryName, Mutex<Lane>>,
    halt: Box<dyn Fn() + Send + Sync>,
}

impl Lanes {
    /// After `halt`, every call that waits in a lane, or would, ends with an error soon. It is called from another thread than those that wait.
    pub fn new(each: impl IntoIterator<Item = (BinaryName, Lane)>, halt: impl Fn() + Send + Sync + 'static) -> Lanes {
        Lanes { each: each.into_iter().map(|(name, lane)| (name, Mutex::new(lane))).collect(), halt: Box::new(halt) }
    }

    /// The same lanes, each with something around it, such as a [`Record`](crate::Record).
    pub fn map(self, f: impl Fn(Lane) -> Lane) -> Lanes {
        let each = self.each.into_iter().map(|(name, lane)| (name, Mutex::new(f(lane.into_inner().unwrap_or_else(PoisonError::into_inner)))));
        Lanes { each: each.collect(), halt: self.halt }
    }

    pub(crate) fn halt(&self) {
        (self.halt)();
    }

    /// The executor lets only one line at a time into a lane, so this does not wait.
    pub(crate) fn lane(&self, name: &BinaryName) -> Result<MutexGuard<'_, Lane>, Error> {
        let lane = self.each.get(name).ok_or_else(|| Error::NoLane { name: name.clone() })?;
        Ok(lane.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// How the lines of a device communicate: all over one transport, or those of each binary over their own.
pub(crate) enum Net<'n> {
    One(&'n mut dyn Transport),
    Lanes(&'n Lanes),
}

impl Net<'_> {
    pub fn with<R>(&mut self, binary: &BinaryName, f: impl FnOnce(&mut dyn Transport) -> Result<R, Reason>) -> Result<R, Reason> {
        match self {
            Net::One(net) => f(*net),
            Net::Lanes(lanes) => f(&mut **lanes.lane(binary)?),
        }
    }
}
