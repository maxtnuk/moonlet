//! How [`Running`] talks to its devices, and why something fails.

use super::words::{say, JOIN, LISTENS, NONE, READY, START};
use super::{Running, StepsError};
use crate::launch::{Process, Started, GRACE};
use crate::{Error, CALLER};
use moonlet_tcp::{Caller, Message, Talk, TcpError};
use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

impl Running<'_> {
    /// Starts the processes, and returns when all devices have met.
    pub(super) fn meet(&mut self, processes: &[Process], limit: Duration, kept: &str) -> Result<(), Error> {
        let caller = Caller::bind()?;
        let (at, key) = (caller.address()?.to_string(), caller.key());
        let started = &mut self.started;
        for (device, p) in processes.iter().enumerate() {
            let options = |c: &mut Command| {
                c.args([CALLER, &at, "--timeout", &limit.as_secs().max(1).to_string()]);
            };
            let mut child = p.start(device, options, Stdio::null())?;
            // the pipe stays open: a device ends when it closes. If the device is gone already, that is found below
            let _ = child.stdin.as_mut().ok_or(Error::NoOutput)?.write_all(format!("{key}\n").as_bytes());
            started.0.push((device, child));
        }
        self.talks = caller.wait(processes.len(), limit, || {
            started.0.iter_mut().try_for_each(|(device, c)| match c.try_wait() {
                Ok(None) => Ok(()),
                _ => Err(Error::from(StepsError::Failed { device: *device, why: ended(c) })),
            })
        })?;
        self.processes = self.started.ids();
        self.say(0, START, kept);
        let at = self.heard(0, LISTENS)?;
        self.say(1, JOIN, &at);
        // whoever speaks first: a device that fails before it has met the others leaves them waiting, and only it knows why
        let mut left: Vec<usize> = (0..processes.len()).collect();
        while !left.is_empty() {
            let (now, later): (Vec<_>, Vec<_>) = left.into_iter().partition(|d| self.talks[*d].incoming());
            left = later;
            now.into_iter().try_for_each(|d| self.heard(d, READY).map(drop))?;
        }
        Ok(())
    }

    /// Says something to all devices from this number on, until one does not take it. That one has failed, and its answer says why.
    fn say(&mut self, from: usize, what: &str, text: &str) {
        let _ = self.talks[from..].iter_mut().try_for_each(|t| t.tell(&say(what, text.to_string())));
    }

    /// The text of the next message of a device, which must be this one.
    pub(super) fn heard(&mut self, device: usize, what: &str) -> Result<String, Error> {
        match self.talks[device].hear(None) {
            Ok(Message::Say { what: found, text }) if found == what => Ok(text),
            other => Err(self.why(device, other).into()),
        }
    }

    /// The value that a device sends next, as bytes. `None` if the device does not have it.
    pub(super) fn value(&mut self, device: usize, name: &str) -> Result<Option<Vec<u8>>, Error> {
        match self.talks[device].hear(None) {
            Ok(Message::Value { name: found, bytes }) if found == name => Ok(Some(bytes)),
            Ok(Message::Say { what, .. }) if what == NONE => Ok(None),
            other => Err(self.why(device, other).into()),
        }
    }

    /// A device often fails only because another one has, so this asks the others too, and gives them a moment to say it. A device that is gone is
    /// named first, and then one with a fault of its own.
    fn why(&mut self, device: usize, said: Result<Message, TcpError>) -> StepsError {
        if self.are_stopped() {
            return StepsError::Stopped;
        }
        let deadline = Instant::now() + GRACE;
        let mut said = Some(said);
        let mut found: Vec<(u8, usize, String)> = vec![];
        let order = std::iter::once(device).chain((0..self.talks.len()).filter(|d| *d != device)).collect::<Vec<_>>();
        for d in order {
            let mut next = said.take();
            loop {
                match next.take().unwrap_or_else(|| self.talks[d].hear(Some(deadline))) {
                    Ok(Message::Failed { own, why }) => found.push((if own { 1 } else { 2 }, d, why)),
                    // an answer that was on its way already; the reason can come after it
                    Ok(_) if d != device => continue,
                    Ok(_) => found.push((3, d, "it sent something else than its answer".to_string())),
                    Err(TcpError::Late { .. }) => {}
                    Err(TcpError::Closed { .. }) => found.push((0, d, self.started.0.iter_mut().find(|(k, _)| *k == d).map_or(String::new(), |(_, c)| ended(c)))),
                    Err(e) => found.push((3, d, e.to_string())),
                }
                break;
            }
        }
        let (_, device, why) = found.into_iter().min().unwrap_or((3, device, "it does not answer".to_string()));
        StepsError::Failed { device, why }
    }

    pub fn stopper(&self) -> Result<Stopper, Error> {
        Ok(Stopper { talks: self.talks.iter().map(|t| t.again()).collect::<Result<_, _>>()?, stopped: self.stopped.clone() })
    }

    /// Whether a [`Stopper`] has stopped the devices.
    pub(super) fn are_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    pub(super) fn end(&mut self) {
        self.talks.clear();
        self.started = Started(vec![]);
    }
}

/// Stops the devices from another thread, also while [`Running::run`] waits for them. Made by [`Running::stopper`].
pub struct Stopper {
    talks: Vec<Talk>,
    stopped: Arc<AtomicBool>,
}

impl Stopper {
    /// What waits returns [`StepsError::Stopped`], and so does everything after that. What the devices have kept is lost.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.talks.iter().for_each(|t| t.close());
    }
}

/// Why a device is gone that has closed its connection.
fn ended(c: &mut Child) -> String {
    let deadline = Instant::now() + GRACE;
    while Instant::now() < deadline {
        match c.try_wait() {
            Ok(Some(status)) => return format!("its process has ended ({status})"),
            Ok(None) => std::thread::sleep(Duration::from_millis(2)),
            Err(e) => return e.to_string(),
        }
    }
    "it closed its connection".to_string()
}
