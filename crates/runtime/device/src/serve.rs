//! One device that runs its program whenever the program that started it says so.
//!
//! What the two tell each other, after the device has shown the key:
//!
//! ```text
//! caller                                      device
//! start    carry <input> <result>  stay <input>  …one line each
//!                                             listens <address>          device 0
//! join     <address>                                                     to all others
//!                                             ready
//! run      <input> <size> <size> …            one line for each input with an upper bound
//! a value for every block that pieces() names, in that order
//!                                             a value for everything that it returns, then: done
//! read     <input>
//!                                             a value, or none
//! ```
//!
//! If the device cannot go on, it says why in the place of any answer. When the caller closes the connection, the device ends.

use crate::interpret::read_folder;
use crate::options::Ended;
use crate::run::{stop_on_eof, STOP_ON_EOF};
use crate::{Error, OptionsError, Parts};
use moonlet::ops::Instructions;
use moonlet::{Sizes, Type};
use moonlet_runtime::{loads, pieces, Carry, Device, Format, Inputs, Piece, Steps, Tensor, Transport};
use moonlet_split::DeviceProgram;
use moonlet_tcp::{Host, Key, Message, Run, Talk, TcpError};
use std::collections::BTreeMap;
use std::io::BufRead;
use std::net::SocketAddr;
use std::time::Duration;

pub(crate) const START: &str = "start";
pub(crate) const LISTENS: &str = "listens";
pub(crate) const JOIN: &str = "join";
pub(crate) const READY: &str = "ready";
pub(crate) const RUN: &str = "run";
pub(crate) const DONE: &str = "done";
pub(crate) const READ: &str = "read";
pub(crate) const NONE: &str = "none";

pub(crate) fn say(what: &str, text: String) -> Message {
    Message::Say { what: what.to_string(), text }
}

/// The text of [`START`].
pub(crate) fn kept(carry: &[Carry], stay: &[String]) -> String {
    let carry = carry.iter().map(|c| format!("carry {} {}\n", c.input, c.result));
    carry.chain(stay.iter().map(|s| format!("stay {s}\n"))).collect()
}

fn read_kept(text: &str) -> Result<(Vec<Carry>, Vec<String>), TcpError> {
    let (mut carry, mut stay) = (vec![], vec![]);
    for line in text.lines() {
        match line.split(' ').collect::<Vec<_>>()[..] {
            ["carry", input, result] => carry.push(Carry { input: input.to_string(), result: result.to_string() }),
            ["stay", input] => stay.push(input.to_string()),
            _ => return Err(TcpError::FromCaller { what: "a line that says what is kept" }),
        }
    }
    Ok((carry, stay))
}

/// The text of [`RUN`].
pub(crate) fn shapes<'a>(all: impl IntoIterator<Item = (&'a String, &'a [usize])>) -> String {
    all.into_iter().map(|(name, shape)| format!("{name}{}\n", shape.iter().map(|n| format!(" {n}")).collect::<String>())).collect()
}

fn read_shapes(text: &str) -> Result<BTreeMap<String, Vec<usize>>, TcpError> {
    let line = |l: &str| {
        let mut words = l.split(' ');
        Some((words.next()?.to_string(), words.map(|n| n.parse().ok()).collect::<Option<_>>()?))
    };
    text.lines().map(line).collect::<Option<_>>().ok_or(TcpError::FromCaller { what: "a line with a shape" })
}

/// The bytes of the block of a value that a device gets or gives.
pub(crate) fn encoded(name: &str, ty: &Type, x: &Tensor, backend: &(impl Device + ?Sized)) -> Result<Message, Error> {
    Ok(Message::Value { name: name.to_string(), bytes: format(ty, backend)?.encode(x)? })
}

pub(crate) fn format<'a>(ty: &'a Type, backend: &'a (impl Device + ?Sized)) -> Result<Format<'a>, Error> {
    Ok(Format::new(ty, backend.codec(&*ty.elem.dtype)?))
}

/// Is the device that the options name.
pub(crate) fn start(dir: &str, caller: &str, named: &BTreeMap<String, String>, backend: &dyn Device, known: &Instructions) -> Ended {
    let get = |k: &str| named.get(k).map_or("", |v| v);
    let at: SocketAddr = caller.parse().map_err(|_| OptionsError::Address { text: caller.to_string() })?;
    let device: usize = get("--device").parse().map_err(|_| OptionsError::Device { text: get("--device").to_string() })?;
    let seconds = get("--timeout").parse().map_err(|_| OptionsError::Timeout { text: get("--timeout").to_string() })?;
    let served = || {
        let mut key = String::new();
        std::io::stdin().lock().read_line(&mut key).map_err(|_| TcpError::CallerGone)?;
        if std::env::var_os(STOP_ON_EOF).is_some() {
            stop_on_eof(device);
        }
        let limit = Duration::from_secs(seconds);
        let mut talk = Talk::join(at, key.trim_end().parse::<Key>()?, device, limit)?;
        match serve(&mut talk, dir, device, limit, backend, known) {
            // the caller has closed the connection, because it needs nothing more
            Err(Error::Tcp(TcpError::CallerGone)) => Ok(()),
            // who starts devices also says what went wrong
            Err(e) => Ok(talk.tell(&Message::Failed { own: !heard(&e), why: e.to_string() })?),
            Ok(never) => match never {},
        }
    };
    Ok(served().map_err(|e: Error| format!("device {device}: {e}")))
}

/// Whether a device only fails because another one has said that it failed.
fn heard(e: &Error) -> bool {
    let stopped = |e: &TcpError| matches!(e, TcpError::Stopped { .. });
    match e {
        Error::Tcp(e) => stopped(e),
        Error::Runtime(moonlet_runtime::Error::Line { reason, .. }) => reason.downcast_ref().is_some_and(stopped),
        _ => false,
    }
}

enum Never {}

fn serve(talk: &mut Talk, dir: &str, device: usize, limit: Duration, backend: &dyn Device, known: &Instructions) -> Result<Never, Error> {
    let (carry, stay) = read_kept(&asked(talk, START)?)?;
    let parts = Parts::read_with(dir, &read_folder(dir)?, known)?;
    let mine = parts.devices.get(device).ok_or(Error::NoDevice { devices: parts.devices.len() })?;
    let steps = Steps::new(&mine.program, device, backend, &carry, &stay)?;
    let run = Run { source: parts.source, devices: parts.devices.len() };
    let mut net = if device == 0 {
        let host = Host::bind(SocketAddr::from(([127, 0, 0, 1], 0)))?;
        talk.tell(&say(LISTENS, host.address()?.to_string()))?;
        host.meet(run, limit)?
    } else {
        let at = asked(talk, JOIN)?.parse().map_err(|_| TcpError::FromCaller { what: "no address" })?;
        moonlet_tcp::join(at, run, device, limit)?
    };
    talk.tell(&say(READY, String::new()))?;
    let names = carry.iter().map(|c| c.input.clone()).chain(stay).collect();
    let mut served = Served { parts: &parts, program: &mine.program, device, backend, steps, kept: names, first: true };
    loop {
        match talk.hear(None)? {
            Message::Say { what, text } if what == RUN => served.run(&text, talk, &mut net)?,
            Message::Say { what, text } if what == READ => served.read(&text, talk)?,
            _ => return Err(TcpError::FromCaller { what: "neither run nor read" }.into()),
        }
    }
}

struct Served<'a> {
    parts: &'a Parts,
    program: &'a DeviceProgram,
    device: usize,
    backend: &'a dyn Device,
    steps: Steps<'a>,
    /// The inputs that only the first run gets.
    kept: Vec<String>,
    first: bool,
}

impl Served<'_> {
    fn run(&mut self, shapes: &str, talk: &mut Talk, net: &mut dyn Transport) -> Result<(), Error> {
        // the others may wait for this device already. What fails later tells them itself
        let (sizes, given) = self.inputs(shapes, talk).inspect_err(|why| net.stop(&why.to_string()))?;
        let results = self.steps.run(&sizes, Inputs::Pieces(&given), net)?;
        self.first = false;
        let values = self.program.values();
        for (name, x) in self.steps.returns().zip(&results) {
            let ty = &values.get(name).ok_or(Error::NothingReturned)?.ty;
            talk.tell(&encoded(&name.to_string(), &sizes.ty(ty)?, x, self.backend)?)?;
        }
        Ok(talk.tell(&say(DONE, String::new()))?)
    }

    fn inputs(&self, shapes: &str, talk: &mut Talk) -> Result<(Sizes, Vec<Piece>), Error> {
        let shapes = read_shapes(shapes)?;
        let missing = |input: &str| moonlet_runtime::Error::NotGiven { input: input.to_string() };
        let sizes = self.parts.sizes_of(|name| Ok(shapes.get(name).cloned().ok_or_else(|| missing(name))?))?;
        let needed = pieces(self.program, self.device, &sizes)?.into_iter().filter(|n| self.first || !self.kept.contains(&n.input));
        let given = needed.map(|n| match talk.hear(None)? {
            Message::Value { name, bytes } if name == n.input => {
                let shape: Vec<_> = n.block.iter().map(|b| b.len()).collect();
                Ok(Piece { cells: format(&n.ty, self.backend)?.decode(&bytes, &shape)?, input: n.input, block: n.block })
            }
            _ => Err(TcpError::FromCaller { what: "not the input that comes next" }.into()),
        });
        Ok((sizes.clone(), given.collect::<Result<_, Error>>()?))
    }

    fn read(&mut self, input: &str, talk: &mut Talk) -> Result<(), Error> {
        let Some(x) = self.steps.read(input).map_err(Error::Program)? else { return Ok(talk.tell(&say(NONE, String::new()))?) };
        let ty = loads(self.program).into_iter().find(|(_, name, _)| name == input).ok_or(Error::NothingReturned)?.2;
        Ok(talk.tell(&encoded(input, ty, &x, self.backend)?)?)
    }
}

/// The text of a message that must be this one.
fn asked(talk: &mut Talk, what: &'static str) -> Result<String, Error> {
    match talk.hear(None)? {
        Message::Say { what: found, text } if found == what => Ok(text),
        _ => Err(TcpError::FromCaller { what: "another message was expected" }.into()),
    }
}
