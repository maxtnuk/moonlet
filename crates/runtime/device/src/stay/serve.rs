//! One device that runs its program whenever the program that started it says so.

use super::words::{read_kept, read_shapes, say, DONE, JOIN, LISTENS, NONE, READ, READY, RUN, START};
use crate::one::{stop_on_eof, Ended, STOP_ON_EOF};
use crate::{read_folder, Error, OptionsError, Parts};
use moonlet::ops::Instructions;
use moonlet::{Sizes, Type};
use moonlet_runtime::{Device, Format, Inputs, Needed, Steps, Tensor, Transport, Unsupported};
use moonlet_split::DeviceProgram;
use moonlet_tcp::{Host, Key, Message, Run, Talk, Tcp, TcpError};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::io::BufRead;
use std::net::SocketAddr;
use std::time::Duration;

/// The bytes of the block of a value that a device gets or gives.
pub(super) fn encoded(name: &str, ty: &Type, x: &Tensor, backend: &(impl Device + ?Sized)) -> Result<Message, Error> {
    Ok(Message::Value { name: name.to_string(), bytes: Format::on(backend, ty)?.encode(x)? })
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
            Err(e) => Ok(talk.tell(&Message::Failed { own: !e.is_from_another(), why: e.to_string() })?),
            Ok(never) => match never {},
        }
    };
    Ok(served().map_err(|e: Error| format!("device {device}: {e}")))
}

fn serve(talk: &mut Talk, dir: &str, device: usize, limit: Duration, backend: &dyn Device, known: &Instructions) -> Result<Infallible, Error> {
    let (carry, stay) = read_kept(&asked(talk, START)?)?;
    let parts = Parts::read_with(dir, &read_folder(dir)?, known)?;
    let mine = parts.devices.get(device).ok_or(Error::NoDevice { devices: parts.devices.len() })?;
    let lines = Unsupported::at_any_size(&mine.program, device, backend);
    if !lines.is_empty() {
        return Err(moonlet_runtime::Error::Unsupported { backend: backend.name().to_string(), lines }.into());
    }
    let steps = Steps::new(&mine.program, device, backend, &carry, &stay)?;
    let run = Run { source: parts.source, devices: parts.devices.len() };
    let mut net = if device == 0 {
        let host = Host::bind(SocketAddr::from(([127, 0, 0, 1], 0)))?;
        talk.tell(&say(LISTENS, host.address()?.to_string()))?;
        host.meet(run, limit)?
    } else {
        let at = asked(talk, JOIN)?.parse().map_err(|_| TcpError::FromCaller { what: "no address" })?;
        Tcp::join(at, run, device, limit)?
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

    fn inputs(&self, shapes: &str, talk: &mut Talk) -> Result<(Sizes, Vec<(Needed, Tensor)>), Error> {
        let shapes = read_shapes(shapes)?;
        let missing = |input: &str| moonlet_runtime::Error::NotGiven { input: input.to_string() };
        let sizes = self.parts.sizes_of(|name| Ok(shapes.get(name).cloned().ok_or_else(|| missing(name))?))?;
        let needed = Needed::of(self.program, self.device, &sizes)?.into_iter().filter(|n| self.first || !self.kept.contains(&n.input));
        let given = needed.map(|n| match talk.hear(None)? {
            Message::Value { name, bytes } if name == n.input => {
                let shape: Vec<_> = n.block.iter().map(|b| b.len()).collect();
                let x = Format::on(self.backend, &n.ty)?.decode(&bytes, &shape)?;
                Ok((n, x))
            }
            _ => Err(TcpError::FromCaller { what: "not the input that comes next" }.into()),
        });
        Ok((sizes.clone(), given.collect::<Result<_, Error>>()?))
    }

    fn read(&mut self, input: &str, talk: &mut Talk) -> Result<(), Error> {
        let all = self.steps.read(input).map_err(Error::Program)?;
        if all.is_empty() {
            return Ok(talk.tell(&say(NONE, String::new()))?);
        }
        for (x, r) in all.into_iter().zip(self.program.loads().iter().filter(|r| r.input == input)) {
            // with the axes of the entry, each of which has one cell
            let mut own = x.shape().iter();
            let shape = (0..r.ty.axes.len()).map(|k| if r.entry.iter().any(|e| e.0 == k) { 1 } else { own.next().copied().unwrap_or(1) }).collect();
            talk.tell(&encoded(input, &r.ty, &x.reshaped(shape), self.backend)?)?;
        }
        Ok(())
    }
}

/// The text of a message that must be this one.
fn asked(talk: &mut Talk, what: &'static str) -> Result<String, Error> {
    match talk.hear(None)? {
        Message::Say { what: found, text } if found == what => Ok(text),
        _ => Err(TcpError::FromCaller { what: "another message was expected" }.into()),
    }
}
