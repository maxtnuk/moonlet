//! How the devices find each other.

use crate::frame::{frame, head, text, write, Fault, Kind};
use crate::{gone, refuse, Tcp, TcpError};
use moonlet_runtime::Transport;
use moonlet_split::Fingerprint;
use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

/// What all devices of a run must agree on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    /// The system that the programs were made from.
    pub source: Fingerprint,
    /// The number of devices.
    pub devices: usize,
}

/// What a device says about itself.
struct Hello {
    run: Run,
    device: usize,
    /// Where it listens for devices with a higher number.
    listens: SocketAddr,
}

/// The place where the devices meet. Device 0 has it.
pub struct Host(TcpListener);

impl Host {
    /// Listens at a loopback address. Port 0 stands for any free port; [`Host::address`] then says which one it is.
    pub fn bind(at: SocketAddr) -> Result<Host, TcpError> {
        listen(at).map(Host)
    }

    /// The address to give to the other devices.
    pub fn address(&self) -> Result<SocketAddr, TcpError> {
        Ok(self.0.local_addr()?)
    }

    /// Waits until all other devices are there, at most for `limit`.
    pub fn meet(self, run: Run, limit: Duration) -> Result<Tcp, TcpError> {
        let mut net = Tcp::new(0);
        self.wait(&mut net, run, limit).inspect_err(|why| net.stop(&why.to_string()))?;
        Ok(net)
    }

    fn wait(self, net: &mut Tcp, run: Run, limit: Duration) -> Result<(), TcpError> {
        let deadline = Instant::now() + limit;
        let mut table = BTreeMap::new();
        while table.len() + 1 < run.devices {
            let Some((stream, hello)) = visitor(&self.0, deadline)? else {
                let missing: Vec<_> = (1..run.devices).filter(|d| !table.contains_key(d)).collect();
                return Err(TcpError::Missing { devices: missing, limit });
            };
            let Hello { run: other, device, listens } = hello;
            let wrong = if other.source != run.source {
                Some(TcpError::OtherSystem { device, theirs: other.source, here: run.source })
            } else if other.devices != run.devices {
                Some(TcpError::OtherCount { device, theirs: other.devices, here: run.devices })
            } else if device == 0 || device >= run.devices {
                Some(TcpError::Number { device, last: run.devices - 1 })
            } else if table.contains_key(&device) {
                Some(TcpError::Twice { device })
            } else {
                None
            };
            if let Some(why) = wrong {
                refuse(&stream, &format!("device 0: {why}"), Instant::now() + Duration::from_secs(1));
                return Err(why);
            }
            table.insert(device, listens);
            net.peers.insert(device, stream);
        }
        let text: String = table.iter().map(|(d, at)| format!("{d} {at}\n")).collect();
        for (device, stream) in &net.peers {
            say(stream, Kind::Table, &text, deadline).map_err(|f| gone(*device, &f))?;
        }
        Ok(())
    }
}

/// Joins the devices that meet at `at`, which is where device 0 listens. Waits about `limit` until all are there.
pub fn join(at: SocketAddr, run: Run, device: usize, limit: Duration) -> Result<Tcp, TcpError> {
    let mut net = Tcp::new(device);
    connect_all(&mut net, at, run, limit).inspect_err(|why| net.stop(&why.to_string()))?;
    Ok(net)
}

fn connect_all(net: &mut Tcp, at: SocketAddr, run: Run, limit: Duration) -> Result<(), TcpError> {
    let deadline = Instant::now() + limit;
    let me = net.device;
    let own = listen(SocketAddr::new(local(at)?.ip(), 0))?;
    let hello = format!("source {}\ndevices {}\ndevice {me}\nlistens {}\n", run.source, run.devices, own.local_addr()?);
    let greet = |net: &mut Tcp, device: usize, at: SocketAddr| {
        let stream = connect(at, deadline).ok_or(TcpError::NoAnswer { device, at, limit })?;
        say(&stream, Kind::Hello, &hello, deadline).map_err(|f| gone(device, &f))?;
        net.peers.insert(device, stream);
        Ok::<_, TcpError>(())
    };
    greet(net, 0, at)?;
    // Device 0 may have started later. It knows better who is missing, so give it time to say so
    let answer = Some(deadline + Duration::from_secs(1));
    let h = net.next(0, answer)?;
    if h.kind != Kind::Table {
        return Err(TcpError::NoList);
    }
    let table = text(net.peer(0)?, &h, answer).map_err(|f| gone(0, &f))?;
    for line in table.lines() {
        let entry = line.split_once(' ').and_then(|(d, at)| Some((d.parse::<usize>().ok()?, at.parse::<SocketAddr>().ok()?)));
        let (device, at) = entry.ok_or_else(|| TcpError::WrongLine { line: line.to_string() })?;
        if device < me {
            greet(net, device, local(at)?)?;
        }
    }
    while net.peers.len() + 1 < run.devices {
        let Some((stream, hello)) = visitor(&own, deadline)? else { return Err(TcpError::TooFew { limit }) };
        if hello.run != run || hello.device <= me || hello.device >= run.devices || net.peers.contains_key(&hello.device) {
            return Err(TcpError::Stranger { device: hello.device });
        }
        net.peers.insert(hello.device, stream);
    }
    Ok(())
}

fn local(at: SocketAddr) -> Result<SocketAddr, TcpError> {
    if !at.ip().is_loopback() {
        return Err(TcpError::NotLoopback { at });
    }
    Ok(at)
}

fn listen(at: SocketAddr) -> Result<TcpListener, TcpError> {
    let l = TcpListener::bind(local(at)?).and_then(|l| l.set_nonblocking(true).map(|_| l));
    l.map_err(|error| TcpError::Listen { at, error })
}

/// The next connection that introduces itself. Whoever does not speak this protocol, or says nothing, is ignored. `None` at the deadline.
fn visitor(listener: &TcpListener, deadline: Instant) -> Result<Option<(TcpStream, Hello)>, TcpError> {
    while Instant::now() < deadline {
        let Ok((stream, _)) = listener.accept() else {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        };
        stream.set_nonblocking(false).and_then(|_| stream.set_nodelay(true))?;
        // a device introduces itself at once
        let patience = Some(deadline.min(Instant::now() + Duration::from_secs(2)));
        let Ok(h) = head(&stream, patience) else { continue };
        let Ok(said) = text(&stream, &h, patience) else { continue };
        if let (Kind::Hello, Some(hello)) = (h.kind, introduction(&said)) {
            return Ok(Some((stream, hello)));
        }
    }
    Ok(None)
}

fn introduction(text: &str) -> Option<Hello> {
    let mut lines = text.lines();
    let mut field = |key: &str| lines.next()?.strip_prefix(key)?.strip_prefix(' ');
    let run = Run { source: field("source")?.parse().ok()?, devices: field("devices")?.parse().ok()? };
    Some(Hello { run, device: field("device")?.parse().ok()?, listens: field("listens")?.parse().ok()? })
}

/// Tries until somebody listens there. `None` at the deadline.
fn connect(at: SocketAddr, deadline: Instant) -> Option<TcpStream> {
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        // If nobody listens at a port, a connection to it can end up connected to itself; that is not the other device
        let real = |s: &TcpStream| matches!((s.local_addr(), s.peer_addr()), (Ok(a), Ok(b)) if a != b);
        if let Some(s) = TcpStream::connect_timeout(&at, left).ok().filter(real) {
            return s.set_nodelay(true).ok().map(|_| s);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn say(stream: &TcpStream, kind: Kind, text: &str, deadline: Instant) -> Result<(), Fault> {
    write(stream, &frame(kind, "", text.as_bytes()), || if Instant::now() < deadline { Ok(()) } else { Err(Fault::Late) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const HELLO: &str = "source fnv1a64:00000000000000ff\ndevices 4\ndevice 2\nlistens 127.0.0.1:9\n";

    #[test]
    fn a_device_introduces_itself() {
        let h = introduction(HELLO).unwrap();
        assert_eq!((h.run.source.to_string().as_str(), h.run.devices, h.device), ("fnv1a64:00000000000000ff", 4, 2));
        assert_eq!(h.listens, "127.0.0.1:9".parse().unwrap());
    }

    #[test_case("", ""; "nothing")]
    #[test_case("device 2\n", ""; "a line is missing")]
    #[test_case("devices 4\ndevice 2", "device 2\ndevices 4"; "another order")]
    #[test_case("device 2", "device two"; "no number")]
    #[test_case("devices 4", "devices4"; "no space")]
    #[test_case("127.0.0.1:9", "127.0.0.1"; "an address without a port")]
    fn no_introduction(old: &str, new: &str) {
        let text = if old.is_empty() { new.to_string() } else { HELLO.replace(old, new) };
        assert!(introduction(&text).is_none());
    }
}
