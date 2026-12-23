//! How the devices find each other.

use crate::stream::message::{frame, head, text, write, Fault, Kind};
use super::tcp::{gone, refuse, Tcp};
use crate::TcpError;
use moonlet_runtime::Transport;
use moonlet_split::Fingerprint;
use std::collections::BTreeMap;
use std::hash::{BuildHasher, RandomState};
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
    /// What device 0 has told it. Nothing, if it speaks to device 0.
    meeting: Option<Meeting>,
}

/// Tells one run from all others, also from those of the same system. Device 0 makes it up and sends it with the addresses. It is no
/// secret: it is there against mistakes, not against attacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Meeting(u64);

impl Meeting {
    fn new() -> Meeting {
        Meeting(RandomState::new().hash_one(()))
    }

    /// Reads what `Display` writes.
    fn parse(text: &str) -> Option<Meeting> {
        u64::from_str_radix(text.strip_prefix("meeting ")?, 16).ok().map(Meeting)
    }
}

impl std::fmt::Display for Meeting {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "meeting {:016x}", self.0)
    }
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
            let Hello { run: other, device, listens, .. } = hello;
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
        let addresses: String = table.iter().map(|(d, at)| format!("{d} {at}\n")).collect();
        let text = format!("{}\n{addresses}", Meeting::new());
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
    let greet = |net: &mut Tcp, device: usize, at: SocketAddr, hello: &str| {
        let stream = connect(at, deadline).ok_or(TcpError::NoAnswer { device, at, limit })?;
        say(&stream, Kind::Hello, hello, deadline).map_err(|f| gone(device, &f))?;
        net.peers.insert(device, stream);
        Ok::<_, TcpError>(())
    };
    greet(net, 0, at, &hello)?;
    // Device 0 may have started later. It knows better who is missing, so give it time to say so
    let answer = Some(deadline + Duration::from_secs(1));
    let h = net.next(0, answer)?;
    if h.kind != Kind::Table {
        return Err(TcpError::NoList);
    }
    let table = text(net.peer(0)?, &h, answer).map_err(|f| gone(0, &f))?;
    let (first, addresses) = table.split_once('\n').unwrap_or((&table, ""));
    let meeting = Meeting::parse(first).ok_or_else(|| TcpError::WrongLine { line: first.to_string() })?;
    let hello = format!("{hello}{meeting}\n");
    for line in addresses.lines() {
        let entry = line.split_once(' ').and_then(|(d, at)| Some((d.parse::<usize>().ok()?, at.parse::<SocketAddr>().ok()?)));
        let (device, at) = entry.ok_or_else(|| TcpError::WrongLine { line: line.to_string() })?;
        if device < me {
            greet(net, device, local(at)?, &hello)?;
        }
    }
    while net.peers.len() + 1 < run.devices {
        let Some((stream, hello)) = visitor(&own, deadline)? else { return Err(TcpError::TooFew { limit }) };
        // A device of another run can come here by mistake: its own device 0 is gone, and the port was free. It must not stop this run
        if hello.meeting != Some(meeting) {
            continue;
        }
        if hello.run != run || hello.device <= me || hello.device >= run.devices || net.peers.contains_key(&hello.device) {
            return Err(TcpError::Stranger { device: hello.device });
        }
        net.peers.insert(hello.device, stream);
    }
    Ok(())
}

pub(crate) fn local(at: SocketAddr) -> Result<SocketAddr, TcpError> {
    if !at.ip().is_loopback() {
        return Err(TcpError::NotLoopback { at });
    }
    Ok(at)
}

pub(crate) fn listen(at: SocketAddr) -> Result<TcpListener, TcpError> {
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
    let (device, listens) = (field("device")?.parse().ok()?, field("listens")?.parse().ok()?);
    let meeting = match lines.next() {
        Some(line) => Some(Meeting::parse(line)?),
        None => None,
    };
    Some(Hello { run, device, listens, meeting })
}

/// Tries until somebody listens there. `None` at the deadline.
pub(crate) fn connect(at: SocketAddr, deadline: Instant) -> Option<TcpStream> {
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
        assert_eq!((h.listens, h.meeting), ("127.0.0.1:9".parse().unwrap(), None));
        // to another device than 0
        let meeting = Meeting(0xa5);
        assert_eq!(introduction(&format!("{HELLO}{meeting}\n")).unwrap().meeting, Some(meeting));
    }

    #[test]
    fn meetings_differ() {
        assert_ne!(Meeting::new(), Meeting::new());
    }

    #[test_case("", ""; "nothing")]
    #[test_case("device 2\n", ""; "a line is missing")]
    #[test_case("devices 4\ndevice 2", "device 2\ndevices 4"; "another order")]
    #[test_case("device 2", "device two"; "no number")]
    #[test_case("devices 4", "devices4"; "no space")]
    #[test_case("127.0.0.1:9", "127.0.0.1"; "an address without a port")]
    #[test_case("127.0.0.1:9\n", "127.0.0.1:9\nmeeting x\n"; "a meeting that is no number")]
    fn no_introduction(old: &str, new: &str) {
        let text = if old.is_empty() { new.to_string() } else { HELLO.replace(old, new) };
        assert!(introduction(&text).is_none());
    }

    /// Device 1 of three. The test is device 0 and all who come to device 1: first `stranger`, and then the real device 2.
    fn device_1_meets(stranger: &str) -> Result<Tcp, TcpError> {
        let limit = Duration::from_secs(60);
        let deadline = Instant::now() + limit;
        let run = Run { source: "fnv1a64:00000000000000ff".parse().unwrap(), devices: 3 };
        let host = Host::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let at = host.address().unwrap();
        std::thread::scope(|s| {
            let one = s.spawn(move || join(at, run, 1, limit));
            let (zero, hello) = visitor(&host.0, deadline).unwrap().unwrap();
            // they are there before device 1 knows which run this is, and wait until it looks
            let come = |text: &str| {
                let stream = connect(hello.listens, deadline).unwrap();
                say(&stream, Kind::Hello, text, deadline).unwrap();
                stream
            };
            let two = "source fnv1a64:00000000000000ff\ndevices 3\ndevice 2\nlistens 127.0.0.1:9\nmeeting 00000000000000a5\n";
            let _stranger = come(stranger);
            let real = come(two);
            say(&zero, Kind::Table, &format!("{}\n1 {}\n2 127.0.0.1:9\n", Meeting(0xa5), hello.listens), deadline).unwrap();
            let net = one.join().unwrap();
            if let Ok(net) = &net {
                assert_eq!(net.peers.keys().collect::<Vec<_>>(), [&0, &2]);
                assert_eq!(net.peers[&2].peer_addr().unwrap(), real.local_addr().unwrap(), "device 2 is somebody else");
            }
            net
        })
    }

    #[test_case("source fnv1a64:00000000000000ff\ndevices 3\ndevice 2\nlistens 127.0.0.1:9\n"; "that looks for its device 0")]
    #[test_case("source fnv1a64:00000000000000ff\ndevices 3\ndevice 2\nlistens 127.0.0.1:9\nmeeting 00000000000000a6\n"; "that looks for another one")]
    #[test_case("source fnv1a64:00000000000000ee\ndevices 12\ndevice 1\nlistens 127.0.0.1:9\n"; "of another system")]
    fn a_device_of_another_run_is_ignored(stranger: &str) {
        device_1_meets(stranger).map(drop).unwrap();
    }

    /// Two devices of one run that call themselves the same are no accident.
    #[test]
    fn a_wrong_device_of_the_same_run_is_an_error() {
        let e = device_1_meets("source fnv1a64:00000000000000ff\ndevices 3\ndevice 1\nlistens 127.0.0.1:9\nmeeting 00000000000000a5\n").err().unwrap();
        assert!(matches!(e, TcpError::Stranger { device: 1 }), "{e}");
    }
}
