//! More connections between devices that have met: one for each binary over which both communicate.

use super::hello::Hello;
use super::Tcp;
use crate::stream::{Fault, Host, Kind, Stream};
use crate::TcpError;
use moonlet::BinaryName;
use moonlet_runtime::{Lane, Lanes};
use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How long the devices have to connect once all have said where they listen.
const LIMIT: Duration = Duration::from_secs(30);
/// The label of the message with which a device asks for lanes.
const LANES: &str = "lanes";

/// What the lanes of a device look at while they wait: the connections that the devices had before. Nothing goes over them now but the reason of a device
/// that stops.
pub(super) struct Above {
    halted: AtomicBool,
    peers: BTreeMap<usize, Stream>,
    /// The same as that of the [`Tcp`] that has these connections.
    heard: Arc<Mutex<Option<String>>>,
}

impl Above {
    /// An error if the run is over.
    fn look(&self) -> Result<(), Fault> {
        if self.halted.load(Ordering::Relaxed) {
            return Err(Fault::Over("another line of this device".to_string()));
        }
        // whoever has this lock is the only one that reads
        let mut heard = self.heard.lock().unwrap_or_else(PoisonError::into_inner);
        if heard.is_none() {
            *heard = self.peers.values().find_map(Stream::stopped);
        }
        heard.as_ref().map_or(Ok(()), |why| Err(Fault::Over(why.clone())))
    }

    /// Why a lane to `device` was closed. If the device has stopped, it says so over the other connection, but that can arrive later.
    pub fn closed(&self, device: usize) -> TcpError {
        let deadline = Instant::now() + super::tcp::GOODBYE;
        loop {
            if let Err(over) = self.look() {
                return over.of(device);
            }
            if Instant::now() >= deadline || self.peers.get(&device).is_none_or(Stream::ended) {
                return TcpError::Closed { device };
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

/// What a device tells every other one when it asks for lanes.
struct Asks {
    /// Whoever connects has to know it, as in [`Hello`].
    meeting: u64,
    listens: SocketAddr,
    names: Vec<String>,
}

impl Asks {
    fn text(&self) -> String {
        self.names.iter().fold(format!("{}\nlistens {}\n", Hello::meeting_line(self.meeting), self.listens), |s, n| s + n + "\n")
    }

    /// Reads what [`Asks::text`] writes.
    fn parse(text: &str) -> Option<Asks> {
        let mut lines = text.lines();
        let meeting = Hello::read_meeting(lines.next()?)?;
        let listens = lines.next()?.strip_prefix("listens ")?.parse().ok()?;
        Some(Asks { meeting, listens, names: lines.map(String::from).collect() })
    }

    /// From the device `me` to `device`, which has asked for this.
    fn connect(&self, me: usize, device: usize, name: &str) -> Result<Stream, TcpError> {
        let deadline = Instant::now() + LIMIT;
        let stream = Stream::connect(self.listens, deadline)?.ok_or(TcpError::NoAnswer { device, at: self.listens, limit: LIMIT })?;
        stream.tell(LANES, &opening(self.meeting, me, name), deadline).map_err(|f| f.of(device))?;
        Ok(stream)
    }
}

/// The first message in a new lane: for which meeting, which device it comes from and which lane it is.
fn opening(meeting: u64, device: usize, name: &str) -> String {
    format!("{}\ndevice {device}\nlane {name}\n", Hello::meeting_line(meeting))
}

fn read_opening(text: &str, meeting: u64) -> Option<(usize, String)> {
    let [first, device, name] = text.lines().collect::<Vec<_>>()[..] else { return None };
    let who = (device.strip_prefix("device ")?.parse().ok()?, name.strip_prefix("lane ")?.to_string());
    (Hello::read_meeting(first) == Some(meeting)).then_some(who)
}

impl Tcp {
    pub(super) fn open_lanes(&mut self, names: &[BinaryName]) -> Result<Lanes, TcpError> {
        let mut each = self.streams(names)?;
        let peers = self.peers.iter().map(|(d, s)| Ok((*d, s.again()?))).collect::<Result<_, TcpError>>()?;
        let device = self.device;
        let above = Arc::new(Above { halted: AtomicBool::new(false), peers, heard: self.heard.clone() });
        let lanes = names.iter().map(|name| {
            let streams = each.remove(name.as_str()).unwrap_or_default();
            let look = || {
                let above = above.clone();
                move || above.look()
            };
            let peers = streams.into_iter().map(|(d, s)| (d, s.looking(look()))).collect();
            (name.clone(), Box::new(Tcp { device, peers, heard: self.heard.clone(), above: Some(above.clone()) }) as Lane)
        });
        let halted = above.clone();
        Ok(Lanes::new(lanes.collect::<Vec<_>>(), move || halted.halted.store(true, Ordering::Relaxed)))
    }

    /// The connections of every lane, one to each device that has it too. The device with the lower number listens, as when the devices met.
    fn streams(&mut self, names: &[BinaryName]) -> Result<BTreeMap<String, BTreeMap<usize, Stream>>, TcpError> {
        let mut each: BTreeMap<String, BTreeMap<usize, Stream>> = names.iter().map(|n| (n.to_string(), BTreeMap::new())).collect();
        let Some(here) = self.peers.values().next().map(Stream::here).transpose()? else { return Ok(each) };
        let own = Host::free(here)?;
        let asks = Asks { meeting: Hello::new_meeting(), listens: own.address()?, names: each.keys().cloned().collect() };
        for (device, stream) in &self.peers {
            stream.tell(LANES, &asks.text(), Instant::now() + LIMIT).map_err(|f| f.of(*device))?;
        }
        let mut to_come = BTreeSet::new();
        let peers: Vec<usize> = self.peers.keys().copied().collect();
        for device in peers {
            let theirs = self.asked_by(device)?;
            for (name, streams) in each.iter_mut().filter(|e| theirs.names.contains(e.0)) {
                if device > self.device {
                    to_come.insert((device, name.clone()));
                } else {
                    streams.insert(device, theirs.connect(self.device, device, name)?);
                }
            }
        }
        let deadline = Instant::now() + LIMIT;
        while !to_come.is_empty() {
            let Some((stream, text)) = own.next(LANES, deadline)? else { return Err(TcpError::TooFew { limit: LIMIT }) };
            // whoever else comes here is ignored
            if let Some((device, name)) = read_opening(&text, asks.meeting).filter(|who| to_come.remove(who)) {
                each.entry(name).or_default().insert(device, stream);
            }
        }
        Ok(each)
    }

    fn asked_by(&mut self, device: usize) -> Result<Asks, TcpError> {
        // that device may still have to compute
        let h = self.next(device, None)?;
        if h.kind != Kind::Say || h.label != LANES {
            return Err(TcpError::NoLanes { device });
        }
        let text = self.peer(device)?.text(&h, Some(Instant::now() + LIMIT)).map_err(|f| f.of(device))?;
        Asks::parse(&text).ok_or(TcpError::WrongLine { line: text })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test]
    fn what_a_device_asks_for() {
        let text = "meeting 00000000000000a5\nlistens 127.0.0.1:9\nib\nnvswitch\n";
        let a = Asks::parse(text).unwrap();
        assert_eq!((a.meeting, a.listens, &a.names[..]), (0xa5, "127.0.0.1:9".parse().unwrap(), &["ib".to_string(), "nvswitch".to_string()][..]));
        assert_eq!(a.text(), text);
    }

    #[test_case(0xa5 => Some((3, "sw.node".to_string())); "of this meeting")]
    #[test_case(0xa6 => None; "of another one")]
    fn who_opens_a_lane(meeting: u64) -> Option<(usize, String)> {
        read_opening(&opening(0xa5, 3, "sw.node"), meeting)
    }
}
