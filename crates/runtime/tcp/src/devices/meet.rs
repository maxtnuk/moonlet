//! How the devices find each other.

use super::hello::Hello;
use super::Tcp;
use crate::stream::{local, Host, Kind, Stream};
use crate::TcpError;
use moonlet_runtime::Transport;
use moonlet_split::Fingerprint;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// What all devices of a run must agree on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    /// The system that the programs were made from.
    pub source: Fingerprint,
    /// The number of devices.
    pub devices: usize,
}

impl Host {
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
            let Some((stream, hello)) = Hello::next(&self, deadline)? else {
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
                stream.refuse(&format!("device 0: {why}"), Instant::now() + Duration::from_secs(1));
                return Err(why);
            }
            table.insert(device, listens);
            net.peers.insert(device, stream);
        }
        let addresses: String = table.iter().map(|(d, at)| format!("{d} {at}\n")).collect();
        let text = format!("{}\n{addresses}", Hello::meeting_line(Hello::new_meeting()));
        for (device, stream) in &net.peers {
            stream.say(Kind::Table, &text, deadline).map_err(|f| f.of(*device))?;
        }
        Ok(())
    }
}

impl Tcp {
    /// Joins the devices that meet at `at`, which is where device 0 listens. Waits about `limit` until all are there.
    pub fn join(at: SocketAddr, run: Run, device: usize, limit: Duration) -> Result<Tcp, TcpError> {
        let mut net = Tcp::new(device);
        net.connect_all(at, run, limit).inspect_err(|why| net.stop(&why.to_string()))?;
        Ok(net)
    }

    fn connect_all(&mut self, at: SocketAddr, run: Run, limit: Duration) -> Result<(), TcpError> {
        let deadline = Instant::now() + limit;
        let me = self.device;
        let own = Host::free(local(at)?.ip())?;
        let mut hello = Hello { run, device: me, listens: own.address()?, meeting: None };
        let greet = |net: &mut Tcp, device: usize, at: SocketAddr, hello: &Hello| {
            let stream = Stream::connect(at, deadline)?.ok_or(TcpError::NoAnswer { device, at, limit })?;
            stream.say(Kind::Hello, &hello.to_string(), deadline).map_err(|f| f.of(device))?;
            net.peers.insert(device, stream);
            Ok::<_, TcpError>(())
        };
        greet(self, 0, at, &hello)?;
        // Device 0 may have started later. It knows better who is missing, so give it time to say so
        let answer = Some(deadline + Duration::from_secs(1));
        let h = self.next(0, answer)?;
        if h.kind != Kind::Table {
            return Err(TcpError::NoList);
        }
        let table = self.peer(0)?.text(&h, answer).map_err(|f| f.of(0))?;
        let (first, addresses) = table.split_once('\n').unwrap_or((&table, ""));
        let meeting = Hello::read_meeting(first).ok_or_else(|| TcpError::WrongLine { line: first.to_string() })?;
        hello.meeting = Some(meeting);
        for line in addresses.lines() {
            let entry = line.split_once(' ').and_then(|(d, at)| Some((d.parse::<usize>().ok()?, at.parse::<SocketAddr>().ok()?)));
            let (device, at) = entry.ok_or_else(|| TcpError::WrongLine { line: line.to_string() })?;
            if device < me {
                greet(self, device, at, &hello)?;
            }
        }
        while self.peers.len() + 1 < run.devices {
            let Some((stream, hello)) = Hello::next(&own, deadline)? else { return Err(TcpError::TooFew { limit }) };
            // A device of another run can come here by mistake: its own device 0 is gone, and the port was free. It must not stop this run
            if hello.meeting != Some(meeting) {
                continue;
            }
            if hello.run != run || hello.device <= me || hello.device >= run.devices || self.peers.contains_key(&hello.device) {
                return Err(TcpError::Stranger { device: hello.device });
            }
            self.peers.insert(hello.device, stream);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// Device 1 of three. The test is device 0 and all who come to device 1: first `stranger`, and then the real device 2.
    fn device_1_meets(stranger: &str) -> Result<Tcp, TcpError> {
        let limit = Duration::from_secs(60);
        let deadline = Instant::now() + limit;
        let run = Run { source: "fnv1a64:00000000000000ff".parse().unwrap(), devices: 3 };
        let host = Host::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let at = host.address().unwrap();
        std::thread::scope(|s| {
            let one = s.spawn(move || Tcp::join(at, run, 1, limit));
            let (zero, hello) = Hello::next(&host, deadline).unwrap().unwrap();
            // they are there before device 1 knows which run this is, and wait until it looks
            let come = |text: &str| {
                let stream = Stream::connect(hello.listens, deadline).unwrap().unwrap();
                stream.say(Kind::Hello, text, deadline).unwrap();
                stream
            };
            let two = "source fnv1a64:00000000000000ff\ndevices 3\ndevice 2\nlistens 127.0.0.1:9\nmeeting 00000000000000a5\n";
            let _stranger = come(stranger);
            let real = come(two);
            zero.say(Kind::Table, &format!("meeting 00000000000000a5\n1 {}\n2 127.0.0.1:9\n", hello.listens), deadline).unwrap();
            let net = one.join().unwrap();
            if let Ok(net) = &net {
                assert_eq!(net.peers.keys().collect::<Vec<_>>(), [&0, &2]);
                assert_eq!(net.peers[&2].raw().peer_addr().unwrap(), real.raw().local_addr().unwrap(), "device 2 is somebody else");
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
