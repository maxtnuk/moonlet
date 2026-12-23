//! The side of the program that started the devices.

use super::talk::HELLO;
use super::{Key, Talk};
use crate::stream::{Host, Kind, Stream};
use crate::TcpError;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// How long somebody who connects may take to show the key.
const PATIENCE: Duration = Duration::from_millis(500);

/// Where a program waits for the devices that it has started.
pub struct Caller {
    host: Host,
    key: Key,
}

impl Caller {
    /// Listens at a free port of this computer.
    pub fn bind() -> Result<Caller, TcpError> {
        Ok(Caller { host: Host::free(Host::HERE)?, key: Key::random()? })
    }

    pub fn address(&self) -> Result<SocketAddr, TcpError> {
        self.host.address()
    }

    pub fn key(&self) -> Key {
        self.key
    }

    /// Waits until all devices are there, at most for `limit`, and returns them in the order of their numbers. Whoever does not have the key is sent
    /// away. `check` is asked all the time, and its error ends the waiting: a device can have ended before it came here.
    pub fn wait<E: From<TcpError>>(&self, devices: usize, limit: Duration, mut check: impl FnMut() -> Result<(), E>) -> Result<Vec<Talk>, E> {
        let deadline = Instant::now() + limit;
        let mut all: Vec<Option<Talk>> = (0..devices).map(|_| None).collect();
        while all.iter().any(|t| t.is_none()) {
            check()?;
            if Instant::now() >= deadline {
                let missing = all.iter().enumerate().filter(|(_, t)| t.is_none()).map(|(d, _)| d).collect();
                return Err(TcpError::Missing { devices: missing, limit }.into());
            }
            let Some(stream) = self.host.accept() else {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            };
            let Some((stream, device)) = stream.ok().and_then(|s| self.guest(s)).filter(|(_, d)| *d < devices) else { continue };
            if all[device].is_some() {
                return Err(TcpError::Twice { device }.into());
            }
            all[device] = Some(Talk::with(stream, device));
        }
        Ok(all.into_iter().flatten().collect())
    }

    /// The device that has connected, if it has the key.
    fn guest(&self, stream: Stream) -> Option<(Stream, usize)> {
        let patience = Some(Instant::now() + PATIENCE);
        let h = stream.head(patience).ok()?;
        if h.kind != Kind::Say || h.label != HELLO {
            return None;
        }
        let said = stream.text(&h, patience).ok()?;
        let (key, device) = said.split_once(' ')?;
        if self.key.is(key) { Some((stream, device.parse().ok()?)) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Message;
    use super::*;
    use std::io::Read;
    use std::net::TcpStream;

    const LIMIT: Duration = Duration::from_secs(20);

    fn soon() -> Option<Instant> {
        Some(Instant::now() + LIMIT)
    }

    fn say(what: &str, text: &str) -> Message {
        Message::Say { what: what.to_string(), text: text.to_string() }
    }

    #[test]
    fn devices_in_any_order() {
        let caller = Caller::bind().unwrap();
        let (at, key) = (caller.address().unwrap(), caller.key());
        std::thread::scope(|s| {
            for device in [1, 0] {
                s.spawn(move || {
                    let mut t = Talk::join(at, key, device, LIMIT).unwrap();
                    let heard = t.hear(None).unwrap();
                    t.tell(&Message::Value { name: format!("{device}"), bytes: vec![device as u8; 3] }).unwrap();
                    t.tell(&Message::Failed { own: device == 1, why: format!("{heard:?}") }).unwrap();
                });
            }
            for (device, mut t) in caller.wait::<TcpError>(2, LIMIT, || Ok(())).unwrap().into_iter().enumerate() {
                t.tell(&say("a", "b")).unwrap();
                assert_eq!(t.hear(None).unwrap(), Message::Value { name: format!("{device}"), bytes: vec![device as u8; 3] });
                assert_eq!(t.hear(None).unwrap(), Message::Failed { own: device == 1, why: format!("{:?}", say("a", "b")) });
                assert!(matches!(t.hear(None), Err(TcpError::Closed { device: d }) if d == device));
            }
        });
    }

    /// Without the right key nobody takes the place of a device, and the real one still comes in.
    #[test]
    fn a_stranger_is_sent_away() {
        let caller = Caller::bind().unwrap();
        let (at, key) = (caller.address().unwrap(), caller.key());
        std::thread::scope(|s| {
            s.spawn(move || {
                let mut stranger = Talk::join(at, Key::random().unwrap(), 0, LIMIT).unwrap();
                assert!(matches!(stranger.hear(soon()), Err(TcpError::CallerGone)));
                // one that says nothing, and one with the key but a number that is not expected
                let mut silent = TcpStream::connect(at).unwrap();
                assert!(silent.read(&mut [0; 1]).map_or(true, |n| n == 0));
                assert!(matches!(Talk::join(at, key, 1, LIMIT).unwrap().hear(soon()), Err(TcpError::CallerGone)));
                Talk::join(at, key, 0, LIMIT).unwrap().tell(&say("me", "")).unwrap();
            });
            let mut all = caller.wait::<TcpError>(1, LIMIT, || Ok(())).unwrap();
            assert_eq!(all[0].hear(soon()).unwrap(), say("me", ""));
        });
    }

    #[test]
    fn closed_while_it_waits() {
        let caller = Caller::bind().unwrap();
        let mut device = Talk::join(caller.address().unwrap(), caller.key(), 0, LIMIT).unwrap();
        let mut talk = caller.wait::<TcpError>(1, LIMIT, || Ok(())).unwrap().remove(0);
        let same = talk.again().unwrap();
        std::thread::scope(|s| {
            let heard = s.spawn(move || talk.hear(soon()));
            same.close();
            assert!(matches!(heard.join().unwrap(), Err(TcpError::Closed { device: 0 })));
        });
        assert!(matches!(device.hear(soon()), Err(TcpError::CallerGone)));
    }

    /// To look takes nothing away.
    #[test]
    fn who_has_said_something() {
        let caller = Caller::bind().unwrap();
        let mut devices: Vec<_> = (0..2).map(|d| Talk::join(caller.address().unwrap(), caller.key(), d, LIMIT).unwrap()).collect();
        let mut talks = caller.wait::<TcpError>(2, LIMIT, || Ok(())).unwrap();
        assert!(!talks[0].incoming() && !talks[1].incoming());
        devices[1].tell(&say("me", "")).unwrap();
        let until = Instant::now() + LIMIT;
        while !talks[1].incoming() {
            assert!(Instant::now() < until);
        }
        assert!(!talks[0].incoming());
        assert_eq!(talks[1].hear(soon()).unwrap(), say("me", ""));
        assert!(!talks[1].incoming());
        // one that has gone
        drop(devices.remove(0));
        while !talks[0].incoming() {
            assert!(Instant::now() < until);
        }
        assert!(matches!(talks[0].hear(soon()), Err(TcpError::Closed { device: 0 })));
    }

    #[test]
    fn waiting_ends() {
        let caller = Caller::bind().unwrap();
        let late = caller.wait::<TcpError>(2, Duration::from_millis(10), || Ok(())).err().unwrap();
        assert!(matches!(late, TcpError::Missing { devices, .. } if devices == [0, 1]));
        let said = caller.wait(2, LIMIT, || Err(TcpError::CallerGone)).err().unwrap();
        assert!(matches!(said, TcpError::CallerGone));
    }
}
