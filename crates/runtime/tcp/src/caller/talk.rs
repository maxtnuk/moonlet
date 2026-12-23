//! The connection between a device and the program that started it.

use crate::stream::message::{bytes, frame, head, text, write, Fault, Kind};
use crate::devices::{connect, listen, local};
use crate::TcpError;
use std::fmt::{self, Debug, Display, Formatter};
use std::fs::File;
use std::io::Read;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::str::FromStr;
use std::time::{Duration, Instant};

/// How long somebody who connects may take to show the key.
const PATIENCE: Duration = Duration::from_millis(500);
const HELLO: &str = "hello";
const RANDOM: &str = "/dev/urandom";

/// What a device shows, so that no other program of this computer can take its place. Do not put it on a command line, which everybody can read.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Key([u8; 16]);

impl Key {
    /// A new one, from the random numbers of the operating system. An error where there is no `/dev/urandom`: nothing in the standard library
    /// promises numbers that nobody can guess.
    pub fn random() -> Result<Key, TcpError> {
        let mut key = [0; 16];
        File::open(RANDOM).and_then(|mut f| f.read_exact(&mut key)).map_err(|error| TcpError::Random { error })?;
        Ok(Key(key))
    }

    /// Looks at all bytes, so that the time does not say how many are right.
    fn is(&self, text: &str) -> bool {
        text.parse::<Key>().is_ok_and(|k| k.0.iter().zip(self.0).fold(0, |all, (a, b)| all | (a ^ b)) == 0)
    }
}

impl Display for Key {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// Does not show it.
impl Debug for Key {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Key(…)")
    }
}

impl FromStr for Key {
    type Err = TcpError;

    fn from_str(s: &str) -> Result<Key, TcpError> {
        if s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(TcpError::Key);
        }
        let mut key = [0; 16];
        for (k, b) in key.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * k..2 * k + 2], 16).map_err(|_| TcpError::Key)?;
        }
        Ok(Key(key))
    }
}

/// Where a program waits for the devices that it has started.
pub struct Caller {
    listener: TcpListener,
    key: Key,
}

impl Caller {
    /// Listens at a free port of this computer.
    pub fn bind() -> Result<Caller, TcpError> {
        Ok(Caller { listener: listen(SocketAddr::from(([127, 0, 0, 1], 0)))?, key: Key::random()? })
    }

    pub fn address(&self) -> Result<SocketAddr, TcpError> {
        Ok(self.listener.local_addr()?)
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
            let Ok((stream, _)) = self.listener.accept() else {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            };
            let Some(device) = self.guest(&stream).filter(|d| *d < devices) else { continue };
            if all[device].is_some() {
                return Err(TcpError::Twice { device }.into());
            }
            all[device] = Some(Talk { stream, device: Some(device) });
        }
        Ok(all.into_iter().flatten().collect())
    }

    /// The number of the device that has connected, if it has the key.
    fn guest(&self, stream: &TcpStream) -> Option<usize> {
        stream.set_nonblocking(false).and_then(|_| stream.set_nodelay(true)).ok()?;
        let patience = Some(Instant::now() + PATIENCE);
        let h = head(stream, patience).ok()?;
        if h.kind != Kind::Say || h.label != HELLO {
            return None;
        }
        let said = text(stream, &h, patience).ok()?;
        let (key, device) = said.split_once(' ')?;
        if self.key.is(key) { device.parse().ok() } else { None }
    }
}

/// What a device and its caller tell each other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// A question or an answer.
    Say { what: String, text: String },
    /// The cells of a value, as bytes of its element type.
    Value { name: String, bytes: Vec<u8> },
    /// The device cannot go on. `own` if that did not begin at another device.
    Failed { own: bool, why: String },
}

/// The connection between one device and its caller. Both have one.
pub struct Talk {
    stream: TcpStream,
    /// The number of the other side, if that is a device.
    device: Option<usize>,
}

impl Talk {
    /// Connects a device to the program that has started it.
    pub fn join(at: SocketAddr, key: Key, device: usize, limit: Duration) -> Result<Talk, TcpError> {
        let stream = connect(local(at)?, Instant::now() + limit).ok_or(TcpError::NoCaller { at })?;
        let mut talk = Talk { stream, device: None };
        talk.tell(&Message::Say { what: HELLO.to_string(), text: format!("{key} {device}") })?;
        Ok(talk)
    }

    /// Waits as long as the other side is there and does not take it.
    pub fn tell(&mut self, m: &Message) -> Result<(), TcpError> {
        let message = match m {
            Message::Say { what, text } => frame(Kind::Say, what, text.as_bytes()),
            Message::Value { name, bytes } => frame(Kind::Data, name, bytes),
            Message::Failed { own, why } => frame(Kind::Stop, if *own { "own" } else { "" }, why.as_bytes()),
        };
        write(&self.stream, &message, || Ok(())).map_err(|f| self.fault(&f))
    }

    /// The next message. Without a deadline, waits as long as the other side is there.
    pub fn hear(&mut self, deadline: Option<Instant>) -> Result<Message, TcpError> {
        let read = || {
            let h = head(&self.stream, deadline)?;
            Ok(match h.kind {
                Kind::Say => Message::Say { text: text(&self.stream, &h, deadline)?, what: h.label },
                Kind::Data => Message::Value { bytes: bytes(&self.stream, h.body, deadline)?, name: h.label },
                Kind::Stop => Message::Failed { why: text(&self.stream, &h, deadline)?, own: h.label == "own" },
                Kind::Hello | Kind::Table => return Err(Fault::Wrong("a message for another device")),
            })
        };
        read().map_err(|f| self.fault(&f))
    }

    /// Ends the connection from another thread, while this one waits in [`Talk::hear`] or [`Talk::tell`].
    pub fn closer(&self) -> Result<Closer, TcpError> {
        Ok(Closer(self.stream.try_clone()?))
    }

    fn fault(&self, f: &Fault) -> TcpError {
        match (self.device, f) {
            (Some(device), f) => crate::devices::gone(device, f),
            (None, Fault::Wrong(what)) => TcpError::FromCaller { what },
            (None, _) => TcpError::CallerGone,
        }
    }
}

/// Made by [`Talk::closer`].
pub struct Closer(TcpStream);

impl Closer {
    pub fn close(&self) {
        // an error means that it is closed already
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const LIMIT: Duration = Duration::from_secs(20);

    fn soon() -> Option<Instant> {
        Some(Instant::now() + LIMIT)
    }

    fn say(what: &str, text: &str) -> Message {
        Message::Say { what: what.to_string(), text: text.to_string() }
    }

    #[test]
    fn keys() {
        let (a, b) = (Key::random().unwrap(), Key::random().unwrap());
        assert!(a != b && a.0[..8] != a.0[8..]);
        let text = a.to_string();
        assert!(a.is(&text) && !b.is(&text));
        assert_eq!(format!("{a:?}"), "Key(…)");
        // the last digit counts, and so does every one before
        let other = if text.ends_with('0') { "1" } else { "0" };
        assert!(!a.is(&format!("{}{other}", &text[..31])));
    }

    #[test_case(""; "nothing")]
    #[test_case("0123456789abcdef0123456789abcde"; "too short")]
    #[test_case("0123456789abcdef0123456789abcdeg"; "no digit")]
    #[test_case("éééééééééééééééé"; "32 bytes that are no digits")]
    fn no_key(text: &str) {
        assert!(matches!(text.parse::<Key>(), Err(TcpError::Key)));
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
        let closer = talk.closer().unwrap();
        std::thread::scope(|s| {
            let heard = s.spawn(move || talk.hear(soon()));
            closer.close();
            assert!(matches!(heard.join().unwrap(), Err(TcpError::Closed { device: 0 })));
        });
        assert!(matches!(device.hear(soon()), Err(TcpError::CallerGone)));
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
