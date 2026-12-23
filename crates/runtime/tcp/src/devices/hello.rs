//! How a device introduces itself.

use super::Run;
use crate::stream::{Host, Kind, Stream};
use crate::TcpError;
use std::fmt::{Display, Formatter};
use std::hash::{BuildHasher, RandomState};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// What a device says about itself.
pub struct Hello {
    pub run: Run,
    pub device: usize,
    /// Where it listens for devices with a higher number.
    pub listens: SocketAddr,
    /// The number that device 0 has told it. Nothing, if it speaks to device 0.
    pub meeting: Option<u64>,
}

impl Hello {
    /// The next connection that introduces itself. Whoever does not speak this protocol, or says nothing, is ignored. `None` at the deadline.
    pub fn next(host: &Host, deadline: Instant) -> Result<Option<(Stream, Hello)>, TcpError> {
        while Instant::now() < deadline {
            let Some(stream) = host.accept() else {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            };
            let stream = stream?;
            // a device introduces itself at once
            let patience = Some(deadline.min(Instant::now() + Duration::from_secs(2)));
            let Ok(h) = stream.head(patience) else { continue };
            let Ok(said) = stream.text(&h, patience) else { continue };
            if let (Kind::Hello, Some(hello)) = (h.kind, Hello::parse(&said)) {
                return Ok(Some((stream, hello)));
            }
        }
        Ok(None)
    }

    /// Reads what `Display` writes.
    fn parse(text: &str) -> Option<Hello> {
        let mut lines = text.lines();
        let mut field = |key: &str| lines.next()?.strip_prefix(key)?.strip_prefix(' ');
        let run = Run { source: field("source")?.parse().ok()?, devices: field("devices")?.parse().ok()? };
        let (device, listens) = (field("device")?.parse().ok()?, field("listens")?.parse().ok()?);
        let meeting = match lines.next() {
            Some(line) => Some(Hello::read_meeting(line)?),
            None => None,
        };
        Some(Hello { run, device, listens, meeting })
    }

    /// A number that tells one run from all others, also from those of the same system. Device 0 makes it up and sends it with the addresses. It
    /// is no secret: it is there against mistakes, not against attacks.
    pub fn new_meeting() -> u64 {
        RandomState::new().hash_one(())
    }

    pub fn meeting_line(meeting: u64) -> String {
        format!("meeting {meeting:016x}")
    }

    /// Reads a [`meeting_line`](Hello::meeting_line).
    pub fn read_meeting(line: &str) -> Option<u64> {
        u64::from_str_radix(line.strip_prefix("meeting ")?, 16).ok()
    }
}

impl Display for Hello {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        write!(f, "source {}\ndevices {}\ndevice {}\nlistens {}\n", self.run.source, self.run.devices, self.device, self.listens)?;
        self.meeting.map_or(Ok(()), |m| writeln!(f, "{}", Hello::meeting_line(m)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const HELLO: &str = "source fnv1a64:00000000000000ff\ndevices 4\ndevice 2\nlistens 127.0.0.1:9\n";

    #[test]
    fn a_device_introduces_itself() {
        let h = Hello::parse(HELLO).unwrap();
        assert_eq!((h.run.source.to_string().as_str(), h.run.devices, h.device), ("fnv1a64:00000000000000ff", 4, 2));
        assert_eq!((h.listens, h.meeting), ("127.0.0.1:9".parse().unwrap(), None));
        // to another device than 0
        let meeting = 0xa5;
        assert_eq!(Hello::parse(&format!("{HELLO}meeting 00000000000000a5\n")).unwrap().meeting, Some(meeting));
        assert_eq!(h.to_string(), HELLO);
    }

    #[test]
    fn meetings_differ() {
        assert_ne!(Hello::new_meeting(), Hello::new_meeting());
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
        assert!(Hello::parse(&text).is_none());
    }
}
