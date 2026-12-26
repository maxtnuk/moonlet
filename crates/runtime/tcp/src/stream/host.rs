//! A place that others connect to.

use super::{local, Head, Kind, Stream};
use crate::TcpError;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::time::{Duration, Instant};

/// A place where others connect. Device 0 has the one where all devices meet.
pub struct Host(TcpListener);

impl Host {
    /// Listens at a loopback address. Port 0 stands for any free port; [`Host::address`] then says which one it is.
    pub fn bind(at: SocketAddr) -> Result<Host, TcpError> {
        let l = TcpListener::bind(local(at)?).and_then(|l| l.set_nonblocking(true).map(|_| l));
        l.map(Host).map_err(|error| TcpError::Listen { at, error })
    }

    /// Listens at a free port of this address of the computer.
    pub(crate) fn free(ip: IpAddr) -> Result<Host, TcpError> {
        Host::bind(SocketAddr::new(ip, 0))
    }

    /// The address that is usual for this computer.
    pub(crate) const HERE: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

    /// The address to give to the others.
    pub fn address(&self) -> Result<SocketAddr, TcpError> {
        Ok(self.0.local_addr()?)
    }

    /// Waits for somebody who connects and begins with a text under this label, and returns the text. Others are ignored. `None` at the deadline.
    pub(crate) fn next(&self, label: &str, deadline: Instant) -> Result<Option<(Stream, String)>, TcpError> {
        self.first(deadline, |h| h.kind == Kind::Say && h.label == label)
    }

    /// Waits for somebody who connects and begins with a message that is `right`, and returns its text. Others are ignored.
    pub(crate) fn first(&self, deadline: Instant, right: impl Fn(&Head) -> bool) -> Result<Option<(Stream, String)>, TcpError> {
        while Instant::now() < deadline {
            let Some(stream) = self.accept() else {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            };
            let stream = stream?;
            // a device introduces itself at once
            let patience = Some(deadline.min(Instant::now() + Duration::from_secs(2)));
            let Ok(h) = stream.head(patience) else { continue };
            let Ok(said) = stream.text(&h, patience) else { continue };
            if right(&h) {
                return Ok(Some((stream, said)));
            }
        }
        Ok(None)
    }

    /// The next one who has connected. `None` if nobody waits. The inner error is about that connection.
    pub(crate) fn accept(&self) -> Option<std::io::Result<Stream>> {
        self.0.accept().ok().map(|(stream, _)| Stream::accepted(stream))
    }
}
