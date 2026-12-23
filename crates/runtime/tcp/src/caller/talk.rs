//! What a device and the program that started it tell each other.

use super::Key;
use crate::stream::{Fault, Kind, Stream};
use crate::TcpError;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

pub(super) const HELLO: &str = "hello";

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
    stream: Stream,
    /// The number of the other side, if that is a device.
    device: Option<usize>,
}

impl Talk {
    /// On the side of the caller.
    pub(super) fn with(stream: Stream, device: usize) -> Talk {
        Talk { stream, device: Some(device) }
    }

    /// Connects a device to the program that has started it.
    pub fn join(at: SocketAddr, key: Key, device: usize, limit: Duration) -> Result<Talk, TcpError> {
        let stream = Stream::connect(at, Instant::now() + limit)?.ok_or(TcpError::NoCaller { at })?;
        let mut talk = Talk { stream, device: None };
        talk.tell(&Message::Say { what: HELLO.to_string(), text: format!("{key} {device}") })?;
        Ok(talk)
    }

    /// Waits as long as the other side is there and does not take it.
    pub fn tell(&mut self, m: &Message) -> Result<(), TcpError> {
        let message = match m {
            Message::Say { what, text } => Kind::Say.frame(what, text.as_bytes()),
            Message::Value { name, bytes } => Kind::Data.frame(name, bytes),
            Message::Failed { own, why } => Kind::Stop.frame(if *own { "own" } else { "" }, why.as_bytes()),
        };
        self.stream.write(&message, || Ok(())).map_err(|f| self.fault(&f))
    }

    /// The next message. Without a deadline, waits as long as the other side is there.
    pub fn hear(&mut self, deadline: Option<Instant>) -> Result<Message, TcpError> {
        let read = || {
            let h = self.stream.head(deadline)?;
            Ok(match h.kind {
                Kind::Say => Message::Say { text: self.stream.text(&h, deadline)?, what: h.label },
                Kind::Data => Message::Value { bytes: self.stream.bytes(h.body, deadline)?, name: h.label },
                Kind::Stop => Message::Failed { why: self.stream.text(&h, deadline)?, own: h.label == "own" },
                Kind::Hello | Kind::Table => return Err(Fault::Wrong("a message for another device")),
            })
        };
        read().map_err(|f| self.fault(&f))
    }

    /// Whether [`Talk::hear`] would not have to wait for the beginning of a message, or the other side has gone. Looks for about a millisecond.
    pub fn incoming(&self) -> bool {
        self.stream.incoming()
    }

    /// The same connection for another thread, which can [close](Talk::close) it while this one waits in [`Talk::hear`] or [`Talk::tell`].
    pub fn again(&self) -> Result<Talk, TcpError> {
        Ok(Talk { stream: self.stream.again()?, device: self.device })
    }

    /// Ends the connection for both sides.
    pub fn close(&self) {
        self.stream.close();
    }

    fn fault(&self, f: &Fault) -> TcpError {
        match (self.device, f) {
            (Some(device), f) => f.of(device),
            (None, Fault::Wrong(what)) => TcpError::FromCaller { what },
            (None, _) => TcpError::CallerGone,
        }
    }
}
