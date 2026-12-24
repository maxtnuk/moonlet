//! What can go wrong between devices.

use moonlet::InstrRef;
use moonlet_runtime::CodecError;
use moonlet_split::Fingerprint;
use std::io;
use std::net::SocketAddr;
use std::time::Duration;
use thiserror::Error;

/// Why devices did not meet, or why a message did not come through.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TcpError {
    /// Another device could not go on, and said why. The reason begins with the number of that device.
    #[error("the run was stopped by {reason}")]
    Stopped { reason: String },
    /// The other device ended without a word.
    #[error("device {device} closed its connection")]
    Closed { device: usize },
    /// Of a [`Talk`](crate::Talk) on the side of the device.
    #[error("the program that started this device is gone")]
    CallerGone,
    #[error("the program that started this device sent something unexpected: {what}")]
    FromCaller { what: &'static str },
    #[error("the program that started this device is not at {at}")]
    NoCaller { at: SocketAddr },
    #[error("no random numbers for a key from /dev/urandom: {error}")]
    Random { error: io::Error },
    #[error("a key has 32 hexadecimal digits")]
    Key,
    #[error("device {device} does not answer")]
    Late { device: usize },
    #[error("device {device} sent something unexpected: {what}")]
    Unexpected { device: usize, what: &'static str },
    /// The devices are at different instructions.
    #[error("device {device} sent its message for {theirs} while this device is at {here}: the devices do not communicate in the same order")]
    Order { device: usize, theirs: String, here: Box<InstrRef> },
    /// One device overlaps its lines, and another one does not.
    #[error("device {device} does its lines one after the other, but this device computes while it communicates: start all devices in the same way")]
    NoLanes { device: usize },
    #[error("device {device} sent {found} bytes instead of {expected}")]
    Length { device: usize, found: usize, expected: usize },
    #[error("there is no connection to device {device}")]
    NotConnected { device: usize },
    /// The value cannot be sent in its element type.
    #[error(transparent)]
    Codec(#[from] CodecError),

    /// Device 0 waited in vain for these devices.
    #[error("these devices did not appear within {limit:?}: {}", .devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "))]
    Missing { devices: Vec<usize>, limit: Duration },
    #[error("device {device} runs a program of another plan: its fingerprint is {theirs}, here it is {here}")]
    OtherSystem { device: usize, theirs: Fingerprint, here: Fingerprint },
    #[error("device {device} expects {theirs} devices, here there are {here}")]
    OtherCount { device: usize, theirs: usize, here: usize },
    #[error("a device calls itself {device}, but only 1 … {last} are expected")]
    Number { device: usize, last: usize },
    #[error("device {device} appeared twice")]
    Twice { device: usize },
    #[error("device {device} did not answer at {at} within {limit:?}")]
    NoAnswer { device: usize, at: SocketAddr, limit: Duration },
    #[error("device 0 sent something else than the list of devices")]
    NoList,
    #[error("device 0 sent a wrong line: {line}")]
    WrongLine { line: String },
    #[error("some devices did not connect within {limit:?}")]
    TooFew { limit: Duration },
    #[error("an unexpected device calls itself {device}")]
    Stranger { device: usize },

    #[error("{at} is not a loopback address (127.0.0.1 or ::1). Others are refused, because connections are neither authenticated nor encrypted")]
    NotLoopback { at: SocketAddr },
    #[error("cannot listen at {at}: {error}")]
    Listen { at: SocketAddr, error: io::Error },
    #[error(transparent)]
    Io(#[from] io::Error),
}
