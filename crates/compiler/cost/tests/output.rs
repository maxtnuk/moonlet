//! The command `moonlet-cost`, with output that cannot be written.

use std::os::{fd::OwnedFd, unix::net::UnixStream};
use std::process::{Command, Output, Stdio};

fn run(out: Stdio) -> Output {
    let args = ["--elem-bytes", "2", "--facts", "tests/ir/ffn-node-chip.system.moonlet"];
    Command::new(env!("CARGO_BIN_EXE_moonlet-cost")).current_dir(env!("CARGO_MANIFEST_DIR")).args(args).stdout(out).output().unwrap()
}

/// `| head -1` is no error, but a full disk is.
#[test]
fn only_a_closed_output_is_no_error() {
    let (end, reader) = UnixStream::pair().unwrap();
    drop(reader);
    let o = run(OwnedFd::from(end).into());
    assert!(o.status.success() && o.stderr.is_empty(), "{o:?}");
    let o = run(std::fs::File::create("/dev/full").unwrap().into());
    let said = String::from_utf8(o.stderr).unwrap();
    assert!(o.status.code() == Some(2) && said.contains("No space left on device"), "{said}");
}
