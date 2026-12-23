//! One process per device, for the tests of the examples that have a device program with instructions or element types of its own.

use moonlet_device::LISTENS;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};

/// Kills what is still running if a test fails.
struct Devices(Vec<Child>);

impl Drop for Devices {
    fn drop(&mut self) {
        self.0.iter_mut().for_each(|c| drop((c.kill(), c.wait())));
    }
}

/// Starts all devices and waits until they have ended without an error. `command` is what to start for a device, without the options
/// that say which device it is and where the devices meet. `name` is for messages.
pub fn run(name: &str, devices: usize, command: impl Fn(usize) -> Command) {
    let start = |device: usize, address: &str| {
        let mut c = command(device);
        c.args(["--device", &device.to_string(), "--join", address]);
        c.stdout(Stdio::piped()).spawn().unwrap()
    };
    // device 0 takes a free port and says which one
    let mut all = Devices(vec![start(0, "127.0.0.1:0")]);
    let mut line = String::new();
    let mut said = BufReader::new(all.0[0].stdout.take().unwrap());
    said.read_line(&mut line).unwrap();
    let address = line.trim_end().strip_prefix(LISTENS).unwrap_or_else(|| panic!("{name}: device 0 said {line:?}")).to_string();
    (1..devices).for_each(|d| all.0.push(start(d, &address)));
    for (d, c) in all.0.iter_mut().enumerate() {
        assert!(c.wait().unwrap().success(), "{name}: device {d} failed");
    }
}
