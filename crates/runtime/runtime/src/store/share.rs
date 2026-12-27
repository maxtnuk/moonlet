//! What a device may use of a memory of the topology.

use crate::Error;
use moonlet::topology::MemoryLine;
use moonlet::Name;
use moonlet_split::DeviceProgram;

/// What one device may use of a memory of the topology. The devices of a group share a memory `of` that group, and each gets the same part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Share<'a> {
    pub memory: &'a MemoryLine,
    /// How many devices share it.
    pub devices: usize,
}

impl<'a> Share<'a> {
    /// The shares of a device that runs `program`, in the order of its `memory` lines.
    pub fn all(program: &'a DeviceProgram) -> Vec<Share<'a>> {
        program.memories.iter().map(|memory| Share { memory, devices: program.machine.sharing(&memory.of) }).collect()
    }

    /// The share of the memory with this name, or of the default memory, as in [`Store::allocate`](crate::Store::allocate).
    pub fn find(shares: &[Share<'a>], memory: Option<&Name>) -> Option<Share<'a>> {
        shares.iter().find(|s| memory.map_or(s.memory.from.is_none(), |m| s.memory.name == *m)).copied()
    }

    /// The bytes of this device.
    pub fn bytes(&self) -> u64 {
        self.memory.bytes() / self.devices as u64
    }

    /// An error if there is no room for `more` bytes while `used` are taken.
    pub fn check_fits(&self, used: u64, more: u64) -> Result<(), Error> {
        if used.checked_add(more).is_some_and(|all| all <= self.bytes()) {
            return Ok(());
        }
        Err(Error::NoRoom { memory: Box::new(self.memory.clone()), devices: self.devices, bytes: self.bytes(), used, more })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// 16 GiB for the 4 cores of a chip, and 512 KiB for each.
    #[test]
    fn shares_of_a_program() {
        let text = "moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels core × 4\nmemory scratch of core  scratchpad size=512KiB  from dram\nmemory dram of chip  dram size=16GiB\n\nprogram\n  core:ld1: load x ← ext → x : {a:4} f32 ^\n  return x\n";
        let p = DeviceProgram::parse("t", text).unwrap();
        let shares = Share::all(&p);
        assert_eq!(shares.iter().map(|s| (s.memory.name.as_str(), s.devices, s.bytes())).collect::<Vec<_>>(), [("scratch", 1, 512 << 10), ("dram", 4, 4 << 30)]);
        let found = |name: Option<&str>| Share::find(&shares, name.map(|n| Name::new(n).unwrap()).as_ref()).map(|s| s.memory.name.to_string());
        assert_eq!([found(None), found(Some("scratch")), found(Some("l1"))], [Some("dram".to_string()), Some("scratch".to_string()), None]);
    }

    #[test_case("core", 1000, 24 => ""; "just enough")]
    #[test_case("core", 1000, 25 => "m has no room: a value needs 25 bytes, and 1000 of 1024 are taken. The topology says: `memory m of core  dram size=1KiB`"; "one byte too many")]
    #[test_case("chip", 0, 342 => "m has no room: a value needs 342 bytes, and 0 of the 341 that each of 3 devices has are taken. The topology says: `memory m of chip  dram size=1KiB`"; "a part of a shared one, rounded down")]
    #[test_case("core", 1, u64::MAX => "m has no room: a value needs 18446744073709551615 bytes, and 1 of 1024 are taken. The topology says: `memory m of core  dram size=1KiB`"; "more than a number can say")]
    fn room_for_a_value(of: &str, used: u64, more: u64) -> String {
        let memory = MemoryLine::read_with(&format!("memory m of {of} dram size=1KiB"), &moonlet::ops::known()).unwrap();
        let share = Share { memory: &memory, devices: if of == "core" { 1 } else { 3 } };
        share.check_fits(used, more).map_or_else(|e| e.to_string(), |()| String::new())
    }
}
