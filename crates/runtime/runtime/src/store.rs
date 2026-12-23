//! The interface for kinds of devices with memory of their own.

use crate::{standard_codec, standard_exchange, Backend, Codec, CodecError, Compute, Error, Exchange, Format, Reason, Tensor};
use moonlet::topology::MemoryLine;
use moonlet::{DType, Name, Op, Type};
use moonlet_split::DeviceProgram;
use std::ops::Range;

/// A kind of device, as the executor sees it. Every [`Backend`] is one; implement this trait instead if the values are to stay in
/// a memory of the device, such as that of a GPU.
///
/// The executor finds the place for every value and says where to read and where to write ([`Store`]). It also does what only
/// moves cells, so a device never sees `copy`, `rename`, `unflatten`, `flatten`, `select`, `pad` and `trim`.
///
/// **Element types.** A device computes in the types of its memory, and rounds. So its last digits can differ from those of
/// another device. [`Device::codec`] refuses the element types that the memory does not have.
pub trait Device {
    /// The name to use in messages.
    fn name(&self) -> &str;

    /// Whether [`Store::run`] can execute this instruction; if not, why. Asked about every instruction before a run starts.
    fn supports(&self, c: &Compute) -> Result<(), Reason>;

    /// The names of the memories that this device has besides the default one, as in the topology: `memory scratch of core …`. A program with
    /// a value in another one is refused before it starts. Whoever writes the topology chooses the names, so a device should get them when
    /// it is made. Without an implementation there is only the default memory.
    fn memories(&self) -> &[Name] {
        &[]
    }

    /// What the device has for one run, or for all runs of [`Steps`](crate::Steps): all its memories, which are empty. `shares` are those of the topology, with what this device may use of
    /// each, and nothing if the topology does not say. The device keeps to them: [`Share::room`] says whether a value has room, and is the
    /// error if not. It also keeps to what it really has, if that is less.
    fn open<'a>(&'a self, shares: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason>;

    /// Like [`Backend::exchange`]. The values go through the memory of the host.
    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        Ok(standard_exchange(op)?)
    }

    /// Like [`Backend::codec`]: an error for an element type that the memory cannot hold.
    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        standard_codec(dtype)
    }

    /// The backend without memory of its own that this is. Leave it out.
    fn backend(&self) -> Option<&dyn Backend> {
        None
    }
}

impl<B: Backend> Device for B {
    fn name(&self) -> &str {
        Backend::name(self)
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Backend::supports(self, c)
    }

    fn open<'a>(&'a self, _: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
        Err(Error::HostOnly { backend: Backend::name(self).to_string() }.into())
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        Backend::exchange(self, op)
    }

    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        Backend::codec(self, dtype)
    }

    fn backend(&self) -> Option<&dyn Backend> {
        Some(self)
    }
}

/// The memory of a device during one run, or during all runs of [`Steps`](crate::Steps), and what the device computes in it.
///
/// Work can be left to the device: only [`Store::read`] has to wait for it. What is given back with [`Store::free`] can still be in use by
/// work that has not ended.
pub trait Store {
    /// Finds a place for a value, in the memory that `room` names. What is in it does not matter. If there is none, the run stops with this
    /// error. The verifier has counted only the values (ME4), so this can happen in a program without violations.
    fn make(&mut self, room: &Room) -> Result<Buffer, Reason>;

    /// Nobody needs this place any more.
    fn free(&mut self, buffer: Buffer);

    /// Copies from the host. `x` has the shape of `to`, whose cells need not be neighbours, here and in [`Store::read`].
    fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason>;

    /// Copies to the host.
    fn read(&mut self, from: &View) -> Result<Tensor, Reason>;

    /// Executes one instruction. There is one input for every operand, with only the cells that the instruction reads, and one
    /// output for every result, with only those that it has to write: padded cells are in none of them. So the sizes of an axis are the
    /// same wherever it is. The axes are in the order of the types.
    ///
    /// A device that has only padding along an axis that is summed gets no cells to add: the size of the axis is 0, and so is the sum.
    /// It is not called if there is nothing to write.
    fn run(&mut self, c: &Compute, inputs: &[View], outputs: &[View]) -> Result<(), Reason>;

    /// Copies cells within the device, also from one of its memories to another. Both have the same shape. Without an implementation they go through the host.
    fn copy(&mut self, from: &View, to: &View) -> Result<(), Reason> {
        let x = self.read(from)?;
        self.write(to, &x)
    }

    /// Writes 0 into cells, which need not be neighbours. The executor does this with the padding of every result. Without an implementation the
    /// zeros come from the host.
    fn clear(&mut self, to: &View) -> Result<(), Reason> {
        self.write(to, &Tensor::full(to.shape(), 0.0))
    }

    /// Adds the cells of `from` to those of `to`, which has the same shape, and rounds every sum to the element type `format`. A loop adds the parts of
    /// a sum with this, one round after the other. Without an implementation they go through the host.
    fn add(&mut self, from: &View, to: &View, format: &Format) -> Result<(), Reason> {
        let sum = sum(self.read(to)?, &self.read(from)?, format)?;
        self.write(to, &sum)
    }

    /// The operands, by number, whose place the first result can take: [`Store::run`] can write a cell of the result where the same cell of
    /// that operand is, because it does not read that one again. So `add` can say `[0, 1]`, and `matmul` none.
    ///
    /// The executor takes the first that nobody reads later, under any name, and that has the same type and shape and is in the same memory.
    fn over(&self, _: &Compute) -> Vec<usize> {
        vec![]
    }

    /// Whether [`Store::run`] can use views for this instruction whose cells are not neighbours. If not, the executor copies them first.
    fn strided(&self, _: &Compute) -> bool {
        false
    }
}

/// `a + b` for every cell, rounded once.
pub(crate) fn sum(mut a: Tensor, b: &Tensor, format: &Format) -> Result<Tensor, CodecError> {
    a.data_mut().iter_mut().zip(b.data()).for_each(|(a, b)| *a += b);
    format.round(a)
}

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

    /// The share of the memory with this name, or of the default memory, as in [`Room::memory`].
    pub fn find(shares: &[Share<'a>], memory: Option<&Name>) -> Option<Share<'a>> {
        shares.iter().find(|s| memory.map_or(s.memory.from.is_none(), |m| s.memory.name == *m)).copied()
    }

    /// The bytes of this device.
    pub fn bytes(&self) -> u64 {
        self.memory.bytes() / self.devices as u64
    }

    /// Whether so many bytes more have room while `used` are taken.
    pub fn room(&self, used: u64, more: u64) -> Result<(), Error> {
        if used.checked_add(more).is_some_and(|all| all <= self.bytes()) {
            return Ok(());
        }
        Err(Error::NoRoom { memory: Box::new(self.memory.clone()), devices: self.devices, bytes: self.bytes(), used, more })
    }
}

/// A place in the memory of a [`Store`], which gives it its number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer(pub u32);

/// What a value needs.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Room<'a> {
    pub cells: usize,
    /// The type of the whole value.
    pub ty: &'a Type,
    /// One of [`Device::memories`], or `None` for the default memory.
    pub memory: Option<&'a Name>,
}

/// Cells of a buffer. The cell (i, j, …) is at `start + i · axes[0].step + j · axes[1].step + …`, counted in cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct View {
    pub buffer: Buffer,
    pub start: usize,
    pub axes: Vec<Along>,
}

/// One axis of a [`View`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Along {
    pub name: Name,
    pub size: usize,
    /// How far apart neighbouring cells are.
    pub step: usize,
}

impl View {
    /// All cells of a buffer in row-major order.
    pub fn whole(buffer: Buffer, axes: impl IntoIterator<Item = (Name, usize)>) -> View {
        let mut axes: Vec<Along> = axes.into_iter().map(|(name, size)| Along { name, size, step: 1 }).collect();
        for k in (1..axes.len()).rev() {
            axes[k - 1].step = axes[k].step * axes[k].size;
        }
        View { buffer, start: 0, axes }
    }

    pub fn shape(&self) -> Vec<usize> {
        self.axes.iter().map(|a| a.size).collect()
    }

    /// The number of cells.
    pub fn cells(&self) -> usize {
        self.axes.iter().map(|a| a.size).product()
    }

    /// Whether the cells are neighbours in row-major order.
    pub fn is_dense(&self) -> bool {
        let mut step = 1;
        self.axes.iter().rev().all(|a| {
            let fits = a.size < 2 || a.step == step;
            step *= a.size;
            fits
        })
    }

    /// Where the cells are, in row-major order.
    pub fn places(&self) -> Vec<usize> {
        self.axes.iter().fold(vec![self.start], |all, a| all.iter().flat_map(|p| (0..a.size).map(move |i| p + i * a.step)).collect())
    }

    /// The same cells for loops over other axes, of which only the names and sizes count. One that this view does not have gets the
    /// step 0: the same cell is used again. An error if an axis has another size there, or is missing.
    pub fn over(&self, axes: &[Along]) -> Result<View, Error> {
        if let Some(a) = self.axes.iter().find(|a| !axes.iter().any(|b| b.name == a.name && b.size == a.size)) {
            return Err(Error::Loops { axis: a.name.clone(), size: a.size, loops: axes.iter().map(|b| format!("{}:{}", b.name, b.size)).collect() });
        }
        let step = |b: &Along| self.axes.iter().find(|a| a.name == b.name).map_or(0, |a| a.step);
        Ok(View { axes: axes.iter().map(|b| Along { step: step(b), ..b.clone() }).collect(), ..*self })
    }

    /// Only the cells of a block, given as one range per axis. Panics if it is not inside the view.
    pub fn part(&self, block: &[Range<usize>]) -> View {
        assert!(block.len() == self.axes.len() && block.iter().zip(&self.axes).all(|(r, a)| r.start <= r.end && r.end <= a.size), "{block:?} is not inside {:?}", self.shape());
        let start = self.start + self.axes.iter().zip(block).map(|(a, r)| a.step * r.start).sum::<usize>();
        View { buffer: self.buffer, start, axes: self.axes.iter().zip(block).map(|(a, r)| Along { size: r.len(), ..a.clone() }).collect() }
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
    #[test_case("core", 1000, 25 => "m has no room: a value needs 25 bytes, and 1000 of 1024 are taken. The topology says: memory m of core  dram size=1KiB"; "one byte too many")]
    #[test_case("chip", 0, 342 => "m has no room: a value needs 342 bytes, and 0 of the 341 that each of 3 devices has are taken. The topology says: memory m of chip  dram size=1KiB"; "a part of a shared one, rounded down")]
    #[test_case("core", 1, u64::MAX => "m has no room: a value needs 18446744073709551615 bytes, and 1 of 1024 are taken. The topology says: memory m of core  dram size=1KiB"; "more than a number can say")]
    fn room_for_a_value(of: &str, used: u64, more: u64) -> String {
        let memory = MemoryLine::read_with(&format!("memory m of {of} dram size=1KiB"), &moonlet::ops::known()).unwrap();
        let share = Share { memory: &memory, devices: if of == "core" { 1 } else { 3 } };
        share.room(used, more).map_or_else(|e| e.to_string(), |()| String::new())
    }

    /// A store that has only what every store needs.
    struct Least(Vec<f64>);

    impl Store for Least {
        fn make(&mut self, _: &Room) -> Result<Buffer, Reason> {
            unreachable!()
        }
        fn free(&mut self, _: Buffer) {}
        fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
            assert_eq!(x.shape(), to.shape());
            to.places().into_iter().zip(x.data()).for_each(|(p, x)| self.0[p] = *x);
            Ok(())
        }
        fn read(&mut self, _: &View) -> Result<Tensor, Reason> {
            unreachable!()
        }
        fn run(&mut self, _: &Compute, _: &[View], _: &[View]) -> Result<(), Reason> {
            unreachable!()
        }
    }

    #[test_case(&[0..2, 2..3] => vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0]; "the last cell of every row")]
    #[test_case(&[1..2, 0..3] => vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0]; "a row")]
    #[test_case(&[0..2, 3..3] => vec![1.0; 6]; "nothing")]
    fn cleared_without_an_implementation(block: &[Range<usize>]) -> Vec<f64> {
        let mut s = Least(vec![1.0; 6]);
        s.clear(&view(&[("a", 2), ("b", 3)]).part(block)).unwrap();
        s.0
    }

    fn view(axes: &[(&str, usize)]) -> View {
        View::whole(Buffer(0), axes.iter().map(|(n, size)| (Name::new(n).unwrap(), *size)))
    }

    #[test]
    fn places_are_those_of_a_part() {
        let x = view(&[("a", 2), ("b", 3), ("c", 4)]);
        assert_eq!(x.places(), (0..24).collect::<Vec<_>>());
        let part = x.part(&[1..2, 0..2, 1..3]);
        assert_eq!((part.shape(), part.places()), (vec![1, 2, 2], vec![13, 14, 17, 18]));
    }

    #[test_case(&[0..2, 0..3], true; "all")]
    #[test_case(&[1..2, 0..3], true; "one row")]
    #[test_case(&[0..2, 0..2], false; "rows with a gap")]
    #[test_case(&[1..2, 1..2], true; "one cell")]
    fn neighbours(block: &[Range<usize>], dense: bool) {
        assert_eq!(view(&[("a", 2), ("b", 3)]).part(block).is_dense(), dense);
    }

    #[test]
    fn loops_over_other_axes() {
        let x = view(&[("a", 2), ("b", 3)]);
        let loops = view(&[("b", 3), ("z", 2), ("a", 2)]).axes;
        assert_eq!(x.over(&loops).unwrap().places(), [0, 3, 0, 3, 1, 4, 1, 4, 2, 5, 2, 5]);
        // an axis with another size, and one that is missing
        assert!(x.over(&view(&[("a", 2), ("b", 4)]).axes).is_err());
        assert!(x.over(&view(&[("a", 2)]).axes).is_err());
    }
}
