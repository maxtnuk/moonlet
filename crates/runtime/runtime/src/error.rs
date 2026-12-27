//! The errors of this crate. An error whose text already contains that of another one does not give it as its
//! [`source`](std::error::Error::source), so a chain of errors never says anything twice.

use crate::{CodecError, NumPy};
use moonlet::error::{FilledError, OpError};
use moonlet::topology::MemoryLine;
use moonlet::shapes::{self, Row};
use moonlet::verify::bytes;
use moonlet::{codes, counted, BinaryName, InstrRef, Name, SizesError, Type, ValueName};
use moonlet_split::{Fingerprint, MachineError};
use std::io;
use std::path::PathBuf;
use thiserror::Error;

/// Why something that this crate does not know itself did not work: a [`Backend`](crate::Backend), an
/// [`Exchange`](crate::Exchange), a [`Transport`](crate::Transport) or a [`Watch`](crate::Watch). Each can have an error type of its
/// own, or give only a text: `Err("out of memory".into())`.
pub type Reason = Box<dyn std::error::Error + Send + Sync>;

/// Why a device program cannot run, or did not get to its end.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// All instructions of a program that a device cannot execute.
    #[error("{} cannot run on the backend `{backend}`:\n  {}", counted(.lines.len(), "instruction"), listed(.lines))]
    Unsupported { backend: String, lines: Vec<Unsupported> },
    /// All inputs that are missing or wrong.
    #[error("{} cannot be used:\n  {}", counted(.wrong.len(), "input"), listed(.wrong))]
    Inputs { wrong: Vec<NpyError> },
    /// An instruction failed during a run. The reason is what the backend or the transport gave, or an error of this crate.
    #[error("{line}: {reason}")]
    Line { line: InstrRef, reason: Reason },
    /// [`Ready::lanes`](crate::Ready::lanes) got this from the transport.
    #[error("this device cannot compute while it communicates: {0}")]
    Lanes(Reason),
    #[error("the transport does not say how lines can communicate at the same time (Transport::lanes)")]
    NoLanes,
    #[error("there is no lane for `{name}`")]
    NoLane { name: BinaryName },
    /// The values have no room, because they stay longer if the device computes while it communicates.
    #[error("to compute while it communicates, this device needs {} of `{memory}` at `{line}`, and it has {}: {}. Run the lines one after the other", bytes(*.needs), bytes(*.has), first(.values))]
    OverlapRoom { memory: Name, line: Box<InstrRef>, needs: u64, has: u64, values: Vec<String> },
    /// It is not known whether the values have room if the device computes while it communicates.
    #[error(transparent)]
    OverlapCount(#[from] FilledError),
    #[error("the backend `{backend}` has memory of its own, and only values in the memory of the host can be used while others are sent. Run the lines one after the other")]
    OverlapStore { backend: String },
    #[error("a loop without lines")]
    NoRounds,
    /// A line inside of a loop failed. `round` begins at 0.
    #[error("in round {round} of {name}: {line}: {reason}")]
    Round { name: Name, round: usize, line: Box<InstrRef>, reason: Reason },
    /// A [`Watch`](crate::Watch) stopped the run.
    #[error(transparent)]
    Watch(Reason),
    /// The memory of a [`Device`](crate::Device) could not be opened, or not give the result.
    #[error(transparent)]
    Store(Reason),
    #[error(transparent)]
    Npy(#[from] NpyError),
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error(transparent)]
    Program(#[from] moonlet_split::Error),
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Op(#[from] OpError),
    #[error(transparent)]
    Entry(#[from] EntryError),
    #[error(transparent)]
    Sizes(#[from] SizesError),
    #[error(transparent)]
    Carry(#[from] Box<CarryError>),
    /// [`Steps`](crate::Steps) cannot go on after a run that failed.
    #[error("a run before this one failed, and the values that it should have kept are lost")]
    Lost,
    #[error("the runtime has no such communication; a device program can add it (moonlet_runtime::Kernels::add_exchange)")]
    NoExchange,

    #[error("not a compute instruction: `{op}`")]
    NotCompute { op: String },
    #[error("not communication")]
    NotCommunication,
    #[error("`{value}` is not an input")]
    NotInput { value: ValueName },
    /// See [`Inputs::Pieces`](crate::Inputs::Pieces).
    #[error("the input `{input}` was not given")]
    NotGiven { input: String },
    #[error("`{value}` is not on this device")]
    NotHere { value: ValueName },
    #[error("`{axis}` is already split and cannot be cut again")]
    AlreadySplit { axis: Name },
    #[error("no axis `{axis}`")]
    NoAxis { axis: Name },
    #[error("nothing is read")]
    NothingRead,
    #[error("no `order=`")]
    NoOrder,
    #[error("the exchange that this backend has for it does not promise to add in the order `{order}`; write `order=any` if the last digits do not matter, or say in Exchange::supports that it does")]
    Order { order: moonlet::ReduceOrder },
    #[error("`{value}` is padded with 0, which `{dtype}` cannot hold")]
    NoZero { value: ValueName, dtype: String },

    #[error("`{value}` is in `{memory}`, and this device has only the default memory")]
    Memory { value: ValueName, memory: Name },
    /// A device has memories besides the default one, but not this one.
    #[error("`{value}` is in `{memory}`, and besides the default memory this device has only {}", codes(.known))]
    OtherMemory { value: Box<ValueName>, memory: Name, known: Box<[Name]> },

    /// The topology gives this device only `bytes` of the memory.
    #[error("{} has no room: a value needs {more} bytes, and {used} of {} are taken. The topology says: `{memory}`", .memory.name, if *.devices == 1 { format!("{bytes}") } else { format!("the {bytes} that each of {devices} devices has") })]
    NoRoom { memory: Box<MemoryLine>, devices: usize, bytes: u64, used: u64, more: u64 },

    /// A result of a backend. `ty` is the type of the whole value.
    #[error("a result has the shape {found:?} instead of {expected:?}, which is `{ty}`")]
    ResultShape { found: Vec<usize>, expected: Vec<usize>, ty: Box<Type> },
    #[error("the result has the shape {found:?} instead of {expected:?}")]
    Shape { found: Vec<usize>, expected: Vec<usize> },
    #[error("the backend made {found} results instead of {expected}")]
    Results { found: usize, expected: usize },
    #[error("{found} results instead of one")]
    NotOne { found: usize },

    /// [`Device::open`](crate::Device::open) was called on a [`Backend`](crate::Backend).
    #[error("the backend `{backend}` has no memory of its own")]
    HostOnly { backend: String },
    #[error("a condition on the range of the new axis is not implemented")]
    Range,
    #[error("`{axis}` has {entries} cells, so none has the index {index}")]
    NoEntry { axis: Name, entries: usize, index: usize },
    #[error("`{axis}` and the axes that it is made of are not the same cells on this device")]
    Regrouped { axis: Name },
    #[error("`{axis}` has {cells} cells, but the operands have {together} together")]
    Together { axis: Name, cells: usize, together: usize },
    /// See [`View::over`](crate::View::over).
    #[error("`{axis}` has {size} cells, which does not fit {}", .loops.join(", "))]
    Loops { axis: Name, size: usize, loops: Vec<String> },

    /// A [`Call`](crate::Call) without devices.
    #[error("empty group")]
    EmptyGroup,
    #[error("{count} pieces of the shape {shape:?} are needed")]
    Pieces { count: usize, shape: Vec<usize> },
    /// `member` is the place of a device in the group.
    #[error("`order={order:?}` has no device {member}")]
    NotInOrder { order: Vec<usize>, member: usize },

    /// A file or folder of a recording.
    #[error("{}: {error}", .path.display())]
    Io { path: PathBuf, error: io::Error },
    #[error("{}: {error}; there is no complete recording of device {device}", .file.display())]
    NoRecording { file: PathBuf, device: usize, error: io::Error },
    /// Of `moonlet.torch.Recorder`, which has no values that a device could take.
    #[error("{} is a recording of a PyTorch program, and not of `moonlet run`\n  help: compare it with the plan: `moonlet follow <plan> {}`. For `--replay`, record a run of the plan: `moonlet run … --record <new folder>`", .folder.display(), .folder.display())]
    ProgramRecording { folder: PathBuf },
    #[error("{} is not a recording of device {device} of the plan `{system}`", .file.display())]
    OtherRecording { file: PathBuf, device: usize, system: Fingerprint },
}

/// Why a result cannot be the input of the next run.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CarryError {
    #[error("`{input}` is an input of this device, but it does not return `{result}`, so the next run would have no `{input}`")]
    NotReturned { input: String, result: String },
    #[error("this device returns `{result}`, but `{input}` is not one of its inputs, so `{result}` would be lost")]
    NotLoaded { input: String, result: String },
    #[error("the lines read single entries of `{input}`, so the result `{result}` cannot take its place. Give `{input}` to every run")]
    Entries { input: String, result: String },
    #[error("`{input}` is there twice")]
    Twice { input: String },
    #[error("`{input}` is loaded by {lines} lines, or in a loop, and only one line outside of loops can be left out")]
    Lines { input: String, lines: usize },
    /// The two must be the same cells in the same form.
    #[error("`{result}` cannot be the next `{input}`: {}{}", compared(input, result, found, expected), keep_divided(result, found, expected))]
    Types { input: String, result: String, found: Box<Type>, expected: Box<Type> },
    #[error("`{input}` has an axis with an upper bound: `{ty}`. What stays from run to run needs a size that does not change")]
    Bound { input: String, ty: Box<Type> },
}

/// Which axes differ, and both types below. If the difference is not in the axes, there is nothing to mark.
fn compared(input: &str, result: &str, found: &Type, expected: &Type) -> String {
    let row = |name: &str, ty: &Type| {
        let all = Row::new(name, &ty.axes);
        let after = ty.to_string().split_once('}').map_or(String::new(), |(_, after)| after.to_string());
        all.after(after)
    };
    let (message, rows) = shapes::mismatch("it", row(input, expected), row(result, found));
    if rows.iter().all(|r| r.wrong.is_empty()) {
        return format!("it is `{found}`, and `{input}` is `{expected}`");
    }
    format!("{message}\n{}", shapes::draw(&rows)).trim_end().to_string()
}

/// Help if the only difference is that the input is divided. Then the result was gathered, although nobody asked for it.
fn keep_divided(result: &str, found: &Type, expected: &Type) -> String {
    // a gathered value has lost its padding, so the sizes can differ
    let same = found.axes.iter().map(|a| &a.name).eq(expected.axes.iter().map(|a| &a.name));
    let mut split = expected.axes.iter().filter(|a| !a.split.is_empty());
    match split.next() {
        Some(a) if same && found.axes.iter().all(|a| a.split.is_empty()) && a.split.iter().all(|d| d.part.is_none()) => {
            let levels = a.split.iter().map(|d| d.level.as_str()).collect::<Vec<_>>().join(",");
            format!("\n  help: keep `{result}` divided too: add `\"{result}.{0}\"` to the list of `\"{levels}\"` in the `Placement`, or in a file the line `{levels}: {result}.{0}`", a.name)
        }
        _ => String::new(),
    }
}

/// An instruction that a device cannot execute.
#[derive(Debug, Error)]
#[error("{line}: {instruction}: {reason}")]
pub struct Unsupported {
    pub line: InstrRef,
    /// The name of the instruction, such as `matmul`.
    pub instruction: String,
    pub reason: Reason,
}

fn listed<T: ToString>(all: &[T]) -> String {
    all.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("\n  ")
}

/// The first four, and how many more there are.
fn first(all: &[String]) -> String {
    let more = all.len().saturating_sub(4);
    all.iter().take(4).cloned().chain((more > 0).then(|| format!("and {more} more"))).collect::<Vec<_>>().join(", ")
}

/// Why it is not clear which cells of a value a device has.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PlaceError {
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error("an axis has no size: `{ty}`")]
    NoSize { ty: Box<Type> },
    /// The axis has only an upper bound.
    #[error("the size of an axis is known only when the program starts: `{ty}`")]
    SizeAtStart { ty: Box<Type> },
    #[error("{cells} cells do not divide into {pieces} pieces")]
    Pieces { cells: usize, pieces: usize },
}

/// A number in a value that is not a row of the table it is read from.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RowError {
    /// NaN and infinity are no integers either.
    #[error("{cell} is {number}, which is not an integer")]
    NotInteger { cell: String, number: f64 },
    #[error("{cell} is {number}, but the table or cache whose entry it names has only the entries 0 to {}\n  help: make that axis larger, or give a number from 0 to {}", rows.saturating_sub(1), rows.saturating_sub(1))]
    Outside { cell: String, number: f64, rows: usize },
    /// Nothing says which of the two rows would stay, so it is an error.
    #[error("{cell} is {row}, as is one before it, but each row can be written only once")]
    Twice { cell: String, row: usize },
}

/// Why an [`OpTable`](crate::OpTable) has no entry for an instruction, or cannot take another one.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EntryError {
    #[error("`{name}` is there already")]
    Twice { name: String },
    /// The entry was written for another definition of the same name. Both are texts of definitions.
    #[error("the program defines it as `{program}`, but implemented is `{implemented}`")]
    Different { program: String, implemented: String },
    #[error("not implemented; there {}", names(.known))]
    Missing { known: Vec<String> },
}

fn names(all: &[String]) -> String {
    match all {
        [] => "are no instructions".to_string(),
        [one] => format!("is only {one}"),
        [first @ .., last] => format!("are {} and {last}", first.join(", ")),
    }
}

/// Why a file with a value cannot be read or written.
#[derive(Debug, Error)]
#[error("{}: {reason}", .file.display())]
pub struct NpyError {
    pub file: PathBuf,
    pub reason: NpyReason,
}

/// What is wrong with a file of a value.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NpyReason {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("not a .npy file")]
    NotNpy,
    #[error("version {version} of the .npy format is not supported")]
    Version { version: u8 },
    #[error("the header is too long")]
    LongHeader,
    #[error("the header has no `{key}`")]
    NoField { key: &'static str },
    #[error("the header has no shape")]
    NoShape,
    #[error("not a size: `{text}`")]
    Size { text: String },
    #[error("the elements are {found}; there are {}", descrs())]
    Elements { found: String },
    #[error("the array is stored in Fortran order; save it with numpy.ascontiguousarray(…)")]
    Fortran,
    #[error("the shape is {found:?}, the program needs {expected:?}")]
    Shape { found: Vec<usize>, expected: Vec<usize> },
    /// The array has the shape of a value that is padded.
    #[error("axis {axis} has {padded} cells, and those after the first {size} are padding, which must be 0, but one is {cell}")]
    Padding { cell: f64, axis: usize, size: usize, padded: usize },
    #[error("too large")]
    TooLarge,
    #[error("the file has {found} bytes, its shape needs {expected}")]
    Length { found: u64, expected: u64 },
    #[error(transparent)]
    Codec(#[from] CodecError),
    /// A number in a file with `stored` elements that the element type of the value does not have. `numpy` is that type in NumPy, if it has it.
    #[error("{cell}: the file has `{}` numbers, and reading rounds nothing. {}", stored.format().name(), not_rounded(cell, *stored, *numpy))]
    NotRounded { cell: CodecError, stored: NumPy, numpy: Option<NumPy> },
}

/// What to do about numbers in a file that an element type does not have.
fn not_rounded(cell: &CodecError, stored: NumPy, numpy: Option<NumPy>) -> String {
    let in_model = format!("write `{}` for this input in the model", stored.format().name());
    match (numpy, cell) {
        (Some(k @ (NumPy::I4 | NumPy::I8)), _) => format!("Save only whole numbers that `{}` has", k.format().name()),
        (Some(k), _) => format!("Save it with `np.save(…, x.astype(np.{}))`, or {in_model}", k.name()),
        (None, CodecError::Cell { dtype, .. }) => format!("Round them to `{dtype}` before you save them, or {in_model}, and there `convert(…, to={dtype})`"),
        (None, _) => format!("Round them before you save them, or {in_model}, and there convert them"),
    }
}

fn descrs() -> String {
    NumPy::ALL.iter().map(|k| format!("'{}'", k.descr())).collect::<Vec<_>>().join(", ")
}

/// Why the pieces of the devices do not make one value.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum AssembleError {
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error("a partial sum is not a result: `{ty}`")]
    Partial { ty: Box<Type> },
    #[error("device {device} has a piece of the shape {found:?}, which does not fit `{ty}`")]
    Shape { device: usize, found: Vec<usize>, ty: Box<Type> },
    /// Two devices have different bits for the same block. `cell` counts within the block.
    #[error("devices {} and {} should have the same copy, but cell {cell} is {:?} on one and {:?} on the other", .devices[0], .devices[1], .numbers[0], .numbers[1])]
    Copies { devices: [usize; 2], cell: usize, numbers: [f64; 2] },
    #[error("the pieces do not cover `{ty}`")]
    Uncovered { ty: Box<Type> },
}

/// What [`check_rules`](crate::check_rules) found, or why it could not check.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RuleError {
    /// A split for which the results differ, or for which the backend fails.
    #[error("`{axis}` {}split over {devices} devices, `{op}`: {reason}", .padded.map(|to| format!("padded to {to} and ")).unwrap_or_default())]
    Split { axis: Name, padded: Option<usize>, devices: usize, op: String, reason: Box<RuleError> },
    /// The definition says `linear` of these operands, but the results of two parts of their sums do not add up to that of the whole.
    #[error("{} taken apart into a sum over 2 devices, `{op}`: {reason}", .operands.join(" and "))]
    NotLinear { operands: Vec<String>, op: String, reason: Box<RuleError> },
    /// The pieces are not those of the undivided result. `result` counts the results from 0. Without a `device`, it is the sum of all
    /// pieces that differs.
    #[error("the result `{result}` should be `{ty}`, but {}cell {cell} is {found}, and {expected} if nothing is split", .device.map(|d| format!("on device {d} ")).unwrap_or_default())]
    Different { result: usize, ty: Box<Type>, device: Option<usize>, cell: usize, found: f64, expected: f64 },
    #[error("on device {device} cell {cell} of the result `{result}` is padding, which must be 0, but it is {found}")]
    Padding { device: usize, cell: usize, result: usize, found: f64 },
    /// The backend does not support the instruction, or failed.
    #[error(transparent)]
    Backend(Reason),
    #[error("{found} inputs for `{op}`")]
    Inputs { found: usize, op: String },
    #[error("the rules do not allow the undivided inputs: {reason}")]
    Undivided { reason: String },
    #[error("there are no rules for `{op}`")]
    NoRules { op: String },
    #[error("nothing says the element type of what `{op}` gives")]
    NoElement { op: String },
    #[error(transparent)]
    Other(#[from] Error),
}

impl From<PlaceError> for RuleError {
    fn from(e: PlaceError) -> RuleError {
        RuleError::Other(e.into())
    }
}

impl From<MachineError> for RuleError {
    fn from(e: MachineError) -> RuleError {
        RuleError::Other(e.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("{ctx:8, head:2} f32", "{ctx:8, head:2/chip} f32" => "\n  help: keep `c.new` divided too: add `\"c.new.head\"` to the list of `\"chip\"` in the `Placement`, or in a file the line `chip: c.new.head`"; "gathered")]
    #[test_case("{head:3} f32", "{head:3▹4/chip} f32" => "\n  help: keep `c.new` divided too: add `\"c.new.head\"` to the list of `\"chip\"` in the `Placement`, or in a file the line `chip: c.new.head`"; "without its padding")]
    #[test_case("{ctx:8/chip, head:2} f32", "{ctx:8, head:2/chip} f32" => ""; "divided along another axis")]
    #[test_case("{tok:8, head:2} f32", "{ctx:8, head:2/chip} f32" => ""; "other axes")]
    #[test_case("{head:2/chip} f32", "{head:2} f32" => ""; "only the result is divided")]
    fn how_a_result_stays_divided(found: &str, expected: &str) -> String {
        keep_divided("c.new", &found.parse().unwrap(), &expected.parse().unwrap())
    }
}
