//! Kinds of memory: what a `memory` line of a topology says about the memory of a device (SPEC 1.2). Like element types, they are
//! known only through a trait, so a new one needs no change in this crate.
//!
//! A [`MemoryKind`] says what a tool must know that never runs anything, such as the verifier.
//!
//! ```
//! use moonlet::memory::{FilledBy, MemoryKind, Piece, Unfit};
//! use moonlet::{ops::Instructions, topology::MemoryLine, Topology};
//!
//! /// The cells along the last axis of a value start on a new line of the memory.
//! struct Rows;
//!
//! impl MemoryKind for Rows {
//!     fn name(&self) -> &str { "rows" }
//!     fn filled_by(&self) -> FilledBy { FilledBy::Program }
//!     fn keys(&self) -> &[&str] { &["line"] }
//!     fn room(&self, memory: &MemoryLine, piece: &Piece) -> Result<u64, Unfit> {
//!         let (last, outer) = piece.axes.split_last().ok_or(Unfit("a value without axes has no rows".to_string()))?;
//!         let row = Piece { axes: vec![*last], elem: piece.elem }.bytes();
//!         let lines = row.div_ceil(memory.key("line").unwrap_or(64));
//!         Ok(outer.iter().map(|a| a.1).fold(lines * memory.key("line").unwrap_or(64), u64::saturating_mul))
//!     }
//! }
//!
//! let mut known = Instructions::standard();
//! known.memories_mut().add(Rows).unwrap();
//! let text = "level core device\nlevel chip = core × 4  noc bw=64\nmemory dram of chip  dram size=16GiB\n\
//!             memory lines of core  rows size=512KiB line=64  from dram bw=32\n";
//! assert_eq!(Topology::parse_with("a.topo.moonlet", text, &known).unwrap().to_string(), text);
//! assert!(Topology::parse("a.topo.moonlet", text).unwrap_err().to_string().contains("unknown kind of memory 'rows'"));
//! ```

use crate::dtype::Elem;
use crate::error::MemoryKindError;
use super::table::Table;
use crate::topology::MemoryLine;
use crate::types::Name;
use std::any::TypeId;
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

/// A kind of memory: `scratchpad` in `memory scratch of core  scratchpad size=512KiB  from dram bw=32`.
///
/// It must not have a state that changes: many threads can ask the same one, and must get the same answers.
pub trait MemoryKind: Send + Sync {
    /// The name in the text: letters, digits and `_`.
    fn name(&self) -> &str;

    /// Who decides what is in it.
    fn filled_by(&self) -> FilledBy;

    /// The keys that a line can have after `size=`, such as `align`, in the order in which they are written. Each stands for a
    /// number that is at least 1, and each can be left out.
    fn keys(&self) -> &[&str] {
        &[]
    }

    /// The bytes that a piece takes there, or why it cannot be there. Never less than it really takes.
    fn room(&self, memory: &MemoryLine, piece: &Piece) -> Result<u64, Unfit>;
}

/// Who decides what is in a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilledBy {
    /// The instructions of the program: a value can be in it.
    Program,
    /// The hardware, as for a cache: no line can say that a value is in it.
    Hardware,
}

/// What one device holds of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece<'a> {
    /// The cells of the piece along each axis, padded ones included, in the order of the type.
    pub axes: Vec<(&'a Name, u64)>,
    pub elem: &'a Elem,
}

impl Piece<'_> {
    /// Its bytes without gaps. `u64::MAX` if there are too many to count.
    pub fn bytes(&self) -> u64 {
        // far more than any memory has, and far enough from the end for the bytes of a cell
        const MOST: u64 = 1 << 56;
        let cells = self.axes.iter().try_fold(1u64, |n, a| n.checked_mul(a.1));
        cells.filter(|n| *n <= MOST).map_or(u64::MAX, |n| self.elem.dtype.bytes(n))
    }
}

/// Why a piece cannot be in a memory, whatever else is there.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Unfit(pub String);

/// A kind of memory that topologies and tables share. A clone is another reference to the same one.
#[derive(Clone)]
pub struct MemoryKindRef(Arc<dyn MemoryKind>);

/// So that tables take a kind as it is.
impl<T: MemoryKind + 'static> From<T> for MemoryKindRef {
    fn from(kind: T) -> MemoryKindRef {
        MemoryKindRef(Arc::new(kind))
    }
}

impl Deref for MemoryKindRef {
    type Target = dyn MemoryKind;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

/// Whether they are the same one, or answer the same without a memory at hand.
impl PartialEq for MemoryKindRef {
    fn eq(&self, o: &MemoryKindRef) -> bool {
        let answers = |k: &MemoryKindRef| (k.name().to_string(), k.filled_by(), k.keys().iter().map(|k| k.to_string()).collect::<Vec<_>>());
        Arc::ptr_eq(&self.0, &o.0) || answers(self) == answers(o)
    }
}

impl Eq for MemoryKindRef {}

impl fmt::Debug for MemoryKindRef {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MemoryKind({})", self.name())
    }
}

/// A memory where a value takes its bytes, rounded up to `align` if the kind has that key.
struct Plain {
    name: &'static str,
    filled_by: FilledBy,
    keys: &'static [&'static str],
}

impl MemoryKind for Plain {
    fn name(&self) -> &str {
        self.name
    }

    fn filled_by(&self) -> FilledBy {
        self.filled_by
    }

    fn keys(&self) -> &[&str] {
        self.keys
    }

    fn room(&self, memory: &MemoryLine, piece: &Piece) -> Result<u64, Unfit> {
        Ok(piece.bytes().checked_next_multiple_of(memory.key("align").unwrap_or(1)).unwrap_or(u64::MAX))
    }
}

/// A table of kinds of memory: the standard ones, and those that somebody adds. It is a part of
/// [`Instructions`](crate::ops::Instructions), so whatever reads text with a table of instructions knows them too.
#[derive(Debug, Clone)]
pub struct MemoryKinds(Table<MemoryKindRef>);

/// The standard ones.
impl Default for MemoryKinds {
    fn default() -> MemoryKinds {
        MemoryKinds::standard()
    }
}

impl MemoryKinds {
    /// `cache`, `dram` and `scratchpad`.
    pub fn standard() -> MemoryKinds {
        let mut all = MemoryKinds(Table::new());
        for (name, filled_by, keys) in [("cache", FilledBy::Hardware, &[][..]), ("dram", FilledBy::Program, &["align"]), ("scratchpad", FilledBy::Program, &["align"])] {
            all.add(Plain { name, filled_by, keys }).expect("the standard kinds have different names");
        }
        all
    }

    /// The kind with this name.
    pub fn find(&self, name: &str) -> Option<MemoryKindRef> {
        self.0.find(name)
    }

    /// All names, sorted.
    pub fn names(&self) -> Vec<&str> {
        self.0.names()
    }

    /// Adds a kind. An error if the name is that of another one, or if its answers cannot be written. To add the same one again
    /// changes nothing.
    pub fn add<T: MemoryKind + 'static>(&mut self, new: T) -> Result<(), MemoryKindError> {
        let name = new.name().to_string();
        if Name::new(&name).is_none() {
            return Err(MemoryKindError::Name { name });
        }
        let keys = new.keys();
        let taken = |i: usize, key: &str| ["size", "from", "bw"].contains(&key) || keys[..i].contains(&key);
        if let Some((_, key)) = keys.iter().enumerate().find(|(i, k)| Name::new(k).is_none() || taken(*i, k)) {
            return Err(MemoryKindError::Key { key: key.to_string(), name });
        }
        if self.0.add(&name, TypeId::of::<T>(), new.into()) { Ok(()) } else { Err(MemoryKindError::Other { name }) }
    }
}

/// [`MemoryKinds::add`] to the default table, for everything that is read afterwards without another table.
pub fn register<T: MemoryKind + 'static>(new: T) -> Result<(), MemoryKindError> {
    crate::ops::change_default(|all| all.memories_mut().add(new))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype;
    use test_case::test_case;

    fn line(more: &str) -> MemoryLine {
        let text = format!("level core device\nlevel chip = core × 4  noc\nmemory m of core  dram size=1KiB{more}\n");
        crate::Topology::parse("t", &text).unwrap().memories[0].clone()
    }

    #[test_case("", &[3, 5], 60; "bytes without gaps")]
    #[test_case(" align=64", &[3, 5], 64; "rounded up")]
    #[test_case(" align=20", &[3, 5], 60; "a multiple already")]
    #[test_case("", &[], 4; "one cell")]
    #[test_case(" align=64", &[1 << 40, 1 << 40], u64::MAX; "more cells than can be counted")]
    #[test_case("", &[1 << 57], u64::MAX; "more bytes than can be counted")]
    fn room_of_a_piece(more: &str, cells: &[u64], bytes: u64) {
        let (name, elem, m) = (Name::new("a").unwrap(), dtype::f32(), line(more));
        let piece = Piece { axes: cells.iter().map(|n| (&name, *n)).collect(), elem: &elem };
        assert_eq!(m.kind.room(&m, &piece), Ok(bytes));
    }

    #[test]
    fn a_table_refuses_what_cannot_be_written() {
        let add = |name, keys| MemoryKinds::standard().add(Plain { name, filled_by: FilledBy::Program, keys }).map_err(|e| e.to_string());
        assert_eq!(add("bank", &["align", "ways"]), Ok(()));
        assert_eq!(add("scratchpad", &["align"]), Ok(()));
        assert!(add("scratchpad", &[]).unwrap_err().contains("already another"));
        assert!(add("a b", &[]).unwrap_err().contains("'a b' cannot be the name"));
        for keys in [&["size"][..], &["from"], &["bw"], &["x", "x"], &["a b"]] {
            assert!(add("bank", keys).unwrap_err().contains("cannot be a key"), "{keys:?}");
        }
    }
}
