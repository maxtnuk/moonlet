//! Element types: how the cells of a value are stored. Like instructions, they are known only through a trait, so a new one
//! needs no change in this crate.
//!
//! A [`DType`] says what a tool must know that never looks at a value, such as the verifier. How cells become bytes is not here.
//!
//! ```
//! use moonlet::{dtype::Precision, ops::Instructions, DType, System};
//!
//! /// 16 cells of 4 bits share a scale of one byte.
//! struct Grouped;
//!
//! impl DType for Grouped {
//!     fn name(&self) -> &str { "grouped4" }
//!     fn bytes(&self, cells: u64) -> u64 { cells / 16 * 9 }
//!     fn block(&self) -> usize { 16 }
//!     fn adds(&self) -> bool { false }
//!     fn precision(&self) -> Precision { Precision::Digits(2) }
//! }
//!
//! let mut known = Instructions::standard();
//! known.dtypes_mut().add(Grouped).unwrap();
//! let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  \
//!             chip:ld1: load W ← ext → W : {hidden:32/chip, ffn:8} grouped4(hidden)\n  return W\n";
//! assert_eq!(System::parse_with("a.system.moonlet", text, &known).unwrap().to_string(), text);
//! assert!(System::parse("a.system.moonlet", text).unwrap_err().reason.to_string().starts_with("unknown element type 'grouped4'"));
//! ```

use crate::error::DTypeError;
use crate::parse::RULES;
use crate::types::Name;
use std::any::TypeId;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, LazyLock};

/// An element type. A value has one, written after its axes: `{tok:8} bf16`.
///
/// It must be able to hold 0 exactly, because padded cells are 0. It must not have a state that changes: many threads can ask the
/// same one, and must get the same answers.
pub trait DType: Send + Sync {
    /// The name in the text: letters, digits and `_`, but not `keep`, `sum` or `whole`, which are rules of `op` lines.
    fn name(&self) -> &str;

    /// The bytes of so many cells, with all scales. `cells` is a multiple of [`block`](DType::block).
    fn bytes(&self, cells: u64) -> u64;

    /// How many neighbouring cells along one axis share something, such as a scale. The type names that axis: `nvfp4(hidden)`.
    /// Devices can hold only whole groups (DT3). 1 if every cell is stored by itself.
    fn block(&self) -> usize {
        1
    }

    /// Whether two values can be added cell by cell, with a result of the same type. Only then can a value be a partial sum
    /// (DT4), and be what an instruction computes (DT5).
    fn adds(&self) -> bool;

    /// Whether all cells of the value share something, such as a scale. Devices that each convert a piece would choose different
    /// ones, so only an undivided value can be converted to it (DT6).
    fn whole_scale(&self) -> bool {
        false
    }

    /// How close a stored number is to the one that was computed.
    fn precision(&self) -> Precision;
}

/// An element type that many values and tables share. A clone is another reference to the same one.
#[derive(Debug, Clone)]
pub struct DTypeRef(Arc<dyn DType>);

/// So that tables take an element type as it is.
impl<T: DType + 'static> From<T> for DTypeRef {
    fn from(dtype: T) -> DTypeRef {
        DTypeRef(Arc::new(dtype))
    }
}

impl Deref for DTypeRef {
    type Target = dyn DType;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

impl PartialEq for DTypeRef {
    fn eq(&self, o: &DTypeRef) -> bool {
        Arc::ptr_eq(&self.0, &o.0) || *self.0 == *o.0
    }
}

/// How close a stored number is to the one that was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Whole numbers.
    Whole,
    /// So many binary digits, with the leading one that is not stored: 53 for `f64`. If cells share a scale, those of the largest cell.
    Digits(u32),
}

/// What a type says about the cells of a value: `bf16`, or `nvfp4(hidden)`.
#[derive(Clone)]
pub struct Elem {
    pub dtype: DTypeRef,
    /// The axis along which cells share a scale. `None` if they do not.
    pub along: Option<Name>,
}

/// Everything that a format answers, to compare two of the same name.
fn answers(d: &dyn DType) -> (&str, u64, usize, bool, bool, Precision) {
    (d.name(), d.bytes(d.block() as u64), d.block(), d.adds(), d.whole_scale(), d.precision())
}

impl PartialEq for dyn DType + '_ {
    fn eq(&self, o: &Self) -> bool {
        answers(self) == answers(o)
    }
}

impl fmt::Debug for dyn DType + '_ {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "DType({})", self.name())
    }
}

impl PartialEq for Elem {
    fn eq(&self, o: &Elem) -> bool {
        self.dtype == o.dtype && self.along == o.along
    }
}

impl Eq for Elem {}

impl fmt::Display for Elem {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.dtype.name())?;
        self.along.iter().try_for_each(|a| write!(f, "({a})"))
    }
}

impl fmt::Debug for Elem {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Elem({self})")
    }
}

/// A number that is stored by itself.
struct Number {
    name: &'static str,
    bytes: u64,
    precision: Precision,
}

impl DType for Number {
    fn name(&self) -> &str {
        self.name
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells * self.bytes
    }

    fn adds(&self) -> bool {
        true
    }

    fn precision(&self) -> Precision {
        self.precision
    }
}

static F64: LazyLock<DTypeRef> = LazyLock::new(|| Number { name: "f64", bytes: 8, precision: Precision::Digits(53) }.into());

static F32: LazyLock<DTypeRef> = LazyLock::new(|| Number { name: "f32", bytes: 4, precision: Precision::Digits(24) }.into());

static I32: LazyLock<DTypeRef> = LazyLock::new(|| Number { name: "i32", bytes: 4, precision: Precision::Whole }.into());

/// The element type `f64`.
pub fn f64() -> Elem {
    Elem { dtype: F64.clone(), along: None }
}

/// The element type `f32`.
pub fn f32() -> Elem {
    Elem { dtype: F32.clone(), along: None }
}

/// The element type `i32`.
pub fn i32() -> Elem {
    Elem { dtype: I32.clone(), along: None }
}

/// The Rust type of a format, and the format.
type Known = (TypeId, DTypeRef);

/// A table of element types: the standard ones, and those that somebody adds. It is a part of
/// [`Instructions`](crate::ops::Instructions), so whatever reads text with a table of instructions knows them too.
#[derive(Debug, Clone)]
pub struct DTypes(BTreeMap<String, Known>);

/// The standard ones.
impl Default for DTypes {
    fn default() -> DTypes {
        DTypes::standard()
    }
}

impl DTypes {
    /// `bf16`, `f16`, `f32`, `f64`, `i32` and `i64`.
    pub fn standard() -> DTypes {
        let number = |name, bytes, precision| DTypeRef::from(Number { name, bytes, precision });
        let others = [
            number("bf16", 2, Precision::Digits(8)),
            number("f16", 2, Precision::Digits(11)),
            F32.clone(),
            number("i64", 8, Precision::Whole),
        ];
        DTypes(others.into_iter().chain([F64.clone(), I32.clone()]).map(|d| (d.name().to_string(), (TypeId::of::<Number>(), d))).collect())
    }

    /// The element type with this name.
    pub fn find(&self, name: &str) -> Option<DTypeRef> {
        self.0.get(name).map(|k| k.1.clone())
    }

    /// All names, sorted.
    pub fn names(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }

    /// Adds an element type. An error if the name is that of another one, or if its answers do not fit together. To add the same one
    /// again changes nothing.
    pub fn add<T: DType + 'static>(&mut self, new: T) -> Result<(), DTypeError> {
        if let Some(why) = refused(&new) {
            return Err(why);
        }
        let new: Known = (TypeId::of::<T>(), new.into());
        let old = self.0.entry(new.1.name().to_string()).or_insert_with(|| new.clone());
        let same = old.0 == new.0 && *old.1 == *new.1;
        if same { Ok(()) } else { Err(DTypeError::Other { name: new.1.name().to_string() }) }
    }
}

/// Why this cannot be an element type, if so.
fn refused(d: &dyn DType) -> Option<DTypeError> {
    let name = d.name().to_string();
    if Name::new(&name).is_none() || RULES.contains(&&name[..]) {
        return Some(DTypeError::Name { name });
    }
    if d.block() == 0 {
        return Some(DTypeError::Empty { name });
    }
    let shares = d.block() > 1 || d.whole_scale();
    (d.adds() && shares).then_some(DTypeError::Adds { name })
}

/// [`DTypes::add`] to the default table, for everything that is read afterwards without another table.
pub fn register<T: DType + 'static>(new: T) -> Result<(), DTypeError> {
    crate::ops::change_default(|all| all.dtypes_mut().add(new))
}
