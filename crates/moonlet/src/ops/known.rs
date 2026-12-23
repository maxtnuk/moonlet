//! [`Instructions`]: the table of what a text can name, and the default one.

use super::{Axes, collective, Def, Instruction, OpDef, standard, structure};
use crate::dtype::DTypes;
use crate::error::DefinitionError;
use crate::memory::MemoryKinds;
use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, RwLock};

/// The Rust type of an instruction, and the instruction.
type Known = (TypeId, Def);

/// A table of what a text can name: the standard instructions, element types ([`DTypes`]) and kinds of memory ([`MemoryKinds`]), and those that somebody adds.
///
/// It is a plain value. Fill it, and then share it between threads by reference or in an [`Arc`]; nothing in it changes by itself.
/// What reads text takes one: [`System::parse_with`](crate::System::parse_with), `moonlet_split::split_with` and others that end in `_with`.
///
/// ```
/// use moonlet::{ops::Instructions, OpDef, System};
///
/// let mut known = Instructions::standard();
/// known.add("double x{*} → {*}".parse::<OpDef>().unwrap()).unwrap();
/// let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  \
///             chip:ld1: load x ← ext → x : {tok:8} f64 ^\n  chip:d1: double x[tok] → y : {tok:8} f64 ^  after(chip:ld1)\n  return y\n";
/// std::thread::scope(|s| {
///     s.spawn(|| System::parse_with("a.system.moonlet", text, &known).unwrap());
///     s.spawn(|| System::parse_with("b.system.moonlet", text, &known).unwrap());
/// });
/// ```
#[derive(Debug, Clone)]
pub struct Instructions {
    all: BTreeMap<&'static str, Known>,
    dtypes: DTypes,
    memories: MemoryKinds,
}

/// The standard ones.
impl Default for Instructions {
    fn default() -> Instructions {
        Instructions::standard()
    }
}

impl Instructions {
    /// Those that are always there.
    pub fn standard() -> Instructions {
        let computed = standard::all().into_iter().map(|d| (TypeId::of::<OpDef>(), d.into()));
        let others = collective::all().into_iter().chain(structure::all()).map(|d| (TypeId::of::<()>(), d));
        Instructions { all: computed.chain(others).map(|k: Known| (k.1.name(), k)).collect(), dtypes: DTypes::standard(), memories: MemoryKinds::standard() }
    }

    /// The element types.
    pub fn dtypes(&self) -> &DTypes {
        &self.dtypes
    }

    /// To add an element type: `known.dtypes_mut().add(…)`.
    pub fn dtypes_mut(&mut self) -> &mut DTypes {
        &mut self.dtypes
    }

    /// The kinds of memory.
    pub fn memories(&self) -> &MemoryKinds {
        &self.memories
    }

    /// To add a kind of memory: `known.memories_mut().add(…)`.
    pub fn memories_mut(&mut self) -> &mut MemoryKinds {
        &mut self.memories
    }

    /// The instruction with this name.
    pub fn find(&self, name: &str) -> Option<Def> {
        self.all.get(name).map(|k| k.1.clone())
    }

    /// All names, sorted.
    pub fn names(&self) -> Vec<&'static str> {
        self.all.keys().copied().collect()
    }

    /// Adds an instruction. An error if the name has another definition, or if the instruction cannot be written. To add the same
    /// one again changes nothing.
    ///
    /// A file that uses it can be read only with a table that has it, unless it is a definition and the file brings it as an `op` line.
    pub fn add<T: Instruction + 'static>(&mut self, def: T) -> Result<(), DefinitionError> {
        if let Some(why) = def.syntax().refused() {
            return Err(why);
        }
        let new: Known = (TypeId::of::<T>(), def.into());
        let old = self.all.entry(new.1.name()).or_insert_with(|| new.clone());
        // what an instruction without a definition does is known only by its type
        let same = old.0 == new.0 && old.1.syntax() == new.1.syntax() && *old.1 == *new.1;
        if same { Ok(()) } else { Err(other_definition(&*old.1)) }
    }

    /// Adds the definition of an `op` line to those of a file. An error if the name is taken or has another definition here.
    pub fn declare(&self, file: &mut Vec<Arc<OpDef>>, def: OpDef) -> Result<(), DefinitionError> {
        let name = def.name();
        if file.iter().any(|d| d.name() == name) {
            return Err(DefinitionError::Twice { name });
        }
        let known = self.find(name);
        match known.as_ref().map(|k| (k, k.definition())) {
            None if name != "recv" => file.push(Arc::new(def)),
            // the one that is here can say more, such as the number of multiplications
            Some((_, Some(k))) if *k == def => file.push(Arc::new(k.clone())),
            Some((k, Some(_))) => return Err(other_definition(&**k)),
            _ => return Err(DefinitionError::NotDefinable { name }),
        }
        Ok(())
    }
}

/// The table of whoever names none. A convenience for programs that need only one; what is here is not needed anywhere else.
static DEFAULT: LazyLock<RwLock<Arc<Instructions>>> = LazyLock::new(|| RwLock::new(Arc::new(Instructions::standard())));

/// The default table as it is now. Later calls of [`register`] do not change it.
pub fn known() -> Arc<Instructions> {
    DEFAULT.read().expect("nothing panics while it is locked").clone()
}

/// [`Instructions::find`] in the default table.
pub fn find(name: &str) -> Option<Def> {
    known().find(name)
}

/// [`Instructions::add`] to the default table, for everything that is read afterwards without another table.
pub fn register<T: Instruction + 'static>(def: T) -> Result<(), DefinitionError> {
    change_default(|all| all.add(def))
}

pub(crate) fn change_default<T>(change: impl FnOnce(&mut Instructions) -> T) -> T {
    change(Arc::make_mut(&mut DEFAULT.write().expect("nothing panics while it is locked")))
}

fn other_definition(known: &dyn Instruction) -> DefinitionError {
    let code = known.definition().is_none_or(|d| !matches!(d.axes, Axes::Rules));
    DefinitionError::Other { name: known.name(), known: known.to_string(), code }
}
