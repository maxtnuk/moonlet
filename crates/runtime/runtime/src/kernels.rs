//! A backend made of one entry per instruction.

use crate::codec::Codecs;
use crate::{standard_codec, standard_exchange, Backend, Codec, CodecError, Compute, Exchange, Tensor};
use moonlet::ops::Instruction;
use moonlet::{DType, Op};
use std::sync::Arc;

/// Something for every instruction, found by its name.
///
/// Each entry has the definition that it was written for. A file that defines the same name differently, for example with
/// another rule for an axis, is refused, because the results could be wrong without anybody noticing.
pub struct OpTable<T>(Vec<(Arc<dyn Instruction>, T)>);

impl<T> Default for OpTable<T> {
    fn default() -> OpTable<T> {
        OpTable(vec![])
    }
}

impl<T> OpTable<T> {
    /// An error if there is an entry with the same name.
    pub fn add(&mut self, def: impl Into<Arc<dyn Instruction>>, item: T) -> Result<(), String> {
        let def = def.into();
        if self.has(def.name()) {
            return Err(format!("{} is there already", def.name()));
        }
        self.0.push((def, item));
        Ok(())
    }

    /// The entry for an instruction, or why there is none.
    pub fn get(&self, op: &Op) -> Result<&T, String> {
        match self.0.iter().find(|(d, _)| d.name() == op.mnemonic()) {
            Some((d, item)) if d == op.def() => Ok(item),
            Some((d, _)) => Err(format!("the program defines it as '{}', but implemented is '{d}'", op.def())),
            None => Err(format!("not implemented; there {}", self.names())),
        }
    }

    /// Whether there is an entry with this name, whatever its definition.
    pub fn has(&self, name: &str) -> bool {
        self.0.iter().any(|(d, _)| d.name() == name)
    }

    fn names(&self) -> String {
        let names: Vec<_> = self.0.iter().map(|(d, _)| d.name()).collect();
        match &names[..] {
            [] => "are no instructions".to_string(),
            [one] => format!("is only {one}"),
            [first @ .., last] => format!("are {} and {last}", first.join(", ")),
        }
    }
}

/// How one instruction is computed. [`Kernels::add_fn`] makes one from a closure.
pub trait Kernel: Send + Sync {
    /// Like [`Backend::supports`]. An instruction that is not in the table is refused without it.
    fn supports(&self, _: &Compute) -> Result<(), String> {
        Ok(())
    }

    /// Like [`Backend::run_all`]: the local pieces of all results. Their padded cells must be the 0 that the types say; see
    /// [`Backend`].
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String>;
}

/// A closure as a [`Kernel`].
struct Function<F>(F);

impl<F: Fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, String> + Send + Sync> Kernel for Function<F> {
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
        self.0(c, inputs)
    }
}

/// A backend that has a [`Kernel`] for every compute instruction and an [`Exchange`] for every collective one.
/// `moonlet_cpu::kernels` gives one to start from.
pub struct Kernels {
    name: String,
    table: OpTable<Box<dyn Kernel>>,
    exchanges: OpTable<Box<dyn Exchange>>,
    codecs: Codecs,
}

impl Kernels {
    /// A backend without compute instructions. The name is for messages.
    pub fn new(name: &str) -> Kernels {
        Kernels { name: name.to_string(), table: OpTable::default(), exchanges: OpTable::default(), codecs: Codecs::default() }
    }

    /// Adds a compute instruction. An error if there is one with the same name.
    ///
    /// The definition is an [`OpDef`](moonlet::OpDef), or what [`moonlet::ops::find`] gives.
    pub fn add(&mut self, def: impl Into<Arc<dyn Instruction>>, kernel: impl Kernel + 'static) -> Result<(), String> {
        self.table.add(def, Box::new(kernel))
    }

    /// Like [`Kernels::add`], for a function that supports every line of the instruction. If it does not look at padding itself, it
    /// can end with [`Compute::fill_padding`].
    pub fn add_fn(&mut self, def: impl Into<Arc<dyn Instruction>>, run: impl Fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, String> + Send + Sync + 'static) -> Result<(), String> {
        self.add(def, Function(run))
    }

    /// Adds a collective instruction. One with the name of a standard one takes its place.
    pub fn add_exchange(&mut self, def: impl Into<Arc<dyn Instruction>>, exchange: impl Exchange + 'static) -> Result<(), String> {
        self.exchanges.add(def, Box::new(exchange))
    }

    /// Adds an element type. An error if there is one with the same name; the standard ones are there already.
    pub fn add_codec(&mut self, dtype: impl DType + 'static, codec: impl Codec + 'static) -> Result<(), CodecError> {
        match standard_codec(&dtype) {
            Err(CodecError::Unknown { .. }) => self.codecs.add(Arc::new(dtype), Box::new(codec)),
            _ => Err(CodecError::Twice { dtype: dtype.name().to_string() }),
        }
    }
}

impl Backend for Kernels {
    fn name(&self) -> &str {
        &self.name
    }

    fn supports(&self, c: &Compute) -> Result<(), String> {
        self.table.get(c.op)?.supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [one] = <[Tensor; 1]>::try_from(self.run_all(c, inputs)?).map_err(|all| format!("{} results instead of one", all.len()))?;
        Ok(one)
    }

    fn run_all(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
        self.table.get(c.op)?.run(c, inputs)
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, String> {
        if self.exchanges.has(op.mnemonic()) { self.exchanges.get(op).map(|e| &**e) } else { standard_exchange(op) }
    }

    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        match self.codecs.get(dtype) {
            Err(CodecError::Unknown { .. }) => standard_codec(dtype).map(|c| c as &dyn Codec),
            found => found,
        }
    }
}
