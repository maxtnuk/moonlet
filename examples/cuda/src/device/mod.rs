//! The device: which instructions it has kernels for, and its memory.
//!
//! | module | what is in it |
//! |---|---|
//! | `memory` | the buffers of one run, and the way in and out |
//! | `run` | choosing and starting a kernel, with copies where they are needed |
//! | `call` | what an instruction says about its operands and results |
//! | `checks` | what has to be right before a value leaves the device |
//! | `pieces` | cells of a view as rows that the driver copies |
//!
//! `run` uses all of them, and `memory` only the last two.

mod call;
mod checks;
mod memory;
mod pieces;
mod run;

use crate::driver::{Function, Gpu};
use crate::kernel::{Kernel, Type, Value};
use crate::CudaError;
use call::{made, number, whole};
use memory::Memory;
use moonlet::DType;
use moonlet_runtime::{standard_codec, Buffer, Codec, CodecError, Compute, Device, Reason, Share, Store, View};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The kind of device.
pub struct Cuda {
    gpu: Gpu,
    folder: PathBuf,
    kernels: Vec<Kernel>,
    /// Those that were needed so far, by their place in `kernels`.
    loaded: RefCell<BTreeMap<usize, Function>>,
    limit: usize,
}

impl Cuda {
    /// The first GPU, with the kernels of a folder. It never uses more than `limit` bytes for values.
    pub fn new(folder: &Path, limit: usize) -> Result<Cuda, CudaError> {
        let kernels = Kernel::read(folder)?;
        Ok(Cuda { gpu: Gpu::new()?, folder: folder.to_path_buf(), kernels, loaded: RefCell::default(), limit })
    }

    /// How many bytes of the GPU hold values, or are kept for the next ones.
    pub fn allocated(&self) -> usize {
        self.gpu.allocated()
    }

    /// The places of the kernels for an instruction.
    fn fitting(&self, c: &Compute) -> Vec<usize> {
        let inputs: Vec<&str> = c.inputs.iter().map(|v| v.ty.elem.dtype.name()).collect();
        let results: Vec<&str> = made(c).map(|ty| ty.elem.dtype.name()).collect();
        let fits = |k: &Kernel| k.computes(c.op.mnemonic(), &inputs, &results);
        (0..self.kernels.len()).filter(|k| fits(&self.kernels[*k])).collect()
    }

    fn load(&self, k: usize) -> Result<(), CudaError> {
        let mut loaded = self.loaded.borrow_mut();
        if loaded.contains_key(&k) {
            return Ok(());
        }
        let kernel = &self.kernels[k];
        let major = self.gpu.major()?;
        if kernel.arch / 10 != major {
            return Err(CudaError::Arch { kernel: kernel.name.clone(), arch: kernel.arch, major });
        }
        let file = self.folder.join(&kernel.file);
        let image = std::fs::read(&file).map_err(|error| CudaError::File { file, error })?;
        let sizes: Vec<usize> = kernel.args.iter().map(|a| a.ty.bytes()).collect();
        loaded.insert(k, self.gpu.load(&image, &kernel.entry, kernel.shared, &sizes)?);
        Ok(())
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        std::mem::take(&mut *self.loaded.borrow_mut()).into_values().for_each(|k| self.gpu.unload(k));
    }
}

/// Views of the sizes that an instruction gets, as if every value was in a place of its own. The steps are not those of the run.
fn views(c: &Compute) -> Result<(Vec<View>, Vec<View>), Reason> {
    let [inputs, results] = c.shapes()?;
    let own = |ty: &moonlet::Type, sizes: &[usize]| View::whole(Buffer(u32::MAX), ty.axes.iter().map(|a| a.name.clone()).zip(sizes.iter().copied()));
    Ok((c.inputs.iter().zip(&inputs).map(|(v, sizes)| own(&v.ty, sizes)).collect(), made(c).zip(&results).map(|(ty, sizes)| own(ty, sizes)).collect()))
}

impl Device for Cuda {
    fn name(&self) -> &str {
        "cuda"
    }

    /// Also loads the kernels, so that a file that is missing or does not fit is found before the run starts.
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        let fitting = self.fitting(c);
        if fitting.is_empty() {
            let types = c.inputs.iter().map(|v| &v.ty).chain(made(c)).map(|t| t.elem.dtype.name()).collect::<Vec<_>>().join(", ");
            let known = self.kernels.iter().map(|k| &*k.name).collect::<Vec<_>>().join(", ");
            return Err(CudaError::NoKernel { instruction: c.op.mnemonic().to_string(), types, known }.into());
        }
        let (x, y) = views(c)?;
        let mut taken = y.iter().all(|y| y.cells() == 0);
        for k in fitting {
            taken |= self.kernels[k].takes(&self.kernels[k].shape(c.op)?, &x, &y).is_some();
            for a in &self.kernels[k].args {
                match &a.value {
                    Value::Attr(key) if a.ty == Type::I32 => drop(whole::<i32>(c, key)?),
                    Value::Attr(key) if a.ty == Type::I64 => drop(whole::<i64>(c, key)?),
                    Value::Attr(key) => drop(number(c, key)?),
                    Value::First(of, key) => drop(of.first_cell(c, key)?),
                    Value::Count(of, key) => drop(of.axis_size(c, key)?),
                    _ => {}
                }
            }
            self.load(k)?;
        }
        if !taken {
            return Err(CudaError::NothingFits(c.op.to_string()).into());
        }
        Ok(())
    }

    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        match dtype.name() {
            "f32" | "f16" | "bf16" | "i32" | "i64" => standard_codec(dtype),
            other => Err(CodecError::Other(format!("this device holds only f32, f16, bf16, i32 and i64, not {other}"))),
        }
    }

    fn open<'a>(&'a self, shares: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
        Ok(Box::new(Memory::new(self, Share::find(shares, None))))
    }
}
