//! A device that computes on an NVIDIA GPU. No crate of Moonlet is changed for it.
//!
//! Every value is in the memory of the GPU, in the format that its type says. The kernels are compiled files: `kernels/build.py` makes
//! them once from Python (Gluon), and this program only starts them. `kernels/README.md` says how it knows what they expect.
//!
//! Nothing waits for the GPU but [`Store::read`]: kernels and copies are put into one stream, which does them in their order.
//!
//! The numbers of rows that `lookup` and `update` read can be wrong, and that has to be an error. A kernel leaves out a number that is no
//! row. The numbers are kept, and checked when the device waits anyway: before the next value leaves it. So no result of a wrong number is
//! ever seen, but if no value leaves the device afterwards, nobody hears of it. The same holds for a result that the whole numbers of
//! its type do not have, such as a sum that is too large: the kernel says so in a place of its own.

pub mod driver;
pub mod kernels;
pub mod loops;

use driver::{Arg, Block, DriverError, Gpu};
use kernels::{Kernel, KernelError, Of, Rows, Type, Value};
use loops::{At, Loops, Shape};
use moonlet::{DType, Elem, Name};
use moonlet_runtime::{row, standard_codec, Along, Buffer, Codec, CodecError, Compute, Device, Reason, Room, RowError, RowsOnce, Shapes, Share, Store, Tensor, View};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Why the device cannot do something.
#[derive(Debug, Error)]
pub enum CudaError {
    #[error(transparent)]
    Driver(#[from] DriverError),
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error("{}: {error}", .file.display())]
    File { file: PathBuf, error: std::io::Error },
    #[error("no kernel for '{instruction}' of {types}; there are: {known}")]
    NoKernel { instruction: String, types: String, known: String },
    #[error("the kernel '{kernel}' is compiled for sm_{arch}, but this GPU has the compute capability {major}.x: run build.py with another --arch")]
    Arch { kernel: String, arch: u32, major: u32 },
    #[error("a value needs {size} bytes, but {used} of the {limit} bytes that this device may use are taken: split the value over more devices, or allow more")]
    Limit { size: usize, used: usize, limit: usize },
    #[error("a value needs {size} bytes and the GPU has no more; this device uses {used}: split the value over more devices, or stop other programs that use the GPU")]
    Full { size: usize, used: usize },
    #[error("'{what}' is {value}, and the kernel '{kernel}' cannot take a number like that")]
    Large { kernel: String, what: String, value: usize },
    #[error("the {what} of '{instruction}' has no axis {axis}")]
    NoAxis { instruction: String, what: String, axis: Name },
    #[error("the size of the axis {0} is not known")]
    NoSize(Name),
    #[error("the '{key}' of '{instruction}' is {value}, but the values are of {ty}, so it has to be a whole number that this type has")]
    Whole { instruction: String, key: String, value: f64, ty: String },
    #[error("{ty} does not have a result of '{instruction}': it is too large, or that of no cells")]
    Range { instruction: String, ty: String },
    #[error("no kernel for '{0}' takes values of these sizes: see `multiple` and `needs` in kernels.json")]
    NothingFits(String),
}

/// The kind of device.
pub struct Cuda {
    gpu: Gpu,
    folder: PathBuf,
    kernels: Vec<Kernel>,
    /// Those that were needed so far, by their place in `kernels`.
    loaded: RefCell<BTreeMap<usize, driver::Kernel>>,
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

/// The value of an attribute that is a number, whole or not.
fn number(c: &Compute, key: &str) -> Result<f64, Reason> {
    Ok(c.op.decimal(key).or_else(|_| c.op.number(key).map(|n| n as f64))?)
}

/// The same for a kernel that computes with whole numbers. It never rounds one.
fn whole<T: TryFrom<i64>>(c: &Compute, key: &str) -> Result<T, Reason> {
    let value = number(c, key)?;
    // an `f64` has every whole number up to here
    let exact = value.fract() == 0.0 && value.abs() < (1u64 << 53) as f64;
    let found = exact.then(|| T::try_from(value as i64).ok()).flatten();
    Ok(found.ok_or_else(|| CudaError::Whole { instruction: c.op.to_string(), key: key.to_string(), value, ty: c.out.elem.dtype.name().to_string() })?)
}

/// The types of the results.
fn made<'a>(c: &Compute<'a>) -> impl Iterator<Item = &'a moonlet::Type> {
    std::iter::once(c.out).chain(c.more.iter().copied())
}

/// The type of an operand or of a result, and the place of an axis in it.
fn along<'a>(c: &Compute<'a>, of: Of, axis: &Name) -> Result<(&'a moonlet::Type, usize), CudaError> {
    let (what, ty) = match of {
        Of::X(k) => (format!("operand {k}"), &c.inputs[k].ty),
        Of::Y(0) => ("result".to_string(), c.out),
        Of::Y(k) => (format!("result {k}"), c.more[k - 1]),
    };
    let none = || CudaError::NoAxis { instruction: c.op.to_string(), what, axis: axis.clone() };
    ty.axes.iter().position(|a| a.name == *axis).map(|at| (ty, at)).ok_or_else(none)
}

/// The number, in the whole value, of the first cell that an instruction reads or writes here, along every axis.
fn starts(c: &Compute, of: Of) -> Result<Vec<usize>, Reason> {
    Ok(match of {
        Of::X(k) => c.block(&c.inputs[k].ty)?.iter().zip(c.reads(&c.op.operands()[k])?).map(|(held, read)| held.start + read.start).collect(),
        Of::Y(k) => c.block(if k == 0 { c.out } else { c.more[k - 1] })?.iter().map(|r| r.start).collect(),
    })
}

/// The same along the axis in an attribute.
fn first(c: &Compute, of: Of, key: &str) -> Result<usize, Reason> {
    let (_, at) = along(c, of, c.op.axis(key)?)?;
    Ok(starts(c, of)?[at])
}

/// How many cells the whole axis in an attribute has, on all devices and without padding.
fn count(c: &Compute, of: Of, key: &str) -> Result<usize, Reason> {
    let axis = c.op.axis(key)?;
    let (ty, at) = along(c, of, axis)?;
    Ok(ty.axes[at].size.actual().ok_or_else(|| CudaError::NoSize(axis.clone()))?)
}

/// What the numbers in an operand have to be: rows of the value that [`Rows`] names. Those of the result are written, so they have to be
/// different.
struct Numbers {
    value: String,
    /// The number, in the whole value, of the first cell that is here, along every axis.
    starts: Vec<usize>,
    /// How many rows there are.
    count: usize,
    /// The axes that the table has too, if the rows are written: along them, other numbers are for other rows.
    once: Option<Vec<usize>>,
}

impl Numbers {
    fn new(c: &Compute, rows: &Rows) -> Result<Numbers, Reason> {
        let (table, _) = along(c, rows.of, c.op.axis(&rows.axis)?)?;
        let value = c.inputs[rows.operand];
        let both = |a: &moonlet::Axis| table.axes.iter().any(|b| b.name == a.name);
        let once = matches!(rows.of, Of::Y(_)).then(|| value.ty.axes.iter().enumerate().filter(|(_, a)| both(a)).map(|(i, _)| i).collect());
        Ok(Numbers { value: value.name.to_string(), starts: starts(c, Of::X(rows.operand))?, count: count(c, rows.of, &rows.axis)?, once })
    }

    fn check(&self, ids: &Tensor) -> Result<(), RowError> {
        let mut written = RowsOnce::default();
        for (mut at, id) in ids.data().iter().enumerate() {
            let mut cell = self.starts.clone();
            for (i, size) in ids.shape().iter().enumerate().rev() {
                cell[i] += at % size;
                at /= size;
            }
            let name = || format!("the cell {cell:?} of {}", self.value);
            match &self.once {
                Some(beside) => written.row(*id, self.count, &beside.iter().map(|i| cell[*i]).collect::<Vec<_>>(), name)?,
                None => row(*id, self.count, name)?,
            };
        }
        Ok(())
    }
}

/// Views of the sizes that an instruction gets, as if every value was in a place of its own. The steps are not those of the run.
fn views(c: &Compute) -> Result<(Vec<View>, Vec<View>), Reason> {
    let Shapes { inputs, results, .. } = c.shapes()?;
    let own = |ty: &moonlet::Type, sizes: &[usize]| View::whole(Buffer(u32::MAX), ty.axes.iter().map(|a| a.name.clone()).zip(sizes.iter().copied()));
    Ok((c.inputs.iter().zip(&inputs).map(|(v, sizes)| own(&v.ty, sizes)).collect(), made(c).zip(&results).map(|(ty, sizes)| own(ty, sizes)).collect()))
}

/// Whether a kernel takes an instruction of these sizes when all cells are copied to where it needs them, and whether with zeros.
fn takes(kernel: &Kernel, shape: &Shape, x: &[View], y: &[View]) -> Option<bool> {
    let copies: Vec<View> = kernel.all().map(|of| shape.near(x, y, of.index(x.len()), kernel.inner(of), kernel.multiple(of)).0).collect();
    let loops = || shape.loops(&copies[..x.len()], &copies[x.len()..]).ok();
    if kernel.sizes_fit(&loops()?) {
        return Some(false);
    }
    kernel.with_zeros(loops()?).filter(|l| kernel.sizes_fit(l)).map(|_| true)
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
            taken |= takes(&self.kernels[k], &self.kernels[k].shape(c.op)?, &x, &y).is_some();
            for a in &self.kernels[k].args {
                match &a.value {
                    Value::Attr(key) if a.ty == Type::I32 => drop(whole::<i32>(c, key)?),
                    Value::Attr(key) if a.ty == Type::I64 => drop(whole::<i64>(c, key)?),
                    Value::Attr(key) => drop(number(c, key)?),
                    Value::First(of, key) => drop(first(c, *of, key)?),
                    Value::Count(of, key) => drop(count(c, *of, key)?),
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
        Ok(Box::new(Memory { cuda: self, share: Share::find(shares, None), places: vec![], free: vec![], unchecked: vec![], wrong: None }))
    }
}

/// The GPU starts at most 65535 blocks along the second and the third direction. This is a multiple of 16, so that pieces of values
/// are where the kernels need them.
const GRID: usize = 65520;

/// The memory for one run.
struct Memory<'a> {
    cuda: &'a Cuda,
    /// What the topology gives this device, if it says so.
    share: Option<Share<'a>>,
    /// Where every buffer is; `None` if nobody needs it any more.
    places: Vec<Option<Place>>,
    /// Memory that nobody needs now. Everything goes through one stream, so the next owner cannot come too early.
    free: Vec<Block>,
    /// Values that nobody has looked at yet: copies of numbers of rows, and what kernels say about their results.
    unchecked: Vec<(Check, View)>,
    /// Where the kernel that runs now says that the type of the result does not have it.
    wrong: Option<Buffer>,
}

/// What has to be right about a value before another one leaves the device.
enum Check {
    /// They are rows.
    Rows(Numbers),
    /// It is 0. If not, the type of a result does not have it.
    Zero(CudaError),
}

impl Check {
    fn check(self, found: &Tensor) -> Result<(), Reason> {
        match self {
            Check::Rows(numbers) => Ok(numbers.check(found)?),
            Check::Zero(error) => if found.data().iter().all(|x| *x == 0.0) { Ok(()) } else { Err(error.into()) },
        }
    }
}

struct Place {
    block: Block,
    elem: Elem,
    /// Bytes per cell.
    cell: usize,
}

/// Room is given out in steps, so that values of nearly the same size can take the same.
fn rounded(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(if bytes < 1 << 20 { 4 << 10 } else { 1 << 20 })
}

impl Memory<'_> {
    fn place(&self, buffer: Buffer) -> Result<&Place, Reason> {
        Ok(self.places.get(buffer.0 as usize).and_then(Option::as_ref).ok_or_else(|| format!("nothing is in the buffer {}", buffer.0))?)
    }

    /// What it takes of the GPU, free places included, is never more than the limit and what the topology says.
    fn block(&mut self, bytes: usize) -> Result<Block, Reason> {
        let size = rounded(bytes);
        // the smallest that is large enough, but not one that would be wasted
        let near = self.free.iter().enumerate().filter(|(_, b)| (size..=size * 2).contains(&b.size())).min_by_key(|(_, b)| b.size());
        if let Some((k, _)) = near {
            return Ok(self.free.swap_remove(k));
        }
        let gpu = &self.cuda.gpu;
        let limit = self.share.map_or(self.cuda.limit, |s| self.cuda.limit.min(s.bytes() as usize));
        let place = |size: usize| if gpu.allocated() + size > limit { Err(DriverError::Full(size)) } else { gpu.alloc(size) };
        let mut found = place(size);
        if let Err(DriverError::Full(_)) = found {
            self.free.drain(..).try_for_each(|b| gpu.free(b)).map_err(CudaError::from)?;
            // the last bytes are not lost because sizes are rounded
            found = place(size).or_else(|e| if let DriverError::Full(_) = e { place(bytes.max(1)) } else { Err(e) });
        }
        let used = gpu.allocated();
        match found {
            Err(DriverError::Full(size)) => {
                self.share.map_or(Ok(()), |s| s.room(used as u64, size as u64))?;
                Err(if used + size > limit { CudaError::Limit { size, used, limit } } else { CudaError::Full { size, used } }.into())
            }
            other => Ok(other.map_err(CudaError::from)?),
        }
    }

    fn put(&mut self, cells: usize, elem: &Elem) -> Result<Buffer, Reason> {
        let cell = elem.dtype.bytes(1) as usize;
        let block = self.block(cells * cell)?;
        self.places.push(Some(Place { block, elem: elem.clone(), cell }));
        Ok(Buffer(self.places.len() as u32 - 1))
    }

    /// The axis along which cells share a scale; the types of this device have none.
    fn codec(&self, elem: &Elem) -> Result<&dyn Codec, Reason> {
        Ok(self.cuda.codec(&*elem.dtype)?)
    }

    /// Room for the same cells next to each other.
    fn dense(&mut self, v: &View) -> Result<View, Reason> {
        let elem = self.place(v.buffer)?.elem.clone();
        Ok(View::whole(self.put(v.cells(), &elem)?, v.axes.iter().map(|a| (a.name.clone(), a.size))))
    }

    /// Starts a kernel whose loops these are.
    fn launch(&self, c: &Compute, k: usize, x: &[View], y: &[View], loops: &Loops) -> Result<(), Reason> {
        let kernel = &self.cuda.kernels[k];
        let long = kernel.grid.iter().skip(1).find(|g| loops.of.get(&g.at).is_some_and(|l| l.size.div_ceil(g.by) > GRID));
        if let Some(g) = long {
            for (first, piece) in loops.pieces(g.at, GRID * g.by) {
                let steps = &loops.of[&g.at].steps;
                let moved = |(v, step): (&View, &usize)| View { start: v.start + first * step, ..v.clone() };
                let all: Vec<View> = x.iter().chain(y).zip(steps).map(moved).collect();
                self.launch(c, k, &all[..x.len()], &all[x.len()..], &piece)?;
            }
            return Ok(());
        }
        let size = |at: At| loops.of.get(&at).map_or(1, |l| l.size);
        let index = |of: Of| of.index(x.len());
        let step = |of: Of, at: At| loops.of.get(&at).map_or(0, |l| l.steps[index(of)]);
        let small = |what: &dyn std::fmt::Debug, value: usize| i32::try_from(value).map_err(|_| CudaError::Large { kernel: kernel.name.clone(), what: format!("{what:?}"), value });
        // kernels add up steps in 32 bits
        for i in 0..x.len() + y.len() {
            small(&"last cell", loops.of.values().map(|l| l.size.saturating_sub(1) * l.steps[i]).sum())?;
        }
        let mut args = vec![];
        for a in &kernel.args {
            args.push(match (&a.value, a.ty) {
                (Value::Null, Type::Ptr) => Arg::Null,
                (Value::Null, _) => Arg::I64(0),
                (Value::Wrong, _) => {
                    let buffer = self.wrong.ok_or_else(|| CudaError::NothingFits(kernel.name.clone()))?;
                    Arg::At(&self.place(buffer)?.block, 0)
                }
                (Value::Cells(of), _) => {
                    let view = of.among(x, y);
                    let place = self.place(view.buffer)?;
                    Arg::At(&place.block, view.start * place.cell)
                }
                (Value::Size(at), Type::I64) => Arg::I64(size(*at) as i64),
                (Value::Size(at), _) => Arg::I32(small(&a.value, size(*at))?),
                (Value::Step(of, at), Type::I64) => Arg::I64(step(*of, *at) as i64),
                (Value::Step(of, at), _) => Arg::I32(small(&a.value, step(*of, *at))?),
                (Value::Count(of, key), Type::I64) => Arg::I64(count(c, *of, key)? as i64),
                (Value::Count(of, key), _) => Arg::I32(small(&a.value, count(c, *of, key)?)?),
                (Value::First(of, key), Type::I64) => Arg::I64(first(c, *of, key)? as i64),
                (Value::First(of, key), _) => Arg::I32(small(&a.value, first(c, *of, key)?)?),
                (Value::Attr(key), Type::I32) => Arg::I32(whole(c, key)?),
                (Value::Attr(key), Type::I64) => Arg::I64(whole(c, key)?),
                (Value::Attr(key), _) => Arg::F32(number(c, key)? as f32),
            });
        }
        let mut grid = [1; 3];
        for (n, g) in grid.iter_mut().zip(&kernel.grid) {
            *n = small(&g.at, size(g.at).div_ceil(g.by))? as u32;
        }
        if grid.contains(&0) {
            return Ok(());
        }
        let loaded = self.cuda.loaded.borrow();
        let function = loaded.get(&k).ok_or_else(|| CudaError::NothingFits(kernel.name.clone()))?;
        // one start for every cell of the loops that the kernel does not have
        let starts = loops.more.iter().fold(vec![vec![0; x.len() + y.len()]], |all, l| {
            let next = |from: &Vec<usize>, i: usize| from.iter().zip(&l.steps).map(|(a, s)| a + i * s).collect::<Vec<_>>();
            all.iter().flat_map(|from| (0..l.size).map(move |i| next(from, i))).collect()
        });
        for from in starts {
            let mut args = args.clone();
            for (arg, a) in args.iter_mut().zip(&kernel.args) {
                if let (Arg::At(_, at), Value::Cells(of)) = (arg, &a.value) {
                    *at += from[index(*of)] * self.place(of.among(x, y).buffer)?.cell;
                }
            }
            self.cuda.gpu.launch(function, grid, kernel.block, &args)?;
        }
        Ok(())
    }

    /// Whether the cells of an operand, or of a result, are where the kernel can use them.
    fn fits(&self, kernel: &Kernel, of: Of, x: &[View], y: &[View], loops: &Loops) -> Result<bool, Reason> {
        let v = of.among(x, y);
        let place = self.place(v.buffer)?;
        Ok(kernel.place_fits(of, loops, x.len(), |more| (v.start + more.iter().sum::<usize>()) * place.cell))
    }

    /// Room for the cells of an operand or of a result, in an order that the kernel can use.
    fn moved(&mut self, kernel: &Kernel, shape: &Shape, x: &[View], y: &[View], of: Of) -> Result<View, Reason> {
        let from = of.among(x, y);
        let (near, cells) = shape.near(x, y, of.index(x.len()), kernel.inner(of), kernel.multiple(of));
        let elem = self.place(from.buffer)?.elem.clone();
        Ok(View { buffer: self.put(cells, &elem)?, ..near })
    }

    fn compute(&mut self, c: &Compute, x: &[View], y: &[View], lent: &mut Vec<Buffer>) -> Result<(), Reason> {
        let cuda = self.cuda;
        let fitting = cuda.fitting(c);
        if let Some(rows) = fitting.iter().find_map(|k| cuda.kernels[*k].rows.as_ref()) {
            let ids = &x[rows.operand];
            // a copy, because something else can be there soon
            let kept = self.dense(ids)?;
            self.copy(ids, &kept)?;
            self.unchecked.push((Check::Rows(Numbers::new(c, rows)?), kept));
        }
        self.wrong = None;
        if fitting.iter().any(|k| cuda.kernels[*k].args.iter().any(|a| a.value == Value::Wrong)) {
            // the type of the result, which has at least the 32 bits that the kernel writes; it is one of whole numbers
            let said = View::whole(self.put(1, &c.out.elem)?, []);
            self.clear(&said)?;
            self.wrong = Some(said.buffer);
            let error = CudaError::Range { instruction: c.op.to_string(), ty: c.out.elem.dtype.name().to_string() };
            self.unchecked.push((Check::Zero(error), said));
        }
        let mut x = x.to_vec();
        if let Some(k) = fitting.iter().find_map(|k| cuda.kernels[*k].keeps) {
            // there is nothing to copy if the result has the place of the operand
            if x[k] != y[0] {
                self.copy(&x[k].over(&y[0].axes)?, &y[0])?;
            }
            x[k] = y[0].clone();
        }
        let x = &x[..];
        // the kernel for which the fewest cells have to be copied
        let mut best: Option<(usize, Shape, usize)> = None;
        for &k in &fitting {
            let kernel = &cuda.kernels[k];
            let shape = kernel.shape(c.op)?;
            let Some(loops) = shape.loops(x, y).ok().filter(|l| kernel.sizes_fit(l)) else { continue };
            let mut cells = 0;
            for of in kernel.all() {
                if !self.fits(kernel, of, x, y, &loops)? {
                    cells += of.among(x, y).cells();
                }
            }
            if cells == 0 {
                return self.launch(c, k, x, y, &loops);
            }
            if best.as_ref().is_none_or(|(_, _, b)| cells < *b) {
                best = Some((k, shape, cells));
            }
        }
        if let Some((k, shape, _)) = best && self.with_copies(c, (k, &shape), x, y, None, lent)? {
            return Ok(());
        }
        // any kernel, with copies of all operands
        for k in fitting {
            let shape = cuda.kernels[k].shape(c.op)?;
            if let Some(zeros) = takes(&cuda.kernels[k], &shape, x, y) && self.with_copies(c, (k, &shape), x, y, Some(zeros), lent)? {
                return Ok(());
            }
        }
        Err(CudaError::NothingFits(c.op.to_string()).into())
    }

    /// Copies what does not fit a kernel, and runs it. With `all`, that is every operand, and it says whether zeros follow the cells.
    /// Returns whether it was possible.
    fn with_copies(&mut self, c: &Compute, (k, shape): (usize, &Shape), x: &[View], y: &[View], all: Option<bool>, lent: &mut Vec<Buffer>) -> Result<bool, Reason> {
        let kernel = &self.cuda.kernels[k];
        let zeros = all == Some(true);
        let (mut near, mut to) = (x.to_vec(), y.to_vec());
        let mut moved: Vec<Of> = vec![];
        loop {
            let loops = shape.loops(&near, &to).ok();
            let loops = if zeros { loops.and_then(|l| kernel.with_zeros(l)) } else { loops };
            let Some(loops) = loops.filter(|l| kernel.sizes_fit(l)).or_else(|| (moved.is_empty() && all.is_some()).then(Loops::default)) else { return Ok(false) };
            // a copy can turn two loops into one, or one into two, so what fitted before is asked again
            let mut wrong = vec![];
            for of in kernel.all() {
                let kept = matches!(of, Of::X(i) if kernel.keeps == Some(i));
                let first = moved.is_empty() && all.is_some() && matches!(of, Of::X(_)) && !kept;
                if first || !self.fits(kernel, of, &near, &to, &loops)? {
                    wrong.push(of);
                }
            }
            if wrong.is_empty() {
                self.launch(c, k, &near, &to, &loops)?;
                for (to, y) in to.iter().zip(y).filter(|(to, y)| to != y) {
                    self.copy(to, y)?;
                }
                return Ok(true);
            }
            if wrong.iter().any(|of| moved.contains(of)) {
                return Ok(false);
            }
            for of in wrong {
                let v = self.moved(kernel, shape, x, y, of)?;
                lent.push(v.buffer);
                moved.push(of);
                let i = match of {
                    Of::X(i) => i,
                    Of::Y(n) => {
                        if let Some(i) = kernel.keeps.filter(|_| n == 0) {
                            self.copy(&y[n], &v)?;
                            near[i] = v.clone();
                        }
                        to[n] = v;
                        continue;
                    }
                };
                if zeros {
                    // all of it, also what is between the lines
                    let block = &self.place(v.buffer)?.block;
                    self.cuda.gpu.clear(block, 0, block.size(), block.size(), 1)?;
                }
                self.copy(&x[i], &v)?;
                near[i] = v;
            }
        }
    }
}

/// Loops over the cells of two views of the same shape, the longest rows inside: how many cells, and the steps in both.
fn rows(from: &View, to: &View) -> Vec<(usize, usize, usize)> {
    let mut all: Vec<(usize, usize, usize)> = vec![];
    let mut axes: Vec<(&Along, &Along)> = from.axes.iter().zip(&to.axes).filter(|(a, _)| a.size != 1).collect();
    axes.sort_by_key(|(a, b)| std::cmp::Reverse((b.step, a.step)));
    for (a, b) in axes {
        match all.last_mut() {
            Some((n, x, y)) if *x == a.step * a.size && *y == b.step * b.size => (*n, *x, *y) = (*n * a.size, a.step, b.step),
            _ => all.push((a.size, a.step, b.step)),
        }
    }
    all
}

/// How the driver goes over the cells of two views of the same shape: rows of `width` neighbours, `rows` of them at once, and that from
/// every one of `starts`.
struct Pieces {
    width: usize,
    /// How many, and the steps in both.
    rows: (usize, usize, usize),
    starts: Vec<(usize, usize)>,
}

fn pieces(from: &View, to: &View) -> Pieces {
    let mut all = rows(from, to);
    // a row of neighbours is one piece, and the longest loop of the others is done by the driver
    let width = if let Some((n, 1, 1)) = all.last().copied() { all.pop(); n } else { 1 };
    let longest = (0..all.len()).max_by_key(|k| all[*k].0);
    let rows = longest.map_or((1, 0, 0), |k| all.remove(k));
    let starts = all.iter().fold(vec![(from.start, to.start)], |s, (n, x, y)| s.iter().flat_map(|(a, b)| (0..*n).map(move |i| (a + i * x, b + i * y))).collect());
    Pieces { width, rows, starts }
}

impl Store for Memory<'_> {
    fn make(&mut self, room: &Room) -> Result<Buffer, Reason> {
        self.put(room.cells, &room.ty.elem)
    }

    fn free(&mut self, buffer: Buffer) {
        if let Some(p) = self.places[buffer.0 as usize].take() {
            self.free.push(p.block);
        }
    }

    fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
        let elem = self.place(to.buffer)?.elem.clone();
        let bytes = self.codec(&elem)?.encode(x, None)?;
        if to.is_dense() {
            let place = self.place(to.buffer)?;
            return Ok(self.cuda.gpu.write(&place.block, to.start * place.cell, bytes)?);
        }
        let near = self.dense(to)?;
        self.write(&near, x)?;
        self.copy(&near, to)?;
        self.free(near.buffer);
        Ok(())
    }

    fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
        for (check, v) in std::mem::take(&mut self.unchecked) {
            let found = self.read(&v)?;
            self.free(v.buffer);
            check.check(&found)?;
        }
        let elem = self.place(from.buffer)?.elem.clone();
        if !from.is_dense() {
            let near = self.dense(from)?;
            self.copy(from, &near)?;
            let x = self.read(&near);
            self.free(near.buffer);
            return x;
        }
        let place = self.place(from.buffer)?;
        let bytes = self.cuda.gpu.read(&place.block, from.start * place.cell, from.cells() * place.cell)?;
        Ok(self.codec(&elem)?.decode(&bytes, &from.shape(), None)?)
    }

    fn copy(&mut self, from: &View, to: &View) -> Result<(), Reason> {
        let (a, b) = (self.place(from.buffer)?, self.place(to.buffer)?);
        let cell = a.cell;
        let Pieces { width, rows, starts } = pieces(from, to);
        let (n, x, y) = rows;
        for (p, q) in starts {
            self.cuda.gpu.copy((&a.block, p * cell, x * cell), (&b.block, q * cell, y * cell), width * cell, n)?;
        }
        Ok(())
    }

    /// All bytes of 0 are 0 in every type of this device.
    fn clear(&mut self, to: &View) -> Result<(), Reason> {
        let Place { block, cell, .. } = self.place(to.buffer)?;
        let Pieces { width, rows: (n, step, _), starts } = pieces(to, to);
        for (p, _) in starts {
            self.cuda.gpu.clear(block, p * cell, step * cell, width * cell, n)?;
        }
        Ok(())
    }

    /// Nothing that a kernel here writes is read again: each has the cells of a line in registers, or did not write them yet.
    fn over(&self, c: &Compute) -> Vec<usize> {
        let all: Vec<&Kernel> = self.cuda.fitting(c).into_iter().map(|k| &self.cuda.kernels[k]).collect();
        (0..c.inputs.len()).filter(|k| all.iter().all(|kernel| kernel.over.contains(k))).collect()
    }

    /// `run` looks at the steps itself and copies only what the kernel cannot use.
    fn strided(&self, _: &Compute) -> bool {
        true
    }

    fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
        let mut lent = vec![];
        let done = self.compute(c, x, y, &mut lent);
        lent.into_iter().for_each(|b| self.free(b));
        done
    }
}

impl Drop for Memory<'_> {
    fn drop(&mut self) {
        let left = self.places.drain(..).flatten().map(|p| p.block);
        for block in left.chain(self.free.drain(..)) {
            // if this fails, the memory comes back when the program ends
            let _ = self.cuda.gpu.free(block);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;
    use test_case::test_case;

    /// Only these cells become 0, in every type and wherever they are. Like the tests in `tests`, it needs a GPU and the compiled kernels.
    #[test_case(&[0..3, 0..4, 0..5]; "all")]
    #[test_case(&[0..3, 0..4, 3..5]; "the ends of all lines")]
    #[test_case(&[0..3, 3..4, 0..5]; "the last lines")]
    #[test_case(&[2..3, 0..4, 0..5]; "one piece")]
    #[test_case(&[0..3, 1..3, 2..3]; "single cells")]
    #[test_case(&[0..3, 2..2, 0..5]; "nothing")]
    fn cleared(block: &[Range<usize>]) {
        let device = match Cuda::new(&Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/compiled"), 1 << 20) {
            Ok(d) => d,
            Err(e) if std::env::var_os("CUDA_DEVICE_REQUIRED").is_none() => return eprintln!("nothing is checked: {e}"),
            Err(e) => panic!("{e}"),
        };
        for dtype in ["bf16", "f16", "f32", "i32", "i64"] {
            let ty: moonlet::Type = format!("{{a:3, b:4, c:5}} {dtype} ^").parse().unwrap();
            // the axes also in the other order, so that the lines are not always along the last one
            for steps in [[20, 5, 1], [1, 3, 12]] {
                let mut store = Memory { cuda: &device, share: None, places: vec![], free: vec![], unchecked: vec![], wrong: None };
                let buffer = store.put(60, &ty.elem).unwrap();
                let mut view = View::whole(buffer, ty.axes.iter().map(|a| a.name.clone()).zip([3, 4, 5]));
                view.axes.iter_mut().zip(steps).for_each(|(a, step)| a.step = step);
                let mut want = Tensor::new(vec![3, 4, 5], (1..=60).map(f64::from).collect());
                store.write(&view, &want).unwrap();
                store.clear(&view.part(block)).unwrap();
                want.put(&block.iter().map(|r| r.start).collect::<Vec<_>>(), &Tensor::full(block.iter().map(|r| r.len()).collect(), 0.0));
                assert_eq!(store.read(&view).unwrap(), want, "{dtype} {steps:?}");
            }
        }
        assert_eq!(device.allocated(), 0, "memory is left");
    }
}
