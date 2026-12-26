//! The memory for one run: buffers, copies, and the way in and out.

use super::checks::Check;
use super::pieces::Pieces;
use super::Cuda;
use crate::driver::{Block, DriverError};
use crate::kernel::Kernel;
use crate::CudaError;
use moonlet::Elem;
use moonlet_runtime::{Buffer, Codec, Compute, Device, Reason, Share, Store, Tensor, View};

pub(super) struct Memory<'a> {
    pub(super) cuda: &'a Cuda,
    /// What the topology gives this device, if it says so.
    share: Option<Share<'a>>,
    /// `None` if nobody needs the buffer any more.
    places: Vec<Option<Place>>,
    /// Memory that nobody needs now. Everything goes through one stream, so the next owner cannot come too early.
    free: Vec<Block>,
    /// Values that nobody has looked at yet: copies of numbers of rows, and what kernels say about their results.
    pub(super) unchecked: Vec<(Check, View)>,
    /// Where the kernel that runs now writes that the type of the result does not have what comes out.
    pub(super) wrong: Option<Buffer>,
}

pub(super) struct Place {
    pub(super) block: Block,
    pub(super) elem: Elem,
    pub(super) cell: usize,
}

/// Room is given out in steps, so that values of nearly the same size can take the same.
fn rounded(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(if bytes < 1 << 20 { 4 << 10 } else { 1 << 20 })
}

impl<'a> Memory<'a> {
    pub(super) fn new(cuda: &'a Cuda, share: Option<Share<'a>>) -> Memory<'a> {
        Memory { cuda, share, places: vec![], free: vec![], unchecked: vec![], wrong: None }
    }

    pub(super) fn place(&self, buffer: Buffer) -> Result<&Place, Reason> {
        Ok(self.places.get(buffer.0 as usize).and_then(Option::as_ref).ok_or_else(|| format!("nothing is in the buffer {}", buffer.0))?)
    }

    /// Memory for so many bytes. With the free places, the device never takes more of the GPU than the limit and what the topology says.
    fn block(&mut self, bytes: usize) -> Result<Block, Reason> {
        let size = rounded(bytes);
        // the smallest free place that is large enough, but not one that would be wasted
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
                self.share.map_or(Ok(()), |s| s.check_fits(used as u64, size as u64))?;
                Err(if used + size > limit { CudaError::Limit { size, used, limit } } else { CudaError::Full { size, used } }.into())
            }
            other => Ok(other.map_err(CudaError::from)?),
        }
    }

    pub(super) fn put(&mut self, cells: usize, elem: &Elem) -> Result<Buffer, Reason> {
        let cell = elem.dtype.bytes(1) as usize;
        let block = self.block(cells * cell)?;
        self.places.push(Some(Place { block, elem: elem.clone(), cell }));
        Ok(Buffer(self.places.len() as u32 - 1))
    }

    /// Reads and writes cells of this type. No type of this device has an axis along which cells share a scale.
    fn codec(&self, elem: &Elem) -> Result<&dyn Codec, Reason> {
        Ok(self.cuda.codec(&*elem.dtype)?)
    }

    /// Room for the cells of `v`, next to each other.
    pub(super) fn dense(&mut self, v: &View) -> Result<View, Reason> {
        let elem = self.place(v.buffer)?.elem.clone();
        Ok(View::whole(self.put(v.cells(), &elem)?, v.axes.iter().map(|a| (a.name.clone(), a.size))))
    }
}

impl Store for Memory<'_> {
    fn allocate(&mut self, cells: usize, ty: &moonlet::Type) -> Result<Buffer, Reason> {
        self.put(cells, &ty.elem)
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
        let Pieces { width, rows, starts } = Pieces::new(from, to);
        let (n, x, y) = rows;
        for (p, q) in starts {
            self.cuda.gpu.copy((&a.block, p * cell, x * cell), (&b.block, q * cell, y * cell), width * cell, n)?;
        }
        Ok(())
    }

    /// All bytes of 0 are 0 in every type of this device.
    fn clear(&mut self, to: &View) -> Result<(), Reason> {
        let Place { block, cell, .. } = self.place(to.buffer)?;
        let Pieces { width, rows: (n, step, _), starts } = Pieces::new(to, to);
        for (p, _) in starts {
            self.cuda.gpu.clear(block, p * cell, step * cell, width * cell, n)?;
        }
        Ok(())
    }

    /// The operands whose place the result can take. A kernel in this folder never reads again what it has written: it has the cells of a line in
    /// registers, or did not write them yet.
    fn reusable_inputs(&self, c: &Compute) -> Vec<usize> {
        let all: Vec<&Kernel> = self.cuda.fitting(c).into_iter().map(|k| &self.cuda.kernels[k]).collect();
        (0..c.inputs.len()).filter(|k| all.iter().all(|kernel| kernel.over.contains(k))).collect()
    }

    /// `run` looks at the steps itself and copies only what the kernel cannot use.
    fn supports_strided(&self, _: &Compute) -> bool {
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
    use std::path::Path;
    use test_case::test_case;

    /// Only the cells of `block` become 0, in every type and wherever they are. Like the tests in `tests`, it needs a GPU and the compiled kernels.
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
                let mut store = Memory::new(&device, None);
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
