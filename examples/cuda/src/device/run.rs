//! Runs an instruction: chooses a kernel, copies what is not where the kernel needs it, and starts it.

use super::call::{count, first, number, takes, whole};
use super::checks::{Check, Numbers};
use super::memory::Memory;
use crate::driver::Arg;
use crate::kernel::{At, Kernel, Loops, Of, Shape, Type, Value};
use crate::CudaError;
use moonlet_runtime::{Buffer, Compute, Reason, Store, View};

/// The GPU starts at most 65535 blocks along the second and the third direction. This is a multiple of 16, so that pieces of values
/// are where the kernels need them.
const GRID: usize = 65520;

impl Memory<'_> {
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

    pub(super) fn compute(&mut self, c: &Compute, x: &[View], y: &[View], lent: &mut Vec<Buffer>) -> Result<(), Reason> {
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
