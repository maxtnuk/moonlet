//! Values on disk: NumPy `.npy` files in C order, little-endian.
//!
//! A value is written in the smallest type of NumPy that holds its element type ([`Codec::numpy`](crate::Codec::numpy)): `bf16`, which NumPy does not
//! have, as `<f4`. A file that is read can have any of `<f2`, `<f4`, `<f8`, `<i4` and `<i8`, if every number is one of the element type.

use crate::tensor::runs;
use crate::{Format, NumPy, Tensor};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";

/// Checks that a file has the expected shape and can be read, from its header and its length.
pub fn check(path: &Path, shape: &[usize]) -> Result<(), String> {
    named(path, open(path, shape).map(|_| ()))
}

/// Reads one block of an array of the given shape. Only the cells of the block are read, unless all cells share a scale. An
/// error if a number is not one of the element type: it would have to be rounded, and only `convert` does that.
pub fn read_block(path: &Path, shape: &[usize], block: &[Range<usize>], format: &Format) -> Result<Tensor, String> {
    let cells = |block: &[Range<usize>]| {
        let File { mut file, start, kind } = open(path, shape)?;
        let stored = kind.format();
        let (len, starts) = runs(shape, block);
        let size = stored.size(&[1]);
        let mut bytes = vec![0; len * size * starts.len()];
        if len > 0 {
            for (s, run) in starts.iter().zip(bytes.chunks_exact_mut(len * size)) {
                file.seek(SeekFrom::Start(start + (s * size) as u64)).and_then(|_| file.read_exact(run)).map_err(|e| e.to_string())?;
            }
        }
        let x = stored.decode(&bytes, &block.iter().map(|r| r.len()).collect::<Vec<_>>())?;
        // whole numbers of 64 bits that a double does not have
        if kind == NumPy::I8 {
            stored.check(&x)?;
        }
        format.check(&x).map_err(|e| format!("{e}; round the values before they are saved"))?;
        Ok(x)
    };
    let read = || match format.whole_scale() {
        true => cells(&all(shape)).map(|x| x.block(block)),
        false => cells(block),
    };
    named(path, read())
}

fn all(shape: &[usize]) -> Vec<Range<usize>> {
    shape.iter().map(|n| 0..*n).collect()
}

/// Reads a whole array of the given shape.
pub fn read(path: &Path, shape: &[usize], format: &Format) -> Result<Tensor, String> {
    read_block(path, shape, &all(shape), format)
}

/// Writes a new file. An existing one is not overwritten. An error if a number is not one of the element type.
pub fn write(path: &Path, x: &Tensor, format: &Format) -> Result<(), String> {
    let data = named(path, format.check(x).and_then(|_| format.numpy().format().encode(x)).map_err(|e| e.to_string()))?;
    // a Python tuple: (8, 4), but (8,) with one element
    let sizes: Vec<_> = x.shape().iter().map(|n| n.to_string()).collect();
    let comma = if sizes.len() == 1 { "," } else { "" };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': ({}{comma}), }}", format.numpy().descr(), sizes.join(", "));
    // the data starts at a multiple of 64 bytes, and the header ends in a newline
    header.push_str(&" ".repeat(63 - (MAGIC.len() + 4 + header.len()) % 64));
    header.push('\n');
    let mut bytes = [MAGIC, &[1, 0], &(header.len() as u16).to_le_bytes(), header.as_bytes()].concat();
    bytes.extend(data);
    named(path, std::fs::File::create_new(path).and_then(|mut f| f.write_all(&bytes)).map_err(|e| e.to_string()))
}

fn named<T>(path: &Path, r: Result<T, String>) -> Result<T, String> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}

/// An open file, where its data starts, and what the elements are.
struct File {
    file: std::fs::File,
    start: u64,
    kind: NumPy,
}

fn open(path: &Path, shape: &[usize]) -> Result<File, String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = |n: usize| -> Result<Vec<u8>, String> {
        let mut b = vec![0; n];
        file.read_exact(&mut b).map_err(|_| "not a .npy file".to_string())?;
        Ok(b)
    };
    let head = bytes(8)?;
    if !head.starts_with(MAGIC) {
        return Err("not a .npy file".to_string());
    }
    let (size, len) = match head[6] {
        1 => (2, u16::from_le_bytes(bytes(2)?.try_into().expect("2 bytes")) as usize),
        2 | 3 => (4, u32::from_le_bytes(bytes(4)?.try_into().expect("4 bytes")) as usize),
        v => return Err(format!("version {v} of the .npy format is not supported")),
    };
    if len > 1 << 20 {
        return Err("the header is too long".to_string());
    }
    let header = String::from_utf8_lossy(&bytes(len)?).into_owned();
    let (kind, found) = array(&header)?;
    if found != shape {
        return Err(format!("the shape is {found:?}, the program needs {shape:?}"));
    }
    let start = (8 + size + len) as u64;
    let cells = shape.iter().try_fold(kind.format().size(&[1]) as u64, |n, s| n.checked_mul(*s as u64)).ok_or("too large")?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    if length != start + cells {
        return Err(format!("the file has {length} bytes, its shape needs {}", start + cells));
    }
    Ok(File { file, start, kind })
}

/// The elements and the shape in a header such as `{'descr': '<f8', 'fortran_order': False, 'shape': (8, 4), }`.
fn array(header: &str) -> Result<(NumPy, Vec<usize>), String> {
    let field = |key: &str| {
        let at = header.split_once(&format!("'{key}':")).map(|(_, rest)| rest.trim_start());
        at.ok_or_else(|| format!("the header has no '{key}'"))
    };
    let descr = field("descr")?;
    let kind = NumPy::ALL.into_iter().find(|k| descr.starts_with(&format!("'{}'", k.descr()))).ok_or_else(|| {
        let known: Vec<_> = NumPy::ALL.iter().map(|k| format!("'{}'", k.descr())).collect();
        format!("the elements are {}; there are {}", descr.split(',').next().unwrap_or(descr), known.join(", "))
    })?;
    if !field("fortran_order")?.starts_with("False") {
        return Err("the array is stored in Fortran order; save it with numpy.ascontiguousarray(…)".to_string());
    }
    let sizes = field("shape")?.strip_prefix('(').and_then(|s| s.split_once(')')).ok_or("the header has no shape")?.0;
    let sizes = sizes.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| format!("not a size: '{s}'")));
    Ok((kind, sizes.collect::<Result<_, _>>()?))
}
