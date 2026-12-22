//! Values on disk: NumPy `.npy` files with little-endian `f64` in C order. Everything else is an error.

use crate::tensor::runs;
use crate::Tensor;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";

/// Checks that a file has the expected shape, from its header and its length.
pub fn check(path: &Path, shape: &[usize]) -> Result<(), String> {
    named(path, open(path, shape).map(|_| ()))
}

/// Reads one block of an array of the given shape. Only the cells of the block are read.
pub fn read_block(path: &Path, shape: &[usize], block: &[Range<usize>]) -> Result<Tensor, String> {
    let read = || {
        let (mut file, start) = open(path, shape)?;
        let (len, starts) = runs(shape, block);
        let mut bytes = vec![0; len * 8];
        let mut data = Vec::with_capacity(len * starts.len());
        for s in starts {
            file.seek(SeekFrom::Start(start + s as u64 * 8)).and_then(|_| file.read_exact(&mut bytes)).map_err(|e| e.to_string())?;
            data.extend(from_bytes(&bytes));
        }
        Ok(Tensor::new(block.iter().map(|r| r.len()).collect(), data))
    };
    named(path, read())
}

/// Reads a whole array of the given shape.
pub fn read(path: &Path, shape: &[usize]) -> Result<Tensor, String> {
    read_block(path, shape, &shape.iter().map(|n| 0..*n).collect::<Vec<_>>())
}

/// Writes a new file. An existing one is not overwritten.
pub fn write(path: &Path, x: &Tensor) -> Result<(), String> {
    // a Python tuple: (8, 4), but (8,) with one element
    let sizes: Vec<_> = x.shape().iter().map(|n| n.to_string()).collect();
    let comma = if sizes.len() == 1 { "," } else { "" };
    let mut header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({}{comma}), }}", sizes.join(", "));
    // the data starts at a multiple of 64 bytes, and the header ends in a newline
    header.push_str(&" ".repeat(63 - (MAGIC.len() + 4 + header.len()) % 64));
    header.push('\n');
    let mut bytes = [MAGIC, &[1, 0], &(header.len() as u16).to_le_bytes(), header.as_bytes()].concat();
    bytes.extend(to_bytes(x.data()));
    named(path, File::create_new(path).and_then(|mut f| f.write_all(&bytes)).map_err(|e| e.to_string()))
}

/// Little-endian bytes of the cells.
pub fn to_bytes(data: &[f64]) -> impl Iterator<Item = u8> {
    data.iter().flat_map(|x| x.to_le_bytes())
}

/// The cells of little-endian bytes. An incomplete last cell is dropped.
pub fn from_bytes(bytes: &[u8]) -> impl Iterator<Item = f64> {
    bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
}

fn named<T>(path: &Path, r: Result<T, String>) -> Result<T, String> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}

/// The file, and where its data starts.
fn open(path: &Path, shape: &[usize]) -> Result<(File, u64), String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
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
    let found = shape_of(&header)?;
    if found != shape {
        return Err(format!("the shape is {found:?}, the program needs {shape:?}"));
    }
    let start = (8 + size + len) as u64;
    let cells = shape.iter().try_fold(8u64, |n, s| n.checked_mul(*s as u64)).ok_or("too large")?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    if length != start + cells {
        return Err(format!("the file has {length} bytes, its shape needs {}", start + cells));
    }
    Ok((file, start))
}

/// The shape in a header such as `{'descr': '<f8', 'fortran_order': False, 'shape': (8, 4), }`.
fn shape_of(header: &str) -> Result<Vec<usize>, String> {
    let field = |key: &str| {
        let at = header.split_once(&format!("'{key}':")).map(|(_, rest)| rest.trim_start());
        at.ok_or_else(|| format!("the header has no '{key}'"))
    };
    let kind = field("descr")?;
    if !kind.starts_with("'<f8'") {
        return Err(format!("the elements are {}, only little-endian f64 ('<f8') is supported", kind.split(',').next().unwrap_or(kind)));
    }
    if !field("fortran_order")?.starts_with("False") {
        return Err("the array is stored in Fortran order; save it with numpy.ascontiguousarray(…)".to_string());
    }
    let sizes = field("shape")?.strip_prefix('(').and_then(|s| s.split_once(')')).ok_or("the header has no shape")?.0;
    let sizes = sizes.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| format!("not a size: '{s}'")));
    sizes.collect()
}
