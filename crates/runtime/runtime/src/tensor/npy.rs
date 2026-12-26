//! Values on disk: NumPy `.npy` files in C order, little-endian.
//!
//! A value is written in the smallest type of NumPy that holds its element type ([`Codec::numpy`](crate::Codec::numpy)): `bf16`, which NumPy does not
//! have, as `<f4`. A file that is read can have any of `<f2`, `<f4`, `<f8`, `<i4` and `<i8`, if every number is one of the element type.

use super::dense::runs;
use super::{Format, NumPy, Tensor};
use crate::{NpyError, NpyReason};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";

/// Checks that a file has the expected shape and can be read, from its header and its length.
pub fn check(path: &Path, shape: &[usize]) -> Result<(), NpyError> {
    named(path, open(path, shape).map(|_| ()))
}

/// Whether a file has an array of the shape `padded`. It is larger than `shape`, and the cells beyond that are padding: an error if one of
/// them in the block `own` is not 0. What a program makes with padding can be read again in this way.
pub fn is_padded(path: &Path, shape: &[usize], padded: &[usize], own: &[Range<usize>], format: &Format) -> Result<bool, NpyError> {
    if self::shape(path)? != padded {
        return Ok(false);
    }
    for k in (0..shape.len()).filter(|k| shape[*k] < padded[*k]) {
        // the added cells of this axis, without those that an axis before it has added
        let added = (0..shape.len()).map(|i| if i == k { shape[i]..padded[i] } else { 0..if i < k { shape[i] } else { padded[i] } });
        let added: Vec<_> = added.zip(own).map(|(a, o)| a.start.max(o.start)..a.end.min(o.end)).collect();
        if added.iter().any(|r| r.start >= r.end) {
            continue;
        }
        if let Some(cell) = read_block(path, padded, &added, format)?.data().iter().find(|x| **x != 0.0) {
            return named(path, Err(NpyReason::Padding { cell: *cell, axis: k, size: shape[k], padded: padded[k] }));
        }
    }
    Ok(true)
}

/// The shape that a file says it has.
pub fn shape(path: &Path) -> Result<Vec<usize>, NpyError> {
    named(path, header(path).map(|(_, shape)| shape))
}

/// Reads one block of an array of the given shape. Only the cells of the block are read, and those between
/// them if that is faster, unless all cells share a scale. An
/// error if a number is not one of the element type: it would have to be rounded, and only `convert` does that.
pub fn read_block(path: &Path, shape: &[usize], block: &[Range<usize>], format: &Format) -> Result<Tensor, NpyError> {
    let cells = |block: &[Range<usize>]| -> Result<Tensor, NpyReason> {
        let File { mut file, start, kind } = open(path, shape)?;
        let stored = kind.format();
        let (len, starts) = runs(shape, block);
        let size = stored.size(&[1]);
        let mut bytes = vec![0; len * size * starts.len()];
        if len > 0 {
            let starts: Vec<_> = starts.iter().map(|s| start + (s * size) as u64).collect();
            read_runs(&mut file, &starts, len * size, &mut bytes)?;
        }
        let x = stored.decode(&bytes, &block.iter().map(|r| r.len()).collect::<Vec<_>>())?;
        // whole numbers of 64 bits that a double does not have
        if kind == NumPy::I8 {
            stored.check(&x)?;
        }
        format.check(&x).map_err(|cell| NpyReason::NotRounded {
            cell,
            stored: kind,
            // the type in files can have more numbers than the element type
            numpy: Some(format.numpy()).filter(|k| k.format().name() == format.name()),
        })?;
        Ok(x)
    };
    let read = || match format.has_single_scale() {
        true => cells(&all(shape)).map(|x| x.block(block)),
        false => cells(block),
    };
    named(path, read())
}

/// Runs with at most this many bytes between them are read together. Up to about 6 KiB, reading the bytes between and dropping
/// them took less time than another call to the system.
const GAP: u64 = 4 << 10;
/// The most bytes that are read together, and so the most memory that this takes besides the block. More was not faster.
const WINDOW: usize = 64 << 10;

/// Reads runs of `len` bytes into `out`, one after the other. `starts` says where they are in the file, in ascending order. Nothing
/// after the last run is read, so a file that has all runs is long enough.
fn read_runs(file: &mut (impl Read + Seek), mut starts: &[u64], len: usize, mut out: &mut [u8]) -> io::Result<()> {
    let mut window = vec![];
    while let [first, ..] = *starts {
        let end = |s: u64| (s - first) as usize + len;
        let near = starts.windows(2).take_while(|s| s[1] - s[0] <= len as u64 + GAP && end(s[1]) <= WINDOW).count();
        let (together, rest) = starts.split_at(near + 1);
        let (to, more) = out.split_at_mut(together.len() * len);
        file.seek(SeekFrom::Start(first))?;
        if near == 0 {
            file.read_exact(to)?;
        } else {
            window.resize(end(together[near]), 0);
            file.read_exact(&mut window)?;
            for (s, run) in together.iter().zip(to.chunks_exact_mut(len)) {
                run.copy_from_slice(&window[end(*s) - len..end(*s)]);
            }
        }
        (starts, out) = (rest, more);
    }
    Ok(())
}

fn all(shape: &[usize]) -> Vec<Range<usize>> {
    shape.iter().map(|n| 0..*n).collect()
}

/// Reads a whole array of the given shape.
pub fn read(path: &Path, shape: &[usize], format: &Format) -> Result<Tensor, NpyError> {
    read_block(path, shape, &all(shape), format)
}

/// Writes a new file. An existing one is not overwritten. An error if a number is not one of the element type.
pub fn write(path: &Path, x: &Tensor, format: &Format) -> Result<(), NpyError> {
    let data = named(path, format.check(x).and_then(|_| format.numpy().format().encode(x)))?;
    // a Python tuple: (8, 4), but (8,) with one element
    let sizes: Vec<_> = x.shape().iter().map(|n| n.to_string()).collect();
    let comma = if sizes.len() == 1 { "," } else { "" };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': ({}{comma}), }}", format.numpy().descr(), sizes.join(", "));
    // the data starts at a multiple of 64 bytes, and the header ends in a newline
    header.push_str(&" ".repeat(63 - (MAGIC.len() + 4 + header.len()) % 64));
    header.push('\n');
    let mut bytes = [MAGIC, &[1, 0], &(header.len() as u16).to_le_bytes(), header.as_bytes()].concat();
    bytes.extend(data);
    named(path, std::fs::File::create_new(path).and_then(|mut f| f.write_all(&bytes)))
}

fn named<T>(path: &Path, r: Result<T, impl Into<NpyReason>>) -> Result<T, NpyError> {
    r.map_err(|e| NpyError { file: path.to_path_buf(), reason: e.into() })
}

/// An open file, where its data starts, and what the elements are.
struct File {
    file: std::fs::File,
    start: u64,
    kind: NumPy,
}

/// The file, and the shape that it says it has.
fn header(path: &Path) -> Result<(File, Vec<usize>), NpyReason> {
    let mut file = std::fs::File::open(path)?;
    let mut bytes = |n: usize| -> Result<Vec<u8>, NpyReason> {
        let mut b = vec![0; n];
        file.read_exact(&mut b).map_err(|_| NpyReason::NotNpy)?;
        Ok(b)
    };
    let head = bytes(8)?;
    if !head.starts_with(MAGIC) {
        return Err(NpyReason::NotNpy);
    }
    let (size, len) = match head[6] {
        1 => (2, u16::from_le_bytes(bytes(2)?.try_into().expect("2 bytes")) as usize),
        2 | 3 => (4, u32::from_le_bytes(bytes(4)?.try_into().expect("4 bytes")) as usize),
        version => return Err(NpyReason::Version { version }),
    };
    if len > 1 << 20 {
        return Err(NpyReason::LongHeader);
    }
    let header = String::from_utf8_lossy(&bytes(len)?).into_owned();
    let (kind, found) = array(&header)?;
    Ok((File { file, start: (8 + size + len) as u64, kind }, found))
}

fn open(path: &Path, shape: &[usize]) -> Result<File, NpyReason> {
    let (File { file, start, kind }, found) = header(path)?;
    if found != shape {
        return Err(NpyReason::Shape { found, expected: shape.to_vec() });
    }
    let cells = shape.iter().try_fold(kind.format().size(&[1]) as u64, |n, s| n.checked_mul(*s as u64)).ok_or(NpyReason::TooLarge)?;
    let length = file.metadata()?.len();
    if length != start + cells {
        return Err(NpyReason::Length { found: length, expected: start + cells });
    }
    Ok(File { file, start, kind })
}

/// The elements and the shape in a header such as `{'descr': '<f8', 'fortran_order': False, 'shape': (8, 4), }`.
fn array(header: &str) -> Result<(NumPy, Vec<usize>), NpyReason> {
    let field = |key| {
        let at = header.split_once(&format!("'{key}':")).map(|(_, rest)| rest.trim_start());
        at.ok_or(NpyReason::NoField { key })
    };
    let descr = field("descr")?;
    let kind = NumPy::ALL.into_iter().find(|k| descr.starts_with(&format!("'{}'", k.descr()))).ok_or_else(|| NpyReason::Elements { found: descr.split(',').next().unwrap_or(descr).to_string() })?;
    if !field("fortran_order")?.starts_with("False") {
        return Err(NpyReason::Fortran);
    }
    let sizes = field("shape")?.strip_prefix('(').and_then(|s| s.split_once(')')).ok_or(NpyReason::NoShape)?.0;
    let sizes = sizes.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| NpyReason::Size { text: s.to_string() }));
    Ok((kind, sizes.collect::<Result<_, _>>()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use test_case::test_case;

    /// Counts the reads, and has the size of the largest one.
    struct Counted {
        file: Cursor<Vec<u8>>,
        reads: usize,
        most: usize,
    }

    impl Read for Counted {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            (self.reads, self.most) = (self.reads + 1, self.most.max(b.len()));
            self.file.read(b)
        }
    }

    impl Seek for Counted {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.file.seek(to)
        }
    }

    const GAP: usize = super::GAP as usize;

    fn file(bytes: usize) -> Vec<u8> {
        (0..bytes).map(|i| (i * 31 + i / 251) as u8).collect()
    }

    /// `n` runs of `len` bytes with `gap` bytes between them, 5 bytes after the start, in a file that ends with the last one.
    #[test_case(8, 8, 100 => (1, 1592); "near ones in one read")]
    #[test_case(8, 0, 3 => (1, 24); "nothing between them")]
    #[test_case(8, GAP, 3 => (1, 3 * 8 + 2 * GAP); "as far apart as allowed")]
    #[test_case(8, GAP + 1, 3 => (3, 8); "too far apart")]
    #[test_case(WINDOW / 2, 0, 5 => (3, WINDOW); "the window is full")]
    #[test_case(WINDOW / 2, 1, 3 => (3, WINDOW / 2); "two do not fit into the window")]
    #[test_case(2 * WINDOW, 8, 2 => (2, 2 * WINDOW); "longer than the window")]
    #[test_case(8, 8, 1 => (1, 8); "a single one")]
    fn runs_that_are_near_are_read_together(len: usize, gap: usize, n: usize) -> (usize, usize) {
        let starts: Vec<_> = (0..n).map(|k| 5 + k * (len + gap)).collect();
        let bytes = file(starts[n - 1] + len);
        let want: Vec<u8> = starts.iter().flat_map(|s| &bytes[*s..s + len]).copied().collect();
        let (mut f, mut out) = (Counted { file: Cursor::new(bytes), reads: 0, most: 0 }, vec![0; n * len]);
        read_runs(&mut f, &starts.iter().map(|s| *s as u64).collect::<Vec<_>>(), len, &mut out).unwrap();
        assert!(out == want);
        (f.reads, f.most)
    }

    /// Near and far runs in turns, and a file that ends anywhere: the bytes and the error are those of reading every run by itself.
    #[test]
    fn a_file_that_ends_too_early() {
        let starts = [3, 20, 21 + 8, 40 + GAP as u64, 60 + GAP as u64, 90 + 3 * GAP as u64];
        let whole = file(98 + 3 * GAP);
        for end in (0..120).chain(GAP..GAP + 120).chain(3 * GAP..whole.len() + 1) {
            let mut f = Cursor::new(&whole[..end]);
            let (mut alone, mut together) = ([0; 48], [0; 48]);
            let want = starts.iter().zip(alone.as_chunks_mut::<8>().0).try_for_each(|(s, run)| f.seek(SeekFrom::Start(*s)).and_then(|_| f.read_exact(run)));
            let found = read_runs(&mut f, &starts, 8, &mut together);
            let said = |r: &io::Result<()>| r.as_ref().map_err(|e| (e.kind(), e.to_string())).copied();
            assert_eq!(said(&found), said(&want), "{end}");
            assert!(found.is_err() || together == alone, "{end}");
        }
    }
}
