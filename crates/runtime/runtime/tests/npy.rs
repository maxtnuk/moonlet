//! Reading and writing `.npy` files.

use moonlet_runtime::npy::{check, read, read_block, write};
use moonlet_runtime::{Format, Tensor};
use std::path::{Path, PathBuf};

fn file(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("npy-{name}"));
    let _ = std::fs::remove_file(&path);
    path
}

/// What `numpy.save` (NumPy 2.5) writes for `numpy.array([[1.0, 2.5]])`.
fn by_numpy() -> Vec<u8> {
    let mut b = b"\x93NUMPY\x01\x00\x76\x00{'descr': '<f8', 'fortran_order': False, 'shape': (1, 2), }".to_vec();
    b.resize(127, b' ');
    b.push(b'\n');
    b.extend([1.0f64, 2.5].iter().flat_map(|x| x.to_le_bytes()));
    b
}

#[test]
fn writes_what_numpy_writes_and_reads_blocks() {
    let (a, b) = (file("a.npy"), file("b.npy"));
    write(&a, &Tensor::new(vec![1, 2], vec![1.0, 2.5]), &Format::f64()).unwrap();
    assert_eq!(std::fs::read(&a).unwrap(), by_numpy());
    assert!(write(&a, &Tensor::full(vec![1], 0.0), &Format::f64()).unwrap_err().to_string().contains("exists"));
    let x = Tensor::new(vec![4, 6], (0..24).map(|x| x as f64).collect());
    write(&b, &x, &Format::f64()).unwrap();
    let block = [1..3, 2..4];
    assert!(read_block(&b, &[4, 6], &block, &Format::f64()).unwrap().same_bits(&x.block(&block)));
    assert!(read(&b, &[4, 6], &Format::f64()).unwrap().same_bits(&x));
    for shape in [vec![], vec![5], vec![2, 0]] {
        let f = file(&format!("{}.npy", shape.len() + 10));
        write(&f, &Tensor::full(shape.clone(), 1.0), &Format::f64()).unwrap();
        assert_eq!(read(&f, &shape, &Format::f64()).unwrap().shape(), shape);
    }
}

#[test]
fn other_files_are_errors() {
    let f = file("c.npy");
    let refused = |bytes: Vec<u8>, why: &str| {
        std::fs::write(&f, bytes).unwrap();
        let e = check(&f, &[1, 2]).unwrap_err().to_string();
        assert!(e.contains("c.npy") && e.contains(why), "{e}");
    };
    let changed = |from: &str, to: &str| {
        let b = by_numpy();
        let at = b.windows(from.len()).position(|w| w == from.as_bytes()).unwrap();
        [&b[..at], to.as_bytes(), &b[at + from.len()..]].concat()
    };
    refused(vec![], "not a .npy file");
    refused(b"hello, this is text".to_vec(), "not a .npy file");
    refused(changed("<f8", ">f8"), "the elements are '>f8'; there are '<f2', '<f4', '<f8', '<i4', '<i8'");
    refused(changed("<f8", "<f4"), "has 144 bytes, its shape needs 136");
    refused(changed("False", "True "), "Fortran");
    refused(changed("(1, 2)", "(2, 1)"), "the shape is [2, 1], the program needs [1, 2]");
    refused(by_numpy()[..140].to_vec(), "has 140 bytes");
}
