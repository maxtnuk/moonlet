//! An element type that this crate does not have: its cells share a scale.

use moonlet::dtype::Precision;
use moonlet::ops::Instructions;
use moonlet::{ops, DType, InstrRef, ReduceOp};
use moonlet_runtime::{npy, Backend, Call, Codec, CodecError, Format, Kernels, Ready, Reason, Tensor, Transport, Unsupported};
use moonlet_split::DeviceProgram;
use std::path::Path;
use test_case::test_case;

/// Two neighbours share the scale of the larger one: whole numbers from −7 to 7 times a power of two.
struct Pairs;

impl DType for Pairs {
    fn name(&self) -> &str {
        "pairs4"
    }
    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 * 3
    }
    fn block_size(&self) -> usize {
        2
    }
    fn supports_addition(&self) -> bool {
        false
    }
    fn precision(&self) -> Precision {
        Precision::Digits(3)
    }
}

impl Codec for Pairs {
    fn encode(&self, x: &Tensor, along: Option<usize>) -> Result<Vec<u8>, CodecError> {
        assert_eq!(along, Some(x.shape().len() - 1), "the pairs are neighbours in memory");
        let pair = |p: &[f64]| {
            let largest = p[0].abs().max(p[1].abs());
            let e = (-20..20).find(|e| largest <= 7.0 * 2f64.powi(*e)).ok_or_else(|| CodecError::Other("too large".to_string()))?;
            Ok([e as i8, (p[0] / 2f64.powi(e)).round_ties_even() as i8, (p[1] / 2f64.powi(e)).round_ties_even() as i8].map(|b| b as u8))
        };
        Ok(x.data().chunks(2).map(pair).collect::<Result<Vec<_>, CodecError>>()?.concat())
    }
    fn decode(&self, bytes: &[u8], shape: &[usize], _: Option<usize>) -> Result<Tensor, CodecError> {
        let cells = bytes.chunks(3).flat_map(|b| [b[1], b[2]].map(|m| m as i8 as f64 * 2f64.powi(b[0] as i8 as i32)));
        Ok(Tensor::new(shape.to_vec(), cells.collect()))
    }
}

const TEXT: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:2, h:4} f64 ^
  chip:e1: convert x[t, h] → y : {t:2, h:4} pairs4(h) ^  after(chip:ld1)
  return y
";

/// For a program of one device.
struct Nobody;

impl Transport for Nobody {
    fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
        unreachable!()
    }
    fn recv(&mut self, _: &Call, _: &[usize]) -> Result<Tensor, Reason> {
        unreachable!()
    }
    fn stop(&mut self, _: &str) {}
}

#[test]
fn a_type_with_shared_scales_can_be_added() {
    let mut known = Instructions::standard();
    known.dtypes_mut().add(Pairs).unwrap();
    let files = moonlet_split::split_with(TEXT, &known).unwrap();
    let p = DeviceProgram::parse_with("p0.prog", &files["p0.prog"], &known).unwrap();
    let inputs = Path::new(env!("CARGO_TARGET_TMPDIR")).join("codec");
    let _ = std::fs::remove_dir_all(&inputs);
    std::fs::create_dir(&inputs).unwrap();
    npy::write(&inputs.join("x.npy"), &Tensor::new(vec![2, 4], vec![1.0, 7.0, 0.3, 100.0, 0.0, 0.0, -3.0, 2.6]), &Format::f64()).unwrap();

    let mut backend = Kernels::new("test");
    backend.add_fn(ops::find("convert").unwrap(), |_, x| Ok(vec![x[0].clone()])).unwrap();
    let e = Ready::new(&p, 0, &backend, &inputs).err().unwrap();
    assert!(e.to_string().contains("chip:e1: convert: there is no codec for the element type `pairs4`; a device program can add it"), "{e}");
    backend.add_codec(Pairs, Pairs).unwrap();
    assert_eq!(backend.add_codec(Pairs, Pairs), Err(CodecError::Twice { dtype: "pairs4".to_string() }));
    let y = Ready::new(&p, 0, &backend, &inputs).unwrap().run(&mut Nobody).unwrap().remove(0);
    // 0.3 is lost next to 100, which becomes 6 · 16; 2.6 is between 2.5 and 3
    assert_eq!(y.data(), [1.0, 7.0, 0.0, 96.0, 0.0, 0.0, -3.0, 2.5]);

    // its bytes, and a file with what every reader of NumPy knows
    let ty = p.type_of(&"y".parse().unwrap()).unwrap();
    let format = Format::new(ty, backend.codec(&*ty.elem.dtype).unwrap());
    let bytes = format.encode(&y).unwrap();
    assert_eq!((bytes.len(), format.size(&[2, 4])), (12, 12));
    assert!(format.decode(&bytes, &[2, 4]).unwrap().same_bits(&y));
    npy::write(&inputs.join("y.npy"), &y, &format).unwrap();
    assert!(npy::read(&inputs.join("y.npy"), &[2, 4], &Format::f64()).unwrap().same_bits(&y));
    assert!(npy::read(&inputs.join("y.npy"), &[2, 4], &format).unwrap().same_bits(&y));
    assert!(npy::read(&inputs.join("x.npy"), &[2, 4], &format).unwrap_err().to_string().contains("the cell [0, 2] is 0.3, which `pairs4` cannot hold"));
}

/// Powers of two from 1/8 to 16, so without a 0.
struct Powers;

impl DType for Powers {
    fn name(&self) -> &str {
        "powers"
    }
    fn bytes(&self, cells: u64) -> u64 {
        cells
    }
    fn supports_addition(&self) -> bool {
        false
    }
    fn precision(&self) -> Precision {
        Precision::Digits(1)
    }
}

impl Codec for Powers {
    fn encode(&self, x: &Tensor, _: Option<usize>) -> Result<Vec<u8>, CodecError> {
        Ok(x.data().iter().map(|x| x.log2().round().clamp(-3.0, 4.0) as i8 as u8).collect())
    }
    fn decode(&self, bytes: &[u8], shape: &[usize], _: Option<usize>) -> Result<Tensor, CodecError> {
        Ok(Tensor::new(shape.to_vec(), bytes.iter().map(|b| 2f64.powi(*b as i8 as i32)).collect()))
    }
}

/// Without the check, the padded cells of `powers` would be 1/8, and a later sum would add them.
#[test_case("powers", false => ""; "nothing is padded")]
#[test_case("powers", true => "chip:pd1: pad: `x` is padded with 0, which `powers` cannot hold"; "a type without 0")]
#[test_case("pairs4(h)", true => ""; "a type whose cells share a scale")]
fn a_type_with_padding_needs_a_0(dtype: &str, padded: bool) -> String {
    let mut known = Instructions::standard();
    known.dtypes_mut().add(Powers).unwrap();
    known.dtypes_mut().add(Pairs).unwrap();
    let load = format!("  chip:ld1: load w ← ext → w : {{h:2}} {dtype} ^\n");
    let pad = format!("  chip:pd1: pad w axis=h 2→4 → x : {{h:2▹4}} {dtype} ^  after(chip:ld1)\n");
    let lines = if padded { format!("{load}{pad}  return x\n") } else { format!("{load}  return w\n") };
    let files = moonlet_split::split_with(&format!("{}program\n{lines}", TEXT.split_once("program\n").unwrap().0), &known).unwrap();
    let p = DeviceProgram::parse_with("p0.prog", &files["p0.prog"], &known).unwrap();
    let mut backend = Kernels::new("test");
    backend.add_fn(ops::find("pad").unwrap(), |_, x| Ok(vec![x[0].clone()])).unwrap();
    backend.add_codec(Powers, Powers).unwrap();
    backend.add_codec(Pairs, Pairs).unwrap();
    Unsupported::of(&p, 0, &backend).iter().map(|u| u.to_string()).collect()
}

/// The transport has only `send` and `recv`. The implementation of `all_reduce` that it gets has to round the sum.
#[test]
fn the_sum_of_a_group_is_rounded() {
    struct Other(Vec<f64>);
    impl Transport for Other {
        fn send(&mut self, _: &Call, x: &Tensor) -> Result<(), Reason> {
            self.0.extend(x.data());
            Ok(())
        }
        fn recv(&mut self, _: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
            Ok(Tensor::full(shape.to_vec(), 2f64.powi(-24)))
        }
        fn stop(&mut self, _: &str) {}
    }
    let id: InstrRef = InstrRef { section: None, binary: moonlet::BinaryName::new("nvswitch").unwrap(), id: moonlet::InstrId { name: moonlet::Name::new("ar1").unwrap(), layer: None } };
    let mut net = Other(vec![]);
    let call = Call { id: &id, group: &[0, 1], device: 0, format: Format::standard("f32") };
    let sum = net.all_reduce(&call, ReduceOp::Sum, &Tensor::full(vec![1], 1.0)).unwrap();
    assert_eq!((sum.data(), &net.0[..]), (&[1.0][..], &[1.0][..]), "half of the last digit goes to the even neighbour");
}

/// Rounding writes only if a number changes, and then not into the cells that another value shares.
#[test]
fn a_rounded_value_keeps_its_cells() {
    let format = Format::standard("f32");
    let x = Tensor::new(vec![3], vec![0.5, -0.0, 0.1]);
    let y = format.round(x.clone()).unwrap();
    assert_eq!((x.data()[2], y.data()), (0.1, &[0.5, -0.0, 0.1f32 as f64][..]));
    assert!(y.data()[1].is_sign_negative());
    assert!(std::ptr::eq(format.round(y.clone()).unwrap().data(), y.data()));
    // the first number that is wrong is named, also after one that changed
    let e = Format::standard("i32").round(Tensor::new(vec![2, 2], vec![-0.0, 2.0, 0.5, 0.25])).unwrap_err();
    assert_eq!(e.to_string(), "the cell [1, 0] is 0.5, which `i32` cannot hold");
}
