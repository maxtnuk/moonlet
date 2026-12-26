//! Compares the axis rules of a definition with what is computed.

use crate::store::Stored;
use crate::{block, whole_shape, Compute, Device, Error, PlaceError, RuleError, Tensor};
use moonlet::verify::{self, Expected, State};
use moonlet::ops::Kind;
use moonlet::dtype::Precision;
use moonlet::{dtype, BinaryName, Digit, InstrId, InstrRef, Name, Op, Placement, Size, Type, Value};
use moonlet_split::{Machine, MachineError};

/// One way to split the inputs that was tried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tried {
    /// The axis that was split, in all inputs that have it.
    pub axis: Name,
    pub devices: usize,
    /// The size to which the axis was padded, in all inputs that have it.
    pub padded: Option<usize>,
    /// Why the rules do not allow the split. Then nothing was computed, and nothing says whether it would be right. `None` if the pieces together are
    /// the undivided result, as the rules say.
    pub refused: Option<String>,
}

/// Tests the rules of an instruction: splits every axis of the inputs over devices, computes each piece alone, puts the results
/// together as the rules say, and compares with the undivided result.
///
/// `op` is written for undivided inputs, such as `sort x[tok, hidden] over=hidden`, and `inputs` are the type and value of every
/// operand. An axis is split over every number of devices up to its size. If that does not divide the size, the axis is padded with
/// 0, as a compiler would do, and one number more is tried. The result must then be the undivided one with 0 in the padded cells,
/// which is what every [`Backend`](crate::Backend) must do. Small random values are normally enough to
/// find a wrong rule, but they do not prove a right one. Numbers may differ by 10⁻⁹ (of their size, if they are above 1),
/// because sums are added in another order. A [`Device`] with memory of its own rounds to the element type of the result, so there it is
/// more: 8·10⁻⁵ for `f32`. Give such a device inputs of a type that it has.
///
/// If the definition says `linear`, those operands are taken apart into sums of two values as well, one on each of two devices. The two
/// results must add up to the undivided one. The list that is returned does not have these.
///
/// An error if the results differ, or if the backend fails. Not tried are padding with another value than 0, and two axes split at
/// once.
///
/// ```
/// use moonlet_runtime::{check_rules, Kernels, Tensor};
///
/// let mut backend = Kernels::new("test");
/// let def: moonlet::OpDef = "negate x{*} → {*}".parse().unwrap();
/// moonlet::ops::register(def.clone()).unwrap();
/// backend.add_fn(def, |_, x| Ok(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().iter().map(|x| -x).collect())])).unwrap();
/// let tried = check_rules(&"negate x[tok]".parse().unwrap(), &[("{tok:4} f64".parse().unwrap(), Tensor::random(&[4], 1))], &backend).unwrap();
/// assert!(tried.iter().all(|t| t.refused.is_none()));
/// // over 2 and 4 devices, and over 3 and 5 with padding
/// assert_eq!(tried.iter().map(|t| t.padded).collect::<Vec<_>>(), [None, Some(6), None, Some(5)]);
/// ```
pub fn check_rules(op: &Op, inputs: &[(Type, Tensor)], backend: &dyn Device) -> Result<Vec<Tried>, RuleError> {
    let Kind::Compute = op.kind() else { return Err(Error::NotCompute { op: op.to_string() }.into()) };
    if inputs.len() != op.operands().len() {
        return Err(RuleError::Inputs { found: inputs.len(), op: op.to_string() });
    }
    let undivided = results(op, inputs, 1, backend)?.map_err(|reason| RuleError::Undivided { reason })?;
    let want = compute(op, inputs, &undivided, &machine(1)?, 0, backend)?;

    for together in op.def().definition().into_iter().flat_map(|d| d.linear()) {
        check_linear(op, inputs, &want, &together, backend)?;
    }
    let mut axes: Vec<(&Name, usize)> = vec![];
    for a in inputs.iter().flat_map(|i| &i.0.axes) {
        match a.size {
            Size::Exact(n) if axes.iter().all(|(b, _)| *b != &a.name) => axes.push((&a.name, n)),
            _ => {}
        }
    }
    // one more than the size: then some device has only padding, also if the size is 1 or 2
    let ways = axes.into_iter().flat_map(|a| (2..=a.1 + 1).map(move |devices| (a, devices)));
    ways.map(|(axis, devices)| check_split(op, inputs, &want, axis, devices, backend)).collect()
}

/// The operands `together` as sums over two devices.
fn check_linear(op: &Op, inputs: &[(Type, Tensor)], want: &[Tensor], together: &[usize], backend: &dyn Device) -> Result<(), RuleError> {
    let named = || together.iter().map(|k| op.operands()[*k].value.to_string()).collect();
    let wrong = |reason: RuleError| RuleError::NotLinear { operands: named(), op: op.to_string(), reason: reason.into() };
    let held = taken_apart(inputs, together, &digit());
    let outs = results(op, &held[0], 2, backend)?.map_err(|reason| wrong(RuleError::Undivided { reason }))?;
    let machine = machine(2)?;
    let made = held.iter().enumerate().map(|(d, x)| compute(op, x, &outs, &machine, d, backend)).collect::<Result<Vec<_>, _>>().map_err(wrong)?;
    for (k, (want, out)) in want.iter().zip(&outs).enumerate() {
        compare(&machine, k, out, &made, want, backend).map_err(wrong)?;
    }
    Ok(())
}

fn check_split(op: &Op, inputs: &[(Type, Tensor)], want: &[Tensor], (axis, size): (&Name, usize), devices: usize, backend: &dyn Device) -> Result<Tried, RuleError> {
    let padded = Some(size.next_multiple_of(devices)).filter(|to| *to != size);
    let tried = |refused| Tried { axis: axis.clone(), devices, padded, refused };
    let (mut op, mut inputs) = (op.clone(), inputs.to_vec());
    let read = op.operands_mut().iter_mut().flat_map(|o| &mut o.axes).filter(|a| a.name == *axis);
    read.for_each(|a| a.split = vec![digit()]);
    for (ty, x) in &mut inputs {
        for a in ty.axes.iter_mut().filter(|a| a.name == *axis) {
            a.split = vec![digit()];
            if let Some(to) = padded {
                a.size = Size::Padded { actual: size, to };
            }
        }
        *x = extended(x, ty)?;
    }
    let outs = match results(&op, &inputs, devices, backend)? {
        Err(why) => return Ok(tried(Some(why))),
        Ok(outs) => outs,
    };
    let wrong = |reason: RuleError| RuleError::Split { axis: axis.clone(), padded, devices, op: op.to_string(), reason: reason.into() };
    let machine = machine(devices)?;
    let made = (0..devices).map(|d| compute(&op, &inputs, &outs, &machine, d, backend)).collect::<Result<Vec<_>, _>>().map_err(wrong)?;
    for (k, (want, out)) in want.iter().zip(&outs).enumerate() {
        compare(&machine, k, out, &made, &extended(want, out)?, backend).map_err(wrong)?;
    }
    Ok(tried(None))
}

fn digit() -> Digit {
    Digit { level: Name::new("part").expect("a name"), part: None }
}

fn machine(devices: usize) -> Result<Machine, MachineError> {
    Machine::new(vec![(digit().level, devices)], vec![])
}

/// The types of the results, if every digit has `devices` numbers. The inner error says which condition of the rules is broken.
fn results(op: &Op, inputs: &[(Type, Tensor)], devices: usize, backend: &dyn Device) -> Result<Result<Vec<Type>, String>, RuleError> {
    let t = op.infer_result(&inputs.iter().map(|i| &i.0).collect::<Vec<_>>());
    // the element type of a sum if the rules leave it open: a backend on the host adds in `f64`, a device in the type of its input
    let sums = || inputs.first().filter(|_| backend.backend().is_none()).map_or_else(dtype::f64, |i| i.0.elem.clone());
    if let Some(b) = t.broken.into_iter().next() {
        return Ok(Err(b.detail));
    }
    let first = match t.expected {
        Some(Expected::Exact(s) | Expected::Pad { state: s, .. }) => s,
        Some(Expected::Regrouped { state, read, made }) => match state.regrouped(&read, &made, &|_| Some(devices)) {
            Ok(s) => s,
            Err(e) => return Ok(Err(e.to_string())),
        },
        _ => return Err(RuleError::NoRules { op: op.to_string() }),
    };
    let ty = |s: State| {
        let elem = match s.elem {
            verify::Stored::As(e) => e,
            verify::Stored::AnyAddable => sums(),
            verify::Stored::Any => return Err(RuleError::NoElement { op: op.to_string() }),
        };
        let marks = s.partial.into_iter().map(|digit| moonlet::Mark { kind: moonlet::MarkKind::Partial, digit }).collect();
        Ok(Type { axes: s.axes, elem, placement: Placement::Marks(marks), owner: s.owner, memory: None })
    };
    std::iter::once(first).chain(t.more).map(ty).collect::<Result<_, RuleError>>().map(Ok)
}

/// `outs` are the types of the results.
fn compute(op: &Op, inputs: &[(Type, Tensor)], outs: &[Type], machine: &Machine, device: usize, backend: &dyn Device) -> Result<Vec<Tensor>, RuleError> {
    let values: Vec<Value> = op.operands().iter().zip(inputs).map(|(o, (ty, _))| Value { name: o.value.clone(), ty: ty.clone() }).collect();
    let id = InstrRef { section: None, binary: BinaryName::new("test").expect("a name"), id: InstrId { name: Name::new(op.mnemonic()).expect("a name"), layer: None } };
    let c = Compute { id, op, inputs: values.iter().collect(), out: &outs[0], more: outs[1..].iter().collect(), machine, device };
    let pieces = || inputs.iter().map(|(ty, x)| Ok(x.block(&block(machine, ty, device)?))).collect::<Result<Vec<_>, RuleError>>();
    let Some(host) = backend.backend() else {
        Stored::supports(backend, &c).map_err(RuleError::Backend)?;
        return Stored::once(backend, &c, pieces()?).map_err(RuleError::Backend);
    };
    host.supports(&c).map_err(RuleError::Backend)?;
    let pieces = pieces()?;
    let made = host.run_multi_output(&c, &pieces.iter().collect::<Vec<_>>()).map_err(RuleError::Backend)?;
    if made.len() != outs.len() {
        return Err(Error::Results { found: made.len(), expected: outs.len() }.into());
    }
    for (k, (x, ty)) in made.iter().zip(outs).enumerate() {
        let shape = machine.local_shape(ty)?;
        if x.shape() != shape {
            return Err(Error::ResultShape { found: x.shape().to_vec(), expected: shape, ty: ty.clone().into() }.into());
        }
        // only the padding: all other cells become 0
        let mut rest = x.clone();
        rest.put(&vec![0; shape.len()], &Tensor::full(c.actual(ty)?.iter().map(|r| r.len()).collect(), 0.0));
        if let Some((cell, v)) = rest.data().iter().enumerate().find(|(_, v)| **v != 0.0) {
            return Err(RuleError::Padding { device, cell, result: k, found: *v });
        }
    }
    Ok(made)
}

/// `ty` is the type of the result `k`, and `want` is the undivided one.
fn compare(machine: &Machine, k: usize, ty: &Type, made: &[Vec<Tensor>], want: &Tensor, backend: &dyn Device) -> Result<(), RuleError> {
    let pieces = made.iter().map(|m| &m[k]).collect::<Vec<_>>();
    let allowed = if backend.backend().is_none() { allowed(ty) } else { SAME };
    let same = |x: &Tensor, want: &Tensor, device| match different(x, want, allowed) {
        Some((cell, found, expected)) => Err(RuleError::Different { result: k, ty: ty.clone().into(), device, cell, found, expected }),
        None => Ok(()),
    };
    let partial = ty.is_partial();
    if partial {
        let mut sum = pieces[0].clone();
        for p in &pieces[1..] {
            sum.data_mut().iter_mut().zip(p.data()).for_each(|(a, b)| *a += b);
        }
        return same(&sum, want, None);
    }
    pieces.iter().enumerate().try_for_each(|(d, p)| same(p, &want.block(&block(machine, ty, d)?), Some(d)))
}

/// What each of two devices has if the operands `together` are partial sums over `digit`: the first one any values, the second one the
/// rest. The other operands are the same on both, and so is padding.
fn taken_apart(inputs: &[(Type, Tensor)], together: &[usize], digit: &Digit) -> [Vec<(Type, Tensor)>; 2] {
    let mut held = [inputs.to_vec(), inputs.to_vec()];
    for &k in together {
        let (ty, x) = &inputs[k];
        let cells: Vec<_> = ty.axes.iter().zip(x.shape()).map(|(a, n)| 0..a.size.actual().unwrap_or(*n)).collect();
        let mut rest = x.block(&cells);
        let mut first = Tensor::random(rest.shape(), 1000 + k as u64);
        if ty.elem.dtype.precision() == Precision::Integer {
            first.data_mut().iter_mut().for_each(|v| *v = (*v * 8.0).round());
        }
        rest.data_mut().iter_mut().zip(first.data()).for_each(|(a, b)| *a -= b);
        for (inputs, part) in held.iter_mut().zip([first, rest]) {
            inputs[k].1.put(&vec![0; cells.len()], &part);
            inputs[k].0.placement = Placement::Marks(vec![moonlet::Mark { kind: moonlet::MarkKind::Partial, digit: digit.clone() }]);
        }
    }
    held
}

/// `x` as a value with the type `ty`, which can have padding that `x` does not have yet.
fn extended(x: &Tensor, ty: &Type) -> Result<Tensor, PlaceError> {
    let shape = whole_shape(ty)?;
    if x.shape() == shape {
        return Ok(x.clone());
    }
    let mut y = Tensor::full(shape, 0.0);
    y.put(&vec![0; x.shape().len()], x);
    Ok(y)
}

/// How far apart numbers can be if only the order of a sum differs.
const SAME: f64 = 1e-9;

/// How far apart numbers of a type can be. As many of its digits must agree, in proportion, as [`SAME`] asks of `f64`: 9 of 16, so 4 of 7 for `f32`.
fn allowed(ty: &Type) -> f64 {
    match ty.elem.dtype.precision() {
        Precision::Digits(n) => SAME.powf(f64::from(n.min(53)) / 53.0),
        Precision::Integer => 0.0,
    }
}

/// The first cell where the two are not near to each other, and what `x` and `want` have there.
fn different(x: &Tensor, want: &Tensor, allowed: f64) -> Option<(usize, f64, f64)> {
    let near = |a: f64, b: f64| {
        let size = a.abs().max(b.abs()).max(1.0);
        // a part of infinity is infinity, so that every number would be near to it
        a.to_bits() == b.to_bits() || size.is_finite() && (a - b).abs() <= allowed * size
    };
    x.data().iter().zip(want.data()).enumerate().find(|(_, (a, b))| !near(**a, **b)).map(|(k, (a, b))| (k, *a, *b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("f64", 1e-9, 1e-9; "that of f64")]
    #[test_case("f32", 8e-5, 9e-5; "more with fewer digits")]
    #[test_case("i32", 0.0, 0.0; "nothing for whole numbers")]
    fn allowed_difference(dtype: &str, least: f64, most: f64) {
        let a = allowed(&format!("{{}} {dtype} ^").parse().unwrap());
        assert!(least <= a && a <= most, "{a}");
    }

    #[test_case(0.0, 5e-10 => true; "small numbers, by the difference")]
    #[test_case(1.0, 1.0 + 2e-9 => false; "too far from each other")]
    #[test_case(1e12, 1e12 + 1.0 => true; "large numbers, by the part")]
    #[test_case(1e12, 1e12 + 1e4 => false; "large numbers that are too far from each other")]
    #[test_case(f64::NAN, f64::NAN => true; "the same bits")]
    #[test_case(f64::NAN, 1.0 => false; "one that is no number")]
    #[test_case(f64::NEG_INFINITY, f64::NEG_INFINITY => true; "both infinite, as cells that a mask hides")]
    #[test_case(f64::NEG_INFINITY, 1.0 => false; "one that is infinite")]
    #[test_case(f64::NEG_INFINITY, f64::INFINITY => false; "infinite on different sides")]
    fn near(a: f64, b: f64) -> bool {
        let one = |x| Tensor::new(vec![2], vec![0.0, x]);
        let found = different(&one(a), &one(b), SAME);
        assert!(found.is_none_or(|(cell, ..)| cell == 1));
        found.is_none()
    }

    /// The first numbers of splitmix64 with this seed, as its description gives them.
    #[test]
    fn random_numbers_are_those_of_splitmix64() {
        let want = [6457827717110365317u64, 3203168211198807973, 9817491932198370423].map(|n| (n >> 11) as f64 / (1u64 << 52) as f64 - 1.0);
        assert_eq!(Tensor::random(&[3], 1234567).data(), want);
    }
}
