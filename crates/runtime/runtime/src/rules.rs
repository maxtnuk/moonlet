//! Compares the axis rules of a definition with what is computed.

use crate::place::{block, fill_value, whole_shape};
use crate::{Backend, Compute, Tensor};
use moonlet::verify::{transfer, Expected, State, Stored};
use moonlet::ops::Kind;
use moonlet::{dtype, BinaryName, Digit, InstrId, InstrRef, Name, Op, Placement, Size, Type, Value};
use moonlet_split::Machine;

/// One way to split the inputs that was tried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tried {
    /// The axis that was split, in all inputs that have it.
    pub axis: Name,
    pub devices: usize,
    /// The size to which the axis was padded, in all inputs that have it.
    pub padded: Option<usize>,
    pub outcome: Outcome,
}

/// See [`check_rules`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The pieces together are the undivided result, as the rule says.
    Same,
    /// The rules do not allow the split, for this reason. So nothing was computed, and nothing says whether it would be right.
    Refused(String),
}

/// Tests the rules of an instruction: splits every axis of the inputs over devices, computes each piece alone, puts the results
/// together as the rules say, and compares with the undivided result.
///
/// `op` is written for undivided inputs, such as `sort x[tok, hidden] over=hidden`, and `inputs` are the type and value of every
/// operand. An axis is split over every number of devices up to its size. If that does not divide the size, the axis is padded with
/// 0, as a compiler would do, and one number more is tried. The result must then be the undivided one with 0 in the padded cells,
/// which is what every [`Backend`] must do. Small random values are normally enough to
/// find a wrong rule, but they do not prove a right one. Numbers may differ by 10⁻⁹ (of their size, if they are above 1),
/// because sums are added in another order.
///
/// An error if the results differ, or if the backend fails. Not tried are padding with another value than 0, and two axes split at
/// once.
///
/// ```
/// use moonlet_runtime::{check_rules, random, Kernels, Outcome, Tensor};
///
/// let mut backend = Kernels::new("test");
/// let def: moonlet::OpDef = "negate x{*} → {*}".parse().unwrap();
/// moonlet::ops::register(def.clone()).unwrap();
/// backend.add_fn(def, |_, x| Ok(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().iter().map(|x| -x).collect())])).unwrap();
/// let tried = check_rules(&"negate x[tok]".parse().unwrap(), &[("{tok:4} f64".parse().unwrap(), random(&[4], 1))], &backend).unwrap();
/// assert!(tried.iter().all(|t| t.outcome == Outcome::Same));
/// // over 2 and 4 devices, and over 3 and 5 with padding
/// assert_eq!(tried.iter().map(|t| t.padded).collect::<Vec<_>>(), [None, Some(6), None, Some(5)]);
/// ```
pub fn check_rules(op: &Op, inputs: &[(Type, Tensor)], backend: &dyn Backend) -> Result<Vec<Tried>, String> {
    let Kind::Compute(_) = op.kind() else { return Err(format!("not a compute instruction: {op}")) };
    if inputs.len() != op.operands().len() {
        return Err(format!("{} inputs for {op}", inputs.len()));
    }
    let level = Name::new("part").expect("a name");
    let alone = Machine::new(vec![(level.clone(), 1)], vec![]).map_err(|e| e.to_string())?;
    let types: Vec<Type> = inputs.iter().map(|i| i.0.clone()).collect();
    let undivided = results(op, &types, 1)?.map_err(|why| format!("the rules do not allow the undivided inputs: {why}"))?;
    let want = compute(op, inputs, &types, &undivided, &alone, 0, backend)?;

    let mut axes: Vec<(&Name, usize)> = vec![];
    for a in types.iter().flat_map(|t| &t.axes) {
        match a.size {
            Size::Exact(n) if axes.iter().all(|(b, _)| *b != &a.name) => axes.push((&a.name, n)),
            _ => {}
        }
    }
    let mut tried = vec![];
    for (axis, size) in axes {
        // one more than the size: then some device has only padding, also if the size is 1 or 2
        for devices in 2..=size + 1 {
            let padded = Some(size.next_multiple_of(devices)).filter(|to| *to != size);
            let digit = Digit { level: level.clone(), part: None };
            let (mut op, mut inputs) = (op.clone(), inputs.to_vec());
            let read = op.operands_mut().iter_mut().flat_map(|o| &mut o.axes).filter(|a| a.name == *axis);
            read.for_each(|a| a.split = vec![digit.clone()]);
            for (ty, x) in &mut inputs {
                for a in ty.axes.iter_mut().filter(|a| a.name == *axis) {
                    a.split = vec![digit.clone()];
                    if let Some(to) = padded {
                        a.size = Size::Padded { actual: size, to, value: 0 };
                    }
                }
                *x = extended(x, ty)?;
            }
            let types: Vec<Type> = inputs.iter().map(|i| i.0.clone()).collect();
            let outcome = match results(&op, &types, devices)? {
                Err(why) => Outcome::Refused(why),
                Ok(outs) => {
                    let to = padded.map(|to| format!("padded to {to} and ")).unwrap_or_default();
                    let wrong = |e: String| format!("{axis} {to}split over {devices} devices, {op}: {e}");
                    let machine = Machine::new(vec![(level.clone(), devices)], vec![]).map_err(|e| e.to_string())?;
                    let made = (0..devices).map(|d| compute(&op, &inputs, &types, &outs, &machine, d, backend)).collect::<Result<Vec<_>, _>>().map_err(wrong)?;
                    for (k, out) in outs.iter().enumerate() {
                        let pieces: Vec<_> = made.iter().map(|m| &m[k]).collect();
                        together(&machine, out, &pieces, &extended(&want[k], out)?).map_err(|e| wrong(format!("the result {k} should be {out}, but {e}")))?;
                    }
                    Outcome::Same
                }
            };
            tried.push(Tried { axis: axis.clone(), devices, padded, outcome });
        }
    }
    Ok(tried)
}

/// The types of the results, if every digit has `devices` numbers. The inner error says which condition of the rules is broken.
fn results(op: &Op, inputs: &[Type], devices: usize) -> Result<Result<Vec<Type>, String>, String> {
    let t = transfer(op, &inputs.iter().collect::<Vec<_>>());
    if let Some(b) = t.broken.into_iter().next() {
        return Ok(Err(b.detail));
    }
    let first = match t.expected {
        Some(Expected::Exact(s) | Expected::Pad { state: s, .. }) => s,
        Some(Expected::Regrouped { state, read, made }) => match state.regrouped(&read, &made, &|_| Some(devices)) {
            Ok(s) => s,
            Err(e) => return Ok(Err(e.to_string())),
        },
        _ => return Err(format!("there are no rules for {op}")),
    };
    let ty = |s: State| {
        let elem = match s.elem {
            Stored::As(e) => e,
            // what a backend computes
            Stored::Adds => dtype::f64(),
            Stored::Any => return Err(format!("nothing says the element type of what {op} gives")),
        };
        let marks = s.partial.into_iter().map(|digit| moonlet::Mark { kind: moonlet::MarkKind::Partial, digit }).collect();
        Ok(Type { axes: s.axes, elem, placement: Placement::Marks(marks), owner: s.owner })
    };
    std::iter::once(first).chain(t.more).map(ty).collect::<Result<_, String>>().map(Ok)
}

/// `x` as a value with the type `ty`, which can have padding that `x` does not have yet.
fn extended(x: &Tensor, ty: &Type) -> Result<Tensor, String> {
    let shape = whole_shape(ty)?;
    if x.shape() == shape {
        return Ok(x.clone());
    }
    let mut y = Tensor::full(shape, fill_value(ty)?);
    y.put(&vec![0; x.shape().len()], x);
    Ok(y)
}

/// What one device makes from its pieces of the inputs.
fn compute(op: &Op, inputs: &[(Type, Tensor)], types: &[Type], outs: &[Type], machine: &Machine, device: usize, backend: &dyn Backend) -> Result<Vec<Tensor>, String> {
    let values: Vec<Value> = op.operands().iter().zip(types).map(|(o, ty)| Value { name: o.value.clone(), ty: ty.clone() }).collect();
    let id = InstrRef { section: None, binary: BinaryName::new("test").expect("a name"), id: InstrId { name: Name::new(op.mnemonic()).expect("a name"), layer: None } };
    let c = Compute { id, op, inputs: values.iter().collect(), out: &outs[0], more: outs[1..].iter().collect(), machine, device };
    backend.supports(&c)?;
    let pieces = inputs.iter().zip(types).map(|((_, x), ty)| Ok(x.block(&block(machine, ty, device)?))).collect::<Result<Vec<_>, String>>()?;
    let made = backend.run_all(&c, &pieces.iter().collect::<Vec<_>>())?;
    if made.len() != outs.len() {
        return Err(format!("the backend made {} results instead of {}", made.len(), outs.len()));
    }
    for (k, (x, ty)) in made.iter().zip(outs).enumerate() {
        let shape = machine.local_shape(ty).map_err(|e| e.to_string())?;
        if x.shape() != shape {
            return Err(format!("a result has the shape {:?} instead of {shape:?}, which is {ty}", x.shape()));
        }
        // what is left if the cells that are not padding are taken away
        let (cells, fill) = (c.actual(ty)?, fill_value(ty)?);
        let mut rest = x.clone();
        rest.put(&vec![0; shape.len()], &Tensor::full(cells.iter().map(|r| r.len()).collect(), fill));
        if let Some((n, v)) = rest.data().iter().enumerate().find(|(_, v)| **v != fill) {
            return Err(format!("on device {device} cell {n} of the result {k} is padding, which must be {fill}, but it is {v}"));
        }
    }
    Ok(made)
}

/// Compares what the devices have of one result with the undivided one.
fn together(machine: &Machine, ty: &Type, pieces: &[&Tensor], want: &Tensor) -> Result<(), String> {
    let partial = matches!(&ty.placement, Placement::Marks(m) if !m.is_empty());
    if partial {
        let mut sum = pieces[0].clone();
        for p in &pieces[1..] {
            sum.data_mut().iter_mut().zip(p.data()).for_each(|(a, b)| *a += b);
        }
        return same(&sum, want);
    }
    pieces.iter().enumerate().try_for_each(|(d, p)| same(p, &want.block(&block(machine, ty, d)?)).map_err(|e| format!("on device {d} {e}")))
}

fn same(x: &Tensor, want: &Tensor) -> Result<(), String> {
    let near = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
    match x.data().iter().zip(want.data()).enumerate().find(|(_, (a, b))| !near(**a, **b)) {
        Some((k, (a, b))) => Err(format!("cell {k} is {a}, and {b} if nothing is split")),
        None => Ok(()),
    }
}

/// Values between −1 and 1 that depend only on the seed.
pub fn random(shape: &[usize], seed: u64) -> Tensor {
    let mut state = seed;
    // splitmix64
    let mut next = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|_| next()).collect())
}
