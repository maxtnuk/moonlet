//! The whole returned value, from the pieces of the devices.

use crate::{block, whole_shape, AssembleError, Tensor};
use moonlet::{MarkKind, Placement, Type};
use moonlet_split::Machine;

/// Puts the pieces of a value together. `pieces` are device numbers and the piece of each, for every device that holds the value.
///
/// Devices that hold the same block must hold the same bits. A partial sum has no whole value and is an error.
/// Padding is part of the result.
pub fn assemble(machine: &Machine, ty: &Type, pieces: &[(usize, Tensor)]) -> Result<Tensor, AssembleError> {
    if matches!(&ty.placement, Placement::Marks(m) if m.iter().any(|m| m.kind == MarkKind::Partial)) {
        return Err(AssembleError::Partial { ty: ty.clone().into() });
    }
    let mut whole = Tensor::full(whole_shape(ty)?, f64::NAN);
    let mut seen: Vec<(Vec<_>, usize, &Tensor)> = vec![];
    for (device, piece) in pieces {
        let at = block(machine, ty, *device)?;
        if !at.iter().map(|r| r.len()).eq(piece.shape().iter().copied()) {
            return Err(AssembleError::Shape { device: *device, found: piece.shape().to_vec(), ty: ty.clone().into() });
        }
        match seen.iter().find(|s| s.0 == at) {
            Some((_, first, copy)) => {
                if !copy.same_bits(piece) {
                    let (cell, (a, b)) = copy.data().iter().zip(piece.data()).enumerate().find(|(_, (a, b))| a.to_bits() != b.to_bits()).expect("they differ");
                    return Err(AssembleError::Copies { devices: [*first, *device], cell, numbers: [*a, *b] });
                }
            }
            None => {
                whole.put(&at.iter().map(|r| r.start).collect::<Vec<_>>(), piece);
                seen.push((at, *device, piece));
            }
        }
    }
    if seen.iter().map(|s| s.2.data().len()).sum::<usize>() != whole.data().len() {
        return Err(AssembleError::Uncovered { ty: ty.clone().into() });
    }
    Ok(whole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{Instr, Name};

    #[test]
    fn pieces_are_joined_and_copies_compared() {
        let name = |s| Name::new(s).unwrap();
        let machine = Machine::new(vec![(name("node"), 2), (name("chip"), 2)], vec![]).unwrap();
        let ty = |t: &str| format!("ld1: load x ← ext → x : {t}").parse::<Instr>().unwrap().out.ty;
        let piece = |x: f64| Tensor::new(vec![2, 1], vec![x, x + 10.0]);
        let four = |xs: [f64; 4]| xs.iter().enumerate().map(|(d, x)| (d, piece(*x))).collect::<Vec<_>>();
        let split = ty("{a:2, b:2/chip} f64 ^node");
        assert_eq!(assemble(&machine, &split, &four([1.0, 2.0, 1.0, 2.0])).unwrap().data(), [1.0, 2.0, 11.0, 12.0]);
        let e = assemble(&machine, &split, &four([1.0, 2.0, 1.0, 3.0])).unwrap_err();
        assert_eq!(e.to_string(), "devices 1 and 3 should have the same copy, but cell 0 is 2.0 on one and 3.0 on the other");
        assert!(assemble(&machine, &split, &four([1.0; 4])[..1]).unwrap_err().to_string().contains("do not cover"));
        assert!(assemble(&machine, &ty("{a:2, b:2/chip} f64 +node"), &four([1.0; 4])).unwrap_err().to_string().contains("partial sum"));
        assert!(assemble(&machine, &ty("{a:4, b:2/chip} f64 ^node"), &four([1.0; 4])).unwrap_err().to_string().contains("does not fit"));
    }
}
