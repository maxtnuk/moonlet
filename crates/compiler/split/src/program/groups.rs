//! Who takes part in a line.

use super::{DeviceProgram, Step, Values};
use crate::Error;
use moonlet::ops::{Kind, Party};
use moonlet::{Instr, Op, Type, ValueName};

/// How to find the type of a value.
type TypeOf<'a, 'f> = &'f dyn Fn(&ValueName) -> Option<&'a Type>;

impl DeviceProgram {
    /// The devices that take part in a line of this program together with `device`, or `None` if it is not communication.
    /// Like [`DeviceProgram::group`], and for a `move` first the sender and then the receivers.
    pub fn members(&self, s: &Step, device: usize) -> Result<Option<Vec<usize>>, Error> {
        self.members_of(s, device, &|v| self.type_of(v))
    }

    /// Like [`DeviceProgram::members`], for whoever asks for many lines. `values` are those of this program.
    pub fn members_with(&self, s: &Step, device: usize, values: &Values) -> Result<Option<Vec<usize>>, Error> {
        self.members_of(s, device, &|v| values.get(v).map(|v| &v.ty))
    }

    fn members_of<'a>(&self, s: &Step, device: usize, type_of: TypeOf<'a, '_>) -> Result<Option<Vec<usize>>, Error> {
        let i = &s.placed.instr;
        let Kind::Move { from, .. } = i.op.kind() else { return self.group_of(i, device, type_of) };
        let to = self.crew(s.section.as_ref().ok_or(Error::Unnamed)?)?;
        let [sender] = self.crew(from)?.devices[..] else { return Err(unsupported("a move from several devices is not supported yet", &i.op)) };
        let mut all = vec![sender];
        for (k, d) in to.devices.iter().enumerate() {
            if to.machine.holds(&i.out.ty.owner, k)? {
                all.push(*d);
            }
        }
        Ok(Some(all))
    }

    /// The devices that take part in an instruction of this program together with `device`, or `None` if it is not communication.
    ///
    /// For a collective they are in the order of their numbers within the group, to which `order=[…]` refers.
    /// For `send` and `recv` they are the sender and the receiver. For `move`, see [`DeviceProgram::members`].
    ///
    /// All numbers are those of the run.
    pub fn group(&self, i: &Instr, device: usize) -> Result<Option<Vec<usize>>, Error> {
        self.group_of(i, device, &|v| self.type_of(v))
    }

    /// Like [`DeviceProgram::group`], with the values that the line sees. So `i` can be inside of a loop, see [`Values::inside`].
    pub fn group_with(&self, i: &Instr, device: usize, values: &Values) -> Result<Option<Vec<usize>>, Error> {
        self.group_of(i, device, &|v| values.get(v).map(|v| &v.ty))
    }

    fn group_of<'a>(&self, i: &Instr, device: usize, type_of: TypeOf<'a, '_>) -> Result<Option<Vec<usize>>, Error> {
        let Some(name) = &self.section else { return self.local_group(i, device, type_of) };
        let crew = self.crew(name)?;
        let group = self.local_group(i, self.local(device)?, type_of)?;
        Ok(group.map(|g| g.into_iter().map(|d| crew.devices[d]).collect()))
    }

    fn local_group<'a>(&self, i: &Instr, device: usize, type_of: TypeOf<'a, '_>) -> Result<Option<Vec<usize>>, Error> {
        let (m, op) = (&self.machine, &i.op);
        let c = match op.kind() {
            // the lines inside of a loop have groups of their own
            Kind::Load { .. } | Kind::Compute | Kind::Loop { .. } => return Ok(None),
            Kind::Move { .. } => return Err(unsupported("not supported yet", op)),
            Kind::Send { hops, .. } => {
                let (from, to) = m.ends(hops, device)?.ok_or_else(|| Error::NotAnEnd { device, line: op.to_string() })?;
                return Ok(Some(vec![from, to]));
            }
            // on the other devices of the group, no line of this program makes the value read
            Kind::Collective(c) if c.root(op).is_some() => return Err(unsupported("not supported yet", op)),
            Kind::Collective(c) => c,
        };
        let input = |x: &ValueName| type_of(x).ok_or_else(|| Error::NotMade { value: x.clone() });
        let inputs = op.inputs().into_iter().map(input).collect::<Result<Vec<_>, _>>()?;
        let group = match c.party(op, &inputs, &i.out.ty) {
            Party::Digits(digits) => m.group(&digits, device)?,
            Party::Pieces(digits) => {
                let group = m.group(&digits, device)?;
                // without order=, nothing on the line says which device has piece k, so it must be the k-th
                for (k, d) in group.iter().enumerate().filter(|_| op.order().is_none()) {
                    if m.piece(&digits, *d)? != k {
                        return Err(unsupported("pieces over several digits in another order than that of the split line are not supported yet without order=", op));
                    }
                }
                group
            }
            Party::Stage { level, sets, partial } => {
                if !m.covers(&partial, level) {
                    return Err(unsupported(format!("a stage over a part of {level} is not supported yet"), op));
                }
                m.stage(level, sets, device)?
            }
        };
        Ok(Some(group))
    }
}

fn unsupported(what: impl Into<String>, op: &Op) -> Error {
    Error::Unsupported { what: what.into(), line: op.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::tests::train;
    use moonlet::ops::{AttrKind, Collective, Instruction, Instructions, Syntax};
    use moonlet::verify::{Expected, Transfer};
    use test_case::test_case;

    #[test]
    fn a_move_goes_from_the_sender_to_the_devices_that_hold_the_result() {
        let p = train();
        assert_eq!(p.members(&p.steps[0], 1).unwrap(), Some(vec![2, 1]));
        assert_eq!(p.members(&p.steps[1], 1).unwrap(), None);
    }

    /// An instruction that puts pieces together, but has no `order=`.
    struct Join(Syntax);

    impl Instruction for Join {
        fn syntax(&self) -> &Syntax {
            &self.0
        }
        fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
            Kind::Collective(self)
        }
        fn transfer(&self, _: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
            None
        }
    }

    impl Collective for Join {
        fn party<'a>(&self, _: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
            Party::Pieces(inputs[0].axes[0].split.clone())
        }
    }

    #[test_case("node·chip" => Ok(Some(vec![0, 1, 2, 3])); "in the order of the devices")]
    #[test_case("chip·node" => Err("pieces over several digits in another order".to_string()); "in another order")]
    fn pieces_without_an_order(split: &str) -> Result<Option<Vec<usize>>, String> {
        let mut known = Instructions::standard();
        known.add(Join(Syntax::names("gather_up", 1).attr("group", AttrKind::Level))).unwrap();
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels node × 2, chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:4/({split})}} f64\n  ib:j1: gather_up x group=node → y : {{t:4}} f64 ^  after(chip:ld1)\n");
        let p = DeviceProgram::parse_with("t", &text, &known).unwrap();
        p.members(&p.steps[1], 3).map_err(|e| {
            let Error::Unsupported { what, .. } = e else { panic!("{e}") };
            what.split(" than ").next().unwrap().to_string()
        })
    }
}
