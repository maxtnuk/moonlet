//! Complex numbers, written as pairs of real ones.
//!
//! A system has no complex numbers, but a rotary embedding is often a product of them. So a tensor `complex64[5,2]` becomes `float32[5,2,2]`,
//! with the real part first in the new last dimension, and each operation becomes those that it does with the parts:
//!
//! ```text
//! z = view_as_complex(x)      z = alias(x)
//! w = polar(r, angle)         w = stack([r * cos(angle), r * sin(angle)], -1)
//! y = z * w                   a, b = z[..., 0], z[..., 1];  c, d = w[..., 0], w[..., 1];  y = stack([a * c - b * d, a * d + b * c], -1)
//! y.transpose(-1, 0)          y.transpose(1, 0)
//! ```
//!
//! An operation that is not known here gets another name, so that nobody takes it for the one with real numbers: `abs` of a pair is not two of them.

use std::rc::Rc;
use crate::log::{Arg, Call, Event, Log, Tensor};

impl Log {
    /// The same log without complex numbers, as far as they are understood.
    pub(super) fn real(mut self) -> Log {
        let tensors = |e: &Event| -> Vec<Rc<Tensor>> {
            match e {
                Event::Input { tensor, .. } | Event::Result { tensor, .. } => vec![tensor.clone()],
                Event::Op { call, out } => call.args.iter().map(|a| &a.1).chain([out]).flat_map(|a| a.tensors()).map(|t| t.0.clone()).collect(),
                Event::Begin { call, .. } | Event::Call { call } => call.args.iter().flat_map(|a| a.1.tensors()).map(|t| t.0.clone()).collect(),
                Event::Began { out, .. } | Event::Called { out: Some(out) } => out.tensors().into_iter().map(|t| t.0.clone()).collect(),
                _ => vec![],
            }
        };
        let all: Vec<Rc<Tensor>> = self.events.iter().flat_map(tensors).collect();
        if all.iter().any(|t| t.parts().is_some()) {
            let next = all.iter().map(|t| t.id.max(t.memory) + 1).max().unwrap_or(0);
            let mut writer = Writer { events: vec![], next };
            // one event can become several
            let mut at = vec![];
            let mut lines = vec![];
            for (e, line) in self.events.into_iter().zip(&self.lines) {
                at.push(writer.events.len());
                writer.event(e);
                lines.resize(writer.events.len(), *line);
            }
            at.push(writer.events.len());
            self.modules.iter_mut().for_each(|m| m.at = at[m.at]);
            (self.events, self.lines) = (writer.events, lines);
        }
        self
    }
}

impl Tensor {
    /// `None` if the numbers are not complex.
    fn parts(&self) -> Option<&'static str> {
        match self.dtype.as_str() {
            "complex32" => Some("float16"),
            "complex64" => Some("float32"),
            "complex128" => Some("float64"),
            _ => None,
        }
    }

    fn real(&self) -> Tensor {
        self.parts().map_or_else(|| self.clone(), |dtype| Tensor { dtype: dtype.into(), shape: [&self.shape[..], &[2]].concat(), ..*self })
    }
}

fn read(tensor: &Rc<Tensor>) -> Arg {
    Arg::Tensor { tensor: tensor.clone(), written: false }
}

struct Writer {
    events: Vec<Event>,
    /// No tensor and no memory has this number, or a larger one.
    next: usize,
}

impl Writer {
    fn event(&mut self, e: Event) {
        match e {
            Event::Op { call, out } if call.args.iter().map(|a| &a.1).chain([&out]).flat_map(|a| a.tensors()).any(|(t, _)| t.parts().is_some()) => {
                let real = |a: &Arg| a.mapped(&|t| t.real());
                if self.product(&call, &out).is_none() {
                    let known = call.with_parts(&out);
                    let call = known.unwrap_or_else(|| Call { op: format!("{} of complex numbers", call.op), ..call });
                    let args = call.args.iter().map(|(n, a)| (n.clone(), real(a))).collect();
                    self.events.push(Event::Op { call: Call { args, ..call }, out: real(&out) });
                }
            }
            Event::Input { name, tensor, start, whole, axes } if tensor.parts().is_some() => {
                // the two parts are an axis of the input in the system, the last one if nothing else is said
                let and = |of: Option<Vec<usize>>, n| of.map(|all| [all, vec![n]].concat());
                self.events.push(Event::Input { name, tensor: Rc::new(tensor.real()), start: and(start, 0), whole: and(whole, 2), axes });
            }
            Event::Call { call } => {
                let args = call.args.iter().map(|(n, a)| (n.clone(), a.mapped(&|t| t.real()))).collect();
                self.events.push(Event::Call { call: Call { args, ..call } });
            }
            Event::Called { out: Some(out) } => self.events.push(Event::Called { out: Some(out.mapped(&|t| t.real())) }),
            Event::Result { tensor, place } => self.events.push(Event::Result { tensor: Rc::new(tensor.real()), place }),
            e => self.events.push(e),
        }
    }

    /// Writes an operation that makes a tensor like `like`.
    fn make(&mut self, op: &str, args: &[(&str, Arg)], like: &Tensor, place: &str) -> Rc<Tensor> {
        let made = Rc::new(Tensor { id: self.next, memory: self.next, ..like.clone() });
        self.next += 1;
        self.write(op, args, &made, place);
        made
    }

    fn write(&mut self, op: &str, args: &[(&str, Arg)], out: &Rc<Tensor>, place: &str) {
        let args = args.iter().map(|(n, a)| (n.to_string(), a.clone())).collect();
        self.events.push(Event::Op { call: Call { op: format!("aten::{op}"), args, place: place.into() }, out: read(out) });
    }

    /// The operations whose two parts are not made in the same way.
    fn product(&mut self, call: &Call, out: &Arg) -> Option<()> {
        let out = Rc::new(out.tensor()?.real());
        let (one, place) = (Arg::Number(1.0), &call.place[..]);
        // what each part of the result is like
        let part = Tensor { shape: out.shape.split_last()?.1.to_vec(), ..(*out).clone() };
        let parts = match call.op.as_str() {
            "aten::complex" => {
                [call.arg("real").tensor()?, call.arg("imag").tensor()?].map(|x| {
                    // `complex(x, zeros(1))`: a stack does not make them equally large
                    if x.shape == part.shape {
                        return x.clone();
                    }
                    let size = Arg::List(part.shape.iter().map(|n| Arg::Number(*n as f64)).collect());
                    // a view of x
                    let own = Rc::new(Tensor { id: self.next, dtype: x.dtype.clone(), shape: part.shape.clone(), memory: x.memory });
                    self.next += 1;
                    self.write("expand", &[("self", read(x)), ("size", size)], &own, place);
                    own
                })
            }
            "aten::polar" => {
                let (r, angle) = (call.arg("abs").tensor()?, call.arg("angle").tensor()?);
                ["cos", "sin"].map(|op| {
                    let of = self.make(op, &[("self", read(angle))], angle, place);
                    self.make("mul", &[("self", read(r)), ("other", read(&of))], &part, place)
                })
            }
            "aten::mul" => {
                let (z, w) = (call.arg("self").tensor()?, call.arg("other").tensor()?);
                if z.parts().is_none() || w.parts().is_none() {
                    return None;
                }
                let [[a, b], [c, d]] = [z, w].map(|z| {
                    [0.0, 1.0].map(|k| {
                        // a view of z
                        let own = Tensor { id: self.next, dtype: part.dtype.clone(), shape: z.shape.clone(), memory: z.memory };
                        self.next += 1;
                        let own = Rc::new(own);
                        let args = [("self", read(&Rc::new(z.real()))), ("dim", Arg::Number(z.shape.len() as f64)), ("index", Arg::Number(k))];
                        self.write("select", &args, &own, place);
                        own
                    })
                });
                [("sub", [(&a, &c), (&b, &d)]), ("add", [(&a, &d), (&b, &c)])].map(|(op, terms)| {
                    let [x, y] = terms.map(|(x, y)| self.make("mul", &[("self", read(x)), ("other", read(y))], &part, place));
                    self.make(op, &[("self", read(&x)), ("other", read(&y)), ("alpha", one.clone())], &part, place)
                })
            }
            _ => return None,
        };
        let both = Arg::List(parts.iter().map(read).collect());
        self.write("stack", &[("tensors", both), ("dim", Arg::Number(part.shape.len() as f64))], &out, place);
        Some(())
    }
}

impl Call {
    /// The call that does the same with both parts, if there is one. The tensors are still those with complex numbers.
    fn with_parts(&self, out: &Arg) -> Option<Call> {
        let op = self.op.strip_prefix("aten::")?;
        let is_complex = |a: &Arg| a.tensors().iter().all(|(t, _)| t.parts().is_some());
        let alias = |name: &str| Some(Call { op: "aten::alias".into(), args: vec![("self".into(), self.arg(name).clone())], place: self.place.clone() });
        match op {
            "view_as_complex" | "view_as_real" => return alias("self"),
            _ if !is_complex(out) => return None,
            _ => {}
        }
        let (x, y) = (self.arg("self"), self.arg("other"));
        let dims = match x {
            Arg::Tensor { tensor, .. } => tensor.shape.len(),
            _ => self.arg("tensors").tensors().first()?.0.shape.len(),
        } as i64;
        // from the front, since there is a new dimension at the end
        let count = if matches!(op, "stack" | "unsqueeze") { dims + 1 } else { dims };
        let front = |a: &Arg| Some(Arg::Number(a.whole()?.rem_euclid(count) as f64));
        let with = |names: &[&str], f: &dyn Fn(&Arg) -> Option<Arg>| {
            let args = self.args.iter().map(|(n, a)| Some((n.clone(), if names.contains(&&n[..]) { f(a)? } else { a.clone() }))).collect::<Option<_>>()?;
            Some(Call { args, ..self.clone() })
        };
        let and = |last: f64| move |a: &Arg| if let Arg::List(all) = a { Some(Arg::List([&all[..], &[Arg::Number(last)]].concat())) } else { None };
        match op {
            _ if !is_complex(x) || !is_complex(self.arg("tensors")) => None,
            "alias" | "detach" | "clone" | "contiguous" | "_to_copy" | "neg" => Some(self.clone()),
            "add" | "sub" if y.tensor().is_some() && is_complex(y) && self.arg("alpha").number().is_some() => Some(self.clone()),
            "mul" | "div" if y.number().is_some() && *self.arg("rounding_mode") == Arg::None => Some(self.clone()),
            "view" | "_unsafe_view" | "reshape" | "expand" if matches!(self.arg("size"), Arg::List(_)) => with(&["size"], &and(2.0)),
            "repeat" => with(&["repeats"], &and(1.0)),
            "permute" => {
                let Arg::List(all) = self.arg("dims") else { return None };
                let all = Arg::List(all.iter().map(front).collect::<Option<_>>()?);
                with(&["dims"], &|_| and(dims as f64)(&all))
            }
            "transpose" | "slice" | "select" | "unsqueeze" | "split" | "split_with_sizes" | "unbind" | "cat" | "stack" => with(&["dim", "dim0", "dim1"], &front),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The operations and shapes after `line`, where `%0` is `z` and `%1` is `w`, both complex, and `%2` is real.
    fn real(line: &str) -> Vec<String> {
        let line = line.replace("%0", "%0:complex64[3,2]&0").replace("%1", "%1:complex64[2]&1").replace("%2", "%2:float32[3,2]&2");
        let log = Log::parse("r", &format!("moonlet recording 1\nrank 0 of 1\naten::{line} @ f.py:1\nfinished\n")).unwrap().real();
        log.events.iter().filter_map(|e| match e {
            Event::Op { call, out } => {
                let out = out.tensor().unwrap();
                let numbers: Vec<String> = call.args.iter().filter_map(|(n, a)| match a {
                    Arg::List(all) if a.tensors().is_empty() => Some(format!(" {n}={:?}", all.iter().map(|k| k.whole().unwrap()).collect::<Vec<_>>())),
                    a => a.whole().map(|k| format!(" {n}={k}")),
                }).collect();
                Some(format!("{}{} {}{:?}", call.op.strip_prefix("aten::").unwrap(), numbers.concat(), out.dtype, out.shape))
            }
            _ => None,
        }).collect()
    }

    /// The product becomes several operations, and all of them are in the module.
    #[test]
    fn modules_stay_around_their_operations() {
        let text = "moonlet recording 1\nrank 0 of 1\naten::neg(self=%0:complex64[2]&0) -> %1:complex64[2]&1 @ f.py:1\nin a\naten::mul(self=%0, other=%1) -> %2:complex64[2]&2 @ f.py:2\nout a\nfinished\n";
        let log = Log::parse("r", text).unwrap().real();
        let place = |e: &Event| if let Event::Op { call, .. } = e { call.place.clone() } else { String::new() };
        let inside = &log.events[log.modules[0].at..log.modules[1].at];
        assert!(inside.len() > 1 && inside.iter().all(|e| place(e) == "f.py:2") && log.events.iter().filter(|e| place(e) == "f.py:2").count() == inside.len());
    }

    #[test_case("view(self=%0, size=[2, 3]) -> %3:complex64[2,3]&0" => "view size=[2, 3, 2] float32[2, 3, 2]"; "a shape")]
    #[test_case("transpose(self=%0, dim0=-1, dim1=0) -> %3:complex64[2,3]&0" => "transpose dim0=1 dim1=0 float32[2, 3, 2]"; "a dimension from the end")]
    #[test_case("unsqueeze(self=%0, dim=-1) -> %3:complex64[3,2,1]&0" => "unsqueeze dim=2 float32[3, 2, 1, 2]"; "a new last dimension")]
    #[test_case("stack(tensors=[%0, %0], dim=-1) -> %3:complex64[3,2,2]&3" => "stack dim=2 float32[3, 2, 2, 2]"; "a new dimension for several")]
    #[test_case("cat(tensors=[%0, %0], dim=-1) -> %3:complex64[3,4]&3" => "cat dim=1 float32[3, 4, 2]"; "joined along the last dimension")]
    #[test_case("permute(self=%0, dims=[-1, 0]) -> %3:complex64[2,3]&0" => "permute dims=[1, 0, 2] float32[2, 3, 2]"; "another order")]
    #[test_case("mul(self=%0, other=2) -> %3:complex64[3,2]&3" => "mul other=2 float32[3, 2, 2]"; "times a number")]
    #[test_case("add(self=%0, other=2, alpha=1) -> %3:complex64[3,2]&3" => "add of complex numbers other=2 alpha=1 float32[3, 2, 2]"; "a number is added to one part only")]
    #[test_case("complex(real=%2, imag=%2) -> %3:complex64[3,2]&3" => "stack dim=2 float32[3, 2, 2]"; "two parts")]
    #[test_case("complex(real=%2, imag=%4:float32[1]&4) -> %3:complex64[3,2]&3" => "expand size=[3, 2] float32[3, 2]; stack dim=2 float32[3, 2, 2]"; "one part for all cells")]
    #[test_case("abs(self=%0) -> %3:float32[3,2]&3" => "abs of complex numbers float32[3, 2]"; "the absolute value")]
    #[test_case("cos(self=%0) -> %3:complex64[3,2]&3" => "cos of complex numbers float32[3, 2, 2]"; "a function of a complex number")]
    #[test_case("_conj(self=%0) -> %3:complex64[3,2]&0" => "_conj of complex numbers float32[3, 2, 2]"; "the conjugate")]
    #[test_case("mul(self=%0, other=%2) -> %3:complex64[3,2]&3" => "mul of complex numbers float32[3, 2, 2]"; "times a real tensor")]
    #[test_case("view(self=%2, dtype=?dtype) -> %3:complex64[3,1]&2" => "view of complex numbers float32[3, 1, 2]"; "real numbers that are read as others")]
    fn one_operation(line: &str) -> String {
        real(line).join("; ")
    }

    #[test]
    fn a_product_of_two() {
        let all = real("mul(self=%0, other=%1) -> %3:complex64[3,2]&3");
        assert_eq!(all[..4], ["select dim=2 index=0 float32[3, 2]", "select dim=2 index=1 float32[3, 2]", "select dim=1 index=0 float32[2]", "select dim=1 index=1 float32[2]"]);
        let ops: Vec<&str> = all[4..].iter().map(|l| l.split(' ').next().unwrap()).collect();
        assert_eq!(ops, ["mul", "mul", "sub", "mul", "mul", "add", "stack"]);
        assert_eq!(all[10], "stack dim=2 float32[3, 2, 2]");
    }

    #[test]
    fn an_input() {
        let log = Log::parse("r", "moonlet recording 1\nrank 0 of 1\ninput z %0:complex64[3,2]&0 at [3,0] of [6,2] axes t,j,c\nfinished\n").unwrap().real();
        let Event::Input { tensor, start, whole, axes, .. } = &log.events[0] else { panic!("{:?}", log.events) };
        assert_eq!((tensor.dtype.as_str(), &tensor.shape[..]), ("float32", &[3, 2, 2][..]));
        assert_eq!((start.clone(), whole.clone(), axes.as_ref().unwrap().concat().join(",")), (Some(vec![3, 0, 0]), Some(vec![6, 2, 2]), "t,j,c".to_string()));
    }

    #[test]
    fn a_log_with_real_numbers_stays() {
        assert_eq!(real("abs(self=%2) -> %3:float32[3,2]&3"), ["abs float32[3, 2]"]);
    }

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3, hd:4} f32 ^
  chip:e1: unflatten x[t, hd] hd→j:2,r:2 → a : {t:3, j:2, r:2} f32 ^  after(chip:ld1)
  chip:e2: position axis=t → p : {t:3} i32 ^
  chip:e3: convert p[t] → angle : {t:3} f32 ^  after(chip:e2)
  chip:e4: cos angle[t] → c : {t:3} f32 ^  after(chip:e3)
  chip:e5: sin angle[t] → s : {t:3} f32 ^  after(chip:e3)
  chip:e6: mul a[t, j, r], c[t] → ac : {t:3, j:2, r:2} f32 ^  after(chip:e1, chip:e4)
  chip:e7: rotate_half a[t, j, r] axis=r → b : {t:3, j:2, r:2} f32 ^  after(chip:e1)
  chip:e8: mul b[t, j, r], s[t] → bs : {t:3, j:2, r:2} f32 ^  after(chip:e7, chip:e5)
  chip:e9: add ac[t, j, r], bs[t, j, r] → y : {t:3, j:2, r:2} f32 ^  after(chip:e6, chip:e8)
  return y
";

    /// Neighbours in `hd` are the parts of a number, which is turned by the angle `t`.
    #[test_case("polar(abs=%6, angle=%7)", "mul(self=%3, other=%8)" => "matches"; "a product")]
    #[test_case("polar(abs=%6, angle=%7)", "mul(self=%8, other=%3)" => "matches"; "the other way round")]
    #[test_case("polar(abs=%7, angle=%7)", "mul(self=%3, other=%8)" => "different"; "another length")]
    #[test_case("polar(abs=%6, angle=%6)", "mul(self=%3, other=%8)" => "different"; "the same angle for all")]
    #[test_case("polar(abs=%6, angle=%7)", "mul(self=%3, other=%3)" => "different"; "a square")]
    #[test_case("polar(abs=%6, angle=%7)", "add(self=%3, other=%8, alpha=1)" => "different"; "a sum")]
    #[test_case("polar(abs=%6, angle=%7)", "div(self=%3, other=%8, rounding_mode=none)" => "unclear"; "turned back")]
    fn turned(w: &str, y: &str) -> &'static str {
        let log = format!("\
moonlet recording 1
torch 2.16.0
rank 0 of 1
input x %0:float32[3,4]&0
aten::view(self=%0, size=[3, 2, 2]) -> %2:float32[3,2,2]&0 @ f.py:1
aten::view_as_complex(self=%2) -> %3:complex64[3,2]&0 @ f.py:1
aten::arange(end=3, dtype=none) -> %4:int64[3]&4 @ f.py:2
aten::_to_copy(self=%4, dtype=?dtype) -> %5:float32[3]&5 @ f.py:2
aten::view(self=%5, size=[3, 1]) -> %7:float32[3,1]&5 @ f.py:2
aten::ones_like(self=%7, dtype=none) -> %6:float32[3,1]&6 @ f.py:2
aten::{w} -> %8:complex64[3,1]&8 @ f.py:3
aten::{y} -> %9:complex64[3,2]&9 @ f.py:4
aten::view_as_real(self=%9) -> %10:float32[3,2,2]&9 @ f.py:5
result %10 @ f.py:5
finished
");
        match crate::follow(&moonlet::System::parse("s", SYSTEM).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }
}
