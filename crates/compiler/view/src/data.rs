//! What the page draws, as JSON.

use super::windows::{Window, Windows};
use super::{Error, Page};
use moonlet::ops::Kind;
use moonlet::verify::Levels;
use moonlet::{Digit, Instr, Layer, MarkKind, Name, Placement, System, Type, Value, ValueName};
use moonlet_cost::{schedule, Exposed, Fact, Seconds, Times, Work};
use moonlet_utils::json::{list, number, or_null, text};
use std::collections::{BTreeMap, HashMap};

/// What a device has of a value: from where to where on every axis, and for a part of a sum its number and how many there are.
type Share = (Vec<(usize, usize)>, Option<(usize, usize)>);

pub struct Data<'a> {
    file: &'a str,
    /// Without loops.
    system: System,
    levels: Levels,
    facts: &'a [Fact],
    clocks: Vec<Clock<'a>>,
    /// Why a line communicates, by its name.
    why: &'a HashMap<String, String>,
    /// The JSON of `moonlet run --times`, and its file.
    measured: Option<(&'a str, &'a str)>,
    placement: Option<&'a str>,
}

/// When the lines run, and where that is from.
struct Clock<'a> {
    id: &'static str,
    /// The file with the speeds. `None` if only the order is known.
    speeds: Option<&'a str>,
    overlap: bool,
    hidden: Option<f64>,
    /// The communication that is not hidden, for the estimate with overlap.
    exposed: Option<Vec<Exposed>>,
    times: Times,
}

impl<'a> Data<'a> {
    pub fn new(page: &'a Page) -> Result<Data<'a>, Error> {
        let facts = &page.facts[..];
        let system = page.system.clone().unroll()?;
        let step = |f: &Fact| if f.work.kind() == "load" { 0.0 } else { 1.0 };
        let mut clocks = vec![Clock::new("order", None, facts, &facts.iter().map(step).collect::<Vec<_>>(), true)];
        if let Some((name, model)) = page.speeds {
            let time = |f: &Fact| f.work.time(model).map_err(|why| Error::NoTime { line: f.at.clone(), why: why.to_string() });
            let seconds = facts.iter().map(time).collect::<Result<Vec<_>, _>>()?;
            clocks.extend([true, false].map(|overlap| Clock::new("estimate", Some(name), facts, &seconds, overlap)));
        }
        let measured = page.measured.map(|(file, printed)| {
            let last = printed.lines().last().filter(|l| l.starts_with("{\"warning\""));
            last.map(|l| (file, l)).ok_or(Error::NoTimes { file: file.to_string() })
        });
        Ok(Data { file: page.file, levels: system.levels()?, system, facts, clocks, why: &page.why, measured: measured.transpose()?, placement: page.placement })
    }

    /// `Err` if the other plan reads other tensors, or gives something else. Whether both compute the same is not looked at.
    pub fn same_model(&self, other: &Data) -> Result<(), Error> {
        let differ = |what: &'static str, [a, b]: [Vec<String>; 2]| {
            let only = |x: &[String], y: &[String]| x.iter().find(|n| !y.contains(n)).cloned();
            let (file, name) = match (only(&a, &b), only(&b, &a)) {
                (Some(name), _) => (self.file, name),
                (None, Some(name)) => (other.file, name),
                (None, None) => return Ok(()),
            };
            Err(Error::OtherModel { files: [self.file.to_string(), other.file.to_string()], only: file.to_string(), what, name })
        };
        differ("reads", [self.read(), other.read()])?;
        differ("returns", [self.returned(), other.returned()])
    }

    /// The names of the tensors that the plan loads.
    fn read(&self) -> Vec<String> {
        let source = |i: &Instr| if let Kind::Load { source, .. } = i.op.kind() { Some(source.to_string()) } else { None };
        self.system.program.instrs.iter().filter_map(|p| source(&p.instr)).collect()
    }

    /// What the plan returns, with its whole sizes.
    fn returned(&self) -> Vec<String> {
        let made = |v: &ValueName| self.system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name == *v);
        let sizes = |v: &Value| v.ty.axes.iter().map(|a| format!("{}:{}", a.name, a.size.most().map_or("?".to_string(), |n| n.to_string()))).collect::<Vec<_>>().join(", ");
        self.system.returns.iter().map(|v| format!("{v} : {{{}}}", made(v).map(sizes).unwrap_or_default())).collect()
    }

    pub fn json(&self) -> String {
        let instrs = self.system.program.instrs.iter().map(|p| &p.instr);
        let made: Vec<&Value> = instrs.flat_map(|i| i.outs()).collect();
        let windows = Windows::new(self.system.program.instrs.iter().map(|p| &p.instr));
        let numbers: HashMap<&ValueName, usize> = made.iter().enumerate().map(|(k, v)| (&v.name, k)).collect();
        let lines = self.system.program.instrs.iter().zip(self.facts).map(|(p, f)| self.line(&p.to_string(), &p.instr, f, (&numbers, &windows)));
        let levels = self.levels.levels.iter().zip(self.system.topology.graph().map(|g| g.levels).unwrap_or_default()).map(|(l, g)| {
            let shape = g.shape.word().unwrap_or("switch");
            format!("{{\"name\": {}, \"count\": {}, \"link\": {}, \"bw\": {}, \"shape\": \"{shape}\"}}", text(l.name.as_str()), l.count, text(l.link.as_str()), or_null(g.link.bw))
        });
        let returns = self.system.returns.iter().filter_map(|v| numbers.get(v)).map(|k| k.to_string());
        let measured = self.measured.as_ref().map(|(file, json)| format!("{{\"file\": {}, \"json\": {}}}", text(file), text(json)));
        format!(
            "{{\"file\": {},\n\"top\": {},\n\"levels\": {},\n\"digits\": {{{}}},\n\"along\": {},\n\"returns\": {},\n\"values\": [\n{}\n],\n\"lines\": [\n{}\n],\n\"clocks\": [\n{}\n],\n\"placement\": {},\n\"measured\": {}}}",
            text(self.file),
            or_null(self.system.topology.levels.last().map(|l| text(l.name.as_str()))),
            list(levels),
            self.digits().join(", "),
            or_null(windows.along.as_ref().map(|(axis, _)| text(axis.as_str()))),
            list(returns),
            made.iter().map(|v| self.value(v, &windows)).collect::<Vec<_>>().join(",\n"),
            lines.collect::<Vec<_>>().join(",\n"),
            self.clocks.iter().map(|c| c.json(self.facts)).collect::<Vec<_>>().join(",\n"),
            or_null(self.placement.map(text)),
            or_null(measured)
        )
    }

    fn line(&self, written: &str, i: &Instr, f: &Fact, (numbers, windows): (&HashMap<&ValueName, usize>, &Windows)) -> String {
        let layer = if let Some(Layer::Number(n)) = &i.id.layer { Some(*n) } else { None };
        let (does, size, bytes) = match (&f.work, i.op.kind()) {
            (Work::Comm(c), _) => ("comm", c.group_size, c.bytes_in),
            (Work::Compute(c), Kind::Load { .. }) => ("load", 1, c.bytes_written),
            (Work::Compute(c), _) => ("compute", 1, c.bytes_written),
        };
        let ids = |all: Vec<&ValueName>| list(all.into_iter().filter_map(|v| numbers.get(v)).map(|k| k.to_string()));
        // which cells each operand reads, by the split that the line writes
        let operands = i.op.written_axes().iter().filter_map(|o| {
            let axes = o.axes.iter().map(|a| format!("[{}, {}]", text(a.name.as_str()), list(a.split.iter().map(|d| text(&d.to_string())))));
            Some(format!("[{}, {}]", numbers.get(&o.value)?, list(axes)))
        });
        let level = i.op.level().or_else(|| if let Kind::Send { hops, .. } = i.op.kind() { hops.first().map(|h| &h.digit.level) } else { None });
        let order = i.op.named_attrs().find(|(key, _)| *key == "order").map(|(_, a)| text(&a.to_string()));
        format!(
            "{{\"level\": {}, \"order\": {}, \"operands\": {}, \"at\": {}, \"lane\": {}, \"text\": {}, \"op\": {}, \"does\": \"{does}\", \"layer\": {}, \"piece\": {}, \"after\": {}, \"devices\": {}, \"group\": {size}, \"bytes\": {bytes}, \"muls\": {}, \"reads\": {}, \"makes\": {}, \"why\": {}}}",
            or_null(level.map(|l| text(l.as_str()))),
            or_null(order),
            list(operands),
            text(&f.at),
            text(&f.binary),
            text(written),
            text(i.op.mnemonic()),
            or_null(layer),
            or_null(windows.piece(i)),
            list(f.after.iter().map(|a| a.to_string())),
            list(f.devices.iter().map(|d| d.to_string())),
            or_null(if let Work::Compute(c) = &f.work { c.muls } else { None }),
            ids(i.reads()),
            ids(i.outs().map(|o| &o.name).collect()),
            or_null(self.why.get(&f.at).map(|w| text(w)))
        )
    }

    /// The value, and which cells each device has. Devices that have the same are together.
    fn value(&self, v: &Value, windows: &Windows) -> String {
        let ty = &v.ty;
        let axes = ty.axes.iter().map(|a| {
            let over = list(a.split.iter().map(|d| text(&d.to_string())));
            let window = windows.of(&v.name, &a.name).map(|Window { of, from, whole }| format!("[{}, {from}, {whole}]", text(of.as_str())));
            format!(
                "{{\"name\": {}, \"size\": {}, \"actual\": {}, \"bound\": {}, \"over\": {over}, \"window\": {}}}",
                text(a.name.as_str()), or_null(a.size.most()), or_null(a.size.actual().or(a.size.bound())), a.size.bound().is_some(), or_null(window)
            )
        });
        let mut has: BTreeMap<Share, Vec<usize>> = BTreeMap::new();
        let devices = self.levels.levels.iter().map(|l| l.count).product::<usize>();
        for d in (0..devices).filter(|d| ty.owner.iter().all(|c| self.at(*d, std::slice::from_ref(&c.digit)).0 == c.index)) {
            let cells = ty.axes.iter().map(|a| {
                let (k, of) = self.at(d, &a.split);
                let each = a.size.most().unwrap_or(0) / of;
                (k * each, (k + 1) * each)
            });
            let parts = partial(ty);
            has.entry((cells.collect(), (!parts.is_empty()).then(|| self.at(d, &parts)))).or_default().push(d);
        }
        let has = has.into_iter().map(|((cells, part), devices)| {
            let bytes = ty.elem.dtype.bytes(cells.iter().map(|(a, b)| (b - a) as u64).product());
            let cells = list(cells.into_iter().map(|(a, b)| format!("[{a}, {b}]")));
            let part = or_null(part.map(|(k, of)| format!("[{k}, {of}]")));
            format!("{{\"devices\": {}, \"cells\": {cells}, \"part\": {part}, \"bytes\": {bytes}}}", list(devices.iter().map(|d| d.to_string())))
        });
        let whole = ty.axes.iter().try_fold(1u64, |n, a| n.checked_mul(a.size.most()? as u64)).map(|n| ty.elem.dtype.bytes(n));
        format!("{{\"name\": {}, \"type\": {}, \"bytes\": {}, \"axes\": {}, \"over\": {}, \"has\": {}}}", text(&v.name.to_string()), text(&ty.to_string()), or_null(whole), list(axes), list(partial(ty).iter().map(|d| text(&d.to_string()))), list(has))
    }

    /// Where the number of a device has each digit: how far apart two devices are that differ by one in it, and its count.
    fn digits(&self) -> Vec<String> {
        let of = |name: &Name, part| Digit { level: name.clone(), part };
        let all = self.levels.levels.iter().flat_map(|l| std::iter::once(of(&l.name, None)).chain(l.parts.iter().map(|n| of(&l.name, Some(*n)))));
        all.filter_map(|d| Some((self.levels.place(&d)?, d))).map(|((step, count), d)| format!("{}: [{step}, {count}]", text(&d.to_string()))).collect()
    }

    /// Which piece a device has of what is divided over these digits, the most significant first, and how many pieces there are.
    fn at(&self, device: usize, digits: &[Digit]) -> (usize, usize) {
        digits.iter().filter_map(|d| self.levels.place(d)).fold((0, 1), |(k, of), (stride, count)| (k * count + device / stride % count, of * count))
    }
}

/// The digits over which a value is a partial sum.
fn partial(ty: &Type) -> Vec<Digit> {
    let Placement::Marks(all) = &ty.placement else { return vec![] };
    all.iter().filter(|m| m.kind == MarkKind::Partial).map(|m| m.digit.clone()).collect()
}

impl<'a> Clock<'a> {
    fn new(id: &'static str, speeds: Option<&'a str>, facts: &[Fact], seconds: &[Seconds], overlap: bool) -> Clock<'a> {
        let found = (overlap && speeds.is_some()).then(|| schedule(facts, seconds));
        let hidden = found.as_ref().and_then(|s| s.hidden);
        Clock { id, speeds, overlap, hidden, exposed: found.map(|s| s.exposed), times: Times::new(facts, seconds, overlap) }
    }

    /// For every line, when it begins and ends on which devices.
    fn json(&self, facts: &[Fact]) -> String {
        let numbers = |all: &[usize]| list(all.iter().map(|d| d.to_string()));
        let exposed = self.exposed.as_ref().map(|all| list(all.iter().map(|e| format!("{{\"at\": {}, \"seconds\": {}, \"why\": {}}}", text(&e.at), number(e.seconds), text(&e.to_string())))));
        let spans = (0..facts.len()).map(|i| list(self.times.spans(i).iter().map(|s| format!("[{}, {}, {}]", number(s.start), number(s.end), numbers(&s.devices)))));
        format!(
            "{{\"id\": \"{}\", \"speeds\": {}, \"overlap\": {}, \"hidden\": {}, \"exposed\": {}, \"spans\": {}}}",
            self.id, or_null(self.speeds.map(text)), self.overlap, or_null(self.hidden), or_null(exposed), list(spans)
        )
    }
}
