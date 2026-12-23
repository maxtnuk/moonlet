//! What one rank wrote down while it ran. `moonlet.torch` writes it, and its documentation describes the lines.

use crate::{Error, LogReason};
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

const TITLE: &str = "moonlet log 1";

#[derive(Debug, Clone)]
pub(crate) struct Log {
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
    pub(crate) events: Vec<Event>,
}

impl Log {
    /// Whether nothing but products with other tensors read what the operation number `at` made, as those of an attention do. Then nothing can make
    /// up for other numbers in a softmax. Something else can: the squares of `softmax(x · 0.5)`, divided by their sum, are `softmax(x)`.
    ///
    /// ```text
    /// p = softmax(s), y = p @ v                  yes
    /// p = softmax(s), q = p * p, y = q / q.sum() no
    /// ```
    pub(crate) fn only_weighs(&self, at: usize) -> bool {
        let Some(Event::Op { out, .. }) = self.events.get(at) else { return false };
        let mut same: BTreeSet<usize> = out.tensors().into_iter().map(|(t, _)| t.id).collect();
        for e in &self.events[at + 1..] {
            let (Event::Op { call, .. } | Event::Begin { call, .. }) = e else { continue };
            let read = call.args.iter().flat_map(|(_, a)| a.tensors()).filter(|(t, _)| same.contains(&t.id)).count();
            match (e, call.op.strip_prefix("aten::").unwrap_or(&call.op)) {
                _ if read == 0 => {}
                (Event::Op { out, .. }, "view" | "_unsafe_view" | "reshape" | "expand" | "t" | "transpose" | "permute" | "unsqueeze" | "squeeze" | "clone" | "contiguous" | "detach" | "alias" | "_to_copy") => {
                    same.extend(out.tensors().into_iter().map(|(t, _)| t.id));
                }
                (Event::Op { .. }, "matmul" | "mm" | "bmm" | "mv") if read == 1 => {}
                _ => return false,
            }
        }
        true
    }
}

/// A tensor as it was when the line was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Tensor {
    pub(crate) id: usize,
    /// As PyTorch calls it: `float32`.
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    /// Tensors with the same number share cells.
    pub(crate) memory: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Arg {
    /// `!%3` is written to.
    Tensor { tensor: Rc<Tensor>, written: bool },
    List(Vec<Arg>),
    Number(f64),
    Bool(bool),
    None,
    Text(String),
    /// `?Generator`: something that the log does not show.
    Other(String),
}

impl Arg {
    pub(crate) fn tensor(&self) -> Option<&Rc<Tensor>> {
        if let Arg::Tensor { tensor, .. } = self { Some(tensor) } else { None }
    }

    /// The tensors in it, also those in lists, and whether each is written to.
    pub(crate) fn tensors(&self) -> Vec<(&Rc<Tensor>, bool)> {
        match self {
            Arg::Tensor { tensor, written } => vec![(tensor, *written)],
            Arg::List(all) => all.iter().flat_map(|a| a.tensors()).collect(),
            _ => vec![],
        }
    }

    pub(crate) fn whole(&self) -> Option<i64> {
        if let Arg::Number(n) = self { Some(*n as i64).filter(|k| *k as f64 == *n) } else { None }
    }
}

/// An operation with its arguments, all of them, also those that have their default.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Call {
    /// `aten::mm`, without the name of the variant.
    pub(crate) op: String,
    pub(crate) args: Vec<(String, Arg)>,
    /// The line of the source.
    pub(crate) place: String,
}

impl Call {
    pub(crate) fn arg(&self, name: &str) -> &Arg {
        self.args.iter().find(|(n, _)| n == name).map_or(&Arg::None, |(_, a)| a)
    }

    /// `x[mask] = 0` is `masked_fill_` from PyTorch 2.16 on, and `index_put_` in 2.14. Of several numbers each goes to another cell, and a mask with
    /// fewer dimensions counts them from the first one here, and from the last one there.
    fn renamed(self) -> Call {
        let (Arg::List(at), Some(value), Some(x)) = (self.arg("indices"), self.arg("values").tensor(), self.arg("self").tensor()) else { return self };
        let [Arg::Tensor { tensor: mask, .. }] = &at[..] else { return self };
        let fills = self.op == "aten::index_put_" && *self.arg("accumulate") == Arg::Bool(false);
        if !fills || mask.dtype != "bool" || mask.shape != x.shape || !value.shape.is_empty() {
            return self;
        }
        let args = ["self", "mask", "value"].iter().zip([self.arg("self"), &at[0], self.arg("values")]).map(|(n, a)| (n.to_string(), a.clone())).collect();
        Call { op: "aten::masked_fill_".into(), args, place: self.place }
    }

    pub(crate) fn written(&self) -> Vec<&Rc<Tensor>> {
        self.args.iter().flat_map(|(_, a)| a.tensors()).filter(|(_, w)| *w).map(|(t, _)| t).collect()
    }
}

/// The ranks that communicate, in the order of their numbers within the group.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Group {
    pub(crate) name: String,
    pub(crate) ranks: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event {
    Input { name: String, tensor: Rc<Tensor>, start: Option<Vec<usize>>, axes: Option<Vec<String>> },
    Op { call: Call, out: Arg },
    /// Written before the call, so that a rank which hangs says where.
    Begin { work: usize, call: Call, group: Group, reduce: Option<String> },
    /// The call returned. The work can still be going on.
    Began { work: usize, out: Arg },
    Waited { work: usize },
    /// The program asked in another way than `wait` whether the work is done.
    Asked { work: usize, how: String },
    /// The place is empty in a log that was written before the line had one.
    Result { tensor: Rc<Tensor>, place: String },
    Stopped { error: String },
    Finished,
}

/// Reads the log of one rank. `file` is for errors.
pub(crate) fn parse(file: &str, text: &str) -> Result<Log, Error> {
    let error = |line: usize, reason: LogReason| Error::Log { file: file.into(), line, reason };
    // a rank that was killed can leave a part of a line
    let text = &text[..text.rfind('\n').map_or(0, |k| k + 1)];
    let mut lines = text.lines().enumerate().map(|(k, l)| (k + 1, l));
    if lines.next().map(|l| l.1) != Some(TITLE) {
        return Err(error(1, LogReason::Title));
    }
    let mut log = Log { rank: 0, ranks: 0, events: vec![] };
    let mut tensors = HashMap::new();
    for (k, line) in lines {
        if let Some(rest) = line.strip_prefix("rank ") {
            let (rank, ranks) = rest.split_once(" of ").and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).ok_or_else(|| error(k, LogReason::Line))?;
            (log.rank, log.ranks) = (rank, ranks);
        } else if !line.starts_with("torch ") {
            let event = Reader { rest: line, tensors: &mut tensors }.event().filter(|_| log.ranks > 0);
            log.events.push(event.ok_or_else(|| error(k, LogReason::Line))?);
        }
    }
    if log.ranks == 0 { Err(error(2, LogReason::NoRank)) } else { Ok(log) }
}

struct Reader<'a, 'b> {
    rest: &'a str,
    /// Each as it was last described.
    tensors: &'b mut HashMap<usize, Rc<Tensor>>,
}

impl<'a> Reader<'a, '_> {
    fn eat(&mut self, what: &str) -> Option<()> {
        self.rest = self.rest.strip_prefix(what)?;
        Some(())
    }

    fn until(&mut self, end: impl Fn(char) -> bool) -> &'a str {
        let (a, b) = self.rest.split_at(self.rest.find(end).unwrap_or(self.rest.len()));
        self.rest = b;
        a
    }

    fn number(&mut self) -> Option<usize> {
        self.until(|c| !c.is_ascii_digit()).parse().ok()
    }

    fn numbers(&mut self) -> Option<Vec<usize>> {
        self.eat("[")?;
        let inside = self.until(|c| c == ']');
        self.eat("]")?;
        inside.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse().ok()).collect()
    }

    fn end(&self) -> Option<()> {
        self.rest.is_empty().then_some(())
    }

    fn event(&mut self) -> Option<Event> {
        let word = self.rest.split([' ', '(']).next()?;
        let event = match word {
            "input" => {
                self.eat("input ")?;
                let name = self.until(|c| c == ' ').to_string();
                self.eat(" ")?;
                let tensor = self.tensor()?;
                let start = if self.eat(" at ").is_some() { Some(self.numbers()?) } else { None };
                let axes = if self.eat(" axes ").is_some() { Some(std::mem::take(&mut self.rest).split(',').map(|a| a.trim().to_string()).collect()) } else { None };
                Event::Input { name, tensor, start, axes }
            }
            "begin" => {
                self.eat("begin ")?;
                let work = self.number()?;
                self.eat(" ")?;
                let (op, args) = self.call()?;
                self.eat(" group ")?;
                let name = self.until(|c| c == ' ').to_string();
                self.eat(" ")?;
                let ranks = self.numbers()?;
                let reduce = if self.eat(" reduce ").is_some() { Some(self.until(|c| c == ' ').to_string()) } else { None };
                Event::Begin { work, call: Call { op, args, place: self.place()? }, group: Group { name, ranks }, reduce }
            }
            "began" => {
                self.eat("began ")?;
                let work = self.number()?;
                self.eat(" -> ")?;
                Event::Began { work, out: self.value()? }
            }
            "waited" => {
                self.eat("waited ")?;
                Event::Waited { work: self.number()? }
            }
            "asked" => {
                self.eat("asked ")?;
                let work = self.number()?;
                self.eat(" ")?;
                Event::Asked { work, how: std::mem::take(&mut self.rest).into() }
            }
            "result" => {
                self.eat("result ")?;
                let tensor = self.tensor()?;
                Event::Result { tensor, place: if self.rest.is_empty() { String::new() } else { self.place()? } }
            }
            "stopped" => {
                self.eat("stopped ")?;
                Event::Stopped { error: std::mem::take(&mut self.rest).into() }
            }
            "finished" => {
                self.eat("finished")?;
                Event::Finished
            }
            _ => {
                let (op, args) = self.call()?;
                self.eat(" -> ")?;
                let out = self.value()?;
                Event::Op { call: Call { op, args, place: self.place()? }.renamed(), out }
            }
        };
        self.end()?;
        Some(event)
    }

    fn place(&mut self) -> Option<String> {
        self.eat(" @ ")?;
        Some(std::mem::take(&mut self.rest).into())
    }

    fn call(&mut self) -> Option<(String, Vec<(String, Arg)>)> {
        let op = self.until(|c| c == '(').to_string();
        self.eat("(")?;
        let mut args = vec![];
        while self.eat(")").is_none() {
            if !args.is_empty() {
                self.eat(", ")?;
            }
            let name = self.until(|c| c == '=').to_string();
            self.eat("=")?;
            args.push((name, self.value()?));
        }
        op.contains("::").then_some((op, args))
    }

    /// `%2:float32[6,8]&2`, or only `%2` if nothing changed since the last time.
    fn tensor(&mut self) -> Option<Rc<Tensor>> {
        self.eat("%")?;
        let id = self.number()?;
        if self.eat(":").is_some() {
            let dtype = self.until(|c| c == '[').to_string();
            let shape = self.numbers()?;
            self.eat("&")?;
            let memory = self.number()?;
            self.tensors.insert(id, Rc::new(Tensor { id, dtype, shape, memory }));
        }
        self.tensors.get(&id).cloned()
    }

    fn value(&mut self) -> Option<Arg> {
        Some(match self.rest.chars().next()? {
            '%' => Arg::Tensor { tensor: self.tensor()?, written: false },
            '!' => {
                self.eat("!")?;
                Arg::Tensor { tensor: self.tensor()?, written: true }
            }
            '[' => {
                self.eat("[")?;
                let mut all = vec![];
                while self.eat("]").is_none() {
                    if !all.is_empty() {
                        self.eat(", ")?;
                    }
                    all.push(self.value()?);
                }
                Arg::List(all)
            }
            '\'' => {
                self.eat("'")?;
                let text = self.until(|c| c == '\'').to_string();
                self.eat("'")?;
                Arg::Text(text)
            }
            '?' => {
                self.eat("?")?;
                Arg::Other(self.until(|c| !c.is_alphanumeric() && c != '_').into())
            }
            _ => match self.until(|c| matches!(c, ',' | ')' | ']' | ' ')) {
                "none" => Arg::None,
                "true" => Arg::Bool(true),
                "false" => Arg::Bool(false),
                n => Arg::Number(n.parse().ok()?),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn read(lines: &str) -> Result<Vec<Event>, String> {
        parse("r", &format!("moonlet log 1\ntorch 2.16.0\nrank 1 of 2\n{lines}")).map(|l| l.events).map_err(|e| e.to_string())
    }

    #[test]
    fn a_tensor_is_described_when_it_changes() {
        let events = read("aten::t_(self=!%0:float32[2,3]&0) -> %0:float32[3,2]&0 @ a b.py:3\nresult %0\n").unwrap();
        let [Event::Op { call, out }, Event::Result { tensor, .. }] = &events[..] else { panic!("{events:?}") };
        assert_eq!((&call.written()[0].shape[..], &tensor.shape[..], call.place.as_str()), (&[2, 3][..], &[3, 2][..], "a b.py:3"));
        assert_eq!(out.tensor(), Some(tensor));
    }

    #[test_case("aten::view(self=%1, size=[4]) -> %2:float32[4]&1 @ f.py:2\naten::mv(self=%9:float32[3,4]&9, vec=%2) -> %3:float32[3]&3 @ f.py:3\naten::pow(self=%3, exponent=2) -> %4:float32[3]&4 @ f.py:4\n" => true; "a product, and then its square")]
    #[test_case("result %1\n" => true; "the result")]
    #[test_case("aten::mul(self=%1, other=%1) -> %3:float32[2,2]&3 @ f.py:2\n" => false; "its square")]
    #[test_case("aten::mm(self=%1, mat2=%1) -> %3:float32[2,2]&3 @ f.py:2\n" => false; "a product with itself")]
    #[test_case("aten::t(self=%1) -> %2:float32[2,2]&1 @ f.py:2\naten::log(self=%2) -> %3:float32[2,2]&3 @ f.py:3\n" => false; "the logarithm of a view")]
    #[test_case("begin 0 c10d::allreduce_(tensors=[!%1]) group 0 [0,1] reduce sum @ f.py:2\n" => false; "an exchange, after which anything can come")]
    fn a_softmax_that_only_weighs(after: &str) -> bool {
        let lines = format!("aten::softmax(self=%0:float32[2,2]&0, dim=1) -> %1:float32[2,2]&1 @ f.py:1\n{after}finished\n");
        parse("r", &format!("moonlet log 1\ntorch 2.16.0\nrank 1 of 2\n{lines}")).unwrap().only_weighs(0)
    }

    #[test_case("indices=[%1:bool[4]&1], values=%2:int64[]&2, accumulate=false" => "aten::masked_fill_ self mask value"; "one number for a mask")]
    #[test_case("indices=[%1:bool[4]&1], values=%2:int64[]&2, accumulate=true" => "aten::index_put_ self indices values accumulate"; "added")]
    #[test_case("indices=[%1:bool[4]&1], values=%2:int64[3]&2, accumulate=false" => "aten::index_put_ self indices values accumulate"; "several numbers")]
    #[test_case("indices=[%1:int64[4]&1], values=%2:int64[]&2, accumulate=false" => "aten::index_put_ self indices values accumulate"; "numbers of cells")]
    #[test_case("indices=[none, %1:bool[4]&1], values=%2:int64[]&2, accumulate=false" => "aten::index_put_ self indices values accumulate"; "a mask of the second dimension")]
    fn a_mask_in_another_version(rest: &str) -> String {
        let events = read(&format!("aten::index_put_(self=!%0:int64[4]&0, {rest}) -> %0 @ f.py:1\n")).unwrap();
        let [Event::Op { call, .. }] = &events[..] else { panic!("{events:?}") };
        assert_eq!((call.written()[0].id, call.place.as_str()), (0, "f.py:1"));
        [vec![call.op.as_str()], call.args.iter().map(|a| a.0.as_str()).collect()].concat().join(" ")
    }

    #[test_case("result %0:float32[]&0 @ a b.py:3\n" => Some("a b.py:3".to_string()); "with its place")]
    #[test_case("result %0:float32[]&0\n" => Some(String::new()); "from an earlier version")]
    #[test_case("result %0:float32[]&0 a.py:3\n" => None; "something else after it")]
    fn a_result(line: &str) -> Option<String> {
        read(line).ok().map(|events| match &events[..] {
            [Event::Result { place, .. }] => place.clone(),
            _ => panic!("{events:?}"),
        })
    }

    #[test]
    fn a_line_that_was_cut_off_is_left_out() {
        assert_eq!(read("finished\nbegin 0 c10d::allr").unwrap(), [Event::Finished]);
    }

    #[test_case("begin 3 c10d::allreduce_(tensors=[%0:float64[]&0], process_group=?ProcessGroup, timeout=-1) group g [0,1] reduce sum @ a.py:1\n" => true; "a collective")]
    #[test_case("input w %0:float32[4]&0 at [4] axes a\n" => true; "an input")]
    #[test_case("aten::mm(self=%7, mat2=%7) -> none @ a.py:1\n" => false; "a tensor that was not described")]
    #[test_case("aten::silu(self=1.5) -> none @ a.py:1 \nfinished now\n" => false; "more on a line")]
    fn lines(text: &str) -> bool {
        read(text).is_ok()
    }

    #[test_case("moonlet log 2\n", "a.log:1: this is not a log of this version"; "another version")]
    #[test_case("moonlet log 1\ntorch 2.16.0\n", "a.log:2: the log does not say which rank it is from"; "no rank")]
    #[test_case("moonlet log 1\nrank 0 of 2\nhello\n", "a.log:3: this line is not in a form that is known"; "another line")]
    fn errors(text: &str, want: &str) {
        assert!(parse("a.log", text).unwrap_err().to_string().starts_with(want));
    }
}
