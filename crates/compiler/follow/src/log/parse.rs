//! Reads the text of a log.

use std::collections::HashMap;
use std::rc::Rc;
use crate::{Error, LogReason};
use crate::log::ops::Stand;
use crate::log::shapes::misfit;
use crate::log::{Arg, Call, Event, Group, Joined, Log, Module, Tensor};

const TITLE: &str = "moonlet recording 1";

impl Log {
    /// `file` is for errors.
    pub(crate) fn parse(file: &str, text: &str) -> Result<Log, Error> {
        let error = |line: usize, reason: LogReason| Error::Log { file: file.into(), line, reason };
        // a rank that was killed can leave a part of a line
        let text = &text[..text.rfind('\n').map_or(0, |k| k + 1)];
        let mut lines = text.lines().enumerate().map(|(k, l)| (k + 1, l));
        if lines.next().map(|l| l.1) != Some(TITLE) {
            return Err(error(1, LogReason::Title));
        }
        let mut log = Log { rank: 0, ranks: 0, stands: vec![], events: vec![], lines: vec![], modules: vec![] };
        let mut tensors = HashMap::new();
        for (k, line) in lines {
            if let Some(rest) = line.strip_prefix("rank ") {
                let (rank, ranks) = rest.split_once(" of ").and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).ok_or_else(|| error(k, LogReason::Line))?;
                (log.rank, log.ranks) = (rank, ranks);
            } else if let Some(rest) = line.strip_prefix("op ") {
                log.stands.push(Stand::parse(rest).ok_or_else(|| error(k, LogReason::Line))?);
            } else if let Some((name, begins)) = module(line) {
                log.modules.push(Module { name: name.into(), begins, at: log.events.len() });
            } else if !line.starts_with("torch ") {
                let event = Reader { rest: line, tensors: &mut tensors }.event().filter(|_| log.ranks > 0).ok_or_else(|| error(k, LogReason::Line))?;
                if let Event::Op { call, out } = &event
                    && let Some((line, reason)) = misfit(call, out)
                {
                    return Err(Error::Shapes { file: file.into(), at: k, line, reason });
                }
                if let Event::Begin { group, .. } = &event
                    && group.ranks.iter().enumerate().any(|(k, r)| *r >= log.ranks || group.ranks[..k].contains(r))
                {
                    return Err(error(k, LogReason::Group));
                }
                log.events.push(event);
                log.lines.push(k);
            }
        }
        if log.ranks == 0 { Err(error(2, LogReason::NoRank)) } else { Ok(log) }
    }
}

/// `in layers.0.attn` or `out layers.0.attn`: the name, and whether it begins.
fn module(line: &str) -> Option<(&str, bool)> {
    let name = |word| line.strip_prefix(word).filter(|name: &&str| !name.is_empty());
    name("in ").map(|n| (n, true)).or_else(|| name("out ").map(|n| (n, false)))
}

/// `heads·hd`, or `heads*hd`, which means the same.
pub(crate) fn joined(text: &str) -> Joined {
    text.split(['·', '*']).map(|a| a.trim().to_string()).collect()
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
        // new tensors get the numbers after the largest one
        self.until(|c| !c.is_ascii_digit()).parse().ok().filter(|n| i64::try_from(*n).is_ok())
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
                let whole = if self.eat(" of ").is_some() { Some(self.numbers()?) } else { None };
                let axes = self.eat(" axes ").map(|()| std::mem::take(&mut self.rest).split(',').filter(|a| !a.trim().is_empty()).map(joined).collect());
                Event::Input { name, tensor, start, whole, axes }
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
                let mut strides = vec![];
                if self.eat(" strides").is_some() {
                    while self.eat(" %").is_some() {
                        let id = self.number()?;
                        self.eat("=")?;
                        strides.push((id, self.numbers()?));
                    }
                }
                Event::Begin { work, call: Call { op, args, place: self.place()? }, group: Group { name, ranks }, reduce, strides }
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
            "call" => {
                self.eat("call ")?;
                self.number()?;
                self.eat(" ")?;
                let (op, args) = self.call()?;
                Event::Call { call: Call { op, args, place: self.place()? } }
            }
            "called" => {
                self.eat("called ")?;
                self.number()?;
                Event::Called { out: if self.eat(" raised").is_some() { None } else { self.eat(" -> ")?; Some(self.value()?) } }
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
            // no computer has more, and then the number of cells is always a number here
            shape.iter().try_fold(1, |a: i64, n| a.checked_mul(i64::try_from(*n).ok()?.max(1)))?;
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
        Log::parse("r", &format!(r#"moonlet recording 1
torch 2.16.0
rank 1 of 2
{lines}"#)).map(|l| l.events).map_err(|e| e.to_string())
    }

    #[test]
    fn a_tensor_is_described_when_it_changes() {
        let events = read("aten::t_(self=!%0:float32[2,3]&0) -> %0:float32[3,2]&0 @ a b.py:3\nresult %0\n").unwrap();
        let [Event::Op { call, out }, Event::Result { tensor, .. }] = &events[..] else { panic!("{events:?}") };
        assert_eq!((&call.written()[0].shape[..], &tensor.shape[..], call.place.as_str()), (&[2, 3][..], &[3, 2][..], "a b.py:3"));
        assert_eq!(out.tensor(), Some(tensor));
    }

    #[test_case("" => Some(vec![]); "nothing, as in an older recording")]
    #[test_case(" strides %0=[6,1]" => Some(vec![(0, vec![6, 1])]); "one tensor")]
    #[test_case(" strides %0=[6,1] %1=[1,4]" => Some(vec![(0, vec![6, 1]), (1, vec![1, 4])]); "two tensors")]
    #[test_case(" strides %0" => None; "a part of it")]
    fn where_the_cells_are(rest: &str) -> Option<Vec<(usize, Vec<usize>)>> {
        let events = read(&format!("begin 0 c10d::f(a=[%0:int64[4,4]&0, %1:int64[4,4]&1]) group 0 [0,1] reduce sum{rest} @ f.py:1\n")).ok()?;
        let [Event::Begin { strides, reduce, .. }] = &events[..] else { panic!("{events:?}") };
        assert_eq!(reduce.as_deref(), Some("sum"));
        Some(strides.clone())
    }

    #[test_case("aten::view(self=%1, size=[4]) -> %2:float32[4]&1 @ f.py:2\naten::mv(self=%9:float32[3,4]&9, vec=%2) -> %3:float32[3]&3 @ f.py:3\naten::pow(self=%3, exponent=2) -> %4:float32[3]&4 @ f.py:4\n" => true; "a product, and then its square")]
    #[test_case("result %1\n" => true; "the result")]
    #[test_case("aten::mul(self=%1, other=%1) -> %3:float32[2,2]&3 @ f.py:2\n" => false; "its square")]
    #[test_case("aten::mm(self=%1, mat2=%1) -> %3:float32[2,2]&3 @ f.py:2\n" => false; "a product with itself")]
    #[test_case("aten::t(self=%1) -> %2:float32[2,2]&1 @ f.py:2\naten::log(self=%2) -> %3:float32[2,2]&3 @ f.py:3\n" => false; "the logarithm of a view")]
    #[test_case("begin 0 c10d::allreduce_(tensors=[!%1]) group 0 [0,1] reduce sum @ f.py:2\n" => false; "an exchange, after which anything can come")]
    fn a_softmax_that_only_weighs(after: &str) -> bool {
        let lines = format!("aten::softmax(self=%0:float32[2,2]&0, dim=1) -> %1:float32[2,2]&1 @ f.py:1\n{after}finished\n");
        Log::parse("r", &format!(r#"moonlet recording 1
torch 2.16.0
rank 1 of 2
{lines}"#)).unwrap().only_weighs(0)
    }

    #[test_case("in layers.0" => Ok(0); "begins")]
    #[test_case("out my layer" => Ok(0); "a name with a space")]
    #[test_case("in " => Err("r:4: this line is not in a form that is known".into()); "no name")]
    #[test_case("inside layers.0" => Err("r:4: this line is not in a form that is known".into()); "another word")]
    fn lines_of_a_module(line: &str) -> Result<usize, String> {
        read(&format!("{line}\n")).map(|events| events.len())
    }

    #[test_case("[0,1]" => true; "both")]
    #[test_case("[1]" => true; "one")]
    #[test_case("[0,2]" => false; "one that the run does not have")]
    #[test_case("[1,1]" => false; "one twice")]
    fn ranks_of_a_group(ranks: &str) -> bool {
        match read(&format!("begin 0 c10d::barrier() group 0 {ranks} @ f.py:1\n")) {
            Ok(_) => true,
            Err(e) => {
                assert_eq!(e, "r:4: a group has a rank twice, or one that the run does not have");
                false
            }
        }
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

    #[test_case("__or__" => "aten::bitwise_or"; "or")]
    #[test_case("__and__" => "aten::bitwise_and"; "and")]
    #[test_case("__xor__" => "aten::__xor__"; "another one")]
    fn an_operator_by_its_name(op: &str) -> String {
        let events = read(&format!("aten::{op}(self=%0:bool[4]&0, other=%0) -> %1:bool[4]&1 @ f.py:1\n")).unwrap();
        let [Event::Op { call, .. }] = &events[..] else { panic!("{events:?}") };
        call.op.clone()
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
    #[test_case("input w %0:float32[4]&0 at [4] of [8] axes a\n" => true; "a piece of a tensor that PyTorch divided")]
    #[test_case("aten::mm(self=%7, mat2=%7) -> none @ a.py:1\n" => false; "a tensor that was not described")]
    #[test_case("aten::silu(self=1.5) -> none @ a.py:1 \nfinished now\n" => false; "more on a line")]
    fn lines(text: &str) -> bool {
        read(text).is_ok()
    }

    /// A tensor without dimensions has no names of axes, which is not one name without letters.
    #[test_case(" axes " => 0; "none")]
    #[test_case(" axes a, b" => 2; "two")]
    fn names_of_axes(text: &str) -> usize {
        axes(text).len()
    }

    #[test_case(" axes a·b,c"; "with a dot")]
    #[test_case(" axes a * b, c"; "with a star")]
    fn axes_in_one_dimension(text: &str) {
        assert_eq!(axes(text), [vec!["a", "b"], vec!["c"]]);
    }

    fn axes(text: &str) -> Vec<Vec<String>> {
        let Event::Input { axes: Some(axes), .. } = read(&format!("input w %0:float32[]&0{text}\n")).unwrap().remove(0) else { panic!() };
        axes
    }

    #[test_case("moonlet recording 2\n", "a.rec:1: this is not a recording of this version"; "another version")]
    #[test_case("moonlet recording 1\ntorch 2.16.0\n", "a.rec:2: the recording does not say which rank it is from"; "no rank")]
    #[test_case("moonlet recording 1\nrank 0 of 2\nhello\n", "a.rec:3: this line is not in a form that is known"; "another line")]
    fn errors(text: &str, want: &str) {
        assert!(Log::parse("a.rec", text).unwrap_err().to_string().starts_with(want));
    }

    /// A file of another version cannot be repaired, and any other line that is wrong says nothing sure of the cause.
    #[test_case("moonlet log 1\nrank 0 of 2\n" => Some("record the program again, with `moonlet.torch.Recorder` of this version".into()); "another version")]
    #[test_case("moonlet recording 1\nrank 0 of 2\nhello\n" => None; "another line")]
    fn what_helps(text: &str) -> Option<String> {
        Log::parse("rank0.rec", text).unwrap_err().help().map(String::from)
    }
}
