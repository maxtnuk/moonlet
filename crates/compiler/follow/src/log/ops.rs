//! The lines about functions that stand for one instruction of the system: `ops=` of `moonlet.torch`.
//!
//! ```text
//! op delta_rule chunk_gated_delta_rule model.py:613 [1, tok, khead·per, vd]      once, with the axes of each result if they are said
//! call 0 op::delta_rule(query=%7, chunk_size=64) @ model.py:962                  then all that the function does
//! called 0 -> [%31, none]                                                        or `called 0 raised`
//! ```

use crate::log::parse::joined;
use crate::log::{Arg, Call, Event, Joined, Log};

/// A function that stands for an instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stand {
    pub(crate) op: String,
    pub(crate) function: String,
    pub(crate) place: String,
    /// For each result what its dimensions are, `1` for one of one cell. Empty if the program does not say it.
    pub(crate) axes: Vec<Vec<Joined>>,
}

impl Stand {
    /// What stands after `op `.
    pub(crate) fn parse(text: &str) -> Option<Stand> {
        let (head, axes) = text.split_at(text.find(" [").unwrap_or(text.len()));
        let mut words = head.splitn(3, ' ');
        let mut word = || words.next().filter(|w| !w.is_empty()).map(String::from);
        let (op, function, place) = (word()?, word()?, word()?);
        let one = |a: &str| Some(a.strip_suffix(']')?.split(',').map(joined).collect());
        Some(Stand { op, function, place, axes: axes.split(" [").skip(1).map(one).collect::<Option<_>>()? })
    }
}

impl Call {
    /// The instruction that this function stands for.
    pub(crate) fn stands_for(&self) -> &str {
        self.op.strip_prefix("op::").unwrap_or(&self.op)
    }

    /// The arguments that are no tensors and hold none, as the program has them: `chunk_size=64`.
    pub(crate) fn settings(&self) -> Vec<String> {
        self.args.iter().filter(|(_, a)| a.tensors().is_empty()).map(|(n, a)| format!("{n}={}", a.text())).collect()
    }
}

impl Arg {
    /// As Python writes it.
    fn text(&self) -> String {
        match self {
            Arg::Tensor { .. } => "a tensor".into(),
            Arg::List(all) => format!("[{}]", all.iter().map(|a| a.text()).collect::<Vec<_>>().join(", ")),
            Arg::Number(n) => n.to_string(),
            Arg::Bool(true) => "True".into(),
            Arg::Bool(false) => "False".into(),
            Arg::None => "None".into(),
            Arg::Text(t) => format!("'{t}'"),
            Arg::Other(kind) => format!("a {kind}"),
        }
    }
}

impl Log {
    /// How often a function that stands for this instruction gave a result.
    pub(crate) fn calls_of(&self, op: &str) -> usize {
        let mut own = false;
        self.events.iter().filter(|e| match e {
            Event::Call { call } => {
                own = call.stands_for() == op;
                false
            }
            Event::Called { out } => own && out.is_some(),
            _ => false,
        }).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("rule f a.py:3" => Some(("a.py:3".into(), vec![])); "without axes")]
    #[test_case("rule f a b.py:3 [1, tok, heads·hd] [tok]" => Some(("a b.py:3".into(), vec!["1 tok heads·hd".into(), "tok".into()])); "two results")]
    #[test_case("rule f" => None; "no place")]
    #[test_case("rule f a.py:3 [tok" => None; "a part of a line")]
    fn a_function(text: &str) -> Option<(String, Vec<String>)> {
        let s = Stand::parse(text)?;
        assert_eq!((s.op.as_str(), s.function.as_str()), ("rule", "f"));
        Some((s.place, s.axes.iter().map(|r| r.iter().map(|d| d.join("·")).collect::<Vec<_>>().join(" ")).collect()))
    }

    #[test]
    fn a_call() {
        let text = "moonlet log 1\nrank 0 of 1\nop rule f a.py:3\ncall 0 op::rule(q=%0:float32[2]&0, n=64, eps=1e-06, on=true, how='sum', more=?dict, all=[1, none], both=[%0]) @ a.py:9\ncalled 0 -> [%1:float32[2]&1, none]\ncall 1 op::rule(q=%0) @ a.py:9\ncalled 1 raised\nfinished\n";
        let log = Log::parse("f", text).unwrap();
        assert_eq!((log.stands.len(), log.calls_of("rule"), log.calls_of("other")), (1, 1, 0));
        let [Event::Call { call }, Event::Called { out: Some(out) }, _, Event::Called { out: None }, Event::Finished] = &log.events[..] else { panic!("{:?}", log.events) };
        assert_eq!((call.stands_for(), out.tensors().len()), ("rule", 1));
        assert_eq!(call.settings(), ["n=64", "eps=0.000001", "on=True", "how='sum'", "more=a dict", "all=[1, None]"]);
    }
}
