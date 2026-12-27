//! What one rank wrote down while it ran. `moonlet.torch` writes it, and its documentation describes the lines.

mod complex;
pub(crate) mod ops;
pub(crate) mod parse;
mod shapes;
pub(crate) mod views;

use std::collections::BTreeSet;
use std::rc::Rc;
use crate::Error;
use crate::together::{repair, Head};

/// What one rank did: a `rank0.rec` of the recording, which has one for each rank.
#[derive(Debug, Clone)]
pub(crate) struct Log {
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
    pub(crate) stands: Vec<ops::Stand>,
    pub(crate) events: Vec<Event>,
    /// In which line of the file each event is.
    pub(crate) lines: Vec<usize>,
    pub(crate) modules: Vec<Module>,
}

/// Where a module of the program begins or ends.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Module {
    pub(crate) name: String,
    pub(crate) begins: bool,
    /// The number of the event after it.
    pub(crate) at: usize,
}

impl Log {
    /// The logs in the order of the ranks, of which there must be one for each device of a plan. Each is a name for errors and a text.
    pub(crate) fn all(texts: &[(String, String)], devices: Option<usize>) -> Result<Vec<Log>, Error> {
        let mut logs = texts.iter().map(|(file, text)| Log::parse(file, text).map(Log::real)).collect::<Result<Vec<_>, _>>()?;
        let heads: Vec<Head> = texts.iter().zip(&logs).map(|((file, _), l)| Head { file, rank: l.rank, ranks: l.ranks }).collect();
        let help = repair(&heads, devices);
        if let Some(devices) = devices.filter(|n| *n != logs.len()) {
            return Err(Error::Devices { devices, logs: logs.len(), help });
        }
        logs.sort_by_key(|l| l.rank);
        if logs.iter().enumerate().any(|(k, l)| l.rank != k || l.ranks != logs.len()) {
            // the logs can say that there are more
            let most = logs.iter().map(|l| l.ranks).fold(logs.len(), usize::max);
            return Err(Error::Ranks { last: most - 1, help });
        }
        Ok(logs)
    }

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

    /// The same argument with `tensor(t)` in the place of each tensor `t`, also in lists.
    pub(crate) fn mapped(&self, tensor: &dyn Fn(&Tensor) -> Tensor) -> Arg {
        match self {
            Arg::Tensor { tensor: t, written } => Arg::Tensor { tensor: Rc::new(tensor(t)), written: *written },
            Arg::List(all) => Arg::List(all.iter().map(|a| a.mapped(tensor)).collect()),
            other => other.clone(),
        }
    }

    /// A number, or `True` and `False`, which a tensor reads as 1 and 0.
    pub(crate) fn number(&self) -> Option<f64> {
        match self {
            Arg::Number(n) => Some(*n),
            Arg::Bool(b) => Some(f64::from(*b)),
            _ => None,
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
    pub(crate) place: String,
}

impl Call {
    pub(crate) fn arg(&self, name: &str) -> &Arg {
        self.args.iter().find(|(n, _)| n == name).map_or(&Arg::None, |(_, a)| a)
    }

    /// `mm` of `aten::mm`.
    pub(crate) fn plain(&self) -> &str {
        self.op.split_once("::").map_or(&self.op, |x| x.1)
    }

    /// `a.__or__(b)` is `a | b`, which PyTorch writes in both ways.
    ///
    /// `x[mask] = 0` is `masked_fill_` from PyTorch 2.16 on, and `index_put_` in 2.14. Of several numbers each goes to another cell, and a mask with
    /// fewer dimensions counts them from the first one here, and from the last one there.
    fn renamed(mut self) -> Call {
        let bits = [("__or__", "bitwise_or"), ("__and__", "bitwise_and")];
        if let Some((_, op)) = bits.iter().find(|(own, _)| self.op.strip_prefix("aten::") == Some(own)) {
            self.op = format!("aten::{op}");
        }
        // the operations for a GPU call the mask `attn_bias`
        if self.plain().starts_with("_scaled_dot_product_") {
            self.args.iter_mut().filter(|(name, _)| name == "attn_bias").for_each(|(name, _)| *name = "attn_mask".into());
        }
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

/// The names of the axes that are one dimension of a tensor, the first of which counts most: `heads·hd`.
pub(crate) type Joined = Vec<String>;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event {
    /// `whole`: the shape of the tensor of which this is a piece, if the program or PyTorch says it.
    Input { name: String, tensor: Rc<Tensor>, start: Option<Vec<usize>>, whole: Option<Vec<usize>>, axes: Option<Vec<Joined>> },
    Op { call: Call, out: Arg },
    /// Written before the call, so that a rank which hangs says where. `strides` are those of the tensors whose cells do not stand one after the
    /// other in memory. An older log does not say this.
    Begin { work: usize, call: Call, group: Group, reduce: Option<String>, strides: Vec<(usize, Vec<usize>)> },
    /// The call returned. The work can still be going on.
    Began { work: usize, out: Arg },
    Waited { work: usize },
    /// The program asked in another way than `wait` whether the work is done.
    Asked { work: usize, how: String },
    /// A function that stands for one instruction begins. What follows is its inside, until it is `Called`.
    Call { call: Call },
    /// `None`: it raised an error, or gave nothing.
    Called { out: Option<Arg> },
    /// The place is empty in a log that was written before the line had one.
    Result { tensor: Rc<Tensor>, place: String },
    Stopped { error: String },
    Finished,
}
