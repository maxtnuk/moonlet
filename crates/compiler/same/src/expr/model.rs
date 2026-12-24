//! The model as expressions: layers are written out, and every expression remembers the line of the model that it comes from.

use super::stack::Stacks;
use super::{text, Expr, Exprs, Id, Stack};
use crate::Unclear;
use moonlet_logical::flat::{Compute, Flat, FlatFunction, FlatInput, Site, Step, Value};
use std::collections::HashMap;
use std::rc::Rc;

/// A line of the model with the expressions that it reads, in the order of the line, and those that it makes.
#[derive(Debug)]
pub(crate) struct Made<'a> {
    pub(crate) step: &'a Step,
    pub(crate) reads: Vec<Id>,
    pub(crate) ids: Vec<Id>,
}

/// Where an expression is in the model.
#[derive(Debug, Clone)]
pub(crate) struct Origin<'a> {
    /// `q_proj@2` in layer 2.
    pub(crate) name: String,
    /// With the name that the line gives it, and its axes.
    pub(crate) value: Value,
    pub(crate) site: Site,
    /// `None` for an input and an entry.
    pub(crate) made: Option<Rc<Made<'a>>>,
}

pub(crate) struct Model<'a> {
    pub(crate) flat: &'a Flat,
    pub(crate) function: &'a FlatFunction,
    /// The first line that computes each expression.
    pub(crate) origins: HashMap<Id, Origin<'a>>,
    pub(crate) named: HashMap<String, Id>,
    /// The entries of weights that have a file of their own, see [`FlatInput::own_file`].
    pub(crate) files: HashMap<(String, usize), &'a FlatInput>,
    /// What is returned, in the order of the model, and the values for their axes.
    pub(crate) returned: Vec<(Id, Value)>,
    /// The tensors that are one value for each entry of an axis.
    pub(crate) stacks: HashMap<Stack, Id>,
}

/// A value while the model is read: a tensor, or the results of all layers.
#[derive(Clone)]
enum Held {
    One(Id),
    Layers(Vec<Id>),
}

struct Reader<'a, 'b> {
    exprs: &'b mut Exprs,
    flat: &'a Flat,
    origins: HashMap<Id, Origin<'a>>,
    named: HashMap<String, Id>,
}

impl<'a> Model<'a> {
    /// The function `function` of a model, with everything that it calls.
    pub(crate) fn read(exprs: &mut Exprs, flat: &'a Flat, function: &str) -> Result<Model<'a>, Unclear> {
        let f = flat.functions.iter().find(|f| f.name == function).ok_or_else(|| Unclear::NoFunction { name: function.into() })?;
        let mut r = Reader { exprs, flat, origins: HashMap::new(), named: HashMap::new() };
        let mut given = vec![];
        for i in &f.inputs {
            // an entry of an input is the same as one that a line of the model reads
            let whole = i.whole.as_ref().unwrap_or(&i.value);
            let mut id = r.exprs.add(Expr::input(&whole.name, whole.elem.to_string()));
            r.origin(id, "", whole.clone(), &i.site, None);
            for (axis, n) in &i.entries {
                id = r.exprs.add(Expr::select(id, axis, *n, i.value.elem.to_string()));
            }
            r.origin(id, "", i.value.clone(), &i.site, None);
            given.push(Held::One(id));
        }
        let mut returned = vec![];
        for (held, name) in r.function(f, given, "")?.into_iter().zip(&f.returns) {
            let Held::One(id) = held else { return Err(Unclear::unknown(f, "a result with all layers")) };
            let mut values = f.inputs.iter().map(|i| &i.value).chain(f.steps.iter().flat_map(|s| &s.outputs));
            returned.push((id, values.find(|v| v.name == *name).expect("a flat program returns its values").clone()));
        }
        let stacks = r.stacks().all();
        let files = f.inputs.iter().filter_map(|i| Some((i.own_file()?, i))).collect();
        Ok(Model { flat, function: f, origins: r.origins, named: r.named, files, returned, stacks })
    }
}

impl<'a> Reader<'a, '_> {
    fn stacks(&self) -> Stacks<'_, 'a> {
        Stacks { exprs: self.exprs, flat: self.flat, origins: &self.origins }
    }

    /// `layer`: what follows the names, such as `@2`.
    fn origin(&mut self, id: Id, layer: &str, value: Value, site: &Site, made: Option<Rc<Made<'a>>>) {
        let name = format!("{}{layer}", value.name);
        self.named.entry(name.clone()).or_insert(id);
        self.origins.entry(id).or_insert_with(|| Origin { name, value, site: site.clone(), made });
    }

    /// What it returns.
    fn function(&mut self, f: &'a FlatFunction, given: Vec<Held>, layer: &str) -> Result<Vec<Held>, Unclear> {
        let mut held: HashMap<&str, Held> = f.inputs.iter().map(|i| i.value.name.as_str()).zip(given).collect();
        let mut types: HashMap<&str, &Value> = f.inputs.iter().map(|i| (i.value.name.as_str(), &i.value)).collect();
        for s in &f.steps {
            let made = self.step(s, &held, &types, layer)?;
            for (o, h) in s.outputs.iter().zip(made) {
                held.insert(&o.name, h);
                types.insert(&o.name, o);
            }
        }
        Ok(f.returns.iter().map(|r| held[r.as_str()].clone()).collect())
    }

    fn step(&mut self, s: &'a Step, held: &HashMap<&str, Held>, types: &HashMap<&str, &Value>, layer: &str) -> Result<Vec<Held>, Unclear> {
        let one = |n: &String| match held.get(n.as_str()) {
            Some(Held::One(id)) => Ok(*id),
            Some(Held::Layers(_)) => Err(Unclear::unknown(s, "the results of all layers in one computation")),
            None => Err(Unclear::Unread { at: s.to_string(), value: n.clone() }),
        };
        let elem = s.outputs[0].elem.to_string();
        let (op, attrs, reads) = match &s.compute {
            Compute::Contract { left, right, over } => ("matmul", over.clone(), vec![one(left)?, one(right)?]),
            Compute::Mul(a, b) | Compute::Outer(a, b) => ("mul", vec![], vec![one(a)?, one(b)?]),
            Compute::Position { axis } => {
                let bound = || self.flat.bounds.iter().find(|(a, _)| a == axis).map(|(_, n)| format!("..{n}"));
                let size = s.outputs[0].axes[0].1.map(|n| n.to_string()).or_else(bound).ok_or_else(|| Unclear::unknown(s, "a size that is not known"))?;
                ("position", vec![format!("axis={axis}"), format!("size={size}")], vec![])
            }
            Compute::Add(a, b) => ("add", vec![], vec![one(a)?, one(b)?]),
            Compute::Op { def, inputs, attrs } => {
                let attrs = def.attributes().zip(attrs).map(|((k, _), a)| format!("{k}={a}")).collect();
                (def.name(), attrs, inputs.iter().map(one).collect::<Result<_, _>>()?)
            }
            // the element type is a part of every expression
            Compute::Convert { input, .. } => ("convert", vec![], vec![one(input)?]),
            Compute::Rename { input, from, to, until: None, same: None } => ("rename", vec![from.clone(), to.clone()], vec![one(input)?]),
            Compute::Rename { .. } => return Err(Unclear::unknown(s, "a rename with a condition")),
            Compute::Window { .. } => return Err(Unclear::unknown(s, "windows")),
            Compute::Unflatten { input, from, to } => {
                let to = to.iter().map(|(a, n)| n.map(|n| format!("{a}:{n}")).ok_or_else(|| Unclear::unknown(s, "a size that is not a number")));
                ("unflatten", [Ok(from.clone())].into_iter().chain(to).collect::<Result<_, _>>()?, vec![one(input)?])
            }
            Compute::Join { inputs, from, to } => ("join", [text(from), vec![to.clone()]].concat(), inputs.iter().map(one).collect::<Result<_, _>>()?),
            Compute::Flatten { input, from, to } => ("flatten", [text(from), vec![to.clone()]].concat(), vec![one(input)?]),
            // the IR has an instruction for each part, so each is an expression of its own
            Compute::Cut { input, from, to } => {
                let (reads, mut first, mut ids) = (vec![one(input)?], 0, vec![]);
                for ((a, n), o) in to.iter().zip(&s.outputs) {
                    let n = n.ok_or_else(|| Unclear::unknown(s, "a size that is not a number"))?;
                    let attrs = vec![from.clone(), format!("{a}:{n}"), format!("from={first}")];
                    ids.push(self.exprs.add(Expr { op: "cut".into(), attrs, reads: reads.clone(), result: 0, elem: o.elem.to_string() }));
                    first += n;
                }
                return Ok(self.made(s, Made { step: s, reads, ids }, layer));
            }
            Compute::Lookup { table, axis, ids } => ("lookup", vec![axis.clone()], vec![one(table)?, one(ids)?]),
            Compute::Update { table, axis, ids, value } => ("update", vec![axis.clone()], vec![one(table)?, one(ids)?, one(value)?]),
            Compute::Entry { input, axis, index } => {
                if let Some(Held::Layers(all)) = held.get(input.as_str()) {
                    return Ok(vec![Held::One(all[*index])]);
                }
                let input = one(input)?;
                if let Some((_, all)) = self.stacks().of(input).filter(|(along, all)| along == axis && index < &all.len()) {
                    return Ok(vec![Held::One(all[*index])]);
                }
                let id = self.exprs.add(Expr::select(input, axis, *index, elem));
                self.origin(id, layer, s.outputs[0].clone(), &s.site, None);
                return Ok(vec![Held::One(id)]);
            }
            // the loops of a system are compared with layers that are written out
            Compute::Loop { .. } => return Err(Unclear::unknown(s, "a loop, which flatten writes only with the option loops")),
            Compute::Repeat { function, axis, first, args } => return Ok(vec![self.repeat(s, function, axis, one(first)?, args, held, types)?]),
        };
        let each = s.outputs.iter().enumerate();
        let ids: Vec<Id> = each.map(|(result, o)| self.exprs.add(Expr { op: op.into(), attrs: attrs.clone(), reads: reads.clone(), result, elem: o.elem.to_string() })).collect();
        Ok(self.made(s, Made { step: s, reads, ids }, layer))
    }

    /// Notes the results of a step.
    fn made(&mut self, s: &Step, made: Made<'a>, layer: &str) -> Vec<Held> {
        let made = Rc::new(made);
        s.outputs.iter().zip(&made.ids).for_each(|(o, id)| self.origin(*id, layer, o.clone(), &s.site, Some(made.clone())));
        made.ids.iter().map(|id| Held::One(*id)).collect()
    }

    #[expect(clippy::too_many_arguments, reason = "all fields of a repeat, and what the step can read")]
    fn repeat(&mut self, s: &Step, function: &str, axis: &str, first: Id, args: &[String], held: &HashMap<&str, Held>, types: &HashMap<&str, &Value>) -> Result<Held, Unclear> {
        let layers = self.flat.sizes.iter().find(|(a, _)| a == axis).map(|x| x.1).ok_or_else(|| Unclear::unknown(s, "a number of layers that is not known"))?;
        let f = self.flat.functions.iter().find(|f| f.name == function).ok_or_else(|| Unclear::NoFunction { name: function.into() })?;
        let (mut last, mut all) = (first, vec![]);
        for l in 0..layers {
            let mut given = vec![Held::One(last)];
            for a in args {
                let ty = types.get(a.as_str()).ok_or_else(|| Unclear::Unread { at: s.to_string(), value: a.clone() })?;
                given.push(match &held[a.as_str()] {
                    Held::One(id) if ty.axes.iter().any(|(x, _)| x == axis) => {
                        let entry = self.exprs.add(Expr::select(*id, axis, l, ty.elem.to_string()));
                        let axes = ty.axes.iter().filter(|(x, _)| x != axis).cloned().collect();
                        self.origin(entry, &format!("@{l}"), Value { name: a.clone(), axes, elem: ty.elem.clone() }, &s.site, None);
                        Held::One(entry)
                    }
                    Held::Layers(each) => Held::One(each[l]),
                    one => one.clone(),
                });
            }
            let id = match self.function(f, given, &format!("@{l}"))?[..] {
                [Held::One(id)] => id,
                [_] => return Err(Unclear::unknown(s, "layers inside of layers")),
                _ => return Err(Unclear::unknown(&f.name, "a layer with several results")),
            };
            last = id;
            all.push(id);
        }
        Ok(Held::Layers(all))
    }
}
