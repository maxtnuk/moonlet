use crate::divided::Divided;
use crate::pass::Context;
use crate::passes::{divide, locate, loops};
use crate::plan::Plan;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{DigitId, FunctionId, Id, ValueId};
use moonlet::Topology;
use moonlet_logical::{flatten, File, Flat, Options};

/// `lines` are those of the placement of `f`.
pub(crate) fn context(nodes: usize, chips: usize, lines: &str) -> Context {
    let topology = format!("level chip device\nlevel node = chip × {chips}  nvswitch bw=900\nlevel pod = node × {nodes}  ib bw=50\n");
    Context::new(format!("place f on G:\n{lines}\n").parse().unwrap(), Topology::parse("g", &topology).unwrap())
}

pub(crate) fn flat(model: &str) -> Flat {
    flatten(&File::parse(model).unwrap(), Default::default()).unwrap().0
}

/// For tests in which the layers have to be a loop.
pub(crate) fn flat_with_loops(model: &str) -> Flat {
    flatten(&File::parse(model).unwrap(), Options { loops: true, ..Options::default() }).unwrap().0
}

pub(crate) fn plan(cx: &Context, model: &str) -> Plan {
    cx.placement.bind(&flat(model), &cx.topology).unwrap().0
}

pub(crate) fn divided(cx: &Context, model: &str) -> Divided {
    divide::run(cx, flat(model)).unwrap().0
}

pub(crate) fn located(cx: &Context, model: &str) -> Divided {
    locate::run(cx, divided(cx, model)).unwrap().0
}

/// Does something only if the context asks for loops.
pub(crate) fn looped(cx: &Context, model: &str) -> Divided {
    loops::run(cx, located(cx, model)).unwrap().0
}

/// What a device has of `axis`: `digits` are the numbers of the digits that divide it, and `padded` is its size with padding.
pub(crate) fn extent(p: &Plan, axis: &str, digits: &[usize], padded: Option<usize>) -> Extent {
    let axis = p.axes.ids().find(|a| p.axes[*a].name.as_str() == axis).unwrap();
    Extent { axis, digits: digits.iter().map(|d| DigitId::new(*d)).collect(), padded }
}

pub(crate) fn shape(axes: Vec<Extent>) -> Shape {
    Shape { axes, partial: vec![], elem: flat("f(x : {t:1}):\n  return x\n").functions[0].inputs[0].value.elem.clone() }
}

pub(crate) fn value(d: &Divided, name: &str) -> ValueId {
    let all = &d.bodies[FunctionId::FIRST].values;
    all.ids().find(|v| all[*v].name.as_str() == name && all[*v].suffix.is_none()).unwrap()
}
