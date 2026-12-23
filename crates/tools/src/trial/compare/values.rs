//! The values that two systems have under the same name: the first one that differs is close to the mistake.

use crate::error::Error;
use crate::trial::{format, Given, Work};
use super::cells::{compare, Comparison, Rounding, Verdict};
use moonlet::{Digit, InstrRef, MarkKind, Name, Placement, Size, SystemFile, Type, ValueName};
use moonlet_device::{Parts, Tensor};
use moonlet_runtime::{assemble, npy, Reason, Watch};
use moonlet_split::DeviceProgram;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The option of a device that keeps its values. Only this module gives it.
pub const VALUES: &str = "--values";

/// The folder for the values of the reference (0) or the changed file (1).
pub fn values(work: &Work, side: usize) -> PathBuf {
    work.path(&format!("values-{side}"))
}

/// Keeps every value that a device makes.
pub struct Keep<'a> {
    pub program: &'a DeviceProgram,
    pub folder: PathBuf,
}

impl Keep<'_> {
    pub fn new<'a>(program: &'a DeviceProgram, values: &Path, device: usize) -> Result<Keep<'a>, Error> {
        let folder = values.join(format!("device{device}"));
        std::fs::create_dir_all(&folder).map_err(Error::io(&folder))?;
        Ok(Keep { program, folder })
    }
}

impl Watch for Keep<'_> {
    fn before(&mut self, _: usize) {}

    fn after(&mut self, line: usize, made: &[Tensor]) -> Result<(), Reason> {
        let outs = self.program.steps[line].placed.instr.outs();
        outs.zip(made).try_for_each(|(o, x)| Ok(npy::write(&self.folder.join(format!("{}.npy", o.name)), x, &format(&o.ty)?)?))
    }
}

/// A value that both files have under the same name, and that is not the same.
pub struct Suspect {
    pub name: String,
    /// The instructions that make it, in the reference and in the changed file.
    pub by: [String; 2],
    pub comparison: Comparison,
    pub ty: Type,
}

fn partial(ty: &Type) -> Vec<&Digit> {
    match &ty.placement {
        Placement::Full => vec![],
        Placement::Marks(marks) => marks.iter().filter(|m| m.kind == MarkKind::Partial).map(|m| &m.digit).collect(),
    }
}

/// The first value of the reference, in the order of its file, that has another value under the same name in the changed file.
/// Also says how many values have the same name and could be compared, the results not counted.
pub fn suspect(work: &Work, texts: &[String; 2], sides: [&Given; 2], rounding: Rounding) -> Result<(Option<Suspect>, usize), Error> {
    let system = SystemFile::parse("reference", &texts[0])?.unroll_layers()?;
    let mut shared = 0;
    let mut first = None;
    let order = system.order();
    let made = order.iter().map(|(section, at)| (&system.sections[*section], *at));
    for (section, name) in made.flat_map(|(s, at)| s.program.instrs[at].instr.outs().map(move |o| (s, &o.name))) {
        let side = |k: usize| value(&sides[k].parts, section.name(), name, &values(work, k));
        let (Some(a), Some(b)) = (side(0)?, side(1)?) else { continue };
        if a.axes != b.axes {
            continue; // the name means something else
        }
        shared += usize::from(!section.returns.contains(name));
        let comparison = compare(&a.value, &b.value, rounding);
        if first.is_none() && comparison.verdict == Verdict::Different {
            let name = section.name().map_or(name.to_string(), |s| format!("{s}/{name}"));
            first = Some(Suspect { name, by: [a.by.to_string(), b.by.to_string()], comparison, ty: a.ty });
        }
    }
    Ok((first, shared))
}

/// A whole value without its padding, put together from the pieces of all devices.
struct Whole {
    pub value: Tensor,
    /// Names and sizes without padding.
    pub axes: Vec<(Name, usize)>,
    pub ty: Type,
    pub by: InstrRef,
}

/// `None` if no device has the value, or if its type does not say what the whole value is.
fn value(parts: &Parts, section: Option<&Name>, name: &ValueName, values: &Path) -> Result<Option<Whole>, Error> {
    let mut found = None;
    // the numbers along the digits of a partial sum → the pieces of that summand
    let mut summands: BTreeMap<Vec<usize>, Vec<(usize, Tensor)>> = BTreeMap::new();
    for (device, d) in parts.devices.iter().enumerate().filter(|(_, d)| d.program.section.as_ref() == section) {
        let p = &d.program;
        let file = values.join(format!("device{device}/{name}.npy"));
        let mut made = p.steps.iter().filter(|s| s.section == p.section).flat_map(|s| s.placed.instr.outs().map(move |o| (s, o)));
        let Some((s, out)) = made.find(|(_, o)| o.name == *name).filter(|_| file.exists()) else { continue };
        let ty = &out.ty;
        // between the stages of a reduction, the devices of a group already have the same sum, and adding them would count it twice
        if !partial(ty).is_empty() && p.members(s, device)?.is_some() {
            return Ok(None);
        }
        let local = p.local(device)?;
        let key = partial(ty).iter().map(|d| p.machine.index(local, d)).collect::<Result<_, _>>()?;
        summands.entry(key).or_default().push((local, npy::read(&file, &p.machine.local_shape(ty)?, &format(ty)?)?));
        found.get_or_insert((p, ty, s.id()));
    }
    let Some((p, ty, by)) = found else { return Ok(None) };
    let complete = Type { placement: Placement::Full, ..ty.clone() };
    let mut sum: Option<Tensor> = None;
    for pieces in summands.values() {
        let x = assemble(&p.machine, &complete, pieces)?;
        match &mut sum {
            None => sum = Some(x),
            Some(sum) => sum.data_mut().iter_mut().zip(x.data()).for_each(|(a, b)| *a += b),
        }
    }
    let none = |s: Size| if s.bound().is_some() { Error::SizeAtStart { ty: ty.clone().into() } } else { Error::NoSize { ty: ty.clone().into() } };
    let axes = ty.axes.iter().map(|a| Ok((a.name.clone(), a.size.actual().ok_or_else(|| none(a.size))?))).collect::<Result<Vec<_>, Error>>()?;
    let block: Vec<_> = axes.iter().map(|(_, n)| 0..*n).collect();
    Ok(sum.map(|x| Whole { value: x.block(&block), axes, ty: ty.clone(), by }))
}
