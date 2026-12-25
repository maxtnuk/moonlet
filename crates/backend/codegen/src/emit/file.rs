//! The whole file of a program: what it needs, the calls of all lines, and the functions.

use super::Emit;
use moonlet::ops::Kind;
use crate::Error;
use moonlet::{Loaded, Type, ValueName};
use moonlet_runtime::whole_shape;
use moonlet_split::PROGRAM;
use std::collections::HashMap;

/// So many lines of the IR a function calls. `rustc` needs more than twice the time for a function that is twice as long.
const LINES: usize = 32;

impl Emit<'_> {
    pub(crate) fn file(mut self, name: &str, devices: usize) -> Result<String, Error> {
        let p = self.program;
        let mut last: HashMap<usize, Vec<&ValueName>> = HashMap::new();
        self.last.iter().for_each(|(v, k)| last.entry(*k).or_default().push(*v));
        let (mut calls, mut code) = (String::new(), String::new());
        for (n, steps) in p.steps.chunks(LINES).enumerate() {
            let part = self.aside(|e| {
                for (k, s) in steps.iter().enumerate() {
                    e.at = n * LINES + k;
                    let of = s.section.iter().filter(|_| s.section != p.section).map(|n| format!("{n}/")).collect::<String>();
                    e.line(1, &format!("// {of}{s}"));
                    e.step(s)?;
                    // in the order of the program, so that the source is always the same
                    let mut done: Vec<_> = last.get(&e.at).into_iter().flatten().filter_map(|v| e.names.get(*v)).cloned().collect();
                    if matches!(s.placed.instr.op.kind(), Kind::Send { .. }) && !s.receives {
                        done.retain(|v| *v != e.names[&s.placed.instr.out.name]); // the sender does not have what it sends under the new name
                    }
                    done.sort();
                    done.iter().for_each(|v| e.line(1, &format!("v.{v}.clear();")));
                    e.text.push('\n');
                }
                Ok(())
            })?;
            let number = if part.numbered { "    let device = d.number;\n\n" } else { "" };
            let start = format!("{number}{}", self.formulas.definitions(part.sizes));
            let uses = |what: &str| start.contains(what) || part.text.contains(what);
            let d = if ["d.number", "d.size(", "d.load(", "d.net"].into_iter().any(uses) { "d" } else { "_" };
            let name = format!("lines{}", n + 1); // the other functions have a _ before the number
            calls.push_str(&format!("    {name}(d, &mut v)?;\n"));
            code.push_str(&format!("\nfn {name}({d}: &mut Device, v: &mut Values) -> Result<(), Error> {{\n{start}{}    Ok(())\n}}\n", part.text));
        }
        code.push_str(&self.functions.text);
        let results: Vec<_> = p.returns.iter().map(|v| format!("v.{}.take()", self.names[v])).collect();
        let returns: Vec<_> = p.returns.iter().map(|v| format!("({:?}, {:?})", v.to_string(), self.values.get(v).expect("a device holds what it returns").ty.elem.to_string())).collect();
        let mut fields = String::new();
        for v in p.steps.iter().flat_map(|s| s.placed.instr.outs()).filter_map(|o| self.names.get(&o.name)) {
            if self.set.remove(v) {
                fields.push_str(&format!("    {v}: Slot,\n"));
            }
        }
        let (d, values) = match p.steps.is_empty() {
            true => ("_", String::new()),
            false => {
                calls.insert_str(0, "    let mut v = Values::default();\n");
                ("d", format!("\n/// The values of the IR, with their names.\n#[derive(Default)]\nstruct Values {{\n{fields}}}\n"))
            }
        };

        let mut loads = vec![];
        for (k, s) in p.steps.iter().enumerate() {
            if let Some(Loaded { source, ty, .. }) = s.placed.instr.loaded() {
                let padded = match p.padded_input(k) {
                    Some(ty) => format!("Some(&{:?})", most(&ty)?),
                    None => "None".to_string(),
                };
                let load = format!("\n        Load {{ value: {:?}, shape: &{:?}, padded: {padded}, dtype: \"{}\" }},", p.input_name(source), most(&ty)?, ty.elem);
                // several lines read entries of one input
                if !loads.contains(&load) {
                    loads.push(load);
                }
            }
        }
        let has = |what: &str| code.contains(what);
        let uses: Vec<_> = [("Addend", has("Addend::")), ("Bounds", !self.bounded.is_empty()), ("Call", has("&Call {")), ("Device", true), ("Error", true), ("Format", has("Format::")), ("Load", !loads.is_empty()), ("Program", true), ("Reason", has(", Reason> {")), ("ReduceOp", has("ReduceOp::")), ("ReduceOrder", has("ReduceOrder::")), ("Slot", !p.steps.is_empty()), ("Tensor", true), ("Transport", has("dyn Transport"))]
            .into_iter()
            .filter(|u| u.1)
            .map(|u| u.0)
            .chain(has("map_err(at(").then_some("at"))
            .chain(has("id: &id(").then_some("id"))
            .chain(has(".set(round(").then_some("round"))
            .chain(has("= erf(").then_some("erf"))
            .chain((has("= maximum(") || has("| maximum(")).then_some("maximum"))
            .chain(has("= minimum(").then_some("minimum"))
            .chain(has("in largest(").then_some("largest"))
            .chain(has("= row(").then_some("row"))
            .chain(has("RowsOnce::").then_some("RowsOnce"))
            .collect();
        let (main, table) = if self.bounded.is_empty() { ("main(&PROGRAM, lines)", String::new()) } else { ("main_sized(&PROGRAM, &SIZES, lines)", format!("\n{}", self.bounded.table())) };
        Ok(format!(
            "//! {name}{PROGRAM}, for {} of {devices} devices. Generated by moonlet build; not meant to be edited.
//!
//! A comment with a line of the IR precedes the code for it. `lines` goes through all of them, {LINES} in each function. What
//! computes is in the functions after that, and lines that compute the same share one. Values are dense arrays in row-major order.

// values keep their names from the IR
#![allow(non_snake_case)]
// indices show which cells are meant, and lists which devices
#![allow(clippy::needless_range_loop, clippy::manual_range_patterns)]

use moonlet_device::{{{}}};

static PROGRAM: Program = Program {{
    source: \"{}\",
    devices: {devices},
    runs: &{:?},
    loads: &[{}],
    returns: &[{}],
}};
{table}{values}
fn main() -> std::process::ExitCode {{
    moonlet_device::{main}
}}

fn lines({d}: &mut Device) -> Result<Vec<Tensor>, Error> {{
{calls}    Ok(vec![{}])
}}
{code}",

            self.runs.len(),
            uses.join(", "),
            p.source,
            self.runs,
            if loads.is_empty() { String::new() } else { format!("{}\n    ", loads.concat()) },
            returns.join(", "),
            results.join(", "),
        ))
    }
}

/// The largest shape that a value can have.
fn most(ty: &Type) -> Result<Vec<usize>, Error> {
    let whole = || Ok(whole_shape(ty)?);
    if ty.axes.iter().any(|a| a.size.bound().is_some()) { ty.axes.iter().map(|a| a.size.most()).collect::<Option<_>>().map_or_else(whole, Ok) } else { whole() }
}
