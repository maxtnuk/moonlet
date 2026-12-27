//! What is said if it is not clear which model, topology and placement are meant. A command that a message gives works as it is.

use super::call::{quoted, Call, Way, PLACEMENT, TOPOLOGY};
use super::folder::{above, inside, names, way, Folder};
use super::output::{OutputError, Target, BUILT, OUTPUT, PARTS};
use super::part::Part;
use super::pick::{Lack, Picked, Pool, Wanted};
use crate::command::Args;
use crate::error::Error;
use crate::model::TextFile;
use crate::text::{and, some, width};
use moonlet::near;
use moonlet_logical::Options;
use std::path::Path;

const NAMED: usize = 10;

/// An example of each file. Together they can be compiled.
pub const EXAMPLES: [(&str, &str, &str); 3] = [
    ("A model says what is computed", "mlp.logical.moonlet", "mlp(x : {tok:8, hidden:16}, up : {hidden, ffn:32}, down : {ffn, hidden}):\n  h = silu(x *[hidden] up)\n  return h *[ffn] down\n"),
    ("A topology says which devices there are", "two-chips.topo.moonlet", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n"),
    ("A placement says which axis of the model is divided over which level of the topology", "split-ffn.place.moonlet", "place mlp on G:\n  chip: ffn\n"),
];

fn a(part: Part) -> String {
    format!("a {}", part.word())
}

/// Lines of cells, each as wide as the widest of its column.
fn columns(rows: &[Vec<String>]) -> String {
    let n = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let wide: Vec<usize> = (0..n).map(|k| rows.iter().filter_map(|r| r.get(k)).map(|c| width(c)).max().unwrap_or(0)).collect();
    let line = |r: &Vec<String>| r.iter().zip(&wide).map(|(c, w)| format!("{c}{}", " ".repeat(w - width(c)))).collect::<Vec<_>>().join("   ");
    rows.iter().map(|r| format!("  {}", line(r)).trim_end().to_string()).collect::<Vec<_>>().join("\n")
}

fn indented(text: &str) -> String {
    text.lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n")
}

fn needed(command: &str, pool: Option<&Pool>) -> String {
    let there = |part: Part| pool.map(|p| if p.of(part).is_empty() { "missing".to_string() } else { listed(p, part) });
    let row = |part: Part| [part.word().to_string(), format!("<name>{}", part.end())].into_iter().chain(there(part)).collect();
    format!("`{command}` needs one of each:\n{}", columns(&Part::ALL.map(row)))
}

fn listed(pool: &Pool, part: Part) -> String {
    pool.of(part).iter().map(|e| e.name.as_str()).collect::<Vec<_>>().join(", ")
}

/// What is in a folder, for somebody who only wants to know that.
pub fn shown(folder: &Folder, call: &Call) -> String {
    let missing = folder.pool.missing();
    let mut parts = if missing.is_empty() { vec![format!("{}:\n{}", folder.path, table(&folder.pool))] } else {
        vec![format!("{}: {}", folder.path, Lack::Missing(missing)), needed("moonlet compile", Some(&folder.pool))]
    };
    parts.extend(misnamed(&folder.misnamed));
    // of a folder with one of each no name has to be said, but this asks for the placement
    parts.extend(likely(&folder.pool.fits()).map(|f| (way(f), &f[2].name)).filter(|(w, _)| w.paths.len() == 1).map(|(w, place)| command("How a placement divides the model, for example:", call, &Way { placement: Some(place.clone()), ..w })));
    parts.join("\n\n") + "\n"
}

/// The files of a folder, and which placement fits which topology.
fn table(pool: &Pool) -> String {
    let fits = pool.fits();
    let mut rows: Vec<Vec<String>> = [Part::Model, Part::Topology].map(|p| vec![p.word().to_string(), listed(pool, p)]).into_iter().filter(|r| !r[1].is_empty()).collect();
    for (k, e) in pool.of(Part::Placement).iter().enumerate() {
        // with several models, also which one
        let on = |m: &str| fits.iter().filter(|f| f[2] == *e && f[0].name == m).map(|f| f[1].name.clone()).collect::<Vec<_>>();
        let models: Vec<_> = pool.of(Part::Model).iter().map(|m| (&m.name, on(&m.name))).filter(|m| !m.1.is_empty()).collect();
        let text = models.iter().map(|(m, on)| if pool.of(Part::Model).len() > 1 { format!("{m} on {}", on.join(", ")) } else { on.join(", ") }).collect::<Vec<_>>().join("; ");
        let text = match text.as_str() {
            "" if !pool.missing().is_empty() => String::new(),
            "" => "fits none of them".to_string(),
            _ => format!("fits {text}"),
        };
        rows.push(vec![if k == 0 { Part::Placement.word().to_string() } else { String::new() }, e.name.clone(), text]);
    }
    // what a placement fits is wider than its name, and the lists of the others are not in a column with it
    let wide = pool.of(Part::Placement).iter().map(|e| width(&e.name)).max().unwrap_or(0);
    let rows: Vec<Vec<String>> = rows.into_iter().map(|r| match r.as_slice() {
        [part, name, fits] => vec![part.clone(), format!("{name}{}   {fits}", " ".repeat(wide - width(name))).trim_end().to_string()],
        _ => r,
    }).collect();
    columns(&rows)
}

fn command(before: &str, call: &Call, way: &Way) -> String {
    format!("{before}\n  {}", call.with(way))
}

/// The files to take for an example: the first placement. If it fits a topology with its own name, that one is most likely meant.
fn likely(fits: &[Picked]) -> Option<&Picked> {
    let first = fits.first()?;
    fits.iter().find(|f| f[2] == first[2] && f[1].name == f[2].name).or(Some(first))
}

fn first(before: &str, call: &Call, fits: &[Picked]) -> Option<String> {
    likely(fits).map(|f| command(before, call, &way(f)))
}

fn examples(parts: &[Part]) -> impl Iterator<Item = String> {
    parts.iter().map(|p| EXAMPLES[*p as usize]).map(|(says, name, text)| format!("{says}, for example {name}:\n{}", indented(text)))
}

fn misnamed(all: &[(String, Option<String>)]) -> Option<String> {
    let right = |r: &Option<String>| r.as_ref().map_or_else(|| format!("has to end in {}", Part::ALL.map(|p| format!("{} if it is a {}", p.end(), p.word())).join(", ")), |r| format!("has to be {r}"));
    let rows: Vec<Vec<String>> = all.iter().take(NAMED).map(|(file, r)| vec![file.clone(), right(r)]).collect();
    (!rows.is_empty()).then(|| format!("Not read, because of the end of the name:\n{}", columns(&rows)))
}

pub fn folder(call: &Call, folder: &Folder, wanted: Wanted, lacks: &[Lack]) -> String {
    let what = lacks.iter().map(|l| format!("{}: {l}", folder.path)).collect::<Vec<_>>().join("\n");
    let missing = folder.pool.missing();
    let rest = if missing.is_empty() { ways_to_choose(call, folder, wanted, lacks) } else { ways_to_what_is_missing(call, folder, missing) };
    [vec![what], rest].concat().join("\n\n")
}

fn ways_to_what_is_missing(call: &Call, folder: &Folder, missing: Vec<Part>) -> Vec<String> {
    let mut parts = vec![needed(call.command, Some(&folder.pool))];
    parts.extend(misnamed(&folder.misnamed));
    let below = folder.below();
    let mut all = folder.pool.clone();
    let files: Vec<String> = below.iter().flat_map(|f| Part::ALL.into_iter().flat_map(|p| f.pool.of(p))).map(|e| e.path.clone()).collect();
    files.iter().for_each(|f| all.add(f));
    if !files.is_empty() {
        let lines: Vec<String> = some(files, NAMED).iter().map(|f| format!("  {f}")).collect();
        parts.push(format!("Not read, because they are in folders below:\n{}", lines.join("\n")));
        let own = below.iter().map(|f| f.pool.fits()).find(|f| !f.is_empty());
        parts.extend(first(&format!("Move them into {}, or take them from there, for example:", folder.path), call, &own.unwrap_or_else(|| all.fits())));
    }
    // somebody gave the folder with the plans
    let from = above(folder.path.trim_end_matches('/'));
    if all.is_empty() && Path::new(&folder.path).file_name().is_some_and(|n| n == OUTPUT) && let Ok(from) = Folder::read(&from) && !from.pool.is_empty() {
        parts.extend(first(&format!("Here are the plans that are compiled from {}, and that is the folder to give:", if from.path == "." { "the folder above" } else { &from.path }), call, &from.pool.fits()));
        return parts;
    }
    // no example of what is there under another name or in another folder
    let there = |p: Part| !all.of(p).is_empty() || folder.misnamed.iter().any(|(_, right)| right.as_ref().is_none_or(|r| r.ends_with(p.end())));
    parts.extend(examples(&missing.into_iter().filter(|p| !there(*p)).collect::<Vec<_>>()));
    parts
}

fn ways_to_choose(call: &Call, folder: &Folder, wanted: Wanted, lacks: &[Lack]) -> Vec<String> {
    let mut parts = vec![table(&folder.pool)];
    parts.extend(misnamed(&folder.misnamed));
    // with the names that were probably meant
    let like = |part: Part| lacks.iter().find_map(|l| match l {
        Lack::Unknown { part: p, like, .. } if *p == part => like.as_deref(),
        _ => None,
    });
    let meant = Wanted { topology: like(Part::Topology).or(wanted.topology), placement: like(Part::Placement).or(wanted.placement) };
    let mut fits = folder.pool.open(meant).fits();
    // a name that is nowhere is no wish for something that does not fit
    let known = Part::ALL.iter().all(|p| meant.of(*p).is_none_or(|n| folder.pool.of(*p).iter().any(|e| e.name == n)));
    if fits.is_empty() && !known {
        fits = folder.pool.fits();
    }
    let models = lacks.iter().any(|l| matches!(l, Lack::Models(_)));
    if models {
        parts.push(a_folder_for_every_model(folder, &fits));
    }
    let printed = call.command == "compile" && !call.args.given("-o");
    let before = if models && printed { "Or give the three files, and -o <file>, or the plan is only printed. For example:" } else if models { "Or give the three files, for example:" } else { "Choose, for example:" };
    parts.push(first(before, call, &fits).unwrap_or_else(|| {
        let named = [(TOPOLOGY, meant.topology), (PLACEMENT, meant.placement)].into_iter().filter_map(|(o, n)| Some(format!(" {o} {}", quoted(n?))));
        let named: String = named.collect();
        let what = if named.is_empty() { "No placement fits a topology here" } else { "What is asked for does not fit together" };
        format!("{what}. This says why:\n  moonlet check {}{named}", quoted(&folder.path))
    }));
    parts
}

/// The advice to move every model but the one that the command below it takes.
fn a_folder_for_every_model(folder: &Folder, fits: &[Picked]) -> String {
    let models = folder.pool.of(Part::Model);
    let kept = likely(fits).map(|f| &f[0]).or(models.first());
    let moved: Vec<String> = models.iter().filter(|m| Some(*m) != kept).map(|m| {
        let to = quoted(&inside(&folder.path, &m.name));
        format!("  mkdir -p {to} && mv {} {to}/", quoted(&m.path))
    }).collect();
    format!("Give every other model a folder of its own. Folders below are not read. For example:\n{}", some(moved, NAMED).join("\n"))
}

/// A command that needs a plan, and got the folder that it can be compiled from.
pub fn not_compiled(call: &Call, folder: &Folder, ready: bool) -> String {
    let head = format!("{} needs a plan, and {} is no plan and no folder of split", call.command, folder.path);
    let then = |plan: &str| if ready { call.with(&Way { paths: vec![plan.to_string()], ..Way::default() }) } else { format!("moonlet {} {}", call.command, quoted(plan)) };
    // the options that are missing are for its usage to say
    let more = if ready { "" } else { " …" };
    let plans = folder.plans();
    if !plans.is_empty() {
        let each: Vec<String> = plans.iter().take(NAMED).map(|p| format!("  {}{more}", then(p))).collect();
        return format!("{head}\n\n{}:\n{}", if above(&plans[0]) == folder.path.trim_end_matches('/') { "The plans in it" } else { "These plans were compiled from it" }, each.join("\n"));
    }
    let args = Args::default();
    let compile = Call { command: "compile", args: &args, paths: vec![] };
    match likely(&folder.pool.fits()) {
        Some(f) => {
            let way = way(f);
            let example = if way == (Way { paths: way.paths.clone(), ..Way::default() }) { "" } else { ", for example" };
            // with several models there is no command for the folder
            let [path] = &way.paths[..] else { return format!("{head}\n\nIt cannot be compiled yet. This says why:\n  moonlet check {}", quoted(&folder.path)) };
            let plan = Target::plan(path, &f[2].name, way.topology.as_deref()).path();
            format!("{head}\n\nCompile it first{example}:\n  {}\n  {}{more}", compile.with(&way), then(&plan))
        }
        None => match folder.pool.pick(Wanted::default()) {
            Err(lacks) if !folder.pool.missing().is_empty() => format!("{head}\n\n{}", self::folder(&compile, folder, Wanted::default(), &lacks)),
            _ => format!("{head}\n\nIt cannot be compiled yet. This says why:\n  moonlet check {}", quoted(&folder.path)),
        },
    }
}

/// What is not written into `output`, and why.
pub fn not_written(call: &Call, e: &OutputError) -> String {
    const PLAN: &str = ".system.moonlet";
    // the name with a number, before the end that says what it is
    let free = |name: &str| {
        let (stem, end) = [PLAN, PARTS, BUILT].iter().find_map(|e| Some((name.strip_suffix(e)?, *e))).unwrap_or((name, ""));
        (1..).map(|k| if k == 1 { format!("{stem}{end}") } else { format!("{stem}-{k}{end}") }).find(|f| !Path::new(f).exists()).expect("a number is free")
    };
    let Some(path) = e.in_the_way() else {
        let name = match call.command { "split" => "parts", "build" => "built", _ => "plan.system.moonlet" };
        return format!("{e}\n\nTo write to another place:\n  {}", call.into(&free(name)));
    };
    let (what, rm) = if path.ends_with(PLAN) { ("the new plan to another file", "rm") } else { ("to another folder", "rm -r") };
    let name = path.rsplit('/').next().unwrap_or(path);
    format!("{e}\n\nTo write {what}:\n  {}\n\nTo throw the old one away:\n  {rm} {}\n  {}", call.into(&free(name)), quoted(path), call.again())
}

fn mistakes(model: &str) -> Option<Error> {
    let file = TextFile::read(model.to_string()).ok()?;
    file.model(Options::default()).err()
}

/// Files that are not one of each. `all` has the others that are next to them too.
pub fn files(call: &Call, given: &Pool, all: &Pool) -> String {
    let paths = |part: Part| given.of(part).iter().map(|e| e.path.clone());
    let mut lines = vec![];
    let missing = given.missing();
    if !missing.is_empty() {
        let there: Vec<String> = Part::ALL.into_iter().flat_map(paths).collect();
        let was = if there.len() == 1 { "was" } else { "were" };
        lines.push(format!("only {} {was} given, and {} needs {} too", and(there), call.command, and(missing.iter().map(|p| a(*p)))));
    }
    for part in Part::ALL.into_iter().filter(|p| given.of(*p).len() > 1) {
        lines.push(format!("{} takes one {}, and there are {}: {}", call.command, part.word(), given.of(part).len(), and(paths(part))));
    }
    // nothing fits a model with mistakes, so what else is needed can wait
    if let [model] = all.of(Part::Model) && let Some(e) = mistakes(&model.path) {
        return format!("{}\n\n{} has mistakes, so nothing can be compiled with it yet:\n{e}", lines.join("\n"), model.path);
    }
    let mut parts = vec![lines.join("\n"), needed(call.command, Some(given))];
    match first("With files that fit together, for example:", call, &all.fits()) {
        Some(c) => parts.push(c),
        None => {
            // they are next to it, so something is wrong with one of them
            let folder = above(&Part::ALL.into_iter().flat_map(paths).next().unwrap_or_default());
            if Folder::read(&folder).is_ok_and(|f| f.pool.missing().is_empty()) {
                return format!("{}\n\nThe others are in the same folder, but they do not fit together. This says why:\n  moonlet check {}", parts.join("\n\n"), quoted(&folder));
            }
            parts.extend(examples(&missing.into_iter().filter(|p| all.of(*p).is_empty()).collect::<Vec<_>>()));
            parts.push("Give the folder that has all three, or the three files in any order.".to_string());
        }
    }
    parts.join("\n\n")
}

/// Folders and files together, or names for files.
pub fn mixed(call: &Call, why: &str, all: &Pool) -> String {
    let start = format!("{why}. Give one folder, or the three files");
    [Some(start), first("For example:", call, &all.fits())].into_iter().flatten().collect::<Vec<_>>().join("\n\n")
}

/// What is said if there is no file or folder with this name.
pub fn absent(call: &Call, path: &str, wanted: Wanted) -> String {
    let trimmed = path.trim_end_matches('/');
    let (folder, last) = (above(trimmed), trimmed.rsplit('/').next().unwrap_or(trimmed));
    let (files, folders) = names(&folder).unwrap_or_default();
    let at = |name: &str| if folder == "." && !trimmed.starts_with("./") { name.to_string() } else { inside(&folder, name) };
    let mut parts = vec![];
    let mut head = format!("{path}: there is no such file or folder");
    let with = |f: Vec<Picked>| first("For example:", call, &f);
    let mut next = None;
    if let Some(like) = near(last, folders.iter().map(|f| f.as_str())) {
        head += &format!(". Did you mean {}?", at(like));
        next = Folder::read(&at(like)).ok().and_then(|f| with(f.pool.open(wanted).fits()));
    } else if let Some(like) = files.iter().find(|f| Part::of(f).is_some_and(|(_, name)| name == last)).map(|f| f.as_str()).or(near(last, files.iter().map(|f| f.as_str()))) {
        head += &format!(". Did you mean {}?", at(like));
        let same = |p: &Picked| p.iter().any(|e| above(&e.path) == folder && e.path.ends_with(like));
        next = Folder::read(&folder).ok().and_then(|f| with(f.pool.fits().into_iter().filter(same).collect()));
    }
    parts.push(head);
    parts.push(needed(call.command, None).replace(" needs one", " needs a folder with one"));
    parts.extend(next);
    parts.join("\n\n")
}

/// What is said if a folder of `split` was given, but files to compile are needed.
pub fn compiled(call: &Call, path: &str) -> String {
    let shown = quoted(path);
    format!("{path} is a folder of split, with the programs of a plan that is compiled already\n\n{}\n\nWhat the programs do:\n  moonlet show {shown}", needed(call.command, None))
}
