//! `moonlet show --html`: one page for one plan, or for several plans of the same model.

use super::args::Args;
use super::kind::Kind;
use super::show::{system_text, CONSTANTS, HTML, TIMES};
use crate::bundle::{Call, FROM, PLACEMENT, TOPOLOGY};
use crate::error::Error;
use crate::model::Sources;
use crate::{or_print, read, why};
use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_cost::Loaded;
use moonlet_view::{side_by_side, Page};
use std::path::Path;

/// How wide the reasons for a communication are on a page.
const WIDTH: usize = 58;

/// One plan of the page.
struct Shown {
    /// What it is called on the page.
    name: String,
    text: String,
    system: System,
    /// What it was made from, if that is known.
    sources: Option<Sources>,
}

fn usage<T>(why: String) -> Result<T, Error> {
    Err(Error::Usage { why })
}

/// Writes the page. `false` if a plan or a model is wrong, which is printed.
pub fn write(command: &'static str, a: &Args) -> Result<bool, Error> {
    let (out, given) = (a.need(HTML)?, a.some("plan or folder")?);
    if let Some(o) = a.options().find(|o| ![HTML, CONSTANTS, TIMES, FROM, TOPOLOGY, PLACEMENT].contains(o)) {
        return usage(format!("{o} does not go with a page"));
    }
    if let Some(name) = given.iter().skip(1).find(|f| !Path::new(f).exists()) {
        return usage(format!("{HTML} does not go with one line, and there is no file {name}"));
    }
    let speeds = a.get(CONSTANTS).map(|f| Ok::<_, Error>((f, Loaded(Basic::parse(&read(f)?).map_err(Error::file(f))?)))).transpose()?;
    let times = a.get(TIMES).map(|f| Ok::<_, Error>((f, read(f)?))).transpose()?;
    let kinds = given.iter().map(|f| Kind::of(f)).collect::<Result<Vec<_>, _>>()?;
    let made = match &kinds[..] {
        [Kind::Bundle] => compiled(command, a, &given[0]),
        all if all.iter().all(|k| matches!(k, Kind::System | Kind::Folder)) => plans(command, a, given.iter().zip(all)),
        all => {
            let (file, kind) = given.iter().zip(all).find(|(_, k)| !matches!(k, Kind::System | Kind::Folder)).unwrap_or((&given[0], &all[0]));
            return usage(format!("{HTML} takes plans, or one folder to compile, and {file} is {}", kind.name()));
        }
    }?;
    let Some(all) = made else { return Ok(false) };
    if times.is_some() && all.len() > 1 {
        return usage(format!("{TIMES} is for a page with one plan"));
    }
    let pages = all.iter().map(|Shown { name, text, system, sources }| {
        let mut page = Page::new(name, system).map_err(Error::file(name))?.why(why::every(name, text, WIDTH, sources.as_ref())?);
        if let Some((name, model)) = &speeds {
            page = page.speeds(name, model);
        }
        if let Some((name, printed)) = &times {
            page = page.measured(name, printed);
        }
        Ok(if let Some(s) = sources { page.placement(&s.file.text) } else { page })
    });
    let pages = pages.collect::<Result<Vec<Page>, Error>>();
    let names = all.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(" and ");
    let Some(page) = or_print(pages.and_then(|p| side_by_side(&p).map_err(Error::file(&names)))) else { return Ok(false) };
    std::fs::write(out, page).map_err(Error::io(out))?;
    println!("{out}: open it in a browser");
    Ok(true)
}

/// How many plans the names in a folder are for. An option that is there once is for all of them.
fn several(a: &Args) -> Result<usize, Error> {
    match [TOPOLOGY, PLACEMENT].map(|o| a.all(o).len()) {
        [t, p] if t > 1 && p > 1 && t != p => usage(format!("{TOPOLOGY} is there {t} times and {PLACEMENT} {p} times: give one of them once, or both for every plan")),
        [t, p] => Ok(t.max(p)),
    }
}

/// Plans that are there already.
fn plans<'a>(command: &'static str, a: &Args, given: impl ExactSizeIterator<Item = (&'a String, &'a Kind)>) -> Result<Option<Vec<Shown>>, Error> {
    let (from, count) = (a.all(FROM), several(a)?);
    if from.is_empty() && count > 0 {
        let o = if a.given(TOPOLOGY) { TOPOLOGY } else { PLACEMENT };
        return usage(format!("{o} needs {FROM} <folder>: where the model, the topology and the placement are"));
    }
    if !from.is_empty() && given.len() > 1 && count != given.len() {
        return usage(format!("{} plans need {PLACEMENT} or {TOPOLOGY} once for each of them, in the same order", given.len()));
    }
    let mut all = vec![];
    for (k, (file, kind)) in given.enumerate() {
        let args = a.number(&[TOPOLOGY, PLACEMENT], k);
        let sources = if from.is_empty() { None } else { Some(Call { command, args: &args, paths: from.iter().map(|p| p.as_str()).collect() }.sources()?) };
        let read = system_text(*kind, file)?.and_then(|text| Ok((System::parse(file, &text)?, text)));
        let Some((system, text)) = or_print(read) else { return Ok(None) };
        all.push(Shown { name: file.clone(), text, system, sources });
    }
    Ok(Some(all))
}

/// The plans of a folder, which are compiled and not written.
fn compiled(command: &'static str, a: &Args, folder: &str) -> Result<Option<Vec<Shown>>, Error> {
    if a.given(FROM) {
        return usage(format!("{FROM} is for a plan, and {folder} is compiled"));
    }
    let mut all = vec![];
    for k in 0..several(a)?.max(1) {
        let args = a.number(&[TOPOLOGY, PLACEMENT], k);
        let sources = Call { command, args: &args, paths: vec![folder] }.sources()?;
        let Some(system) = or_print(sources.system()) else { return Ok(None) };
        let file = |name: &str| Path::new(name).file_name().map_or(String::new(), |f| f.to_string_lossy().split('.').next().unwrap_or_default().to_string());
        // what makes this plan another one than those next to it
        let of = [&sources.file.name, &sources.topology.name].into_iter().zip([PLACEMENT, TOPOLOGY]).filter(|(_, o)| *o == PLACEMENT && a.all(TOPOLOGY).len() < 2 || a.all(o).len() > 1);
        let name = format!("{}/{}", folder.trim_end_matches('/'), of.map(|(f, _)| file(f)).collect::<Vec<_>>().join("-"));
        all.push(Shown { name, text: system.to_string(), system, sources: Some(sources) });
    }
    Ok(Some(all))
}
