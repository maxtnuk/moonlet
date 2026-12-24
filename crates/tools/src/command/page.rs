use super::args::Args;
use super::kind::Kind;
use super::logs::{has_logs, of_ranks, same_cells, traces};
use super::show::{system_text, CONSTANTS, HTML, TIMES};
use crate::bundle::{Call, Folder, FROM, PLACEMENT, TOPOLOGY};
use crate::error::Error;
use crate::model::Sources;
use crate::{or_print, read, why};
use moonlet::{System, SystemFile};
use moonlet_cost::models::Basic;
use moonlet_cost::Loaded;
use moonlet_follow::seen::seen;
use moonlet_follow::trace::times;
use moonlet_view::{side_by_side, Page, WHY_WIDTH};
use std::path::Path;

struct Shown {
    name: String,
    text: String,
    system: System,
    /// `None` if nobody said what the plan was made from.
    sources: Option<Sources>,
}

fn usage<T>(why: String) -> Result<T, Error> {
    Err(Error::Usage { why })
}

/// `false` if a plan or a model is wrong, which is printed.
pub fn write(command: &'static str, a: &Args) -> Result<bool, Error> {
    let (out, given) = (a.need(HTML)?, a.some("plan or folder")?);
    if let Some(o) = a.options().find(|o| ![HTML, CONSTANTS, TIMES, FROM, TOPOLOGY, PLACEMENT].contains(o)) {
        return usage(format!("{o} does not go with a page"));
    }
    if let Some(name) = given.iter().skip(1).find(|f| !Path::new(f).exists()) {
        return usage(format!("{HTML} does not go with one line, and there is no file {name}"));
    }
    let kinds = given.iter().map(|f| Kind::of(f)).collect::<Result<Vec<_>, _>>()?;
    if is_run(a, given, &kinds)? {
        return run(&given[0], out);
    }
    if let ([file], [kind @ (Kind::System | Kind::Folder)]) = (given, &kinds[..]) && !a.given(FROM) && let Some(all) = named(file, *kind)? {
        return programs(a, file, &all, out);
    }
    let speeds = a.get(CONSTANTS).map(|f| Ok::<_, Error>((f, Loaded(Basic::parse(&read(f)?).map_err(Error::file(f))?)))).transpose()?;
    let times = a.get(TIMES).map(|f| Ok::<_, Error>((f, read(f)?))).transpose()?;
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
        let mut page = Page::new(name, system).map_err(Error::file(name))?.why(why::every(name, text, WHY_WIDTH, sources.as_ref())?);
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
    finish(out, pages.and_then(|p| side_by_side(&p).map_err(Error::file(&names))))
}

/// If the file has named programs. A mistake in it is told where plans are read.
fn named(file: &str, kind: Kind) -> Result<Option<SystemFile>, Error> {
    let read = system_text(kind, file)?.ok().and_then(|text| SystemFile::parse(file, &text).ok());
    Ok(read.filter(|f| f.sections.iter().any(|s| s.head.is_some())))
}

fn programs(a: &Args, file: &str, all: &SystemFile, out: &str) -> Result<bool, Error> {
    if let Some(o) = [CONSTANTS, TIMES].into_iter().find(|o| a.given(o)) {
        return usage(format!("{o} does not go with {file}: it has named programs, and only their order can be shown so far, without times"));
    }
    let page = why::every(file, &all.to_string(), WHY_WIDTH, None).and_then(|why| moonlet_view::programs(file, all, why).map_err(Error::file(file)));
    finish(out, page)
}

/// Whether this is one folder with logs. An error if nobody can tell what is meant.
fn is_run(a: &Args, given: &[String], kinds: &[Kind]) -> Result<bool, Error> {
    for (folder, kind) in given.iter().zip(kinds) {
        match kind {
            Kind::Folder | Kind::Bundle if has_logs(Path::new(folder)) => {
                return usage(format!("{folder} is {}, and has the logs of a run too. Put rank0.log and the other files of the run into a folder of their own", kind.name()));
            }
            Kind::Run if given.len() > 1 => return usage(format!("{folder} is a run, and a page shows one run by itself")),
            Kind::Run => {
                let other = a.options().find(|o| *o != HTML);
                return other.map_or(Ok(true), |o| usage(format!("{o} does not go with a run: {folder} has only logs")));
            }
            Kind::Bundle if given.len() == 1 => {
                let f = Folder::read(folder)?;
                if f.pool.is_empty() && f.below().is_empty() {
                    return usage(format!("{folder} has no model, topology and placement to compile, and no rank0.log of a run"));
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

/// A page from the logs alone, and with times if there are traces next to them.
fn run(folder: &str, out: &str) -> Result<bool, Error> {
    let at = Path::new(folder);
    let logs = of_ranks(at)?;
    let page = |traces: Option<Vec<_>>| {
        let seen = seen(&logs, &|input, a, b| same_cells(at, input, a, b)).map_err(Error::file(folder))?;
        let times = traces.map(|t| times(&logs, &seen, &t)).transpose().map_err(Error::from)?;
        moonlet_view::run(&name(at), &seen, times.as_ref()).map_err(Error::file(folder))
    };
    finish(out, traces(at, logs.len()).and_then(page))
}

/// Of a folder, without where it is: a page is shown to others.
fn name(folder: &Path) -> String {
    // `.` and `..` have none by themselves
    let whole = || folder.canonicalize().ok().and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()));
    folder.file_name().map(|n| n.to_string_lossy().into_owned()).or_else(whole).unwrap_or_else(|| "run".into())
}

fn finish(out: &str, page: Result<String, Error>) -> Result<bool, Error> {
    let Some(page) = or_print(page) else { return Ok(false) };
    std::fs::write(out, page).map_err(Error::io(out))?;
    println!("{out}: open it in a browser");
    Ok(true)
}

/// An option that is there once is for all plans.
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

/// They are compiled and not written.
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
        // only what makes this plan another one than those next to it
        let of = [&sources.file.name, &sources.topology.name].into_iter().zip([PLACEMENT, TOPOLOGY]).filter(|(_, o)| *o == PLACEMENT && a.all(TOPOLOGY).len() < 2 || a.all(o).len() > 1);
        let name = format!("{}/{}", folder.trim_end_matches('/'), of.map(|(f, _)| file(f)).collect::<Vec<_>>().join("-"));
        all.push(Shown { name, text: system.to_string(), system, sources: Some(sources) });
    }
    Ok(Some(all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("runs/my-run/" => "my-run"; "one below")]
    #[test_case("." => "tools"; "here, where the tests run")]
    #[test_case(".." => "crates"; "above")]
    fn names(folder: &str) -> String {
        name(Path::new(folder))
    }
}
