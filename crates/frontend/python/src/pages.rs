//! Pages for a browser: of plans, and of the logs of a run.

use crate::checks::of_logs;
use crate::costs::{Constants, basic};
use crate::programs::work;
use moonlet::{System, SystemFile};
use moonlet_compile::why::Why;
use moonlet_cost::Loaded;
use moonlet_follow::folder::Logs;
use moonlet_view::{ONLY_ORDER, Page, WHY_WIDTH, side_by_side};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::error::Error;
use std::path::PathBuf;

/// What the page calls the plan, its text, and that of its placement if that is known.
type Plan = (String, String, Option<String>);

/// What `moonlet show --html` writes for these plans of one model. `speeds` are those for times on the page, and where they are from.
/// A `ValueError` says why there is no page.
#[pyfunction]
pub(crate) fn page(py: Python, plans: Vec<Plan>, speeds: Option<(String, Constants)>) -> PyResult<String> {
    work(py, || drawn(&plans, speeds).map_err(|e| e.to_string()))?.map_err(PyValueError::new_err)
}

/// The argument of `Plan.show` and `moonlet.view.show`.
const SPEEDS_BY: &str = "hardware=";

fn drawn(plans: &[Plan], speeds: Option<(String, Constants)>) -> Result<String, Box<dyn Error>> {
    if let [(name, text, _)] = plans {
        let file = SystemFile::parse(name, text)?;
        if file.sections.iter().any(|s| s.head.is_some()) {
            return if speeds.is_some() { Err(format!("{SPEEDS_BY} does not go with {name}: {ONLY_ORDER}").into()) } else { of_programs(name, file) };
        }
    }
    // a mistake in the text has the name already, and the line
    let systems = plans.iter().map(|(name, text, _)| System::parse(name, text)).collect::<Result<Vec<_>, _>>()?;
    // as in the command: the page begins when the inputs are there
    let speeds = speeds.map(|(from, constants)| (from, Loaded(basic(constants))));
    let mut pages = vec![];
    for ((name, text, placement), system) in plans.iter().zip(&systems) {
        let one = || -> Result<Page, Box<dyn Error>> {
            let page = Page::new(name, system)?;
            let mut page = page.why(Why::new(SystemFile::parse(name, text)?)?.every(WHY_WIDTH, None)?).speeds_by(SPEEDS_BY);
            if let Some((from, model)) = &speeds {
                page = page.speeds(from, model);
            }
            Ok(if let Some(p) = placement { page.placement(p) } else { page })
        };
        pages.push(one().map_err(|e| format!("{name}: {e}"))?);
    }
    let names = || plans.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(" and ");
    side_by_side(&pages).map_err(|e| if e.names_plans() { e.into() } else { format!("{}: {e}", names()).into() })
}

fn of_programs(name: &str, file: SystemFile) -> Result<String, Box<dyn Error>> {
    let page = || -> Result<String, Box<dyn Error>> { Ok(moonlet_view::programs(name, &file, Why::new(file.clone())?.every(WHY_WIDTH, None)?)?) };
    page().map_err(|e| format!("{name}: {e}").into())
}

/// The page of a folder with the logs of a run.
#[pyfunction]
pub(crate) fn run_page(py: Python, folder: PathBuf) -> PyResult<String> {
    let page = || {
        let logs = Logs::read(&folder)?;
        let (seen, times) = logs.seen()?;
        Ok(moonlet_view::run(&logs.name(), &seen, times.as_ref()).map_err(|e| format!("{}: {e}", folder.display())))
    };
    work(py, page)?.map_err(of_logs)?.map_err(PyValueError::new_err)
}
