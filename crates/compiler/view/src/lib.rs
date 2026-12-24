//! A plan as one page for a browser, with what every device has and when it does what.
//!
//! ```
//! let text = "\
//! topology
//!   level chip device
//!   level node = chip × 2  nvswitch bw=900
//!
//! program
//!   chip:ld1: load x ← ext → x : {tok:8/chip, h:4} f32
//!   nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {tok:8, h:4} f32 ^  after(chip:ld1)
//!   return y
//! ";
//! let system = moonlet::System::parse("two-chips", text).unwrap();
//! let page = moonlet_view::Page::new("two-chips", &system).unwrap().html().unwrap();
//! assert!(page.starts_with("<!DOCTYPE html>"));
//! ```
//!
//! The page is a file by itself: its style and its script are in it, and it asks for nothing from outside. What is counted here goes into it
//! as JSON, and the script only draws. All text from the plan is in that JSON and is shown as text, never as HTML.

mod data;
mod error;
mod windows;

pub use error::Error;

use data::Data;
use moonlet::System;
use moonlet_cost::{facts, CostModel, Fact};
use std::collections::HashMap;

const PAGE: &str = include_str!("page.html");
const STYLE: &str = include_str!("page.css");
const SCRIPT: &str = concat!(
    include_str!("shapes.js"), include_str!("shared.js"),
    "\nfunction view(D, at, plan) {\n", include_str!("page.js"), include_str!("waits.js"), include_str!("now.js"), "}\n",
    include_str!("start.js")
);

/// A browser draws no more lines than this in a reasonable time.
const MOST: usize = 10_000;

/// What the page is about. Only the plan is needed.
#[derive(Clone)]
pub struct Page<'a> {
    file: &'a str,
    system: &'a System,
    /// Of the lines without loops.
    facts: Vec<Fact>,
    speeds: Option<(&'a str, &'a dyn CostModel)>,
    measured: Option<(&'a str, &'a str)>,
    why: HashMap<String, String>,
    placement: Option<&'a str>,
}

impl<'a> Page<'a> {
    /// `file` is the name of the plan on the page. `Err` if the plan is wrong, or if it is too long or of a kind that cannot be drawn.
    pub fn new(file: &'a str, system: &'a System) -> Result<Page<'a>, Error> {
        let facts = facts(system)?;
        if facts.len() > MOST {
            return Err(Error::TooLong { lines: facts.len(), most: MOST });
        }
        Ok(Page { file, system, facts, speeds: None, measured: None, why: HashMap::new(), placement: None })
    }

    /// Estimated times, by a model that has a time for every line. `name` says where its speeds are from.
    pub fn speeds(self, name: &'a str, model: &'a dyn CostModel) -> Page<'a> {
        Page { speeds: Some((name, model)), ..self }
    }

    /// Measured times: what `moonlet run --times` has printed for this plan into `file`.
    pub fn measured(self, file: &'a str, printed: &'a str) -> Page<'a> {
        Page { measured: Some((file, printed)), ..self }
    }

    /// Texts that say why a line communicates, by the name of the line: `nvswitch:ar1`.
    pub fn why(self, why: impl IntoIterator<Item = (String, String)>) -> Page<'a> {
        Page { why: why.into_iter().collect(), ..self }
    }

    /// The text of the placement that the plan was made from. Next to another plan, the page shows which of its lines are only here.
    pub fn placement(self, text: &'a str) -> Page<'a> {
        Page { placement: Some(text), ..self }
    }

    /// The page.
    pub fn html(&self) -> Result<String, Error> {
        side_by_side(std::slice::from_ref(self))
    }
}

/// One page for several plans of the same model, in the order in which they are given: their times below each other on one scale, and what
/// every device has in each of them at the same moment. `Err` also if they read other tensors or give other results.
///
/// ```
/// # let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8} f32 ^\n  return x\n";
/// # let (a, b) = (moonlet::System::parse("a", text).unwrap(), moonlet::System::parse("b", text).unwrap());
/// use moonlet_view::Page;
/// let page = moonlet_view::side_by_side(&[Page::new("whole", &a).unwrap(), Page::new("pieces", &b).unwrap()]).unwrap();
/// assert!(page.contains("<title>whole and pieces</title>"));
/// ```
pub fn side_by_side(pages: &[Page]) -> Result<String, Error> {
    let all = pages.iter().map(Data::new).collect::<Result<Vec<_>, _>>()?;
    if let Some((first, rest)) = all.split_first() {
        rest.iter().try_for_each(|d| first.same_model(d))?;
    }
    let data = in_html(&format!("[{}]", all.iter().map(|d| d.json()).collect::<Vec<_>>().join(",\n")));
    let title = escaped(&pages.iter().map(|p| p.file).collect::<Vec<_>>().join(" and "));
    // the marks are replaced from the last one to the first, so that nothing that was put in is looked at
    let put = |page: String, (mark, what): (&str, &str)| match page.split_once(mark) {
        Some((before, after)) => format!("{before}{what}{after}"),
        None => page,
    };
    Ok([("/*SCRIPT*/", SCRIPT), ("/*DATA*/", &data), ("/*STYLE*/", STYLE), ("<!--TITLE-->", &title)].into_iter().fold(PAGE.to_string(), put))
}

/// JSON that can stand in a `<script>`: nothing in it can end the element or begin a comment.
fn in_html(json: &str) -> String {
    json.replace('<', "\\u003c").replace('>', "\\u003e").replace('&', "\\u0026")
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}
