//! What is on the page before the script draws. A part has one name everywhere: `times` is a function here, `style/times.css` and `script/times.js`.

use super::json::{Found, Plan, Run};
use moonlet::counted;
use maud::{html, Html, DOCTYPE};

// XSS-SAFETY: this and the script are files of this crate, and nothing of a plan is in them.
const STYLE: Html = Html::from_already_escaped_const(concat!(
    include_str!("style/colours.css"), include_str!("style/base.css"), include_str!("style/controls.css"), include_str!("style/keys.css"),
    include_str!("style/devices.css"), include_str!("style/details.css"), include_str!("style/compared.css"), include_str!("style/times.css"),
    include_str!("style/waits.css"), include_str!("style/state.css"), include_str!("style/memories.css"), include_str!("style/programs.css"), include_str!("style/run.css"), include_str!("style/narrow.css")
));

/// The files in the middle are inside one function, which runs once for every plan. The others are there once: `shared.js` has the moment, the zoom
/// and the colours of all plans, and `views.js` begins to draw.
const SCRIPT: Html = Html::from_already_escaped_const(concat!(
    include_str!("script/shapes.js"), include_str!("script/shared.js"), include_str!("script/fold.js"),
    "\nfunction view(D, at, plan, kept = {}) {\n",
    include_str!("script/plan.js"), include_str!("script/alike.js"), include_str!("script/pile.js"), include_str!("script/times.js"), include_str!("script/details.js"), include_str!("script/calculation.js"),
    include_str!("script/waits.js"), include_str!("script/ran.js"), include_str!("script/places.js"), include_str!("script/memories.js"),
    include_str!("script/states.js"), include_str!("script/state.js"), include_str!("script/figures.js"),
    "}\n",
    include_str!("script/views.js"), include_str!("script/compared.js"), include_str!("script/programs.js"), include_str!("script/moments.js"), include_str!("script/controls.js"),
    include_str!("script/start.js")
));

/// Nothing is asked for from outside, not even by a mistake in the script.
const POLICY: &str = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:";

pub fn document(plans: &[Plan], json: &str) -> Html {
    let files = if programs(plans) { plans[0].file.to_string() } else { plans.iter().map(|p| p.file).collect::<Vec<_>>().join(" and ") };
    html! {
        (DOCTYPE)
        html lang="en" {
            head {
                meta charset="utf-8";
                meta name="viewport" content="width=device-width, initial-scale=1";
                meta http-equiv="Content-Security-Policy" content=(POLICY);
                title { (files) }
                style { (STYLE) }
            }
            body {
                (title(plans))
                (controls(plans.iter().any(|p| p.run.as_ref().is_some_and(|r| !r.modules.is_empty()))))
                main {
                    @for p in plans { @if let Some(run) = &p.run { (said(run)) } }
                    section #time aria-label="Time" {
                        #compared hidden[plans.len() < 2 || programs(plans)] {}
                        @for (n, p) in plans.iter().enumerate() { (times(n, p, plans.len() > 1)) }
                    }
                    #below.many[plans.len() > 1].programs[programs(plans)] {
                        @for (n, p) in plans.iter().enumerate() { (state(n, p, plans.len() > 1)) }
                    }
                    #legend {}
                    details #table { summary { "All lines as a table" } div {} }
                }
                (keys())
                #tip role="status" hidden {}
                noscript { "This page needs its script to draw. Nothing is fetched from anywhere." }
                script #data type="application/json" { (in_script(json)) }
                script { (SCRIPT) }
            }
        }
    }
}

fn title(plans: &[Plan]) -> Html {
    let names = if programs(plans) { plans[0].file.to_string() } else { plans.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(" and ") };
    html! {
        header {
            h1 { (names) }
            p { @if programs(plans) { (about_programs(plans)) } @else if let [one] = plans { (about(one)) } @else { "the same model, and one time for all plans" } }
            button type="button" popovertarget="keys" { "Keys" }
            button #theme type="button" { "Dark" }
        }
    }
}

/// Above the times, since it is what a page about a run is opened for.
fn said(run: &Run) -> Html {
    html! {
        section #run aria-label="What the recording says" {
            div {
                h2 { "What stands out" }
                @if run.found.is_empty() {
                    p.quiet { "Nothing of what can be told without a plan. That does not say that the run is right: only a comparison with a plan can." }
                } @else {
                    .found { (list(&run.found.iter().map(standing).collect::<Vec<_>>())) }
                }
            }
            div {
                h2 { "What the recording does not say" }
                (list(&run.unsaid.iter().map(|u| html! { (u) }).collect::<Vec<_>>()))
            }
        }
    }
}

/// The first ones, and the others behind a click.
fn list(all: &[Html]) -> Html {
    let (first, rest) = all.split_at(all.len().min(SHOWN));
    html! {
        ul { @for x in first { li { (x) } } }
        @if !rest.is_empty() {
            details { summary { "and " (rest.len()) " more" } ul { @for x in rest { li { (x) } } } }
        }
    }
}

const SHOWN: usize = 8;

/// It leads to the line that it is about.
fn standing(f: &Found) -> Html {
    html! {
        @if let Some(line) = f.line { button type="button" data-line=(line) { "! " (f.text) } } @else { (f.text) }
        @if let Some(given) = &f.given { .quiet { (given) } }
    }
}

/// `4 chips: 2 nodes × 2 chips. 46 lines`
fn about(p: &Plan) -> String {
    if p.run.is_some() {
        let ranks = p.levels.iter().map(|l| l.count).product::<usize>();
        return format!("a run of {}, from its recording. {}", counted(ranks, "rank"), counted(p.lines.len(), "line"));
    }
    let (count, device) = (p.levels.iter().map(|l| l.count).product::<usize>(), p.levels.last().map_or("device", |l| l.name));
    let levels: Vec<_> = p.levels.iter().map(|l| counted(l.count, l.name)).collect();
    format!("{}: {}. {}", counted(count, device), levels.join(" × "), counted(p.lines.iter().filter(|l| l.r#loop.is_none()).count(), "line"))
}

/// Whether they are the programs of one file, and not plans to compare.
fn programs(plans: &[Plan]) -> bool {
    plans.iter().any(|p| p.program.is_some())
}

/// `2 programs on 3 devices: prep on cpu[0], serve on chip[0..1]. 7 lines`
fn about_programs(plans: &[Plan]) -> String {
    let devices = plans.iter().map(|p| p.levels.iter().map(|l| l.count).product::<usize>()).sum();
    let names = plans.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ");
    // a `move` is one line, which both ends show
    let lines = plans.iter().flat_map(|p| &p.lines).filter(|l| l.r#loop.is_none() && (l.other.is_none() || !l.makes.is_empty())).count();
    format!("{} on {}: {names}. {}", counted(plans.len(), "program"), counted(devices, "device"), counted(lines, "line"))
}

/// The script fills the lists, since what is in them depends on the clocks that all plans have.
fn controls(modules: bool) -> Html {
    html! {
        nav #controls aria-label="What is drawn" {
            @if modules { label { "Show " select #parts {} } }
            label { "Times " select #clock {} }
            label #comparing { "Also show " select #other {} }
            label { "Colour " select #colour {} }
            span.buttons role="group" aria-label="What part of the time" {
                button #left type="button" title="Earlier, as long as it is held (left arrow key or A)" aria-label="Earlier" { "◀" }
                button #out type="button" title="Zoom out (S)" aria-label="Zoom out" { "−" }
                button #fit type="button" { "All" }
                button #in type="button" title="Zoom in (W)" aria-label="Zoom in" { "+" }
                button #right type="button" title="Later, as long as it is held (right arrow key or D)" aria-label="Later" { "▶" }
            }
            span.buttons {
                button #before type="button" title="To where a line begins or ends (comma key)" { "◀ Step" }
                button #play type="button" { "Play" }
                button #after type="button" title="To where the next line begins or ends (period key)" { "Step ▶" }
            }
            label {
                "Speed "
                select #speed { @for x in ["0.25", "0.5", "1", "2", "4"] { option value=(x) selected[x == "1"] { (x) "×" } } }
            }
        }
    }
}

fn times(n: usize, p: &Plan, many: bool) -> Html {
    html! {
        .times data-plan=(n) {
            h2.title hidden[!many] { (p.name) }
            .plots {}
            p.modules hidden {}
            .waits {}
            p.notes {}
        }
    }
}

fn state(n: usize, p: &Plan, many: bool) -> Html {
    let what = if many { format!("What every device has in {}", p.name) } else { "What every device has".to_string() };
    html! {
        .plan.wide data-plan=(n) {
            section.state aria-label=(what) {
                .top { h2.when {} label { input.each type="checkbox"; " every device by itself" } }
                .cards {}
            }
            section.details aria-label="Details of a value" hidden {}
        }
    }
}

fn keys() -> Html {
    let key = |k: &str| html! { kbd { (k) } };
    html! {
        #keys popover {
            h2 { "Keys" }
            dl {
                dt { (key("←")) " " (key("→")) " or " (key("A")) " " (key("D")) } dd { "move the time, as long as they are held" }
                dt { (key("W")) " " (key("S")) } dd { "zoom in and out, around the moment" }
                dt { (key(",")) " " (key(".")) } dd { "step to where a line begins or ends" }
                dt { (key("Esc")) } dd { "close the details" }
                dt { (key("?")) } dd { "show this" }
            }
            h2 { "Mouse, over the times" }
            dl {
                dt { (key("Shift")) " + wheel" } dd { "move the time" }
                dt { (key("Ctrl")) " + wheel" } dd { "zoom, around the pointer" }
            }
        }
    }
}

/// JSON inside a `<script>`, where a browser does not undo the escapes of HTML. So the signs that could end the element or begin a comment
/// are written in the way of JSON.
fn in_script(json: &str) -> Html {
    // XSS-SAFETY: without `<`, nothing in it can end the element
    Html::from_already_escaped(json.replace('<', "\\u003c").replace('>', "\\u003e").replace('&', "\\u0026"))
}
