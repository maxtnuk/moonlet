//! A plan with an instruction that `moonlet` does not know, as a page for a browser: what `moonlet show --html` does for other plans.

use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_cost::Loaded;
use moonlet_view::Page;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [plan, constants, page] = &args[..] else {
        return Err("usage: page <plan> <constants> <new page>".into());
    };
    let system = System::parse_with(plan, &std::fs::read_to_string(plan)?, &reduce_scatter::instructions())?;
    let speeds = Loaded(Basic::parse(&std::fs::read_to_string(constants)?)?);
    std::fs::write(page, Page::new(plan, &system)?.speeds(constants, &speeds).html()?)?;
    println!("{page}: open it in a browser");
    Ok(())
}
