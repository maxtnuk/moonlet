//! A page for a plan with an instruction that `moonlet` does not know.

use moonlet::System;
use moonlet_view::Page;

#[test]
fn the_page_has_the_instruction() {
    let text = include_str!("../systems/chip-4.system.moonlet");
    assert!(System::parse("chip-4", text).is_err(), "it is not in the default table");
    let system = System::parse_with("chip-4", text, &reduce_scatter::instructions()).unwrap();
    let page = Page::new("chip-4", &system).unwrap().html().unwrap();
    assert!(page.contains("\"op\": \"reduce_scatter\", \"does\": \"comm\""));
}
