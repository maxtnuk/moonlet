# moonlet-view

A plan as one page for a browser: which device has which piece of every value, and when it does what. [`moonlet show --html`](../../../docs/plan/page.md) writes it. The page is a file by itself. It asks for nothing from outside.

```rust
let system = moonlet::System::parse_with(file, text, &known)?; // `known` can have instructions of your own
let page = moonlet_view::Page::new(file, &system)?.speeds("my.constants", &model).html()?;
```

`model` is any `moonlet_cost::CostModel`. Without `speeds`, the page only has the order of the lines. `side_by_side` writes [several plans of one model](../../../docs/plan/compare.md) on one page.

| File | What it does |
|---|---|
| `src/data.rs` | counts everything that the page shows, and writes it as JSON |
| `src/windows.rs` | follows `cut`, to know which cells of an axis a piece has |
| `src/shapes.js` | draws a value in the proportions of its axes, and the signs of the communication |
| `src/shared.js` | what all plans on the page share: the time, the zoom and the colours |
| `src/page.js` | draws the times, and the details of a value |
| `src/waits.js` | finds the gaps in which a device computes nothing, and what it waits for |
| `src/now.js` | draws what every device has at one moment |
| `src/start.js` | the table that compares the plans, the controls, and the first moment |

The end of the address can say which moment and which colours the page has: `plan.html#at=3.2 µs&theme=dark`, or `#at=step 2` without times. A link can so point at a moment, also of a page in a frame.

All text of a plan is in the JSON, and the script puts it on the page as text and never as HTML.

The tests are about the JSON and the page around it. What the script draws has to be looked at in a browser.
