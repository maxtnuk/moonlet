# moonlet-view

A plan as one page for a browser: which device has which piece of every value, and when it does what. [`moonlet show --html`](../../../docs/plan/page.md) writes it. The page is a file by itself. It asks for nothing from outside.

```rust
let system = moonlet::System::parse_with(file, text, &known)?; // `known` can have instructions of your own
let page = moonlet_view::Page::new(file, &system)?.speeds("in my.constants", &model).html()?;
```

`model` is any `moonlet_cost::CostModel`. Without `speeds`, the page only has the order of the lines. `side_by_side` writes [several plans of one model](../../../docs/plan/compare.md) on one page. `run` writes a page from [the logs of a run](../../../docs/pytorch/page.md), without a plan.

| File | What it does |
|---|---|
| `src/data.rs` | counts everything that the page shows of a plan |
| `src/run.rs` | the same for the logs of a run, from `moonlet_follow::seen` |
| `src/json.rs` | the types of it, as the script gets them |
| `src/rounds.rs` | gives every round of a loop lines and values of its own |
| `src/windows.rs` | follows `cut`, to know which cells of an axis a piece has |
| `src/html.rs` | the document, with one function for each part, and the order of the files below |
| `src/style/` | the rules, with one file for each part |
| `src/script/` | what draws, and what the reader can do |

A part of the page has the same name everywhere: `times` is a function, `times.css` and `times.js`. In the script, the files from `plan.js` to `figures.js` run once for every plan. The others are there once: `shared.js` has the moment, the zoom and the colours of all plans, and `views.js` begins to draw.

The end of the address can say which moment and which colours the page has: `plan.html#at=3.2 µs&theme=dark`, or `#at=step 2` without times. A link can so point at a moment, also of a page in a frame.

All text of a plan is escaped by [`maud`](https://maud.lambda.xyz) or is in the JSON, and the script puts it on the page as text and never as HTML.

The tests are about the JSON and the page around it. What the script draws has to be looked at in a browser.
