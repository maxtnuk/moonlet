//! The passes of [`crate::Pipeline::standard`]:
//!
//! | Pass | Reads | Makes | What it does |
//! |---|---|---|---|
//! | `conditions` | logical IR | logical IR | Writes the condition of a rename, such as `t <= tok`, as instructions that fill the cells which are left out. |
//! | `divide` | logical IR | divided IR | Says what every device has of each value: the placement divides the inputs, and the rules of the instructions say the rest. |
//! | `locate` | divided IR | divided IR | Says which devices have a value, and what they send, if every group of devices has its own layers. |
//! | `loops` | divided IR | divided IR | Says which layers are written as a loop, if the context asks for loops. |
//! | `lower` | divided IR | system IR | Writes the instructions, with their names, links and order. |
//!
//! There is no pass for reading the placement: [`crate::bind`] makes a [`crate::Plan`] of it, which is no program, and `divide` begins
//! with that. Padding is a part of `divide`, because an instruction can only be asked about pieces that have it already.
//!
//! # A small program in every step
//!
//! The two texts and the topology that a compilation starts with, here two chips that divide the inner axis of an mlp:
//!
//! ```text
//! # mlp: model
//! mlp(x : {tok:8, hidden:6}, up : {hidden, ffn:16}, down : {ffn, hidden}):
//!   h = x *[hidden] up
//!   return h *[ffn] down
//! ```
//! ```text
//! # mlp: topology
//! level chip device
//! level node = chip × 2  nvswitch bw=900
//! ```
//! ```text
//! # mlp: placement
//! place mlp on G:
//!   chip: ffn
//! ```
//!
//! `moonlet_logical::flatten` writes out calls and sizes:
//!
//! ```text
//! # mlp after flatten
//! mlp(x : {tok:8, hidden:6} f32, up : {hidden:6, ffn:16} f32, down : {ffn:16, hidden:6} f32):
//!   h = x ·[hidden] up
//!   mlp = h ·[ffn] down
//!   return mlp
//! ```
//!
//! `divide` finds that a chip has a piece of `h`, and only a part of the sum `mlp`:
//!
//! ```text
//! # mlp after divide
//!   h : {tok:8, ffn:16/chip} f32
//!       matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden
//!       ffn stays divided over chip, as in up
//!   mlp : {tok:8, hidden:6} f32 ^
//!       matmul h[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn
//!       ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
//! ```
//!
//! There are no layers, so `locate` and `loops` change nothing. `lower` writes the system:
//!
//! ```text
//! # mlp after lower
//! program
//!   chip:ld1: load x ← ext → x : {tok:8, hidden:6} f32 ^
//!   chip:ld2: load up ← ext → up : {hidden:6, ffn:16/chip} f32
//!   chip:ld3: load down ← ext → down : {ffn:16/chip, hidden:6} f32
//!   chip:m1: matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden → h : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
//!   chip:m2: matmul h[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:6} f32 +chip  after(chip:m1, chip:ld3)
//!   nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:6} f32 ^  after(chip:m2)
//!   return mlp
//! ```
//!
//! # A program with layers
//!
//! `locate` and `loops` show what they do with this one, whose layers are divided over two nodes. Loops are asked for.
//!
//! ```text
//! # stack: model
//! block(x, w):
//!   h = x * w
//!   return silu(h)
//!
//! stack(x : {tok:8}, w : {layer:3, tok}):
//!   return repeat block over layer (x ; w)
//! ```
//! ```text
//! # stack: topology
//! level node device
//! level pod = node × 2  ib bw=50
//! ```
//! ```text
//! # stack: placement
//! place stack on G:
//!   node: layer
//! ```
//!
//! # A program with a condition
//!
//! ```text
//! # causal: model
//! causal(q : {tok:4, hd:8}, k : {tok, hd}):
//!   s = q *[hd] rename(k, tok -> t where t <= tok)
//!   return softmax(s, over=t)
//! ```
//! ```text
//! # causal: topology
//! level chip device
//! level node = chip × 2  nvswitch bw=900
//! ```
//! ```text
//! # causal: placement
//! place causal on G:
//!   chip: hd
//! ```
//!
//! # What the passes share
//!
//! `divided` is the IR between them. `links` says what joins the devices, `groups` which devices compute a layer, `blame` which lines of
//! the placement are the reason of a mistake, and `jobs` does independent work on several threads. `examples` tests the texts in these
//! comments: a block that begins with `# <program> after <pass>` is in what the pass gives, and `…` stands for lines that are left out.

mod blame;
pub(crate) mod conditions;
pub(crate) mod divide;
pub(crate) mod divided;
#[cfg(test)]
mod examples;
mod groups;
mod jobs;
mod links;
pub(crate) mod locate;
pub(crate) mod loops;
pub(crate) mod lower;
mod memory;

