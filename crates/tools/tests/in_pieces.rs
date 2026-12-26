//! Plans whose devices compute an axis in pieces, one after the other, run beside the plans without that line.

mod common;

use common::*;
use test_case::test_case;

const ONE: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";

const MLP: &str = "net(x : {tok:7, hidden:6} f64, u : {hidden, ffn:8} f64, d : {ffn, hidden} f64):
  return x + silu(x *[hidden] u) *[ffn] d
";
const EVEN: &str = "net(x : {tok:8, hidden:6} f64, u : {hidden, ffn:8} f64, d : {ffn, hidden} f64):
  y = softmax(x + silu(x *[hidden] u) *[ffn] d, over=tok)
  each = y * x
  all = y *[tok] rename(x, hidden -> h)
  return each, all
";
const ATTENTION: &str = "net(x : {tok:6, hidden:4} f64, q : {hidden, kv:2, hd:4} f64, k : {hidden, kv, hd} f64, v : {hidden, kv, hd} f64, o : {kv, hd, hidden} f64):
  t_k = rename(x *[hidden] k, tok -> t where t <= tok)
  t_v = rename(x *[hidden] v, tok -> t where t <= tok)
  s = softmax((x *[hidden] q) *[hd] t_k, over=t)
  return rmsnorm(x + (s *[t] t_v) *[kv, hd] o, over=hidden, eps=1e-5)
";
const LAYERS: &str = "block(x, u, d):
  return x + silu(x *[hidden] u) *[ffn] d

net(x : {tok:7, hidden:6} f64, u : {layer:3, hidden, ffn:8} f64, d : {layer, ffn, hidden} f64):
  return rmsnorm(repeat block over layer (x ; u, d), over=hidden, eps=1e-5)
";
const RESHAPED: &str = "net(x : {tok:6, hidden:4} f64):
  y = silu(flatten(x, tok, hidden -> all))
  return unflatten(y, all -> tok:6, hidden:4) * x
";

const CACHE: &str = "net(q : {tok:1, head:2, hd:4} f64, k : {tok, head, hd} f64, v : {tok, head, hd} f64, kc : {ctx:8, head, hd} f64, vc : {ctx, head, hd} f64, slot : {tok} i32):
  kc = kc[ctx=slot <- k]
  vc = vc[ctx=slot <- v]
  scores = q *[hd] rename(kc, ctx -> t where t <= slot[tok])
  y = softmax(scores, over=t) *[t] rename(vc, ctx -> t where t <= slot[tok])
  return y, kc, vc
";

/// Whether sums are cut, whose pieces are rounded in another order. Without such sums, every bit is the same.
#[derive(Clone, Copy)]
enum Sums {
    None,
    Cut,
}
use Sums::{Cut, None as Whole};

#[test_case(MLP, ONE, "  chip: ffn", "tok:3", Whole; "a size that does not come out even")]
#[test_case(MLP, ONE, "  chip: ffn", "ffn:4", Cut; "a sum")]
#[test_case(MLP, ONE, "  chip: hidden", "ffn:3", Cut; "a sum of pieces of several sizes")]
#[test_case(EVEN, ONE, "  chip: tok", "tok:2", Cut; "pieces of a piece")]
#[test_case(EVEN, NODES, "  node,chip: tok", "tok:2", Cut; "pieces of a piece of two levels")]
#[test_case(ATTENTION, ONE, "  chip: kv", "tok:3", Whole; "tokens that see each other")]
#[test_case(ATTENTION, ONE, "  chip: hidden", "hidden:2", Cut; "a mean over the pieces")]
#[test_case(LAYERS, ONE, "  chip: ffn", "tok:4", Whole; "through layers")]
#[test_case(LAYERS, NODES, "  node: layer\n  chip: ffn", "tok:4", Whole; "through layers on several nodes")]
#[test_case(CACHE, ONE, "  chip: head\n  chip: kc.new.head, vc.new.head", "ctx:2", Cut; "a cache, whose axis has another name where it is read")]
#[test_case(RESHAPED, ONE, "", "tok:3", Whole; "an axis that is put together with another one")]
#[test_case(RESHAPED, ONE, "  chip: tok", "tok:2", Whole; "a device has three rows of six, which are not two equal pieces")]
fn the_same_values(model: &str, topology: &str, lines: &str, pieces: &str, sums: Sums) {
    let dir = folder(&this_test());
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write("m.logical.moonlet", model);
    write("g.topo.moonlet", topology);
    write("once.place.moonlet", &format!("place net on G:\n{lines}\n"));
    write("pieces.place.moonlet", &format!("place net on G:\n{lines}\n  time: {pieces}\n"));
    write("ahead.place.moonlet", &format!("place net on G:\n{lines}\n  time: {pieces} ahead=1\n"));
    let compile = |place: &str, plan: &str, loops: &[&str]| {
        let plan = dir.join(format!("{plan}.system.moonlet"));
        // a plan of which moonlet same says that it computes something else is not written
        let (code, _, said) = moonlet(&[&["compile", s(&dir), "--place", place, "-o", s(&plan)], loops].concat());
        assert_eq!(code, 0, "{said}");
        // an axis that is put together with another one is not followed in pieces that are written out; on chips that divide it, it is not cut before
        assert_eq!(said.contains("was not compared"), place == "pieces" && loops.is_empty() && model == RESHAPED && !lines.contains("chip: tok"), "{said}");
        (plan, said)
    };
    let (once, _) = compile("once", "once", &[]);
    for (name, place, loops) in [("copies", "pieces", &[][..]), ("rounds", "pieces", &["--loops"]), ("overlapping", "ahead", &["--loops"])] {
        if !loops.is_empty() && lines.contains("chip: tok") && model == RESHAPED {
            continue; // rounds have equal sizes, so this is refused
        }
        let (plan, said) = compile(place, name, loops);
        let text = std::fs::read_to_string(&plan).unwrap();
        assert_eq!(text.contains(" ahead=1"), place == "ahead" && !said.contains("because no round communicates"), "{said}{text}");
        assert!(text.contains(if loops.is_empty() { "_i2" } else { ": loop i:" }) || pieces.ends_with(":2") && text.contains("_i1"), "{text}");
        let (code, said, wrong) = moonlet(&["check", s(&plan)]);
        assert!(code == 0 && said.contains(" 0 violations, 0 notes"), "{said}{wrong}");
        let tolerance = if matches!(sums, Whole) { "0" } else { "1e-12" };
        let (code, said, wrong) = moonlet(&["same", s(&once), s(&plan), "--random", "1,2", "--tolerance", tolerance]);
        assert_eq!(code, 0, "{said}{wrong}\n{text}");
    }
}
