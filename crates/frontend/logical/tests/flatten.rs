//! What flattening gives: names, layers, axes under another name, and files built without text.

use moonlet_logical::syntax::{
    AxisSize, Comments, Expr, ExprKind, Field, File, Function, Ident, Input, Item, ItemKind, Params, Pos, Statement, StatementKind, Type,
};
use moonlet_logical::{flat, flatten, flatten_with, Flat, Options};
use test_case::test_case;

fn read(text: &str) -> File {
    File::parse(text).unwrap_or_else(|p| panic!("{}", p.iter().map(|p| p.show("x", text)).collect::<String>()))
}
fn flat(text: &str, unroll: bool) -> Flat {
    flatten(&read(text), Options { unroll, ..Options::default() }).unwrap_or_else(|p| panic!("{}", p.iter().map(|p| p.show("x", text)).collect::<String>())).0
}
fn example(name: &str) -> String {
    std::fs::read_to_string(format!("{}/examples/{name}.logical.moonlet", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// The examples are written in canonical form, so printing them gives the file.
#[test]
fn examples_are_canonical() {
    for name in ["decode", "llama3-8b", "mixed-layers", "mlp", "mlp-twice", "moe"] {
        let text = example(name);
        let file = read(&text);
        assert_eq!(file.to_string(), text);
        let (_, warnings) = flatten(&file, Options::default()).unwrap();
        assert!(warnings.is_empty(), "{name}: {warnings:?}");
    }
}

/// Older files say the same in other symbols. The canonical form has only one way.
#[test]
fn older_symbols() {
    let text = include_str!("older/block.moonlet");
    let new = read(text).to_string();
    assert!(new.contains("k = rename(k_c, tok -> t where t <= tok)\n") && new.contains("x[") | new.contains("last = X[layer=2]"), "{new}");
    assert!(new.contains("# comments can stand anywhere"), "{new}");
    assert!(!new.contains(['·', '⊙', '→', '⟨', '≤', '∧']), "{new}");
    assert_eq!(flat(text, false), flat(&new, false));
}

/// A call keeps what it says, and the flat form always has the number.
#[test_case("rmsnorm(x, over=h)", "rmsnorm(x, over=h)", "1e-5"; "no number")]
#[test_case("rmsnorm over h (x)", "rmsnorm(x, over=h)", "1e-5"; "no number in the older form")]
#[test_case("rmsnorm(x, over=h, eps=1e-5)", "rmsnorm(x, over=h, eps=1e-5)", "1e-5"; "the number that is meant anyway")]
#[test_case("rmsnorm(x, over=h, eps = 1e-06)", "rmsnorm(x, over=h, eps=1e-6)", "1e-6"; "another form of a number")]
#[test_case("rmsnorm(x, eps=0.50, over=h)", "rmsnorm(x, eps=0.5, over=h)", "0.5"; "the number before the axis")]
#[test_case("rmsnorm(x, over=h, eps=0,)", "rmsnorm(x, over=h, eps=0)", "0"; "zero and a last comma")]
fn the_number_of_an_operation(written: &str, printed: &str, eps: &str) {
    let text = |call: &str| format!("f(x : {{t:8, h:4}}):\n  y = {call}\n  return y\n");
    assert_eq!(read(&text(written)).to_string(), text(printed));
    let flat_ = flat(&text(written), false);
    assert!(flat_.to_string().contains(&format!("  y = rmsnorm(x, over=h, eps={eps})\n")), "{flat_}");
    assert_eq!(flat(&flat_.to_string(), false), flat_);
}

/// It is the same as the computation on a line before, and is no entry of the axis.
#[test_case("7 - back"; "a difference")]
#[test_case("2 * back"; "a product")]
#[test_case("-1 + back"; "a negative number")]
#[test_case("7 - 2 * back"; "two operations")]
fn ids_that_begin_with_a_number(ids: &str) {
    let text = |lines: &str| format!("f(x : {{tok:8, h:4}}, v : {{ctx:3, h:4}}, back : {{ctx:3}} i32):\n{lines}");
    for (before, after) in [("return x[tok=", "]\n"), ("return x[tok=", " <- v]\n")] {
        let at_once = text(&format!("  {before}{ids}{after}"));
        assert_eq!(read(&at_once).to_string(), at_once);
        let steps = |t: &str| flat(t, false).to_string().lines().filter(|l| l.contains(" = ")).count();
        assert_eq!(steps(&at_once), steps(&text(&format!("  at = {ids}\n  {before}at{after}"))));
    }
}

#[test]
fn names() {
    let text = "\
dim t:8, h:4, f:16

params Two:
  a, b : {h, f}

inner(x, w):
  y = silu(x *[h] w)
  return y * y

f(x : {t, h}, y_2 : {t, f}, p : Two):
  y = inner(x, p.a) + inner(x, p.b)
  y = y + y_2
  same_as = y
  return y + silu(same_as)
";
    let want = "\
f(x : {t:8, h:4} f32, y_2 : {t:8, f:16} f32, p_a : {h:4, f:16} f32, p_b : {h:4, f:16} f32):
  inner_y_a = x ·[h] p_a
  inner_y = silu(inner_y_a)
  inner = inner_y ⊙ inner_y
  inner_2_y_b = x ·[h] p_b
  inner_2_y = silu(inner_2_y_b)
  inner_2 = inner_2_y ⊙ inner_2_y
  y = inner + inner_2
  y_3 = y + y_2
  silu = silu(y_3)
  f = y_3 + silu
  return f
";
    // an input keeps its name; `same_as` is not a new value
    assert_eq!(flat(text, false).to_string(), want);
    // one more line in the middle does not change the other names
    let more = flat(&text.replace("  same_as = y\n", "  same_as = y\n  z = inner(x, p.a) + y\n"), false).to_string();
    let without: String = more.lines().filter(|l| !l.starts_with("  inner_3") && !l.starts_with("  z = ")).map(|l| format!("{l}\n")).collect();
    assert_eq!(without, want);
}

const LAYERS: &str = "\
dim t:8, h:4, layer:3

norm(x, w):
  return rmsnorm(x, over=h) * w

block(x, w, u):
  return x + norm(x, w) * u

net(x : {t, h}, w : {layer, h}, u : {h}):
  x = repeat block over layer (x, w, u)
  return repeat block over layer (x, w, u)
";

/// The layers of a repeat inside of repeated layers are written out. What each has for itself is an input, and is given
/// from outside. An input that is also read as a whole is there too.
#[test]
fn layers_in_layers() {
    let text = "\
inner(x, w):
  return x * w
outer(x, v, u, g):
  y = repeat inner over m (x ; v)
  z = repeat inner over m[1..2] (y ; u)
  return z * (u *[m] g)
net(x : {t:4, h:2}, v : {m:3, h}, u : {n:2, m, h}, g : {n, m}):
  return repeat outer over n (x ; v, u, g)
";
    let f = flat(text, false);
    for (f, n) in f.functions.iter().zip(["", "n:2, "]) {
        let inputs: Vec<String> = f.inputs.iter().map(|i| i.value.to_string()).collect();
        let entry = |v: &str, n: &str| format!("{v} : {{{n}h:2}} f32");
        let of_u = [format!("u : {{{n}m:3, h:2}} f32"), entry("u_l1", n), entry("u_l2", n), format!("g : {{{n}m:3}} f32")];
        assert_eq!(inputs[1..], [&[entry("v_l0", ""), entry("v_l1", ""), entry("v_l2", "")][..], &of_u].concat());
    }
    let once = f.to_string();
    assert!(once.contains("= outer(shift(net_layers, n, +1, fill=x), v_l0, v_l1, v_l2, u, u_l1, u_l2, g)\n"), "{once}");
    // read again, it says the same, without the comments
    let again = flat(&once, false).to_string();
    assert!(once.lines().map(|l| l.split("  #").next().unwrap()).eq(again.lines()), "{again}");
}

/// Layers stay a function, and two repeats do not share the name of a value.
#[test]
fn layers_as_a_function() {
    let f = flat(LAYERS, false);
    let names: Vec<&str> = f.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["block", "block_2", "net"]);
    let of = |n: usize| -> Vec<String> {
        let f = &f.functions[n];
        f.inputs.iter().map(|i| i.value.name.clone()).chain(f.steps.iter().flat_map(|s| s.outputs.iter().map(|v| v.name.clone()))).collect()
    };
    assert!(of(0).iter().all(|n| !of(1).contains(n)), "{f}");
    let net = f.functions[2].to_string();
    assert!(net.contains("x_layers = block(shift(x_layers, layer, +1, fill=x), w, u)\n  x_2 = x_layers[layer=2]\n"), "{net}");
    assert!(net.contains("w : {layer:3, h:4}"), "{net}");
}

/// Written out, every weight has an input for each layer, and every step says which layer it is of.
#[test]
fn layers_written_out() {
    let f = flat(LAYERS, true);
    assert_eq!(f.functions.len(), 1);
    let net = &f.functions[0];
    let inputs: Vec<&str> = net.inputs.iter().map(|i| i.value.name.as_str()).collect();
    assert_eq!(inputs, ["x", "w_l0", "w_l1", "w_l2", "u"]);
    assert_eq!((net.inputs[2].path.as_str(), &net.inputs[2].entries[..]), ("w", &[("layer".to_string(), 1)][..]));
    assert_eq!(net.steps.len(), 2 * 3 * 4);
    assert_eq!(net.steps[4].layers, [("layer".to_string(), 1)]);
    assert!(f.to_string().contains("  # layer=1\n"), "{f}");
}

/// Entries of an input along two axes are inputs of their own too, once each, whichever axis comes first. An entry of which only entries are read is none.
#[test_case(&["repeat rows over layer[1..1] (x ; u)"], &["layer1 sub0", "layer1 sub1"]; "the entries of a layer")]
#[test_case(&["repeat rows over layer[1..1] (x ; u)", "repeat columns over sub[0..0] (x ; u)"], &["layer1 sub0", "layer1 sub1"]; "one entry in two ways")]
#[test_case(&["repeat whole over layer[1..1] (x ; u)"], &["layer1", "layer1 sub0", "layer1 sub1"]; "an entry that is also read as it is")]
#[test_case(&["repeat columns over sub[0..0] (x ; u)", "x * sum(sum(u, over=sub), over=layer)"], &["", "layer1 sub0"]; "all of it and an entry")]
fn entries_along_two_axes(lines: &[&str], want: &[&str]) {
    let functions = [
        ("rows", "rows(x, u):\n  return repeat one over sub (x ; u)\n\n"),
        ("columns", "columns(x, u):\n  return repeat one over layer[1..1] (x ; u)\n\n"),
        ("whole", "whole(x, u):\n  y = repeat one over sub (x ; u)\n  return y * sum(u, over=sub)\n\n"),
    ];
    let functions: String = functions.iter().filter(|(name, _)| lines.iter().any(|l| l.contains(name))).map(|f| f.1).collect();
    let lines: String = lines.iter().map(|l| format!("  x = {l}\n")).collect();
    let f = flat(&format!(r#"dim layer:2, sub:2, h:4

one(x, w):
  return x * w

{functions}f(x : {{h}}, u : {{layer, sub, h}}):
{lines}  return x
"#), false);
    let inputs = &f.functions[0].inputs[1..];
    let entries: Vec<String> = inputs.iter().map(|i| i.entries.iter().map(|(a, n)| format!("{a}{n}")).collect::<Vec<_>>().join(" ")).collect();
    assert_eq!(entries, want);
    assert!(inputs.iter().all(|i| i.whole.is_some() != i.entries.is_empty() && i.own_file().is_none()));
}

/// `round` stays a function and gets entry 0 of `u` along `sub`. Another line reads only an entry of this entry, and both are inputs.
#[test]
fn an_entry_that_a_loop_is_given() {
    let model = r#"dim layer:2, sub:2, n:3, h:4

one(x, w):
  return x * w

summed(x, u):
  return x * sum(u, over=layer)

columns(x, u):
  return repeat one over layer[1..1] (x ; u)

round(x, v, u):
  return repeat summed over sub[0..0] (x * v ; u)

f(x : {h}, v : {n, h}, u : {layer, sub, h}):
  y = repeat columns over sub[0..0] (x ; u)
  return repeat round over n (y ; v, u)
"#;
    let (f, _) = flatten(&read(model), Options { loops: true, ..Options::default() }).unwrap();
    let inputs: Vec<&str> = f.functions.last().unwrap().inputs.iter().map(|i| i.value.name.as_str()).collect();
    assert_eq!(inputs, ["x", "v", "u_l0_l1", "u_l0"], "{f}");
}

/// In a group, the outer layer is the number of the file, and the inner one is in the name.
#[test]
fn files_of_weights_in_a_group() {
    let model = r#"dim layer:3, sub:2, h:4

params W:
  w : {sub, h}

inner(x, w):
  return x * w

outer(x, w):
  return repeat inner over sub (x ; w)

f(x : {h}, p : W over layer):
  return repeat outer over layer[1..2] (x ; p.w)
"#;
    let files: Vec<_> = flat(model, false).functions[0].inputs.iter().filter_map(|i| i.own_file()).map(|(name, n)| format!("{name}@{n}")).collect();
    assert_eq!(files, ["p_w_l0@1", "p_w_l1@1", "p_w_l0@2", "p_w_l1@2"]);
}

/// Every step says where it is written and what called it, but this is no part of the program or of its text.
#[test]
fn sites() {
    for unroll in [false, true] {
        let f = flat(LAYERS, unroll);
        for g in &f.functions {
            let line = |p: Pos| p.line(LAYERS).unwrap().1;
            let end = if g.name == "net" { "return repeat block over layer (x, w, u)" } else { "return x + norm(x, w) * u" };
            assert_eq!(line(g.site.pos), end);
            for s in &g.steps {
                let code = &LAYERS[s.site.pos.byte().unwrap()..];
                let calls: Vec<&str> = s.site.calls.iter().map(|c| c.0.as_str()).collect();
                let want: (&str, &[&str]) = match &s.compute {
                    flat::Compute::Op { .. } => ("rmsnorm(x, over=h) * w", &["norm", "block"]),
                    flat::Compute::Mul(_, b) if b.starts_with('w') => ("* w\n", &["norm", "block"]),
                    flat::Compute::Mul(..) => ("* u\n", &["block"]),
                    flat::Compute::Add(..) => ("+ norm", &["block"]),
                    _ => ("repeat block over", &[]),
                };
                assert!(code.starts_with(want.0) && calls == want.1, "{s}: {calls:?} {code}");
                assert!(s.site.calls.iter().all(|c| LAYERS[c.1.byte().unwrap()..].starts_with(&c.0)));
            }
        }
        let mut other = f.clone();
        other.functions.iter_mut().flat_map(|g| &mut g.steps).for_each(|s| s.site = flat::Site::default());
        assert!(other == f && other.to_string() == f.to_string());
    }
}

/// What lines call a value, also if another line gives it a second name. Parts of a line have none.
#[test]
fn names_of_lines() {
    let text = r#"g(x):
  k = silu(x)
  v = x * x
  return k * v

h(x):
  y = g(x)
  return y

f(x : {t:2}):
  a = h(x)
  b = a
  c = x
  return silu(b) + c
"#;
    let f = flat(text, false);
    let all: Vec<String> = f.functions[0].steps.iter().map(|s| {
        let names: Vec<String> = s.written[0].0.iter().map(|n| format!("{}.{}", n.function, n.name)).collect();
        format!("{}: {}", s.outputs[0].name, names.join(" "))
    }).collect();
    assert_eq!(all, ["h_g_k: g.k", "h_g_v: g.v", "a: h.y f.a f.b", "silu: ", "f: "]);
    // two calls are one line, and two lines with one name are not
    let text = r#"g(x):
  k = silu(x)
  k = k * x
  v = k + x
  return v

f(x : {t:2}):
  return g(g(x))
"#;
    let f = flat(text, false);
    let functions: Vec<&flat::FlatFunction> = f.functions.iter().collect();
    assert_eq!([("g", "v"), ("g", "k"), ("f", "k")].map(|(f, n)| flat::LineName::lines(&functions, f, n)), [1, 2, 0]);
}

/// In a call, an axis of the function can be another axis outside, also in the types of its inputs.
#[test]
fn axes_under_another_name() {
    let f = flat(&example("mlp-twice"), false).to_string();
    assert!(f.contains("wide") && f.contains("·[wide]") && f.contains("·[ffn]"), "{f}");
    let text = "\
dim q:2, k:3, h:4

g(x : {q, h}, y : {k, h}):
  return x *[h] y

f(x : {q, h}, y : {k, h}):
  a = g(x, y)
  return a *[k] g(y, x, q=k, k=q)
";
    // both ways round: the names are exchanged at the same time
    assert!(flat(text.replace("a *[k] g", "a * g").as_str(), false).to_string().contains("g_2 = y ·[h] x\n"));
}

/// A front end can build the file itself.
#[test]
fn built_by_hand() {
    let id = |s: &str| Ident::new(s).unwrap();
    let size = |a: &str, n: usize| AxisSize { axis: id(a), size: Some(n) };
    let path = |s: &str| Expr::new(ExprKind::Path(s.split('.').map(id).collect()));
    let shape = |axes| Type::Shape(Pos::NONE, axes, None);
    let item = |kind| Item { comments: Comments::default(), kind };
    let params = Params { name: id("P"), fields: vec![Field { comments: Comments::default(), names: vec![id("w")], ty: shape(vec![size("h", 4), size("f", 16)]) }] };
    let product = Expr::new(ExprKind::Contract { left: Box::new(path("x")), right: Box::new(path("p.w")), over: vec![id("h")] });
    let function = Function {
        name: id("f"),
        inputs: vec![
            Input { name: id("x"), ty: Some(shape(vec![size("t", 8), size("h", 4)])) },
            Input { name: id("p"), ty: Some(Type::Params { name: id("P"), axes: vec![], elem: None, over: None }) },
        ],
        returns: vec![],
        body: vec![Statement { comments: Comments::default(), kind: StatementKind::Return { pos: Pos::NONE, values: vec![product] } }],
    };
    let mut file = File { items: vec![item(ItemKind::Params(params)), item(ItemKind::Function(function))], end: vec![] };
    // the text of it is the same file
    assert_eq!(read(&file.to_string()), file);
    let (f, warnings) = flatten(&file, Options::default()).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(f.functions[0].steps[0].outputs[0].axes, [("t".to_string(), Some(8)), ("f".to_string(), Some(16))]);
    // mistakes have no line, but all are told
    let ItemKind::Function(g) = &mut file.items[1].kind else { unreachable!() };
    g.body.insert(0, Statement { comments: Comments::default(), kind: StatementKind::Let { names: vec![id("a")], ty: None, value: path("q") } });
    g.body.insert(0, Statement { comments: Comments::default(), kind: StatementKind::Let { names: vec![id("b")], ty: None, value: path("p.v") } });
    let problems = flatten(&file, Options::default()).unwrap_err();
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert_eq!(problems[0].show("model.py", ""), "model.py: `p` has no weight `v`. It has `w`\n");
    assert!(["", "2x", "a b", "over", "x-y", "a.b"].iter().all(|s| Ident::new(s).is_none()));
}

/// The element type of the inputs, and of every value that is computed.
fn stored(f: &Flat, function: &str) -> Vec<String> {
    let f = f.functions.iter().find(|g| g.name == function).unwrap();
    let all = f.inputs.iter().map(|i| &i.value).chain(f.steps.iter().flat_map(|s| &s.outputs));
    all.map(|v| format!("{} {}", v.name, v.elem)).collect()
}

const PART: &str = "\
dim t:8, h:4, f:16, v:32, layer:2
params Mlp:
  up   : {h, f}
  down : {f, h} f16
";

const MLP: &str = "mlp(x, p):\n  return x *[h] p.up\n";

#[test_case("f(x : {t, h}):\n  return silu(x)", &["x f32", "f f32"]; "nothing is written")]
#[test_case("f(x : {t, h} bf16):\n  return silu(x)", &["x bf16", "f bf16"]; "an input")]
#[test_case("f(x : {t, h} bf16, p : Mlp bf16):\n  return mlp(x, p)", &["x bf16", "p_up bf16", "p_down f16", "f bf16"]; "a group, and a function that takes what it is given")]
#[test_case("f(x : {t, h} f32, p : Mlp):\n  return mlp(x, p)", &["x f32", "p_up f32", "p_down f16", "f f32"]; "a weight that says its own")]
#[test_case("f(x : {t, h} bf16, p : Mlp bf16 over layer):\n  y = mlp(x, p[layer=1])\n  return y", &["x bf16", "p_up_l1 bf16", "p_down_l1 f16", "y bf16"]; "one entry of a group")]
#[test_case("f(x : {t, h} bf16):\n  y = silu(convert(x, to=f32))\n  return convert(y, to=bf16)", &["x bf16", "y_f32 f32", "y f32", "f bf16"]; "convert")]
#[test_case("f(i : {t} i32, e : {v, h} f16):\n  return e[v=i]", &["i i32", "e f16", "f f16"]; "a lookup has the type of the table")]
#[test_case("op top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over\nf(x : {t, h} f16):\n  a, b = top_k(x, over=h, k=n:2)\n  return a", &["x f16", "a f16", "b i32"]; "positions")]
#[test_case("g(x, w):\n  return x * w\nf(x : {t, h} bf16, w : {layer, h} bf16):\n  return repeat g over layer (x, w)", &["x bf16", "w bf16", "f_layers bf16", "f bf16"]; "layers")]
#[test_case("f(x : {t, h} bf16):\n  y = unflatten(x, h -> a:2, b)\n  z = y[a=1]\n  return flatten(z, t, b -> all)", &["x bf16", "y bf16", "z bf16", "f bf16"]; "axes that are taken apart, and one entry")]
fn element_types(function: &str, want: &[&str]) {
    let mlp = if function.contains("mlp(") { MLP } else { "" };
    let text = format!("{PART}{mlp}{function}\n");
    let f = flat(&text, false);
    assert_eq!(stored(&f, "f"), want, "{f}");
    // the flat text says all of it
    assert_eq!(flat(&f.to_string(), false).to_string(), f.to_string());
    let file = read(&text);
    assert_eq!(read(&file.to_string()), file);
}

/// The cells of an input are given in the order of its axes, also if entries of a later axis are looked up.
#[test]
fn a_table_keeps_the_order_of_its_axes() {
    let f = flat("f(c : {b:3, ctx:3}, i : {tok:2} i32):\n  return c[ctx=i]\n", false);
    assert_eq!(f.to_string(), "f(c : {b:3, ctx:3} f32, i : {tok:2} i32):\n  f = c[ctx = i]\n  return f\n");
}

/// The compiler does not need it, but the line goes into the system as it is.
#[test]
fn operands_that_can_be_partial_sums() {
    let f = flat(r#"op fused a{*}, b{*}, c{*} -> {*} linear (a, c), linear b

f(x : {t:8}):
  return fused(x, x, x)
"#, false);
    assert!(f.to_string().starts_with("op fused a{*}, b{*}, c{*} → {*} linear (a, c), linear b\n\n"), "{f}");
}

/// `op` is no word of the grammar.
#[test]
fn a_function_with_the_name_op() {
    let f = flat(r#"op gelu x{*} -> {*}

op(x):
  return gelu(x)

f(op : {t:8}):
  op = op(op)
  return op
"#, false);
    assert_eq!(f.to_string(), r#"op gelu x{*} → {*}

f(op : {t:8} f32):
  op_2 = gelu(op)
  return op_2
"#);
}

/// A called function whose inputs have shapes is also given by itself, unless that needs element types that it does not say.
#[test_case("ids : {t}", &["f"]; "it cannot be given by itself")]
#[test_case("ids : {t} i32", &["f", "g"]; "it says enough")]
fn called_functions(ids: &str, want: &[&str]) {
    let f = flat(&format!(r#"dim t:8, h:4, v:32
g({ids}, e : {{v, h}}):
  return e[v=ids]
f(ids : {{t}} i32, e : {{v, h}} bf16):
  return g(ids, e)
"#), false);
    let names: Vec<&str> = f.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, want);
}

/// `b` pairs: each of its entries has numbers for its own part of the table. A result that is read has it once, among the axes of the numbers.
#[test_case("c[ctx=s]", &["b", "tok", "h"]; "read")]
#[test_case("c[ctx=s <- k]", &["b", "ctx", "h"]; "written")]
fn numbers_with_an_axis_of_the_table(text: &str, want: &[&str]) {
    let f = flat(&format!("f(c : {{b:2, ctx:8, h:4}}, s : {{b, tok:3}} i32, k : {{b, tok, h}}):\n  return {text}\n"), false);
    let made = &f.functions[0].steps[0].outputs[0];
    assert_eq!(made.axes.iter().map(|a| a.0.as_str()).collect::<Vec<_>>(), want, "{f}");
}

/// Sixteen cells share a scale.
struct Grouped;

impl moonlet::DType for Grouped {
    fn name(&self) -> &str {
        "grouped4"
    }
    fn bytes(&self, cells: u64) -> u64 {
        cells / 16 * 9
    }
    fn block_size(&self) -> usize {
        16
    }
    fn supports_addition(&self) -> bool {
        false
    }
    fn precision(&self) -> moonlet::dtype::Precision {
        moonlet::dtype::Precision::Digits(2)
    }
}

fn grouped(function: &str) -> Result<Flat, String> {
    let mut dtypes = moonlet::dtype::DTypes::standard();
    dtypes.add(Grouped).unwrap();
    let text = format!("{PART}{function}\n");
    flatten_with(&read(&text), Options::default(), &dtypes).map(|f| f.0).map_err(|all| all.iter().map(|p| p.show("x", &text)).collect())
}

/// An element type from outside needs no change here.
#[test_case("f(x : {t, h} bf16, w : {h, f} grouped4(f)):\n  return x *[h] w", &["x bf16", "w grouped4(f)", "f bf16"]; "the sum has the type that can be added")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return rename(w, f -> g)", &["w grouped4(f)", "f grouped4(g)"]; "the axis gets another name")]
#[test_case("f(w : {h, f}):\n  return convert(w, to=grouped4(f))", &["w f32", "f grouped4(f)"]; "convert to it")]
#[test_case("g(w : {h, k} grouped4(k)):\n  return convert(w, to=f32)\nf(w : {h, f} grouped4(f)):\n  return g(w, k=f)", &["w grouped4(f)", "f f32"]; "a function with another axis")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return flatten(w, h, f -> all)", &["w grouped4(f)", "f grouped4(all)"]; "whole groups in a longer axis")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return unflatten(w, f -> a, b:16)", &["w grouped4(f)", "f grouped4(b)"]; "whole groups in the last axis")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return unflatten(w, f -> a:16, b)", &["w grouped4(f)", "f grouped4(a)"]; "the last axis has one entry")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return unflatten(w, h -> a, b:2)[a=1]", &["w grouped4(f)", "a_b grouped4(f)", "f grouped4(f)"]; "other axes")]
fn types_from_outside(function: &str, want: &[&str]) {
    // in a function with another axis, k is only a name for it
    let f = grouped(&format!("dim k:16\n{function}")).unwrap();
    assert_eq!(stored(&f, "f"), want, "{f}");
}

#[test_case("f(w : {h, f} grouped4):\n  return w", "16 cells of `grouped4` share a scale, so it has to say along which axis: `grouped4(<axis>)`"; "no axis")]
#[test_case("f(w : {h, f} grouped4(t)):\n  return w", "this has no axis `t`, along which cells of `grouped4` share a scale"; "an axis of another value")]
#[test_case("f(w : {h, f} grouped4(h)):\n  return w", "16 neighbouring cells of `grouped4` share a scale, and the 4 entries of `h` do not make whole groups"; "a group that is not complete")]
#[test_case("dim s: ..32\nf(x : {s, f} grouped4(s)):\n  return x", "16 neighbouring cells of `grouped4` share a scale, but the size of `s` is known only when the program starts (at most 32), so the last group can be incomplete"; "a group along an axis with an upper bound")]
#[test_case("f(p : Mlp grouped4(t)):\n  return p.down", "`Mlp.up` has no axis `t`, along which cells of `grouped4` share a scale"; "a weight in a group without the axis")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return silu(w)", "the values of `grouped4(f)` cannot be added, so nothing says which element type the result has"; "nothing to add")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return w[f=3]", "one entry of `f` cannot be read by itself, because cells of `grouped4` share a scale along it"; "a part of a group")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return flatten(w, f, h -> all)", "16 neighbouring cells of `grouped4` along `f` share a scale, and they have to stay together"; "another axis comes between them")]
#[test_case("f(w : {h, f} grouped4(f)):\n  return unflatten(w, f -> a:2, b)", "the last of the axes has to hold a multiple of 16 of them"; "groups that are taken apart")]
fn types_from_outside_that_do_not_fit(function: &str, want: &str) {
    let e = grouped(function).unwrap_err();
    assert!(e.contains(want), "{e}");
}

/// The conditions of `rename`, and `repeat`, can name an axis that no value has. The flat text says its size, so it can be read again.
#[test_case("dim tok:8, tik:16\nf(x : {tok}):\n  return rename(x, tok -> t where t <= tik)\n", "dim tik:16\n"; "an upper limit")]
#[test_case("dim tok:8, req:3, h : H\nf(x : {tok, h}):\n  return rename(x, tok -> t where same req(tok, t))\n", "dim h : H\ndim req:3\n"; "the same entry of an axis")]
#[test_case("dim tok:8, req:3, tik:16\nf(x : {tok}):\n  return rename(x, tok -> t where same req(tok, t) and t <= tik)\n", "dim req:3\ndim tik:16\n"; "both")]
#[test_case("dim tok:8, tik:16\nf(x : {tok}):\n  a = rename(x, tok -> t where t <= tik)\n  b = rename(a, t -> u where u <= tik)\n  return b\n", "dim tik:16\n"; "twice")]
#[test_case("dim tok:8, a:2, b:4\nf(x : {tok}):\n  y = rename(x, tok -> t where t <= a)\n  z = unflatten(x, tok -> a, b)\n  return y, z\n", "dim a:2\n"; "a value has it only later")]
#[test_case("dim tok:8, tik:16\nf(x : {tok}, y : {tik}):\n  return rename(x, tok -> t where t <= tik), y\n", ""; "an input has it")]
#[test_case("dim tok:8\nf(x : {tok}):\n  return rename(x, tok -> t where t <= tok)\n", ""; "the axis itself")]
#[test_case("f(x : {tok:8, h}):\n  return rename(x, tok -> t where same req(tok, t))\n", ""; "no size is known")]
#[test_case("f(x : {tok:8, h}):\n  return rename(x, tok -> t where t <= tik)\ng(z : {tik:16}):\n  return z\n", ""; "an input of a later function has it")]
#[test_case("dim tok:8, layer:4\nf(x : {tok}):\n  return repeat one over layer (x)\none(x):\n  return silu(x)\n", "dim layer:4\n"; "layers without weights")]
fn an_axis_that_no_value_has(text: &str, dims: &str) {
    let first = flat(text, false);
    let printed = first.to_string();
    let written: String = printed.lines().filter(|l| l.starts_with("dim ")).map(|l| format!("{l}\n")).collect();
    assert_eq!(written, dims, "{printed}");
    assert_eq!(flat(&printed, false).to_string(), printed);
}

/// A number that counts from the end stays as it is written, and the flat form has that from the start.
#[test_case("return x[t=-1]" => "x[t=5]"; "the last one")]
#[test_case("return x[t=-6]" => "x[t=0]"; "the first one")]
#[test_case("return x[t=0]" => "x[t=0]"; "from the start")]
#[test_case("return unflatten(x, t -> j, r)[j=-2]" => "j_r[j=1]"; "an axis whose size is computed")]
#[test_case("return x * w[l=-3][t=-2]" => "w[l=0] at[t=4]"; "an entry of an entry")]
fn entries_from_the_end(body: &str) -> String {
    let text = format!(r#"dim r:2

both(x : {{t, h}}, w : {{t, h}}):
  return x * w, silu(x)

f(x : {{t:6, h:4}}, w : {{l:3, t, h}}):
  {body}
"#);
    let file = File::parse(&text).unwrap();
    assert_eq!(file.to_string(), text);
    let (flat, _) = flatten(&file, Options::default()).unwrap_or_else(|p| panic!("{p:?}"));
    let steps = flat.functions.iter().find(|f| f.name == "f").unwrap().steps.iter().map(|s| s.to_string().split_once(" = ").unwrap().1.to_string());
    steps.filter(|s| s.contains("[")).collect::<Vec<_>>().join(" ")
}

/// Without `dim` lines, sizes can be left out. An entry from the start needs none.
#[test]
fn the_last_entry_of_an_unknown_size() {
    let said = |n: i64| flatten(&File::parse(&format!("f(x : {{t, h:4}}):\n  return x[t={n}]\n")).unwrap(), Options::default()).map(|_| ()).map_err(|p| p[0].message.clone());
    assert_eq!(said(1), Ok(()));
    assert_eq!(said(-1), Err("the size of `t` is not known, so -1 cannot be counted from its end".into()));
}

/// What the layers returned beside the value that goes on is one value for each layer.
#[test]
fn what_the_last_layer_returned() {
    let of = |n: i64| {
        let text = format!(r#"g(x, w):
  return x * w, silu(x)

f(x : {{t:6, h:4}}, w : {{l:3, t, h}}):
  y, all = repeat g over l (x, w)
  return y + all[l={n}]
"#);
        flatten(&File::parse(&text).unwrap(), Options::default()).map(|(f, _)| f.to_string()).map_err(|p| p[0].message.clone())
    };
    assert_eq!(of(-1), of(2));
    assert_ne!(of(-1), of(1));
    assert_eq!(of(-4), Err("`l` has the entries 0 to 2, so there is no -4".into()));
}

/// What a layer reads of a value is its entry, whether the value is an input or computed, also in layers in layers.
#[test_case("f(x : {h}, w : {l, h}):\n  return repeat g over l (x ; w * 2)\n" => 1; "computed")]
#[test_case("two(x, w):\n  return repeat g over l (x ; w * 2)\nf(x : {h}, w : {n, l, h}):\n  return repeat two over n (x ; w)\n" => 2; "computed in the layers outside")]
#[test_case("back(x, w):\n  return x * repeat g over l (w ; x)\nf(x : {l, h}, w : {h}):\n  return repeat back over n (x ; w)\n" => 1; "what goes from layer to layer, which is an input for the first")]
#[test_case("both(x, w):\n  return x * w, silu(x)\nf(x : {h}, w : {l, h}):\n  y, all = repeat both over l (x ; w)\n  return repeat g over l (y ; all)\n" => 0; "the values of the layers of another repeat")]
fn entries_of_computed_values(model: &str) -> usize {
    let f = flat(&format!(r#"dim l:3, n:2, h:4
g(x, w):
  return x * w
{model}"#), true);
    let count = |of: usize| f.functions[0].steps.iter().filter(|s| matches!(&s.compute, flat::Compute::Entry { axis, index, .. } if axis == "l" && *index == of)).count();
    assert!(count(0) == count(1) && count(0) == count(2), "{f}");
    count(0)
}

/// The values of all layers are a tensor wherever one can be. It has the name that the line gives it. What is returned:
#[test_case("f(x : {h}):\n  y, each = repeat g over l (x)\n  return y, each\n" => ["y : {h:4} f32", "each : {l:3, h:4} f32"]; "returned")]
#[test_case("f(x : {h}):\n  y, all = repeat g over one (x)\n  return y, all\n" => ["y : {h:4} f32", "all : {one:1, h:4} f32"]; "one layer")]
#[test_case("f(x : {h}) -> {h}, {h, l}:\n  y, all = repeat g over l (x)\n  return y, all\n" => ["y : {h:4} f32", "all : {h:4, l:3} f32"]; "the function says its result")]
#[test_case("last(x):\n  y, all = repeat g over l (x)\n  return all\nf(x : {h}):\n  z : {l, h} = last(x)\n  return x, z\n" => ["x : {h:4} f32", "z : {l:3, h:4} f32"]; "the line says its shape")]
#[test_case("add(x, w):\n  return x + w\nf(x : {h}):\n  y, all = repeat g over l (x)\n  return y, repeat add over n (all, all)\n" => ["y : {h:4} f32", "f_2 : {l:3, h:4} f32"]; "read whole by another repeat")]
#[test_case("add(x, w):\n  return x + sum(w, over=l)\nf(x : {h}):\n  y, all = repeat both over l (x)\n  return y, repeat add over n (x, all)\nboth(x):\n  return x * x, outer(convert(position(n), to=f32), x)\n" => ["y : {h:4} f32", "add_l1 : {h:4} f32"]; "divided by another repeat")]
fn all_layers_as_a_tensor(model: &str) -> Vec<String> {
    let f = flat(&format!("dim l:3, n:2, h:4, one:1\n{}{model}", if model.contains("repeat g") { "g(x):\n  return x * x, silu(x)\n" } else { "" }), false);
    // it can be read again
    flat(&f.to_string(), false);
    let f = f.functions.last().unwrap();
    let all: Vec<_> = f.inputs.iter().map(|i| &i.value).chain(f.steps.iter().flat_map(|s| &s.outputs)).collect();
    f.returns.iter().map(|r| all.iter().find(|v| v.name == *r).unwrap().to_string()).collect()
}

/// With the option `loops`, a function that gives several values, or reads entries of what is computed, stays one. Its text can be read again.
#[test_case("two(x, w):\n  x = x * w\n  return x, silu(x)\nf(x : {h}, w : {l, h}):\n  y, all = repeat two over l (x ; w * 2)\n  return y, all\n", "  y, all = repeat two over l (x ; y_mul)\n"; "several results")]
#[test_case("two(x, z):\n  return z, x\nf(x : {h}, z : {h}):\n  y, u = repeat two over l (x, z ;)\n  return y, u\n", "  y, u = repeat two over l (x, z ;)\n"; "several values go from layer to layer, and nothing else")]
#[test_case("g(x, w):\n  return x * w\nf(x : {h}, w : {l, h}):\n  return repeat g over l (x ; w * 2)\n", "  f = repeat g over l (x ; mul)\n"; "entries of a value that is computed")]
#[test_case("two(x, w):\n  return x * w, silu(x)\nf(x : {h}, w : {l, h}):\n  y, all = repeat two over l (x ; w)\n  return y, all\n", "  y, all = repeat two over l (x ; w)\n"; "entries of an input")]
fn layers_as_a_loop(model: &str, line: &str) {
    let text = format!("dim l:3, h:4\n{model}");
    let looped = |text: &str| flatten(&read(text), Options { loops: true, ..Options::default() }).unwrap().0;
    let made = looped(&text);
    assert!(made.functions.len() == 2 && made.to_string().contains(line), "{made}");
    assert_eq!(looped(&made.to_string()), made);
    // without it they are written out
    let written_out = flat(&text, false);
    assert!(written_out.functions.len() == 1 && !written_out.to_string().contains("repeat"), "{written_out}");
    assert_eq!(flat(&made.to_string(), false).functions[0].returns.len(), written_out.functions[0].returns.len());
}

/// Layers that are written out all the same leave no trace of a function that was looked at.
#[test_case("both(x, w):\n  return x * w, outer(x, position(l) * 1)\nf(x : {h} i32, w : {l, h} i32):\n  y, all = repeat both over l (x ; w * 2)\n  return y, all[l=1]\n"; "results that are no tensor")]
#[test_case("both(x, w):\n  return x * w, silu(x)\nparams W:\n  w : {l, h}\nf(x : {h}, p : W):\n  y, all = repeat both over l (x ; p.w)\n  return y, all\n"; "entries of a weight")]
#[test_case("in(x, w):\n  return x * w\nboth(x, w):\n  x = repeat in over h (x ; w)\n  return x, silu(x)\nparams W:\n  w : {h, n}\nf(x : {n:2}, p : W):\n  y, all = repeat both over l (x ; p.w)\n  return y, all\n"; "entries of a weight in a layer")]
#[test_case("both(x, w):\n  return x * w, silu(x)\nf(x : {n:2}, w : {h:4, n}):\n  y, all = repeat both over h[1..3] (x ; w * 1)\n  return y, all[h=2]\n"; "some of the layers")]
#[test_case("both(x, w):\n  return x * w, silu(x)\nf(x : {n:2}, w : {n, one:1}):\n  y, all = repeat both over one (x ; w * 1)\n  return y, all\n"; "one layer")]
#[test_case("g(x, w):\n  return x * w\nf(x : {h}, w : {l, h}):\n  v = w * 2\n  all = g(shift(all, l, +1, fill=x), v)\n  return all\n"; "the older form, whose result is that of all layers")]
#[test_case("g(x, w):\n  return x * w, silu(x)\nparams W:\n  w : {l, h}\nf(x : {h}, p : W):\n  y, all = repeat g over l (x ; p.w)\n  z, more = repeat g over l (y ; all)\n  return z, more\n"; "values of layers that are written out")]
fn layers_that_are_no_loop(model: &str) {
    let text = format!("dim l:3, h:4\n{model}");
    let looped = flatten(&read(&text), Options { loops: true, ..Options::default() }).unwrap().0;
    assert_eq!(looped.to_string(), flat(&text, false).to_string());
}

/// The same mistakes as if the layers were written out.
#[test_case("g(x, w):\n  return x\nf(x : {h}, w : {l, h}):\n  y, z = repeat g over l (x, x ; w * 1)\n  return y, z\n", "`g` takes 2 (`x`, `w`), but gets 3"; "too many values")]
#[test_case("g(x, z, w):\n  return x * w\nf(x : {h}, w : {l, h}):\n  y, z = repeat g over l (x, x ; w * 1)\n  return y, z\n", "`g` returns 1, but 2 go from layer to layer"; "too few results")]
#[test_case("g(x, w):\n  return sum(x, over=h), w\nf(x : {h}, w : {l, h}):\n  y, z = repeat g over l (x ; w * 1)\n  return y, z\n", "what `g` returns for the next layer has no axis `h`"; "another shape")]
fn mistakes_in_a_loop(model: &str, why: &str) {
    let text = format!("dim l:3, h:4\n{model}");
    for loops in [false, true] {
        let all = flatten(&read(&text), Options { loops, ..Options::default() }).unwrap_err();
        assert!(all.iter().any(|p| p.message == why), "{loops}: {all:?}");
    }
}

/// The second of the values that go from layer to layer is no input of the function, so a repeat in it can read single entries.
#[test]
fn entries_of_what_goes_from_layer_to_layer() {
    let text = r#"dim l:3, h:4, d:2
k(x, v):
  return x * v
g(x, v, w):
  x = repeat k over d (x ; v)
  return x * w, v + 1
f(x : {h}, v : {d, h}, w : {l, h}):
  z = v * 2
  y, u = repeat g over l (x, z ; w * 1)
  return y, u
"#;
    let (made, warnings) = flatten(&read(text), Options { loops: true, ..Options::default() }).unwrap();
    assert!(made.to_string().contains("  y, u = repeat g over l (x, z ; ") && warnings.is_empty(), "{warnings:?} {made}");
    let gets: Vec<(&str, usize)> = made.functions[0].inputs.iter().map(|i| (i.value.name.as_str(), i.value.axes.len())).collect();
    assert_eq!(gets, [("x", 1), ("v", 2), ("w", 1)], "{made}");
}

/// A loop has to name all results. That is no value that nobody reads.
#[test]
fn a_result_of_a_loop_that_nobody_reads() {
    let text = r#"dim l:3, h:4
g(x, w):
  x = x * w
  return x, exp(x), silu(x)
f(x : {h}, w : {l, h}):
  y, _a, b = repeat g over l (x ; w * 1)
  return y, b
"#;
    let (made, warnings) = flatten(&read(text), Options { loops: true, ..Options::default() }).unwrap();
    assert!(made.to_string().contains(" = repeat g over l (") && warnings.is_empty(), "{warnings:?} {made}");
}

/// The values of all layers are added up, which such a type cannot.
#[test_case("grouped4(f)" => false; "a type that cannot be added")]
#[test_case("bf16" => true; "one that can")]
fn the_type_of_what_all_layers_give(to: &str) -> bool {
    let mut dtypes = moonlet::dtype::DTypes::standard();
    dtypes.add(Grouped).unwrap();
    let text = format!(r#"dim l:3
{PART}g(x, w):
  x = x * w
  return x, convert(x, to={to})
f(x : {{h, f}}, w : {{l, h, f}}):
  y, all = repeat g over l (x ; w * 1)
  return y, all[l=1]
"#);
    flatten_with(&read(&text), Options { loops: true, ..Options::default() }, &dtypes).unwrap().0.to_string().contains("repeat")
}
