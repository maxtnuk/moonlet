//! What flattening gives: names, layers, axes under another name, and files built without text.

use moonlet_logical::syntax::*;
use moonlet_logical::{flat, flatten, Flat, Options};
use test_case::test_case;

fn read(text: &str) -> File {
    File::parse(text).unwrap_or_else(|p| panic!("{}", p.iter().map(|p| p.show("x", text)).collect::<String>()))
}
fn flat(text: &str, unroll: bool) -> Flat {
    flatten(&read(text), Options { unroll }).unwrap_or_else(|p| panic!("{}", p.iter().map(|p| p.show("x", text)).collect::<String>())).0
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
f(x : {t:8, h:4}, y_2 : {t:8, f:16}, p_a : {h:4, f:16}, p_b : {h:4, f:16}):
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
        let entry = |v: &str, n: &str| format!("{v} : {{{n}h:2}}");
        let of_u = [format!("u : {{{n}m:3, h:2}}"), entry("u_l1", n), entry("u_l2", n), format!("g : {{{n}m:3}}")];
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
    assert_eq!((net.inputs[2].path.as_str(), &net.inputs[2].entry), ("w", &Some(("layer".to_string(), 1))));
    assert_eq!(net.steps.len(), 2 * 3 * 4);
    assert_eq!(net.steps[4].layers, [("layer".to_string(), 1)]);
    assert!(f.to_string().contains("  # layer=1\n"), "{f}");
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
    let shape = |axes| Type::Shape(Pos::NONE, axes);
    let item = |kind| Item { comments: Comments::default(), kind };
    let params = Params { name: id("P"), fields: vec![Field { comments: Comments::default(), names: vec![id("w")], ty: shape(vec![size("h", 4), size("f", 16)]) }] };
    let product = Expr::new(ExprKind::Contract { left: Box::new(path("x")), right: Box::new(path("p.w")), over: vec![id("h")] });
    let function = Function {
        name: id("f"),
        inputs: vec![
            Input { name: id("x"), ty: Some(shape(vec![size("t", 8), size("h", 4)])) },
            Input { name: id("p"), ty: Some(Type::Params { name: id("P"), axes: vec![], over: None }) },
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
    assert_eq!(problems[0].show("model.py", ""), "model.py: p has no weight v. It has w\n");
    assert!(["", "2x", "a b", "over", "x-y", "a.b"].iter().all(|s| Ident::new(s).is_none()));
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
