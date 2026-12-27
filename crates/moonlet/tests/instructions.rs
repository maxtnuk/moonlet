//! Instructions are found by name, so the compiler does not notice one that lacks an answer. These tests ask every instruction
//! that is there for all of them.

use moonlet::ops::{find, known, register, Instructions, AttrKind, Collective, ForTools, Instruction, Kind, Participants, Syntax};
use moonlet::verify::{Expected, InferredResult, Levels, Rule};
use moonlet::{verify, Digit, Op, OpDef, Placed, System, Type};

/// For every instruction a correct line and the types of what it reads, on `node × 2, chip × 2` with a stage within a node.
const LINES: &[(&str, &[&str])] = &[
    ("chip:i: load x ← ext → x : {tok:8} f64 ^", &[]),
    ("ib:i: send x group=node from=0 to=1 → y : {tok:8} f64 ^chip @node:1", &["{tok:8} f64 ^chip @node:0"]),
    ("pcie:i: move x from=prep → y : {tok:8} f64 ^", &[]),
    ("nvswitch:i: all_reduce x group=chip op=sum order=[0 1] → y : {tok:8} f64 ^", &["{tok:8} f64 +chip"]),
    ("sw.node:i: switch_reduce x group=chip op=sum order=[0 1] → y : {tok:8} f64 ^", &["{tok:8} f64 +chip"]),
    ("nvswitch:i: all_gather x group=chip axis=tok order=[0 1] → y : {tok:8} f64 ^", &["{tok:8/chip} f64"]),
    ("nvswitch:i: all_to_all x group=chip from=tok to=h order=[0 1] → y : {tok:8, h:4/chip} f64", &["{tok:8/chip, h:4} f64"]),
    ("nvswitch:i: scatter x group=chip root=0 axis=tok order=[0 1] → y : {tok:8/chip} f64", &["{tok:8} f64 @chip:0"]),
    ("nvswitch:i: broadcast x group=chip root=0 → y : {tok:8} f64 ^", &["{tok:8} f64 @chip:0"]),
    ("chip:i: matmul x[a, b/chip], y[b/chip, c] contract=b → z : {a:4, c:4} f64 +chip", &["{a:4, b:4/chip} f64", "{b:4/chip, c:4} f64"]),
    ("chip:i: mul x[a], y[a] → z : {a:4} f64 ^", &["{a:4} f64 ^", "{a:4} f64 ^"]),
    ("chip:i: add x[a], y[a] → z : {a:4} f64 ^", &["{a:4} f64 ^", "{a:4} f64 ^"]),
    ("chip:i: sub x[a], y[a] → z : {a:4} f64 +chip", &["{a:4} f64 +chip", "{a:4} f64 +chip"]),
    ("chip:i: div x[a], y[a] → z : {a:4} f64 +chip", &["{a:4} f64 +chip", "{a:4} f64 ^"]),
    ("chip:i: scale x[a] by=-0.5 → z : {a:4} f64 +chip", &["{a:4} f64 +chip"]),
    ("chip:i: offset x[a] by=1 → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: maximum x[a], y[a] → z : {a:4} f64 ^", &["{a:4} f64 ^", "{a:4} f64 ^"]),
    ("chip:i: minimum x[a], y[a] → z : {a:4} f64 ^", &["{a:4} f64 ^", "{a:4} f64 ^"]),
    ("chip:i: clamp_min x[a] by=0 → z : {a:4} i32 ^", &["{a:4} i32 ^"]),
    ("chip:i: clamp_max x[a] by=-0.5 → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: sqrt x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: convert x[a] → z : {a:4} bf16 ^", &["{a:4} f64 ^"]),
    ("chip:i: copy x[a] → z : {a:4} f64 +chip in scratch", &["{a:4} f64 +chip"]),
    ("chip:i: silu x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: exp x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: log x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: reciprocal x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: erf x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: cos x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: sin x[a] → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: softmax x[a] over=a → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: rmsnorm x[a] over=a eps=1e-5 → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: rotate_half x[a] axis=a → z : {a:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: amax x[a/chip, b] over=b → z : {a:4/chip} f64", &["{a:4/chip, b:4} f64"]),
    ("chip:i: topk x[a/chip, b] over=b k=c:2 → z : {a:4/chip, c:2} f64, n : {a:4/chip, c:2} i32", &["{a:4/chip, b:4} f64"]),
    ("chip:i: sum x[a, b/chip] over=b → z : {a:4} f64 +node +chip", &["{a:4, b:4/chip} f64 +node"]),
    ("chip:i: sumsq x[a, b/chip] over=b → z : {a:4} f64 +chip", &["{a:4, b:4/chip} f64"]),
    ("chip:i: rmsnorm_apply x[a, b/chip], s[a] over=b eps=1e-5 → z : {a:4, b:4/chip} f64", &["{a:4, b:4/chip} f64", "{a:4} f64 ^"]),
    ("chip:i: rename x[a] a→b → z : {b:4} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: select x[a/chip, b] axis=b index=1 → z : {a:4/chip} f64", &["{a:4/chip, b:2} f64"]),
    ("chip:i: unflatten x[a/chip] a→b:2,c:2 → z : {b:2/chip, c:2} f64", &["{a:4/chip} f64"]),
    ("chip:i: flatten x[b/chip, c] b,c→a → z : {a:4/chip} f64", &["{b:2/chip, c:2} f64"]),
    ("chip:i: cut x[a/chip, b] b→c:2 from=1 → z : {a:4/chip, c:2} f64", &["{a:4/chip, b:4} f64"]),
    ("chip:i: join x[a/chip, b], y[c, a/chip], w[a/chip, b] b,c,b→d → z : {a:4/chip, d:7} f64", &["{a:4/chip, b:2} f64", "{c:3, a:4/chip} f64", "{a:4/chip, b:2} f64"]),
    ("chip:i: lookup x[a, b], y[c] axis=a → z : {c:2, b:4} f64 ^", &["{a:4, b:4} f64 ^", "{c:2} i32 ^"]),
    ("chip:i: update x[a, b/chip], y[c], w[c, b/chip] axis=a → z : {a:4, b:4/chip} f64", &["{a:4, b:4/chip} f64", "{c:2} i32 ^", "{c:2, b:4/chip} f64"]),
    ("chip:i: causal_inf x[a, b], y[a], w[b] → z : {a:4, b:2} f64 ^", &["{a:4, b:2} f64 ^", "{a:4} i32 ^", "{b:2} i64 ^"]),
    ("chip:i: causal_zero x[a/chip, b], y[a/chip], w[b] → z : {a:4/chip, b:2} f64", &["{a:4/chip, b:2} f64", "{a:4/chip} i32", "{b:2} i32 ^"]),
    ("chip:i: position axis=a → z : {a:4▹6/chip} i32", &[]),
    ("chip:i: pad x axis=a 4→6 → z : {a:4▹6} f64 ^", &["{a:4} f64 ^"]),
    ("chip:i: trim x axis=a → z : {a:4} f64 ^", &["{a:4▹6} f64 ^"]),
];

fn levels() -> Levels {
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8} f64 ^\n  return x\n";
    System::parse("t", text).unwrap().levels().unwrap()
}

fn ty(text: &str) -> Type {
    text.parse().unwrap()
}

#[test]
fn every_instruction_has_all_its_answers() {
    let levels = levels();
    let mut seen = vec![];
    for (line, inputs) in LINES {
        let p: Placed = line.parse().unwrap_or_else(|e| panic!("{line}: {e}"));
        let (op, out) = (&p.instr.op, &p.instr.out.ty);
        let name = op.mnemonic();
        seen.push(name);
        assert_eq!(p.to_string(), *line);
        assert_eq!(find(name).unwrap().name(), name);
        assert!(op.def().to_string().starts_with(&format!("{name} ")));
        // what it says about the result is what the line says
        let inputs: Vec<Type> = inputs.iter().map(|t| ty(t)).collect();
        let types: Vec<&Type> = inputs.iter().collect();
        let t = op.infer_result(&types);
        assert_eq!(t.broken, [], "{line}");
        let state = match t.expected.unwrap_or_else(|| panic!("{line}: no result")) {
            Expected::Regrouped { state, read, made } => Some(state.regrouped(&read, &made, &|d| levels.count(d)).unwrap()),
            Expected::Exact(s) | Expected::Pad { state: s, .. } | Expected::Stage { last: s, .. } => Some(s),
            Expected::Stated { axes, elem } => {
                assert_eq!((axes, &elem), (out.axes.iter().map(|a| a.name.clone()).collect(), &out.elem), "{line}");
                None
            }
            Expected::Load | Expected::Outside(_) => None,
        };
        if let Some(s) = state {
            assert_eq!((&s.axes, &s.owner), (&out.axes, &out.owner), "{line}");
        }
        assert_eq!(op.def().result_rule() == Rule::Outside, ["scatter", "broadcast"].contains(&name), "{line}");
        match op.kind() {
            Kind::Compute => assert_eq!(p.binary, levels.leaf, "{line}"),
            Kind::Collective(c) => {
                let (Participants::Digits(d) | Participants::Pieces(d) | Participants::Stage { partial: d, .. }) = c.participants(op, &types, out);
                assert_eq!(d.len(), 1, "{line}: nobody takes part");
                assert_eq!(c.root(op).is_some(), op.number("root").is_ok());
                if name != "switch_reduce" {
                    assert_eq!(c.allowed_binaries(op, &levels), [&p.binary], "{line}");
                }
            }
            Kind::Load { .. } | Kind::Send { .. } | Kind::Move { .. } => {}
            Kind::Loop { .. } => unreachable!("a line alone cannot be a loop"),
        }
    }
    seen.push("loop"); // it has a body, so it cannot be one line above; mistakes/loops.rs has files with loops
    seen.sort();
    assert_eq!(seen, Instructions::standard().names(), "every instruction needs a line above");
}

/// Whether nothing is rounded, and the operand whose cells the result has. The default is that all is computed, and that is easily
/// forgotten, so every instruction has to be here.
const NUMBERS: &[(&str, bool, Option<usize>)] = &[
    ("add", false, None),
    ("all_gather", true, Some(0)),
    ("all_reduce", false, None),
    ("all_to_all", true, Some(0)),
    ("amax", true, None),
    ("broadcast", true, Some(0)),
    ("causal_inf", true, None),
    ("causal_zero", true, None),
    ("clamp_max", false, None),
    ("clamp_min", false, None),
    ("convert", false, Some(0)),
    ("copy", true, Some(0)),
    ("cos", false, None),
    ("cut", true, Some(0)),
    ("div", false, None),
    ("erf", false, None),
    ("exp", false, None),
    ("flatten", true, Some(0)),
    ("join", true, None),
    ("log", false, None),
    ("lookup", true, None),
    ("matmul", false, None),
    ("maximum", true, None),
    ("minimum", true, None),
    ("mul", false, None),
    ("offset", false, None),
    ("pad", true, Some(0)),
    ("position", true, None),
    ("reciprocal", false, None),
    ("rename", true, Some(0)),
    ("rmsnorm", false, None),
    ("rmsnorm_apply", false, None),
    ("rotate_half", true, None),
    ("scale", false, None),
    ("scatter", true, Some(0)),
    ("select", true, Some(0)),
    ("silu", false, None),
    ("sin", false, None),
    ("softmax", false, None),
    ("sqrt", false, None),
    ("sub", false, None),
    ("sum", false, None),
    ("sumsq", false, None),
    ("switch_reduce", false, None),
    ("topk", true, None),
    ("trim", true, Some(0)),
    ("unflatten", true, Some(0)),
    ("update", true, None),
];

#[test]
fn every_instruction_says_what_happens_to_the_numbers() {
    let all = Instructions::standard();
    let asked = all.names().into_iter().filter(|n| !["load", "send", "move", "loop"].contains(n));
    let answers: Vec<_> = asked.map(|n| all.find(n).unwrap()).map(|d| (d.name(), d.for_tools().exact, d.for_tools().cells_of)).collect();
    assert_eq!(answers, NUMBERS);
}

/// Without an answer the numbers are computed. A definition can get one in code, and an `op` line that repeats it has it too.
#[test]
fn a_definition_can_say_what_happens_to_the_numbers() {
    let text = "test_reversed x{*, over} → {*, over} whole over";
    let plain: OpDef = text.parse().unwrap();
    assert_eq!((plain.for_tools(), product("test_plain").for_tools()), (ForTools::default(), ForTools::default()));
    let told = ForTools { exact: true, cells_of: Some(0), ..ForTools::default() };
    let mut known = Instructions::standard();
    known.add(plain.clone().with(told)).unwrap();
    let mut file = vec![];
    known.declare(&mut file, plain).unwrap();
    assert_eq!(file[0].for_tools(), told);
}

/// An instruction that is not a definition: every device gets the product of all pieces.
struct Product(Syntax);

fn product(name: &str) -> Product {
    Product(Syntax::names(name, 1).attr("group", AttrKind::Level))
}

impl Instruction for Product {
    fn syntax(&self) -> &Syntax {
        &self.0
    }
    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }
    fn expected_result(&self, op: &Op, inputs: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        t.reduced(verify::State::of(inputs[0]), op.level()?).map(Expected::Exact)
    }
}

impl Collective for Product {
    fn participants<'a>(&self, op: &'a Op, _: &[&Type], _: &Type) -> Participants<'a> {
        Participants::Digits(op.level().map(|l| Digit { level: l.clone(), part: None }).into_iter().collect())
    }
}

#[test]
fn a_collective_can_be_registered() {
    register(product("test_product")).unwrap();
    register(product("test_product")).unwrap(); // the same again
    let system = |binary: &str, x: &str, level: &str, y: &str| {
        format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load W ← ext → W : {{a:4, b:4/chip}} f64\n  chip:q1: sumsq W[a, b/chip] over=b → x : {x}  after(chip:ld1)\n  {binary}:p1: test_product x group={level} → y : {y}  after(chip:q1)\n  return y\n")
    };
    let found = |text: String| {
        let s = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert_eq!(s.to_string(), text);
        s.verify().unwrap().violations.iter().map(|v| v.rule.to_string()).collect::<Vec<_>>()
    };
    assert_eq!(found(system("nvswitch", "{a:4} f64 +chip", "chip", "{a:4} f64 ^")), [""; 0]);
    // the default answers: the link of the level, the owner of the input, and names that the topology has
    assert_eq!(found(system("chip", "{a:4} f64 +chip", "chip", "{a:4} f64 ^")), ["L5"]);
    assert_eq!(found(system("nvswitch", "{a:4} f64 +chip", "chip", "{a:4} f64 +chip")), ["OP2", "RT4"]);
    assert_eq!(found(system("nvswitch", "{a:4} f64 +chip", "pod", "{a:4} f64 ^")), ["AR1", "L1"]);
}

/// One device, written in Rust and not as a definition.
struct Reverse(Syntax);

impl Instruction for Reverse {
    fn syntax(&self) -> &Syntax {
        &self.0
    }
    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Compute
    }
    fn expected_result(&self, op: &Op, inputs: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        t.whole(&op.operands()[0], inputs[0]).map(Expected::Exact)
    }
}

#[test]
fn what_cannot_be_registered() {
    let refused = |s: Syntax| register(Reverse(s)).unwrap_err().to_string();
    assert!(refused(Syntax::values("all_reduce", 1)).contains("already has another definition here: `all_reduce <value> group="));
    assert!(refused(Syntax::values("silu", 1)).contains("already has another definition here: `silu x{*} → {*}`"));
    assert!(refused(Syntax::values("recv", 1)).contains("cannot be the name"));
    assert!(refused(Syntax::values("two words", 1)).contains("cannot be the name"));
    assert!(refused(Syntax::values("test_none", 0)).contains("must have operands"));
    assert!(refused(Syntax::values("test_twice", 1).attr("a", AttrKind::Axis).attr("a", AttrKind::Number)).contains("same name"));
    assert!(refused(Syntax::names("test_hops", 1).attr("", AttrKind::Hops)).contains("only `load`, `send` and `move` have"));
    // another type under the same name can mean something else
    register(Reverse(Syntax::values("test_reverse", 1))).unwrap();
    assert!(register(product("test_reverse")).is_err());
    // a file cannot define what this process has code for
    let mut file = vec![];
    assert!(known().declare(&mut file, "test_reverse x{*} → {*}".parse().unwrap()).unwrap_err().to_string().contains("is not a compute instruction with a definition"));
}

/// An instruction written in Rust can have such a number too.
#[test]
fn a_decimal_in_an_instruction_of_another_crate() {
    register(Reverse(Syntax::values("test_scaled", 1).attr("axis", AttrKind::Axis).attr("by", AttrKind::Decimal))).unwrap();
    let op: Op = "test_scaled x[a] axis=a by=0.25".parse().unwrap();
    assert_eq!((op.decimal("by"), op.to_string().as_str()), (Ok(0.25), "test_scaled x[a] axis=a by=0.25"));
    assert_eq!(op.def().to_string(), "test_scaled <value>[<axes>] axis=<axis> by=<decimal>");
}

/// Two tables with different instructions of one name, used at the same time, and the default table knows neither.
#[test]
fn tables_do_not_affect_each_other() {
    fn shared<T: Send + Sync>(_: &T) {}
    let table = |def: &str| {
        let mut t = Instructions::standard();
        t.add(def.parse::<OpDef>().unwrap()).unwrap();
        t
    };
    let (free, whole) = (table("test_own x{*, a} → {*, a} keep a"), table("test_own x{*, a} → {*, a} whole a"));
    shared(&free);
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8/chip} f64\n  chip:o1: test_own x[tok/chip] a=tok → y : {tok:8/chip} f64  after(chip:ld1)\n  return y\n";
    let violations = |t: &Instructions| (0..50).map(|_| System::parse_with("t", text, t).unwrap().verify().unwrap().violations.len()).collect::<Vec<_>>();
    let (a, b) = std::thread::scope(|s| {
        let (a, b) = (s.spawn(|| violations(&free)), s.spawn(|| violations(&whole)));
        (a.join().unwrap(), b.join().unwrap())
    });
    assert!(a.iter().all(|n| *n == 0) && b.iter().all(|n| *n > 0), "{a:?} {b:?}");
    assert!(System::parse("t", text).is_err() && find("test_own").is_none());
}
