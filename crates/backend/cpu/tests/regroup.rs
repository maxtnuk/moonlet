//! `unflatten`, `flatten` and `select`: every split that the rules allow gives the undivided result, and the cells keep their order.

use moonlet::{Op, Size, Type};
use moonlet_cpu::Cpu;
use moonlet_runtime::{check_rules, random, Backend, Compute, Outcome};
use test_case::test_case;

/// For every axis, the numbers of devices over which it can be split. If there are more than cells, some devices have only padding.
#[test_case("unflatten x[tok, hidden] hidden→head:4,hd:2", "{tok:2, hidden:8}" => "tok 2 3, hidden 2 4 5 6 7"; "an axis in two")]
#[test_case("unflatten x[hidden, tok] hidden→a:2,b:3,c:2", "{hidden:12, tok:2}" => "hidden 2, tok 2 3"; "an axis in three")]
#[test_case("unflatten x[hidden] hidden→head:1,hd:4", "{hidden:4}" => "hidden 2 3 4 5"; "an axis of one cell takes no part")]
#[test_case("unflatten x[hidden] hidden→head:7,hd:2", "{hidden:14}" => "hidden 4 7 8 9 10 11 12 13"; "with padding")]
#[test_case("flatten x[tok, head, hd] head,hd→hidden", "{tok:2, head:4, hd:3}" => "tok 2 3, head 2 3 4 5, hd"; "two axes in one")]
#[test_case("flatten x[head, tok, hd] head,hd→hidden", "{head:4, tok:2, hd:3}" => "head 2 3 4 5, tok 2 3, hd"; "axes that are not neighbours")]
#[test_case("flatten x[hd, tok, head] head,hd→hidden", "{hd:3, tok:2, head:2}" => "hd, tok 2 3, head 2 3"; "the axis that counts most comes last")]
#[test_case("flatten x[one, hd] one,hd→hidden", "{one:1, hd:3}" => "one 2, hd 2 3 4"; "one cell and an axis")]
#[test_case("select x[a, r, b] axis=r index=1", "{a:3, r:2, b:4}" => "a 2 3 4, r, b 2 3 4 5"; "one entry")]
fn splits(op: &str, ty: &str) -> String {
    let op: Op = op.parse().unwrap();
    let ty: Type = format!("{ty} f64").parse().unwrap();
    let shape: Vec<usize> = ty.axes.iter().map(|a| if let Size::Exact(n) = a.size { n } else { panic!("no padding") }).collect();
    let tried = check_rules(&op, &[(ty.clone(), random(&shape, 1))], &Cpu).unwrap_or_else(|e| panic!("{e}"));
    let of = |name: &moonlet::Name| tried.iter().filter(|t| t.axis == *name && t.outcome == Outcome::Same).map(|t| format!(" {}", t.devices)).collect::<String>();
    ty.axes.iter().map(|a| format!("{}{}", a.name, of(&a.name))).collect::<Vec<_>>().join(", ")
}

/// The result has the very cells of the operand, unless they get another order or some are padding.
#[test_case("rename x[tok, h] tok→t", "{tok:2, h:4}", "{t:2, h:4}" => true; "another name")]
#[test_case("unflatten x[tok, h] h→head:2,hd:2", "{tok:2, h:4}", "{tok:2, head:2, hd:2}" => true; "an axis in two")]
#[test_case("flatten x[tok, head, hd] head,hd→h", "{tok:2, head:2, hd:2}", "{tok:2, h:4}" => true; "two axes in one")]
#[test_case("convert x[tok, h]", "{tok:2, h:4}", "{tok:2, h:4}" => true; "another element type")]
#[test_case("flatten x[one, tok, h] one,h→k", "{one:1, tok:2, h:4}", "{k:4, tok:2}" => false; "an axis of one cell before another")]
#[test_case("flatten x[head, tok, hd] head,hd→h", "{head:2, tok:2, hd:2}", "{h:4, tok:2}" => false; "axes that are not neighbours")]
#[test_case("rename x[tok, h] tok→t", "{tok:3▹4{0}, h:2}", "{t:3▹4{0}, h:2}" => false; "padding")]
fn cells_are_shared(op: &str, x: &str, y: &str) -> bool {
    let (load, more) = if x.contains('▹') { ("{tok:3, h:2}", "  chip:pd1: pad x0 axis=tok 3→4 value=0 → x : {tok:3▹4{0}, h:2} f64 ^  after(chip:ld1)\n") } else { (x, "") };
    let (name, after) = if more.is_empty() { ("x", "ld1") } else { ("x0", "pd1") };
    let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load {name} ← ext → {name} : {load} f64 ^\n{more}  chip:m1: {op} → y : {y} f64 ^  after(chip:{after})\n  return y\n");
    let files = moonlet_split::split(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let p = moonlet_split::DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
    let c = Compute::new(&p, p.steps.iter().find(|s| s.id().to_string() == "chip:m1").unwrap(), 0).unwrap();
    // the padding is 0, as its type says
    let mut given = random(&p.machine.local_shape(&c.inputs[0].ty).unwrap(), 1);
    if !more.is_empty() {
        given.data_mut()[6..].fill(0.0);
    }
    let made = Cpu.run(&c, &[&given]).unwrap();
    let shared = std::ptr::eq(made.data(), given.data());
    if shared {
        assert_eq!(made.shape(), p.machine.local_shape(c.out).unwrap());
    }
    shared
}
