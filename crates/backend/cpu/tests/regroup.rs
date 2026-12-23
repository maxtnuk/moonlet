//! `unflatten`, `flatten` and `select`: every split that the rules allow gives the undivided result, and the cells keep their order.

use moonlet::{Op, Size, Type};
use moonlet_cpu::Cpu;
use moonlet_runtime::{check_rules, random, Outcome};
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
