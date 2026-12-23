//! Coordinates, pieces, shapes and groups, compared with values worked out by hand.

use moonlet::{Digit, Name, Placed, Type};
use moonlet_split::{DeviceProgram, Machine};

fn name(s: &str) -> Name {
    Name::new(s).unwrap()
}

/// 2 nodes of 8 chips, with `chip = chip⟨4⟩ × chip⟨2⟩`. Device 13 is node 1, chip 5, and 5 = 2 · 2 + 1.
fn machine() -> Machine {
    Machine::new(vec![(name("node"), 2), (name("chip"), 8)], vec!["split chip = chip⟨4⟩ × chip⟨2⟩".parse().unwrap()]).unwrap()
}

/// The type written in an instruction line.
fn ty(s: &str) -> Type {
    format!("chip:l: load x ← ext → x : {s}").parse::<Placed>().unwrap().instr.out.ty
}

fn digit(level: &str, part: Option<usize>) -> Digit {
    Digit { level: name(level), part }
}

#[test]
fn coordinates() {
    let m = machine();
    assert_eq!(m.devices(), 16);
    assert_eq!(m.coords(13).iter().map(|c| c.to_string()).collect::<Vec<_>>(), ["node:1", "chip:5"]);
    let index = |d| m.index(13, &d).unwrap();
    assert_eq!((index(digit("node", None)), index(digit("chip", None))), (1, 5));
    assert_eq!((index(digit("chip", Some(4))), index(digit("chip", Some(2)))), (2, 1));
    assert!(m.index(13, &digit("rack", None)).is_err() && m.index(13, &digit("chip", Some(3))).is_err());
    let holders = |owner: &str| (0..16).filter(|d| m.holds(&ty(&format!("{{}} f64 ^{owner}")).owner, *d).unwrap()).collect::<Vec<_>>();
    assert_eq!(holders(" @node:1 @chip⟨4⟩:3"), [14, 15]);
    assert_eq!(holders(" @chip⟨2⟩:1"), [1, 3, 5, 7, 9, 11, 13, 15]);
    assert_eq!(holders("").len(), 16);
}

#[test]
fn pieces_and_shapes() {
    let m = machine();
    let piece = |s: &str| m.piece(&ty(s).axes[0].split, 13).unwrap();
    assert_eq!(piece("{a:16} f64"), 0);
    assert_eq!(piece("{a:16/chip} f64"), 5);
    assert_eq!(piece("{a:16/(node·chip)} f64"), 13); // 1 · 8 + 5
    assert_eq!(piece("{a:16/(chip·node)} f64"), 11); // 5 · 2 + 1
    assert_eq!(piece("{a:16/(chip⟨4⟩·node)} f64"), 5); // 2 · 2 + 1
    assert_eq!(piece("{a:16/(chip⟨2⟩·chip⟨4⟩)} f64"), 6); // 1 · 4 + 2

    assert_eq!(m.local_shape(&ty("{tok:3, a:16/(node·chip⟨4⟩), b:4/chip⟨2⟩} f64")).unwrap(), [3, 2, 2]);
    assert!(m.local_shape(&ty("{a:6/chip⟨4⟩} f64")).is_err() && m.local_shape(&ty("{a} f64")).is_err());

    // padding: 16 cells on 2 · 3 devices are extended to 18, 3 on each
    let six = Machine::new(vec![(name("node"), 2), (name("chip"), 3)], vec![]).unwrap();
    let padded = ty("{ffn:16▹18/(node·chip), tok:8} f64");
    assert_eq!(six.local_shape(&padded).unwrap(), [3, 8]);
    assert_eq!(six.piece(&padded.axes[0].split, 5).unwrap(), 5);
}

#[test]
fn groups() {
    let text = "\
moonlet device program (provisional)
source fnv1a64:0000000000000000
levels node × 2, chip × 8
split chip = chip⟨4⟩ × chip⟨2⟩

program
  chip:a: load p ← ext → p : {} f64 +chip
  chip:b: load q ← ext → q : {} f64 +node +chip⟨4⟩
  chip:c: load r ← ext → r : {a:16/(node·chip⟨4⟩), b:4/chip⟨2⟩} f64
  chip:d: load s ← ext → s : {a:16/(chip⟨2⟩·chip⟨4⟩)} f64
";
    let p = DeviceProgram::parse("p0.prog", text).unwrap();
    let group = |op: &str, device| {
        let line: Placed = format!("nvswitch:x: {op} → y : {{}} f64").parse().unwrap();
        p.group(&line.instr, device).map(Option::unwrap)
    };
    let of_13 = |op: &str| group(op, 13).unwrap();
    assert_eq!(of_13("all_reduce p group=chip op=sum order=[0 1 2 3 4 5 6 7]"), [8, 9, 10, 11, 12, 13, 14, 15]);
    // only chip⟨4⟩ is partial, so chips with the same chip⟨2⟩ form a group
    assert_eq!(of_13("all_reduce q group=chip op=sum order=[0 1 2 3]"), [9, 11, 13, 15]);
    assert_eq!(of_13("all_reduce q group=node op=sum order=[0 1]"), [5, 13]);
    assert_eq!(of_13("switch_reduce p group=chip op=sum order=[0 1 2 3 4 5 6 7]"), [8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(of_13("all_gather r group=chip axis=a order=[0 1 2 3]"), [9, 11, 13, 15]);
    assert_eq!(of_13("all_gather r group=chip axis=b order=[0 1]"), [12, 13]);
    // in the order of their numbers also if the pieces are not
    assert_eq!(of_13("all_gather s group=chip axis=a order=[0 2 4 6 1 3 5 7]"), [8, 9, 10, 11, 12, 13, 14, 15]);
    // stages: chip 5 of node 1
    assert_eq!(of_13("all_reduce p group=chip[{0 1 2 3}{4 5 6 7}] op=sum order=[0 1 2 3]"), [12, 13, 14, 15]);
    assert_eq!(of_13("all_reduce p group=chip[{0 4}{1 5}{2 6}{3 7}] op=sum order=[0 1]"), [9, 13]);
    assert_eq!(of_13("all_reduce p group=chip[{0 4}] op=sum order=[0 1]"), [13]); // not listed: keeps its value
    // send: the ends are the same seen from both sides
    let send = "send p group=node·chip⟨2⟩ from=0·1 to=1·0";
    assert_eq!((group(send, 3).unwrap(), group(send, 10).unwrap()), (vec![3, 10], vec![3, 10]));
    assert!(group(send, 2).is_err());

    let error = |op: &str| group(op, 13).unwrap_err().to_string();
    assert!(error("all_reduce q group=chip[{0 1}] op=sum order=[0 1]").contains("part of chip"));
    assert!(error("all_reduce p group=chip[{0 5}{5 6}] op=sum order=[0 1]").contains("twice"));
    assert!(error("broadcast p group=chip root=0").contains("not supported"));
    assert!(error("all_reduce z group=chip op=sum order=[0 1 2 3 4 5 6 7]").contains("makes z"));
    let local: Placed = "chip:y: silu p[] → z : {} f64".parse().unwrap();
    assert_eq!(p.group(&local.instr, 13), Ok(None));
}
