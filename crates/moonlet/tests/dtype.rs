//! Element types: how they are written, and the rules about them (SPEC 3.7). The formats with a shared scale are made up here, as
//! another crate would add them.

mod common;

use moonlet::dtype::{self, DTypes, Precision};
use moonlet::ops::Instructions;
use moonlet::{DType, System, SystemFile, Type};

/// `block` neighbouring cells share a scale, and with `whole` so do all cells.
struct Shared {
    name: &'static str,
    block: usize,
    whole: bool,
}

impl DType for Shared {
    fn name(&self) -> &str {
        self.name
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 + cells / self.block as u64 + if self.whole { 4 } else { 0 }
    }

    fn block_size(&self) -> usize {
        self.block
    }

    fn supports_addition(&self) -> bool {
        false
    }

    fn has_single_scale(&self) -> bool {
        self.whole
    }

    fn precision(&self) -> Precision {
        Precision::Digits(2)
    }
}

/// `four`: 4 cells share a scale. `both`: so do all cells. `one`: only all cells do.
fn known() -> Instructions {
    let mut all = Instructions::standard();
    for (name, block, whole) in [("four", 4, false), ("both", 4, true), ("one", 1, true)] {
        all.dtypes_mut().add(Shared { name, block, whole }).unwrap();
    }
    all
}

const TOP: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\n";

/// The rules that a program breaks, in the order of the report. The last line makes the result.
fn broken(ops: &str, lines: &str) -> Vec<String> {
    let last = lines.trim_end().lines().last().unwrap();
    let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
    let text = format!("{TOP}{ops}program\n{lines}  return {result}\n");
    let s = System::parse_with("t", &text, &known()).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(s.to_string(), text);
    s.verify().unwrap().violations.iter().map(|v| v.to_string()).collect()
}

/// One program without and one with a mistake: the rule, and a part of the message.
#[track_caller]
fn rule(right: &str, wrong: &str, rule: &str, says: &str) {
    assert_eq!(broken("", right), [""; 0], "{right}");
    let found = broken("", wrong);
    assert!(matches!(&found[..], [one] if one.starts_with(rule) && one.contains(says)), "{found:#?}\n{wrong}");
}

#[test]
fn types_are_read_and_written() {
    for ty in ["{tok:8, hidden:4096} bf16", "{tok:8, ffn:16} bf16 +chip", "{} f32 ^", "{tok:8/chip} i32 @node:0", "{hidden:8, ffn:4/chip} four(hidden) ^node"] {
        let line = format!("ld1: load x ← ext → x : {ty}");
        let text = format!("{TOP}program\n  chip:{line}\n  return x\n");
        assert_eq!(System::parse_with("t", &text, &known()).unwrap().to_string(), text);
    }
    let ty: Type = "{tok:8} bf16 ^".parse().unwrap();
    assert_eq!((ty.elem.dtype.name(), ty.elem.dtype.bytes(8), ty.elem.dtype.precision()), ("bf16", 16, Precision::Digits(8)));
    assert_ne!(ty, "{tok:8} f16 ^".parse().unwrap());
}

/// DT1.
#[test]
fn a_type_without_a_known_format_is_an_error() {
    let error = |ty: &str| {
        let e = System::parse_with("t", &format!("{TOP}program\n  chip:ld1: load x ← ext → x : {ty}\n  return x\n"), &known()).unwrap_err();
        (e.rule.unwrap().to_string(), e.column, e.reason.to_string())
    };
    let missing = "the element type after the axes is missing\n    help: write it there, as in `{tok:8} f32`";
    for ty in ["{tok:8}", "{tok:8} ^", "{tok:8} +chip", "{tok:8} @node:0", "{tok:8}  after(chip:a)", "{tok:8}, y : {tok:8} f32"] {
        assert_eq!(error(ty), ("DT1".to_string(), 39, missing.to_string()), "{ty}");
    }
    let (rule, column, reason) = error("{tok:8} f23 ^");
    assert_eq!((&rule[..], column), ("DT1", 40));
    assert!(reason.starts_with("unknown element type `f23`; there are `bf16`, `both`, `f16`, `f32`, `f64`, `four`, `i32`, `i64`, `one`\n    help: write one of these. "), "{reason}");
    for (name, own) in [("float32", "f32"), ("bfloat16", "bf16"), ("half", "f16"), ("long", "i64")] {
        assert!(error(&format!("{{tok:8}} {name} ^")).2.ends_with(&format!("help: write `{own}`, as `{name}` is called here")));
        assert!(System::parse_with("t", &format!("{TOP}program\n  chip:ld1: load x ← ext → x : {{tok:8}} {own} ^\n  return x\n"), &known()).is_ok());
    }
    assert_eq!(error("{tok:8} four(tok").2, "expected `)`, found end of line\n    help: write `chip:ld1: load x ← ext → x : {tok:8} four(tok)`");
}

/// DT2.
#[test]
fn the_axis_of_a_shared_scale_is_written() {
    let load = |ty: &str| format!("  chip:ld1: load x ← ext → x : {ty}\n");
    let right = load("{tok:8, h:8/chip} four(h)");
    rule(&right, &load("{tok:8, h:8/chip} four"), "DT2", "4 cells of `four` share a scale, so the type must say along which axis");
    rule(&right, &load("{tok:8, h:8/chip} f32(h)"), "DT2", "must be written without `(h)`");
    rule(&right, &load("{tok:8, h:8/chip} four(k)"), "DT2", "must be an axis of the value");
    rule(&load("{h:8} one ^"), &load("{h:8} one(h) ^"), "DT2", "must be written without `(h)`");
}

/// DT3: where a value is split, where it is only read in pieces, with padding, and not split at all.
#[test]
fn groups_are_not_cut() {
    let load = |ty: &str| format!("  chip:ld1: load x ← ext → x : {ty}\n");
    rule(&load("{t:4, h:8/chip} four(h)"), &load("{t:4, h:4/chip} four(h)"), "DT3", "`h:4/chip` gives it 2");
    rule(&load("{t:2/chip, h:4} four(h)"), &load("{t:2/chip, h:6} four(h)"), "DT3", "`h:6` gives it 6");
    let cut = |n: usize| format!("{}  chip:ld2: load w ← ext → w : {{h:{n}/chip}} f32\n  chip:m1: mul x[t, h/chip], w[h/chip] → y : {{t:4, h:{n}/chip}} f32  after(chip:ld1, chip:ld2)\n", load(&format!("{{t:4, h:{n}}} four(h) ^")));
    rule(&cut(8), &cut(4), "DT3", "`h:4/chip` gives it 2");
    let pad = |to: usize| {
        format!("  chip:ld1: load x ← ext → x : {{h:5}} f32 ^\n  chip:pd1: pad x axis=h 5→{to} → x.pd : {{h:5▹{to}/chip}} f32  after(chip:ld1)\n  chip:e1: convert x.pd[h/chip] → y : {{h:5▹{to}/chip}} four(h)  after(chip:pd1)\n")
    };
    assert!(broken("", &pad(6)).iter().any(|v| v.starts_with("DT3") && v.contains("`h:5▹6/chip` gives it 3")));
}

/// DT4.
#[test]
fn what_cannot_be_added_is_no_partial_sum() {
    let lines = |elem: &str| {
        format!(
            "  chip:ld1: load x ← ext → x : {{t:4, h:8/chip}} four(h)\n  chip:ld2: load w ← ext → w : {{h:8/chip, k:4}} four(h)\n  chip:m1: matmul x[t, h/chip], w[h/chip, k] contract=h → y.p : {{t:4, k:4}} {elem} +chip  after(chip:ld1, chip:ld2)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {{t:4, k:4}} {elem} ^  after(chip:m1)\n"
        )
    };
    assert_eq!(broken("", &lines("bf16")), [""; 0]);
    let found = broken("", &lines("four(k)"));
    assert!(found.iter().any(|v| v.starts_with("DT4") && v.contains("values of `four` cannot be added")), "{found:#?}");
    let sum = |elem: &str| format!("  chip:ld1: load x ← ext → x : {{h:8/chip}} {elem}\n  chip:e1: sumsq x[h/chip] over=h → s.p : {{}} {elem} +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {{}} {elem} ^  after(chip:e1)\n");
    assert_eq!(broken("", &sum("f16")), [""; 0]);
}

/// DT5 for what is computed: one format of the operands that can be added; without any, what the line says.
#[test]
fn the_format_of_a_computed_value() {
    let product = |x: &str, w: &str, y: &str| {
        format!("  chip:ld1: load x ← ext → x : {{t:4, h:8}} {x} ^\n  chip:ld2: load w ← ext → w : {{h:8, k:4}} {w} ^\n  chip:m1: matmul x[t, h], w[h, k] contract=h → y : {{t:4, k:4}} {y} ^  after(chip:ld1, chip:ld2)\n")
    };
    let same = product("bf16", "bf16", "bf16");
    rule(&same, &product("bf16", "f32", "f32"), "DT5", "`x` is `bf16` and `w` is `f32`\n    help: convert one of them, and read what that makes");
    rule(&same, &product("bf16", "bf16", "f32"), "DT5", "gives `bf16`, but the line says `f32` for `y`; only `convert` changes the element type");
    // one operand cannot be added: the other one says it
    rule(&product("bf16", "four(h)", "bf16"), &product("bf16", "four(h)", "f32"), "DT5", "gives `bf16`, but the line says `f32` for ");
    rule(&product("both(h)", "f32", "f32"), &product("both(h)", "f32", "both(t)"), "DT5", "gives `f32`, but the line says `both(t)` for ");
    // no operand can be added: the line says it
    assert_eq!(broken("", &product("four(h)", "both(h)", "f32")), [""; 0]);
    rule(&product("four(h)", "four(h)", "bf16"), &product("four(h)", "four(h)", "four(k)"), "DT5", "what is computed must have an element type whose values can be added, but `y` is `four(k)`");

    let alone = |op: &str, x: &str, y: &str| format!("  chip:ld1: load x ← ext → x : {{h:8}} {x} ^\n  chip:e1: {op} → y : {{h:8}} {y} ^  after(chip:ld1)\n");
    for op in ["silu x[h]", "rmsnorm x[h] over=h eps=1e-5"] {
        assert_eq!(broken("", &alone(op, "four(h)", "f16")), [""; 0]);
        rule(&alone(op, "four(h)", "bf16"), &alone(op, "four(h)", "four(h)"), "DT5", "can be added, but `y` is `four(h)`");
        rule(&alone(op, "bf16", "bf16"), &alone(op, "bf16", "f64"), "DT5", "gives `bf16`, but the line says `f64` for ");
        assert!(broken("", &alone(op, "one", "one"))[0].starts_with("DT5"));
    }
}

/// DT5 for what only moves values.
#[test]
fn values_that_are_only_moved_keep_their_format() {
    let one = |ty: &str, op: &str, out: &str| format!("  chip:ld1: load x ← ext → x : {ty}\n  {op} → y : {out}  after(chip:ld1)\n");
    let rename = |out| one("{t:4, h:8} four(h) ^", "chip:e1: rename x[t, h] h→k", out);
    rule(&rename("{t:4, k:8} four(k) ^"), &rename("{t:4, k:8} four(t) ^"), "DT5", "gives `four(k)`, but the line says `four(t)` for ");
    let gather = |out| one("{t:4/chip, h:8} both(h)", "nvswitch:ag1: all_gather x group=chip axis=t order=[0 1]", out);
    rule(&gather("{t:4, h:8} both(h) ^"), &gather("{t:4, h:8} f32 ^"), "DT5", "gives `both(h)`, but the line says `f32` for ");
    let pad = |out| one("{t:3, h:8} four(h) ^", "chip:pd1: pad x axis=t 3→4", out);
    rule(&pad("{t:3▹4/chip, h:8} four(h)"), &pad("{t:3▹4/chip, h:8} f32"), "DT5", "gives `four(h)`, but the line says `f32` for ");
    let trim = |out: &str| format!("  chip:ld1: load x ← ext → x : {{t:3, h:8}} f32 ^\n  chip:pd1: pad x axis=t 3→4 → p : {{t:3▹4, h:8}} f32 ^  after(chip:ld1)\n  chip:tr1: trim p axis=t → y : {{t:3, h:8}} {out} ^  after(chip:pd1)\n");
    rule(&trim("f32"), &trim("f16"), "DT5", "gives `f32`, but the line says `f16` for ");
    let reduce = |out: &str| format!("  chip:ld1: load x ← ext → x : {{h:8/chip}} f16\n  chip:e1: sumsq x[h/chip] over=h → s.p : {{}} f16 +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {{}} {out} ^  after(chip:e1)\n");
    rule(&reduce("f16"), &reduce("f32"), "DT5", "gives `f16`, but the line says `f32` for ");
}

/// The numbers of rows do not decide the format of the rows.
#[test]
fn the_format_of_a_lookup_is_that_of_the_table() {
    let lookup = |table: &str, ids: &str, y: &str| format!("  chip:ld1: load E ← ext → E : {{row:4, h:8}} {table} ^\n  chip:ld2: load i ← ext → i : {{t:3}} {ids} ^\n  chip:e1: lookup E[row, h], i[t] axis=row → y : {{t:3, h:8}} {y} ^  after(chip:ld1, chip:ld2)\n");
    rule(&lookup("bf16", "i32", "bf16"), &lookup("bf16", "i32", "i32"), "DT5", "gives `bf16`, but the line says `i32` for ");
    assert_eq!(broken("", &lookup("four(h)", "i32", "f32")), [""; 0]);
    // LK3: any whole numbers will do
    rule(&lookup("bf16", "i64", "bf16"), &lookup("bf16", "f64", "bf16"), "LK3", "must be one of whole numbers, such as `i32`, but `i` is `f64`");
}

/// The numbers of entries do not decide either.
#[test]
fn the_format_of_filled_cells_is_that_of_the_others() {
    let fill = |name: &str, s: &str, pos: &str, t: &str| format!("  chip:ld1: load s ← ext → s : {{a:3, b:4}} {s} ^\n  chip:ld2: load p ← ext → p : {{a:3}} {pos} ^\n  chip:ld3: load n ← ext → n : {{b:4}} {t} ^\n  chip:e1: {name} s[a, b], p[a], n[b] → y : {{a:3, b:4}} {s} ^  after(chip:ld1, chip:ld2, chip:ld3)\n");
    for name in ["causal_inf", "causal_zero"] {
        rule(&fill(name, "bf16", "i32", "i64"), &fill(name, "bf16", "f32", "i32"), "DT5", "`pos` has numbers of entries, so its element type must be one of whole numbers");
        rule(&fill(name, "f64", "i32", "i32"), &fill(name, "f64", "i32", "f64"), "DT5", "`t` has numbers of entries");
    }
    rule(&fill("causal_zero", "i32", "i32", "i32"), &fill("causal_inf", "i32", "i32", "i32"), "DT5", "`causal_inf` writes −∞, which `i32` does not have");
}

/// Both the table and what is written into it decide.
#[test]
fn the_format_of_an_update_is_that_of_the_table_and_of_the_value() {
    let update = |table: &str, ids: &str, x: &str, y: &str| format!("  chip:ld1: load E ← ext → E : {{row:4, h:8}} {table} ^\n  chip:ld2: load i ← ext → i : {{t:3}} {ids} ^\n  chip:ld3: load x ← ext → x : {{t:3, h:8}} {x} ^\n  chip:e1: update E[row, h], i[t], x[t, h] axis=row → y : {{row:4, h:8}} {y} ^  after(chip:ld1, chip:ld2, chip:ld3)\n");
    let right = update("bf16", "i32", "bf16", "bf16");
    rule(&right, &update("bf16", "i32", "f32", "bf16"), "DT5", "the operands must have one element type, but `E` is `bf16` and `x` is `f32`");
    rule(&right, &update("bf16", "i32", "bf16", "f32"), "DT5", "gives `bf16`, but the line says `f32` for ");
    rule(&right, &update("bf16", "f64", "bf16", "bf16"), "UD3", "must be one of whole numbers, such as `i32`, but `i` is `f64`");
}

/// DT6.
#[test]
fn a_scale_of_the_whole_value_needs_the_whole_value() {
    let convert = |x: &str, read: &str, y: &str| format!("  chip:ld1: load x ← ext → x : {{t:4, {x}\n  chip:e1: convert x[t, {read}] → y : {{t:4, {y}  after(chip:ld1)\n");
    let right = convert("h:8} f32 ^", "h", "h:8} both(h) ^");
    let split = convert("h:8/chip} f32", "h/chip", "h:8/chip} both(h)");
    rule(&right, &split, "DT6", "all cells of `both` share a scale, but devices that convert only a piece would each choose their own");
    rule(&right, &convert("h:8} f32 ^", "h/chip", "h:8/chip} both(h)"), "DT6", "convert the value before it is split");
    // a scale for each group is the same in a piece, and to leave such a format is always right
    assert_eq!(broken("", &convert("h:8/chip} f32", "h/chip", "h:8/chip} four(h)")), [""; 0]);
    assert_eq!(broken("", &convert("h:8/chip} both(h)", "h/chip", "h:8/chip} bf16")), [""; 0]);
    // its state is that of the input, and a partial sum is not rounded
    assert!(broken("", &convert("h:8/chip} f32", "h/chip", "h:8} bf16 ^"))[0].starts_with("OP2"));
}

/// Two values can have different scales, but the result would have only one.
#[test]
fn values_with_a_scale_of_their_own_cannot_be_joined() {
    let join = |elem: &str| format!("  chip:ld1: load x ← ext → x : {{t:4}} {elem}(t) ^\n  chip:ld2: load w ← ext → w : {{h:4}} {elem}(h) ^\n  chip:e1: join x[t], w[h] t,h→k → y : {{k:8}} {elem}(k) ^  after(chip:ld1, chip:ld2)\n");
    rule(&join("four"), &join("both"), "DT5", "all cells of a value of the type `both(k)` share a scale");
}

/// A definition in a file says the format of a result, or the rule of all that is computed holds.
#[test]
fn definitions_of_a_file() {
    let lines = |x: &str, v: &str, i: &str| format!("  chip:ld1: load x ← ext → x : {{t:4, h:8}} {x} ^\n  chip:t1: top_k x[t, h] over=h k=best:2 → v : {{t:4, best:2}} {v} ^, i : {{t:4, best:2}} {i} ^  after(chip:ld1)\n");
    let same = "op top_k x{*, over} → {*, k}, {*, k} whole over, k ≤ over\n\n";
    assert_eq!(broken(same, &lines("bf16", "bf16", "bf16")), [""; 0]);
    assert_eq!(broken(same, &lines("four(h)", "f32", "f32")), [""; 0]);
    let found = broken(same, &lines("bf16", "bf16", "i32"));
    assert!(found.len() == 1 && found[0].starts_with("DT5") && found[0].contains("gives `bf16`, but the line says `i32` for `i`"), "{found:#?}");

    let written = "op top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over\n\n";
    assert_eq!(broken(written, &lines("bf16", "bf16", "i32")), [""; 0]);
    assert_eq!(broken(written, &lines("four(h)", "f16", "i32")), [""; 0]);
    let found = broken(written, &lines("bf16", "i32", "bf16"));
    assert!(found.len() == 2 && found[0].contains("gives `bf16`, but the line says `i32` for `v`") && found[1].contains("gives `i32`, but the line says `bf16` for `i`"), "{found:#?}");

    // operands of two formats: only if every result says its own
    let two = |z: &str| format!("  chip:ld1: load x ← ext → x : {{t:4}} f32 ^\n  chip:ld2: load y ← ext → y : {{t:4}} bf16 ^\n  chip:e1: less x[t], y[t] → z : {{t:4}} {z} ^  after(chip:ld1, chip:ld2)\n");
    assert_eq!(broken("op less a{*}, b{*} → {*} i32\n\n", &two("i32")), [""; 0]);
    assert!(broken("op less a{*}, b{*} → {*}\n\n", &two("f32"))[0].contains("help: convert one of them"));
}

/// The format of a result in an `op` line is one of the table, and one that can be added.
#[test]
fn formats_in_a_definition() {
    let e = |def: &str| moonlet::OpDef::read_with(def, &known()).unwrap_err().to_string();
    assert!(e("double x{*} → {*} four").contains("must have an element type whose values can be added, but this result is `four`"));
    assert!(e("double x{*} → {*} five").contains("unknown element type `five`; there are `bf16`, `both`, `f16`"));
    let mut table = known();
    assert!(table.dtypes_mut().add(Shared { name: "whole", block: 4, whole: false }).unwrap_err().to_string().contains("cannot be the name"));
}

/// DT5 for a `move`, whose input is in another program.
#[test]
fn a_move_keeps_the_format() {
    let text = common::text("sections/prep-train.system.moonlet");
    assert_eq!(SystemFile::parse("t", &text).unwrap().verify().unwrap().violations, []);
    let line = text.lines().find(|l| l.contains(": move ")).unwrap();
    let changed = text.replace(line, &line.replace("} f64", "} f32"));
    let found = SystemFile::parse("t", &changed).unwrap().verify().unwrap().violations;
    assert!(found.iter().any(|v| v.rule.to_string() == "DT5" && v.detail.contains("gives `f64`, but the line says `f32`")), "{found:#?}");
}

#[test]
fn tables() {
    let mut all = DTypes::standard();
    assert_eq!(all.names(), ["bf16", "f16", "f32", "f64", "i32", "i64"]);
    let bytes: Vec<_> = all.names().iter().map(|n| all.find(n).unwrap().bytes(3)).collect();
    assert_eq!(bytes, [6, 6, 12, 24, 12, 24]);
    assert!(*all.find("f64").unwrap() == *dtype::f64().dtype);

    let four = |block| Shared { name: "four", block, whole: false };
    all.add(four(4)).unwrap();
    all.add(four(4)).unwrap();
    assert_eq!(all.add(four(8)).unwrap_err().to_string(), "there is already another element type `four`");
    assert_eq!(all.add(Shared { name: "f32", block: 1, whole: true }).unwrap_err().to_string(), "there is already another element type `f32`");
    assert!(all.add(Shared { name: "a b", block: 1, whole: true }).unwrap_err().to_string().contains("cannot be the name"));
    assert!(all.add(four(0)).unwrap_err().to_string().contains("have no cells"));

    /// Says that it can be added, but its cells share a scale.
    struct Adds;
    impl DType for Adds {
        fn name(&self) -> &str {
            "adds"
        }
        fn bytes(&self, cells: u64) -> u64 {
            cells
        }
        fn block_size(&self) -> usize {
            2
        }
        fn supports_addition(&self) -> bool {
            true
        }
        fn precision(&self) -> Precision {
            Precision::Integer
        }
    }
    assert_eq!(all.add(Adds).unwrap_err().to_string(), "cells of `adds` share a scale, so two values cannot be added cell by cell");

    // the default table is the one of functions that take none
    assert!("{h:4} registered(h)".parse::<Type>().unwrap_err().to_string().starts_with("unknown element type"));
    dtype::register(Shared { name: "registered", block: 4, whole: false }).unwrap();
    assert_eq!("{h:4} registered(h)".parse::<Type>().unwrap().to_string(), "{h:4} registered(h)");
}
