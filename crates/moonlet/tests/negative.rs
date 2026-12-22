//! Broken lines are rejected, and the error says which file and line, and why.

use moonlet::*;

/// (broken line, text that must be in the reason)
const BAD: &[(&str, &str)] = &[
    // unknown instructions
    ("u1: update Kc[slot] → Kc2 : {tok:8} f64 ^", "unknown instruction 'update'"),
    ("rv1: recv x group=node from=0 to=1 → y : {tok:8} f64 ^", "unknown instruction 'recv'"),
    ("e3: perm q[tok, hd] axis=hd → r : {tok:4, hd:4} f64 ^", "unknown instruction 'perm'"),
    // missing, swapped and unknown fields
    ("m1: matmul x[tok, hidden], W[hidden, ffn] → y : {tok:8, ffn:16} f64 ^", "missing field contract="),
    ("m1: matmul x[tok, hidden], W[hidden, ffn] contract= → y : {tok:8, ffn:16} f64 ^", "expected axis name"),
    ("m1: matmul x[tok, hidden] contract=hidden → y : {tok:8, ffn:16} f64 ^", "expected ', '"),
    ("ar1: all_reduce y.p group=chip → y : {tok:8} f64 ^", "missing field op="),
    ("ar1: all_reduce y.p op=sum group=chip → y : {tok:8} f64 ^", "missing field group="),
    ("ar1: all_reduce y.p group=chip op=max → y : {tok:8} f64 ^", "unknown op=max"),
    ("ar1: all_reduce y.p group=chip[] op=sum → y : {tok:8} f64 ^", "has no groups"),
    ("ar1: all_reduce y.p group=chip op=sum root=0 → y : {tok:8} f64 ^", "after the fields of all_reduce"),
    ("ag1: all_gather y.s group=chip axis=ffn → y : {tok:8} f64 ^", "missing field order="),
    ("ag1: all_gather y.s group=chip axis=ffn order=[] → y : {tok:8} f64 ^", "expected a number"),
    ("e2: rmsnorm_apply x[tok, hidden/chip], s[tok] over=hidden → xn : {tok:4, hidden:16/chip} f64", "missing field n="),
    ("e2: rmsnorm_apply x[tok, hidden/chip], s[tok] over=hidden n=16 → xn : {tok:4, hidden:16/chip} f64", "missing field eps= (before ' → xn : {"),
    // numbers that need not be whole
    ("e1: rmsnorm x[tok, h] over=h → y : {tok:4, h:4} f64 ^", "add the number, for example eps=1e-5"),
    ("e1: rmsnorm x[tok, h] eps=1e-5 over=h → y : {tok:4, h:4} f64 ^", "missing field over="),
    ("e1: rmsnorm x[tok, h] over=h eps= → y : {tok:4, h:4} f64 ^", "expected a number such as 1e-5, found ' → "),
    ("e1: rmsnorm x[tok, h] over=h eps=-1 → y : {tok:4, h:4} f64 ^", "expected a number that is at least 0, such as 1e-5 or 0.5, found '-1'"),
    ("e1: rmsnorm x[tok, h] over=h eps=-0 → y : {tok:4, h:4} f64 ^", "at least 0"),
    ("e1: rmsnorm x[tok, h] over=h eps=nan → y : {tok:4, h:4} f64 ^", "found 'nan'"),
    ("e1: rmsnorm x[tok, h] over=h eps=inf → y : {tok:4, h:4} f64 ^", "found 'inf'"),
    ("e1: rmsnorm x[tok, h] over=h eps=.5 → y : {tok:4, h:4} f64 ^", "found '.5'"),
    ("e1: rmsnorm x[tok, h] over=h eps=1e400 → y : {tok:4, h:4} f64 ^", "number too large: 1e400"),
    ("e1: rmsnorm x[tok, h] over=h eps=1e-400 → y : {tok:4, h:4} f64 ^", "number too small: 1e-400 would be read as 0"),
    ("e1: softmax x[tok, h] over=h eps=1e-5 → y : {tok:4, h:4} f64 ^", "after the fields of softmax"),
    ("sd1: send x group=pod·node from=0 to=1·0 → x.to2 : {tok:4} f64 ^ @pod:1 @node:0", "different lengths (2, 1, 2)"),
    ("ld1: load x → x : {tok:8} f64 ^", "expected ' ← ext'"),
    // padding
    ("pd1: pad W axis=ffn 16 value=0 → W.pd : {ffn:16▹18{0}/chip} f64", "expected '→'"),
    ("pd1: pad W axis=ffn 16→18 value=0 → W.pd : {ffn:16▹18/chip}", "expected '{'"),
    // pad takes a value name without axes
    ("e3: pad xn.f[tok, hidden] axis=hidden 16→18 value=0 → xn : {tok:4, hidden:16▹18{0}/chip} f64", "missing field axis="),
    // range conditions
    ("e1: rename k[tok] {tok → t:ctx ≤ tok} → k2 : {t:4} f64 ^", "takes its size from ctx"),
    ("e1: rename k[tok] {tok → t:tok ≥ tok} → k2 : {t:4} f64 ^", "expected ' | '"),
    ("e1: rename k[tok] {tok → t:tok | u ≤ tok} → k2 : {t:4} f64 ^", "must be the new axis t"),
    ("e1: rename k[tok] {tok → t:tok | t ≤ tok ∧ t ≤ tok} → k2 : {t:4} f64 ^", "appears twice"),
    ("e1: rename k[tok] {tok → t:tok | same req(tok, u)} → k2 : {t:4} f64 ^", "must be tok and t"),
    ("e1: rename k[tok] tok→t where=t≤tok → k2 : {t:4} f64 ^", "expected ' → '"),
    // types and tails
    ("ld1: load x ← ext → x : tok:8", "expected '{'"),
    ("ld1: load x ← ext → x : {tok:8/}", "expected level name"),
    ("ld1: load x ← ext → x : {tok:8/(chip)} f64", "without parentheses"),
    ("ld1: load x ← ext → x : {tok:8/chip⟨4}", "expected '⟩'"),
    ("ld1: load x ← ext → x : {tok:08} f64", "expected a number"),
    ("ld1: load x ← ext → x : {tok:99999999999999999999999} f64", "too large"),
    ("ld1: load x ← ext → x : {tok:8} f64 ^ +chip", "expected end of line"),
    ("ld1: load x ← ext → x : {tok:8} f64 +", "expected level name"),
    ("ld1: load x ← ext → x : {tok:8} f64 *chip", "expected end of line"),
    ("ld1: load x ← ext → x : {tok:8} f64 @node", "expected ':'"),
    ("ld1: load x ← ext → x : {tok:8} f64 @node:a", "expected a number"),
    ("ld1: load x ← ext → x : {tok:8} f64 @node:0 ^", "expected end of line"),
    ("ld1: load x ← ext → x : {tok:8} f64 ^ ", "expected end of line"),
    // after
    ("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^ after(chip:m1)", "expected end of line"),
    ("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after()", "expected a binary name"),
    ("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after(m1)", "expected ':'"),
    ("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after(chip:m1", "expected ')'"),
    ("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after(chip:m1@all)", "expected a number"),
    // the whole line
    ("load x ← ext → x : {tok:8} f64 ^", "expected ': '"),
    ("ld1@: load x ← ext → x : {tok:8} f64 ^", "expected a number"),
    ("ld1: load x@sw ← ext → x : {tok:8} f64 ^", "expected a number"),
    (" ld1: load x ← ext → x : {tok:8} f64 ^", "expected instruction name"),
    ("ld1: load x ← ext → x : {tok:8} f64 ^\r", "'\\r'"),
    ("", "expected instruction name"),
    ("# a comment", "expected instruction name"),
];

#[test]
fn broken_lines_are_errors_with_place_and_reason() {
    for (bad, why) in BAD {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld9: load z ← ext → z : {{tok:8}} f64 ^\n  chip:{bad}\n  return z\n");
        let e = System::parse("out/system.moonlet", &text).expect_err(bad);
        assert_eq!((e.file.as_str(), e.line), ("out/system.moonlet", 7), "{bad}");
        assert!(e.reason.contains(why), "{bad}\n  reason: {}\n  expected: {why}", e.reason);
    }
}

/// Deleting one character of a correct line is an error, or it reads as exactly the text that remains (never silently repaired).
#[test]
fn deleting_any_char_never_reads_as_something_else() {
    let line = "ar2@15: all_reduce o_proj@15.c1 group=node op=sum → o_proj@15 : {tok:4, hidden:16▹18{0}/(node·chip⟨4⟩)} f64 +node ^chip @pod:1  after(nvswitch:ar1@15, chip:m6)";
    for (i, c) in line.char_indices() {
        let cut = format!("{}{}", &line[..i], &line[i + c.len_utf8()..]);
        if let Ok(x) = cut.parse::<Instr>() {
            assert_eq!(x.to_string(), cut);
        }
    }
}

#[test]
fn names_reject_symbols() {
    for s in ["", "a b", "a.b", "a@1", "a·b"] {
        assert!(Name::new(s).is_none(), "{s}");
    }
    for s in ["", ".", "sw.", "sw node"] {
        assert!(BinaryName::new(s).is_none(), "{s}");
    }
}
