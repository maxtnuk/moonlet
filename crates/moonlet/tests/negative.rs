//! Broken lines are rejected, and the error says which file and line, and why.

use moonlet::{BinaryName, Instr, Name, System};
use test_case::test_case;

/// The line cannot be read, and the reason contains `why`.
#[track_caller]
fn unreadable(line: &str, why: &str) {
    let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld9: load z ← ext → z : {{tok:8}} f64 ^\n  chip:{line}\n  return z\n");
    let e = System::parse("out/system.moonlet", &text).unwrap_err();
    assert_eq!((e.file.as_str(), e.line), ("out/system.moonlet", 7));
    assert!(e.reason.to_string().contains(why), "\n  reason: {}\n  expected: {why}", e.reason);
}

#[test_case("w1: write Kc[slot] → Kc2 : {tok:8} f64 ^", "unknown instruction `write`"; "write")]
#[test_case("rv1: recv x group=node from=0 to=1 → y : {tok:8} f64 ^", "unknown instruction `recv`"; "recv is not written by hand")]
#[test_case("e3: perm q[tok, hd] axis=hd → r : {tok:4, hd:4} f64 ^", "unknown instruction `perm`"; "perm")]
fn unknown_instructions(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("m1: matmul x[tok, hidden], W[hidden, ffn] → y : {tok:8, ffn:16} f64 ^", "missing field `contract=`"; "no contract")]
#[test_case("m1: matmul x[tok, hidden], W[hidden, ffn] contract= → y : {tok:8, ffn:16} f64 ^", "expected axis name"; "contract without an axis")]
#[test_case("m1: matmul x[tok, hidden] contract=hidden → y : {tok:8, ffn:16} f64 ^", "expected `, `"; "matmul with one operand")]
#[test_case("ar1: all_reduce y.p group=chip → y : {tok:8} f64 ^", "missing field `op=`"; "no op")]
#[test_case("ar1: all_reduce y.p op=sum group=chip → y : {tok:8} f64 ^", "missing field `group=`"; "fields in another order")]
#[test_case("ar1: all_reduce y.p group=chip op=max → y : {tok:8} f64 ^", "unknown `op=max`"; "an unknown op")]
#[test_case("ar1: all_reduce y.p group=chip[] op=sum order=[0 1] → y : {tok:8} f64 ^", "has no groups"; "group without groups")]
#[test_case("ar1: all_reduce y.p group=chip.b·chip.a op=sum order=[0 1] → y : {tok:8} f64 ^", "the outermost first, each once"; "digits of a group in another order")]
#[test_case("ar1: all_reduce y.p group=chip.a·chip.a op=sum order=[0 1] → y : {tok:8} f64 ^", "the outermost first, each once"; "a digit of a group twice")]
#[test_case("ar1: all_reduce y.p group=chip·chip.a op=sum order=[0 1] → y : {tok:8} f64 ^", "the outermost first, each once"; "a level and its digit")]
#[test_case("ag1: all_gather y.s group=node.a·chip.b axis=ffn order=[0 1] → y : {tok:8} f64 ^", "must name one level"; "a group of two levels")]
#[test_case("ar1: all_reduce y.p group=chip op=sum order=[0 1] root=0 → y : {tok:8} f64 ^", "after the fields of `all_reduce`"; "a field too many")]
#[test_case("ag1: all_gather y.s group=chip axis=ffn → y : {tok:8} f64 ^", "missing field `order=`"; "no order")]
#[test_case("ar1: all_reduce y.p group=chip op=sum → y : {tok:8} f64 ^", "missing field `order=` (before ` → y : {"; "a sum without an order")]
#[test_case("nr1: switch_reduce y.p group=chip op=sum → y : {tok:8} f64 ^", "for example `order=[0 1]` for two, or `order=any` if it does not matter"; "a sum in a switch without an order")]
#[test_case("ar1: all_reduce y.p group=chip op=sum order=ring → y : {tok:8} f64 ^", "`order=` must be a list, such as `[0 1 2 3]` or `[[0 1] [2 3]]`, or `any`"; "an order that has no meaning")]
#[test_case("ar1: all_reduce y.p group=chip op=sum order=[[0] 1] → y : {tok:8} f64 ^", "brackets around a single summand"; "brackets around one device")]
#[test_case("ag1: all_gather y.s group=chip axis=ffn order=[] → y : {tok:8} f64 ^", "expected a number"; "order without numbers")]
#[test_case("e2: rmsnorm_apply x[tok, hidden/chip], s[tok] over=hidden → xn : {tok:4, hidden:16/chip} f64", "missing field `eps=` (before ` → xn : {"; "no eps after the axis")]
#[test_case("e2: rmsnorm_apply x[tok, hidden/chip], s[tok] over=hidden n=16 eps=1e-5 → xn : {tok:4, hidden:16/chip} f64", "`rmsnorm_apply` has no `n=`; remove `n=16`"; "the n= of older texts")]
#[test_case("e2: rmsnorm_apply x[tok, hidden/chip], s[tok] over=hidden n=16 → xn : {tok:4, hidden:16/chip} f64", "missing field `eps=` (before ` n=16"; "another field in the place of eps")]
#[test_case("sd1: send x group=pod·node from=0 to=1·0 → x.to2 : {tok:4} f64 ^chip @pod:1 @node:0", "different lengths (2, 1, 2)"; "coordinates of different lengths")]
#[test_case("ld1: load x → x : {tok:8} f64 ^", "expected ` ← ext`"; "load without ext")]
fn fields(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("e1: rmsnorm x[tok, h] over=h → y : {tok:4, h:4} f64 ^", "add the number, for example `eps=1e-5`"; "no eps")]
#[test_case("e1: rmsnorm x[tok, h] eps=1e-5 over=h → y : {tok:4, h:4} f64 ^", "missing field `over=`"; "eps before over")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps= → y : {tok:4, h:4} f64 ^", "expected a number such as 1e-5, found ` → "; "eps without a number")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=-1 → y : {tok:4, h:4} f64 ^", "expected a number that is at least 0, such as 1e-5 or 0.5, found `-1`"; "a negative number")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=-0 → y : {tok:4, h:4} f64 ^", "at least 0"; "minus zero")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=nan → y : {tok:4, h:4} f64 ^", "found `nan`"; "nan")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=inf → y : {tok:4, h:4} f64 ^", "found `inf`"; "inf")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=.5 → y : {tok:4, h:4} f64 ^", "found `.5`"; "no digit before the point")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=1e400 → y : {tok:4, h:4} f64 ^", "number too large: `1e400`"; "too large")]
#[test_case("e1: rmsnorm x[tok, h] over=h eps=1e-400 → y : {tok:4, h:4} f64 ^", "number too small: `1e-400` would be read as 0"; "too small")]
#[test_case("e1: softmax x[tok, h] over=h eps=1e-5 → y : {tok:4, h:4} f64 ^", "after the fields of `softmax`"; "an instruction that has no eps")]
#[test_case("e1: scale x[tok, h] by=inf → y : {tok:4, h:4} f64 ^", "`by=inf` is not possible: `scale` can work on parts of a sum"; "an infinite factor")]
#[test_case("e1: offset x[tok, h] by=infinity → y : {tok:4, h:4} f64 ^", "found `infinity`"; "infinity in full")]
fn decimals(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("pd1: pad W axis=ffn 16 → W.pd : {ffn:16▹18/chip} f64", "expected `→`"; "no new size")]
#[test_case("pd1: pad W axis=ffn 16→18 value=0 → W.pd : {ffn:16▹18/chip} f64", "padded cells are always 0, so leave out `value=0`"; "the 0 of pad")]
#[test_case("pd1: pad W axis=ffn ..16→×3 value=0 → W.pd : {ffn:..16▹×3/chip} f64", "so leave out `value=0`"; "the 0 of pad up to a bound")]
#[test_case("pd1: pad W axis=ffn 16→18 → W.pd : {ffn:16▹18{0}/chip} f64", "padded cells are always 0, so leave out `{0}`"; "the 0 of a type")]
#[test_case("pd1: pad W axis=ffn ..16→×3 → W.pd : {ffn:..16▹×3{0}/chip} f64", "so leave out `{0}`"; "the 0 of a type with a bound")]
#[test_case("pd1: pad W axis=ffn 16→18 value=1 → W.pd : {ffn:16▹18/chip} f64", "padded cells are always 0, not 1"; "another number")]
#[test_case("pd1: pad W axis=ffn 16→18 value=x → W.pd : {ffn:16▹18/chip} f64", "after the fields of `pad`: expected ` → `"; "no number")]
// pad takes a value name without axes
#[test_case("e3: pad xn.f[tok, hidden] axis=hidden 16→18 → xn : {tok:4, hidden:16▹18/chip} f64", "missing field `axis=`"; "pad with axes")]
fn padding(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("e1: rename k[tok] {tok → t:ctx ≤ tok} → k2 : {t:4} f64 ^", "takes its size from `ctx`"; "a size from another axis")]
#[test_case("e1: rename k[tok] {tok → t:tok ≥ tok} → k2 : {t:4} f64 ^", "expected ` | `"; "an unknown relation")]
#[test_case("e1: rename k[tok] {tok → t:tok | u ≤ tok} → k2 : {t:4} f64 ^", "must be the new axis `t`"; "a condition on another axis")]
#[test_case("e1: rename k[tok] {tok → t:tok | t ≤ tok ∧ t ≤ tok} → k2 : {t:4} f64 ^", "appears twice"; "a condition twice")]
#[test_case("e1: rename k[tok] {tok → t:tok | same req(tok, u)} → k2 : {t:4} f64 ^", "must be `tok` and `t`"; "same with another axis")]
#[test_case("e1: rename k[tok] tok→t where=t≤tok → k2 : {t:4} f64 ^", "expected ` → `"; "a condition outside of the braces")]
fn range_conditions(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("ld1: load x ← ext → x : tok:8", "expected `{`"; "no braces")]
#[test_case("ld1: load x ← ext → x : {tok:8/}", "expected level name"; "a split without a level")]
#[test_case("ld1: load x ← ext → x : {tok:8/(chip)} f64", "without parentheses"; "one level in parentheses")]
#[test_case("ld1: load x ← ext → x : {tok:8/chip.}", "expected one letter"; "a digit without a name")]
#[test_case("ld1: load x ← ext → x : {tok:8/chip.ab} f64", "expected one letter"; "a digit with two letters")]
#[test_case("ld1: load x ← ext → x : {tok:8/chip.0} f64", "expected one letter"; "a digit with a number")]
#[test_case("ld1: load x ← ext → x : {tok:8/chip⟨4⟩} f64", "`chip⟨4⟩` is not a name for a digit of `chip`\n    help: write `chip.a` for the outermost digit"; "a digit with its count")]
#[test_case("ld1: load x ← ext → x : {tok:08} f64", "expected a number"; "a size with a zero in front")]
#[test_case("ld1: load x ← ext → x : {tok:99999999999999999999999} f64", "too large"; "a size that is too large")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 ^ ^chip", "expected end of line"; "all levels and one of them")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 ^chip ^", "expected level name"; "one level and all of them")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 +", "expected level name"; "plus without a level")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 *chip", "expected end of line"; "an unknown mark")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 @node", "expected `:`"; "an owner without a number")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 @node:a", "expected a number"; "an owner that is not a number")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 @node:0 ^", "expected end of line"; "a mark after the owner")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 ^ ", "expected end of line"; "a space at the end")]
fn types_and_tails(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^ after(chip:m1)", "expected end of line"; "one space before after")]
#[test_case("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after()", "expected a binary name"; "after without a name")]
#[test_case("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after(m1)", "expected `:`"; "after without a binary")]
#[test_case("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after(chip:m1", "expected `)`"; "after without the last parenthesis")]
#[test_case("tr1: trim y.g axis=ffn → y : {tok:8} f64 ^  after(chip:m1@)", "expected a number or the name of a loop"; "after with an empty layer")]
fn after(line: &str, why: &str) {
    unreadable(line, why);
}

#[test_case("load x ← ext → x : {tok:8} f64 ^", "expected `: `"; "no name")]
#[test_case("ld1@: load x ← ext → x : {tok:8} f64 ^", "expected a number"; "a name with an empty layer")]
#[test_case("ld1: load x@01 ← ext → x : {tok:8} f64 ^", "expected a number"; "a layer with a zero before it")]
#[test_case(" ld1: load x ← ext → x : {tok:8} f64 ^", "expected instruction name"; "a space before the name")]
#[test_case("ld1: load x ← ext → x : {tok:8} f64 ^\r", "ends with CRLF"; "a carriage return")]
#[test_case("", "expected instruction name"; "an empty line")]
#[test_case("# a comment", "comments (`#`)"; "a comment")]
fn whole_lines(line: &str, why: &str) {
    unreadable(line, why);
}

/// Deleting one character of a correct line is an error, or it reads as exactly the text that remains (never silently repaired).
#[test]
fn deleting_any_char_never_reads_as_something_else() {
    let line = "ar2@15: all_reduce o_proj@15.c1 group=node op=sum order=[0 1] → o_proj@15 : {tok:4, hidden:16▹18/(node·chip.a)} f64 +node ^chip @pod:1  after(nvswitch:ar1@15, chip:m6)";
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
