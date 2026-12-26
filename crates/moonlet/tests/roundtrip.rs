//! Text that is read and printed again is the same to the character.

use moonlet::{ops, Decimal, Instr, Layer, MarkKind, Part, Placement, Size};

/// Lines of twenty instructions, with each kind of type and tail. `instructions.rs` has a line for every instruction.
const LINES: &[&str] = &[
    "ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64",
    "ld2: load W ← ext at=node:0,chip:0 → W.w : {hidden:4, ffn:16} f64 @node:0 @chip:0",
    "ld1@7: load Wq@7 ← ext → Wq@7 : {hidden:16, kv:8/(node·chip.a), g:4/chip.b, hd:4} f64",
    "m6: matmul attn[tok, kv/(node·chip.a), g/chip.b, hd], Wo[kv/(node·chip.a), g/chip.b, hd, hidden] contract=kv,g,hd → o_proj.p : {tok:4, hidden:16} f64 +node +chip.a +chip.b  after(chip:m5, chip:ld7)",
    "e2: mul xn[tok, hidden], w1[hidden] → input_layernorm : {tok:4, hidden:16} f64 ^  after(chip:e1, chip:ld2)",
    "e19@15: add residual1@15[tok, hidden], down_proj@15[tok, hidden] → residual2@15 : {tok:4, hidden:16} f64 ^chip @node:0  after(chip:e14@15, nvswitch:ar2@15)",
    "e16: silu gate_proj[tok, ffn/pod] → act : {tok:4, ffn:16▹18/pod} f64 ^node ^chip  after(chip:m7)",
    "e13: softmax scores[tok, kv/chip, g, t] over=t → probs : {tok:4, kv:8/chip, g:4, t:4} f64 ^node @pod:0 @node:1  after(chip:m4)",
    "e1@16: rmsnorm residual2@15.to1[tok, hidden] over=hidden eps=1e-5 → xn@16 : {tok:4, hidden:16} f64 ^chip @node:1  after(ib:sd1@15)",
    "e1: sumsq x.pd[tok, hidden/(node·chip)] over=hidden → xn.ss.p : {tok:4} f64 +node +chip  after(chip:pd1)",
    "e2: rmsnorm_apply x.pd[tok, hidden/(node·chip)], xn.ss[tok] over=hidden eps=1e-5 → xn : {tok:4, hidden:16▹18/(node·chip)} f64  after(chip:pd1, ib:ar2)",
    "e11: rename k_rope[tok, kv, hd] tok→t → k : {t:4, kv:8, hd:4} f64 ^  after(chip:e10)",
    "e11: rename k_rope[tok, kv/chip, hd] {tok → t:tok ≤ tok} → k : {t, kv:8▹10/chip, hd:128} f64  after(chip:e10)",
    "e11: rename k_rope[tok, kv/chip, hd] {tok → t:tok | same req(tok, t) ∧ t ≤ tok} → k : {t, kv:8▹9/chip, hd:128} f64  after(chip:e10)",
    "e3: rotate_half q_proj[tok, kv, g, hd] axis=hd → q_rot : {tok:4, kv:8, g:4, hd:4} f64 ^  after(chip:m1)",
    "e1: lookup E[vocab/chip, hidden], ids[tok] axis=vocab → embed.p : {tok:4, hidden:16} f64 +chip @node:0  after(chip:ld1, chip:ld2)",
    "pd1: pad W axis=ffn 16→18 → W.pd : {hidden:4, ffn:16▹18/chip} f64  after(chip:ld2)",
    "tr1: trim y.g axis=ffn → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ag1)",
    "ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)",
    "ar1: all_reduce o_proj.p group=chip[{0 1 2 3}{4 5 6 7}] op=sum order=[0 1 2 3] → o_proj.p1 : {tok:4, hidden:16} f64 +chip  after(chip:m6)",
    "ag1: all_gather y.s group=chip axis=ffn order=[0 1 2] → y.g : {tok:8, ffn:16▹18} f64 ^  after(chip:m1)",
    "sc1: scatter x.w group=chip root=0 axis=hidden order=[0 1] → x : {tok:8, hidden:4/chip} f64  after(chip:ld1)",
    "bc1: broadcast x.w group=node root=0 → x.b1 : {tok:8, hidden:4} f64 @chip:0  after(chip:ld1)",
    "sd2@15: send residual2@15 group=pod·node from=0·1 to=1·0 → residual2@15.to2 : {tok:4, hidden:16} f64 ^chip @pod:1 @node:0  after(chip:e19@15)",
    "nr1: switch_reduce o_proj.p group=chip op=sum order=[0 1 2 3 4 5 6 7] → o_proj.c1 : {tok:4, hidden:16} f64 +node ^chip.a ^chip.b  after(chip:m6)",
    "ar1: all_reduce y.p group=chip op=sum order=[[0 1] [2 3]] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)",
    "nr1: switch_reduce y.p group=chip op=sum order=any → y : {tok:8, ffn:16} f64 ^  after(chip:m1)",
    "m2: matmul x[tok/i, h], W[tok/i] contract=tok → y.i : {h:4} f64 ^ +i",
    // corner cases: a table bound, and values without axes
    "e11: rename Kc2[ctx, kv, hd] {ctx → t:ctx ≤ slot[tok]} → k : {t:8, kv:8, hd:4} f64 ^  after(chip:e10)",
    "e2: rmsnorm_apply w[hidden/chip], n.ss[] over=hidden eps=1e-5 → n : {hidden:4/chip} f64  after(chip:ld1, nvswitch:ar1)",
    "ar1: all_reduce n.ss.p group=chip op=sum order=[0 1] → n.ss : {} f64 ^  after(chip:e1)",
    "ar1: all_reduce y.p group=chip.a·chip.c op=sum order=[0 1 2 3] → y : {tok:8} f64 +node ^chip.a ^chip.b ^chip.c  after(chip:m1)",
];

#[test]
fn every_line_prints_back() {
    for l in LINES {
        let i: Instr = l.parse().unwrap_or_else(|e| panic!("{l}\n{e}"));
        assert_eq!(&i.to_string(), l);
    }
}

/// One number has one text, whatever it was written like, and reading that gives the same number.
#[test]
fn decimals_have_one_text() {
    let line = |eps: &str| format!("e1: rmsnorm x[h] over=h eps={eps} → y : {{h:4}} f64 ^");
    for (written, printed) in [
        ("1e-5", "1e-5"), ("1e-05", "1e-5"), ("0.00001", "1e-5"), ("1E-5", "1e-5"), ("10e-6", "1e-5"), ("1e-6", "1e-6"), ("0.001", "1e-3"), ("1e-2", "0.01"), ("5e-1", "0.5"),
        ("0", "0"), ("0.0", "0"), ("0e7", "0"), ("1", "1"), ("1e+2", "100"), ("1000", "1e3"), ("1e-300", "1e-300"), ("5e-324", "5e-324"), ("0.1", "0.1"),
        ("0.30000000000000004", "0.30000000000000004"), ("1.7976931348623157e308", "1.7976931348623157e308"),
    ] {
        let i: Instr = line(written).parse().unwrap_or_else(|e| panic!("{written}: {e}"));
        assert_eq!(i.op.decimal("eps").unwrap().to_bits(), written.parse::<f64>().unwrap().to_bits(), "{written}");
        assert_eq!(i.to_string(), line(printed), "{written}");
        assert_eq!(line(printed).parse::<Instr>().unwrap(), i, "{written}");
    }
    let number = |s: &str| s.parse::<Decimal>().unwrap();
    assert_eq!(std::collections::HashSet::from(["1e-5", "0.00001", "1e-6"].map(number)).len(), 2);
    assert_eq!((Decimal::new(-0.0).unwrap().to_string(), Decimal::new(f64::NEG_INFINITY).unwrap().to_string(), Decimal::new(f64::NAN), Decimal::new(f64::INFINITY).unwrap().to_string()), ("0".to_string(), "-inf".to_string(), None, "inf".to_string()));
}

/// So that a line that is taken out does not take its instruction with it unnoticed.
#[test]
fn lines_cover_every_op() {
    let mut ops: Vec<_> = LINES.iter().map(|l| l.parse::<Instr>().unwrap().op.mnemonic()).collect();
    ops.sort();
    ops.dedup();
    assert_eq!(ops.len(), 20, "{ops:?}");
}

/// The fields hold what the text means, for those that are easy to confuse.
#[test]
fn fields_land_where_they_should() {
    let i: Instr = LINES[23].parse().unwrap();
    let ops::Kind::Send { x, hops } = i.op.kind() else { panic!() };
    assert_eq!((x.base.as_str(), x.layer.clone()), ("residual2", Some(Layer::Number(15))));
    assert_eq!(hops.iter().map(|h| (h.digit.level.as_str(), h.from, h.to)).collect::<Vec<_>>(), [("pod", 0, 1), ("node", 1, 0)]);
    assert_eq!(i.out.name.suffix[0].as_str(), "to2");
    let Placement::Marks(m) = &i.out.ty.placement else { panic!() };
    assert_eq!(m.iter().map(|m| (m.digit.level.as_str(), m.kind)).collect::<Vec<_>>(), [("chip", MarkKind::Replicated)]);
    assert_eq!(i.out.ty.owner.iter().map(|c| (c.digit.level.as_str(), c.index)).collect::<Vec<_>>(), [("pod", 1), ("node", 0)]);

    let i: Instr = LINES[24].parse().unwrap();
    let Placement::Marks(m) = &i.out.ty.placement else { panic!() };
    assert_eq!(m.iter().map(|m| (m.kind, m.digit.part)).collect::<Vec<_>>(), [(MarkKind::Partial, None), (MarkKind::Replicated, Part::new(0)), (MarkKind::Replicated, Part::new(1))]);

    let i: Instr = LINES[16].parse().unwrap();
    let ffn = &i.out.ty.axes[1];
    assert_eq!(ffn.size, Size::Padded { actual: 16, to: 18 });
    assert_eq!(ffn.split[0].level.as_str(), "chip");
}
