//! Values of which every cell is one number that is known without running anything. A loop counts its rounds with them:
//!
//! ```text
//! position axis=one          0, if the axis has one entry
//! select p[tok] index=2      2, if p is the position along tok
//! offset n[] by=1            1 more than n
//! convert one[tok]           the same number, if every type has it
//! mul a[tok], b[h]           the product of both, and 0 if one is 0 and they are whole numbers
//! ```
//!
//! Whatever is not certain is not a number.

use super::{Expr, Exprs};

impl Exprs {
    /// The number that all cells of `e` are. What it reads is there already.
    pub(super) fn count(&self, e: &Expr) -> Option<i64> {
        // an axis with one entry has only the number 0
        if e.op == "position" {
            return e.attrs.iter().any(|a| a == "size=1").then_some(0);
        }
        let of = *e.reads.first()?;
        let whole = |elem: &str| matches!(elem, "i32" | "i64");
        let of_attr = |key: &str| e.attrs.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('='));
        let read = self.number(of);
        let n = match e.op.as_str() {
            "select" if self.get(of).op == "position" && self.get(of).attrs.first() == e.attrs.first() => of_attr("index")?.parse().ok()?,
            "select" | "convert" => read?,
            "offset" => read?.checked_add(of_attr("by")?.parse().ok()?)?,
            // 0 times infinity would not be 0
            "scale" => match of_attr("by")?.parse().ok()? {
                0 if whole(&self.get(of).elem) => 0,
                by => read?.checked_mul(by)?,
            },
            "mul" => match (read, self.number(*e.reads.get(1)?)) {
                (Some(0), _) | (_, Some(0)) if whole(&e.elem) => 0,
                (a, b) => a?.checked_mul(b?)?,
            },
            _ => return None,
        };
        let has = match e.elem.as_str() {
            "i32" => i32::try_from(n).is_ok(),
            "i64" => true,
            "f64" | "f32" | "f16" | "bf16" => n == 0 || n == 1,
            _ => false,
        };
        has.then_some(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{text, Id};
    use test_case::test_case;

    /// Each reads the one before. The first is `position` of `t`, whose cells differ.
    #[test_case(&[("select", &["axis=t", "index=2"], "i32")] => Some(2); "an entry of the numbers of an axis")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("offset", &["by=1"], "i32")] => Some(1); "ones")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("offset", &["by=3"], "i32"), ("scale", &["by=2"], "i32")] => Some(6); "a multiple")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("offset", &["by=1"], "i32"), ("convert", &[], "f32")] => Some(1); "one of another type")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("offset", &["by=3"], "i32"), ("convert", &[], "f16")] => None; "a number that not every type has")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("convert", &[], "nvfp4(t)")] => None; "a type that nothing is known of")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("offset", &["by=0.5"], "i32")] => None; "no whole number")]
    #[test_case(&[("scale", &["by=0"], "i32"), ("offset", &["by=2147483648"], "i32")] => None; "too large for the type")]
    #[test_case(&[("convert", &[], "f32"), ("scale", &["by=0"], "f32")] => None; "0 times what can be infinite")]
    #[test_case(&[("offset", &["by=1"], "i32")] => None; "cells that differ")]
    #[test_case(&[("silu", &[], "i32")] => None; "another instruction")]
    #[test_case(&[("select", &["axis=u", "index=2"], "i32")] => None; "an entry of another axis")]
    fn numbers(steps: &[(&str, &[&str], &str)]) -> Option<i64> {
        let mut all = Exprs::default();
        let mut last = all.add(Expr { op: "position".into(), attrs: text(&["axis=t", "size=4"]), reads: vec![], result: 0, elem: "i32".into() });
        for (op, attrs, elem) in steps {
            last = all.add(Expr { op: op.to_string(), attrs: text(attrs), reads: vec![last], result: 0, elem: elem.to_string() });
        }
        all.number(last)
    }

    /// The product of two numbers, or of one and the position along an axis of 4.
    #[test_case(3, Some(2), "i32" => Some(6); "two numbers")]
    #[test_case(65536, Some(65536), "i32" => None; "too large a product")]
    #[test_case(0, None, "i32" => Some(0); "0 times what differs")]
    #[test_case(1, None, "i32" => None; "1 times what differs")]
    #[test_case(0, None, "f32" => None; "0 times what can be infinite, in a product")]
    fn products(a: i64, b: Option<i64>, elem: &str) -> Option<i64> {
        let mut all = Exprs::default();
        let mut add = |op: &str, attrs: &[&str], reads: Vec<Id>, elem: &str| all.add(Expr { op: op.into(), attrs: text(attrs), reads, result: 0, elem: elem.into() });
        let zero = add("position", &["axis=one", "size=1"], vec![], "i32");
        let mut factor = |n: Option<i64>| {
            let whole = match n {
                Some(n) => add("offset", &[&format!("by={n}")], vec![zero], "i32"),
                None => add("position", &["axis=t", "size=4"], vec![], "i32"),
            };
            if elem == "i32" { whole } else { add("convert", &[], vec![whole], elem) }
        };
        let reads = vec![factor(Some(a)), factor(b)];
        let id = add("mul", &[], reads, elem);
        all.number(id)
    }

    #[test_case(1 => Some(0); "only 0")]
    #[test_case(2 => None; "0 and 1")]
    fn the_numbers_of_an_axis(size: usize) -> Option<i64> {
        let mut all = Exprs::default();
        let id = all.add(Expr { op: "position".into(), attrs: text(&["axis=t".to_string(), format!("size={size}")]), reads: vec![], result: 0, elem: "i32".into() });
        all.number(id)
    }
}
