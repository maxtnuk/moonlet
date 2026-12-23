//! What only computed values show (SPEC 4): the types are right, so nothing is found.
//!
//! These mistakes are here to say what the verifier cannot do.

use super::*;
use test_case::test_case;

#[test_case("ops-kv-g", &[change("chip:e11", "add a", "mul a")]; "mul instead of add")]
#[test_case("ops-kv-g", &[change("chip:e7", "k0[", "k2[")]; "another value of the same type is read")]
#[test_case("ops-kv-g", &[change("chip:e1", "rmsnorm", "softmax"), change("chip:e1", " eps=1e-5", "")]; "softmax instead of rmsnorm")]
#[test_case("ops-kv-g", &[
    delete("chip:e10"),
    change("chip:e11", "b[", "a["),
    change("chip:e11", ", chip:e10", ""),
]; "a silu is left out and the ends are joined")]
#[test_case("norm-pad", &[change("chip:e4", "x.pd[", "xn["), change("chip:e4", "chip:pd1", "chip:e2")]; "a residual adds the wrong value")]
fn is_not_found(base: &str, edits: &[Edit]) {
    broken(base, edits).finds_nothing();
}
