//! What a run on the CPU does not show about the memories of a topology.

use moonlet::Name;
use moonlet_device::Planned;
use std::collections::BTreeSet;

/// Says once, on the standard error, which memories are only imitated. Nothing if no value is in one.
pub fn say<'a>(devices: impl IntoIterator<Item = &'a Planned>) {
    if let Some(line) = line(&names(devices)) {
        eprintln!("{line}");
    }
}

/// The memories that values of these devices are in, without the default one.
fn names<'a>(devices: impl IntoIterator<Item = &'a Planned>) -> BTreeSet<&'a Name> {
    let values = devices.into_iter().flat_map(|d| &d.program.steps).flat_map(|s| s.placed.instr.outs());
    values.filter_map(|v| v.ty.memory.as_ref()).collect()
}

fn line(names: &BTreeSet<&Name>) -> Option<String> {
    let all: Vec<_> = names.iter().map(|n| n.as_str()).collect();
    (!all.is_empty()).then(|| format!("note: ordinary memory stands for {}: the values are right, but sizes are not enforced and times are not real", all.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[] => None; "nothing to say")]
    #[test_case(&["scratch", "l1", "scratch"] => Some("note: ordinary memory stands for l1, scratch: the values are right, but sizes are not enforced and times are not real".to_string()); "each once")]
    fn what_is_said(names: &[&str]) -> Option<String> {
        let names: Vec<_> = names.iter().map(|n| Name::new(n).unwrap()).collect();
        line(&names.iter().collect())
    }
}
