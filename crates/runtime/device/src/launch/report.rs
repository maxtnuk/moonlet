//! What `moonlet run` prints.

use crate::{Error, Folders, Parts, Planned, Start};
use moonlet::{counted, Name};
use moonlet_runtime::Device;
use std::collections::BTreeSet;

impl Parts {
    /// Prints what `moonlet run` prints: the numbers of the processes, and where the results are.
    pub fn run_all_and_print(&self, dir: &str, folders: &Folders, backend: &dyn Device, start: impl Fn(&Planned) -> Start) -> Result<(), Error> {
        self.run_all_with(dir, folders, backend, start, |ids| {
            crate::println!("{}, one process each: {}", counted(ids.len(), "device"), ids.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" "));
        })?;
        let sizes = self.sizes(&folders.inputs)?;
        for v in &self.returns {
            crate::println!("{} : {} → {}", v.name, sizes.ty(&v.ty)?, folders.whole(&v.name).display());
        }
        Ok(())
    }
}

impl Planned {
    /// Says on the standard error for which memories ordinary memory stands. Nothing if no value is in one besides the default one.
    pub fn say_imitated<'a>(devices: impl IntoIterator<Item = &'a Planned>) {
        if let Some(line) = imitated(&Planned::memories(devices)) {
            crate::eprintln!("{line}");
        }
    }

    /// The memories that values are in, without the default one.
    fn memories<'a>(devices: impl IntoIterator<Item = &'a Planned>) -> BTreeSet<&'a Name> {
        let values = devices.into_iter().flat_map(|d| d.program.instrs()).flat_map(|i| i.outs());
        values.filter_map(|v| v.ty.memory.as_ref()).collect()
    }
}

fn imitated(names: &BTreeSet<&Name>) -> Option<String> {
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
        imitated(&names.iter().collect())
    }
}
