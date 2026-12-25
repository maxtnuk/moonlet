//! The names of the fields are those of the Rust types.

use crate::{ComputeFacts, Fact, LinkUse, Work};
use moonlet_utils::json::{or_null, text};
use moonlet_utils::text::join;

/// An instruction in a loop over pieces is there once for every round, with `"rounds": [3]` after its name, the outermost loop first.
///
/// `{"files": [{"file": …, "instrs": [{"at": …, "binary": …, "compute"|"comm": {…}}]}]}`
pub fn facts(files: &[(String, Vec<Fact>)]) -> String {
    let files: Vec<_> = files
        .iter()
        .map(|(name, facts)| {
            let instrs: Vec<_> = facts.iter().map(|f| format!("    {}", f.json())).collect();
            format!("  {{\"file\": {}, \"instrs\": [\n{}\n  ]}}", text(name), instrs.join(",\n"))
        })
        .collect();
    format!("{{\"files\": [\n{}\n]}}\n", files.join(",\n"))
}

impl ComputeFacts {
    /// Empty if all is in the default memory.
    fn memories(&self) -> String {
        if self.elsewhere.is_empty() {
            return String::new();
        }
        let elsewhere = join(self.elsewhere.iter().map(|(name, n)| format!("{}: {n}", text(name))), ", ");
        let across = self.across.as_ref().map(|a| format!("{{\"memory\": {}, \"from\": {}, \"bw\": {}, \"bytes\": {}}}", text(&a.memory), text(&a.from), or_null(a.bw), a.bytes));
        format!(", \"elsewhere\": {{{elsewhere}}}, \"across\": {}", or_null(across))
    }
}

impl Fact {
    fn json(&self) -> String {
        let work = match &self.work {
            Work::Compute(c) => format!(
                "\"compute\": {{\"kind\": \"{}\", \"bytes_read\": {}, \"bytes_written\": {}, \"muls\": {}, \"steps\": {}, \"bytes_permuted\": {}{}}}",
                c.kind,
                c.bytes_read,
                c.bytes_written,
                or_null(c.muls),
                c.steps,
                c.bytes_permuted,
                c.memories()
            ),
            Work::Comm(c) => {
                let link = |l: &LinkUse| format!("{{\"kind\": {}, \"bw\": {}, \"sharing\": {}, \"count\": {}}}", text(&l.kind), or_null(l.bw), l.sharing, l.count);
                let links: Vec<_> = c.links.iter().map(link).collect();
                format!(
                    "\"comm\": {{\"kind\": \"{}\", \"bytes_in\": {}, \"bytes_out\": {}, \"group_size\": {}, \"groups\": {}, \"links\": [{}], \"shape\": {}, \"order\": {}}}",
                    c.kind,
                    c.bytes_in,
                    c.bytes_out,
                    c.group_size,
                    c.groups,
                    links.join(", "),
                    c.shape.map_or("null".to_string(), |s| text(s.word().unwrap_or("switch"))),
                    c.order.as_ref().map_or("null".to_string(), |o| text(&o.to_string()))
                )
            }
        };
        let rounds = if self.rounds.is_empty() { String::new() } else { format!("\"rounds\": [{}], ", self.numbers()) };
        format!("{{\"at\": {}, {rounds}\"binary\": {}, {work}}}", text(&self.at), text(&self.binary))
    }
}
