//! Facts as JSON. Field names are those of the Rust types.

use crate::{Fact, LinkUse, Work};

/// `{"files": [{"file": …, "instrs": [{"at": …, "binary": …, "compute"|"comm": {…}}]}]}`
pub fn facts(files: &[(String, Vec<Fact>)]) -> String {
    let files: Vec<_> = files
        .iter()
        .map(|(name, facts)| {
            let instrs: Vec<_> = facts.iter().map(|f| format!("    {}", fact(f))).collect();
            format!("  {{\"file\": {}, \"instrs\": [\n{}\n  ]}}", text(name), instrs.join(",\n"))
        })
        .collect();
    format!("{{\"files\": [\n{}\n]}}\n", files.join(",\n"))
}

fn fact(f: &Fact) -> String {
    let work = match &f.work {
        Work::Compute(c) => format!(
            "\"compute\": {{\"kind\": \"{}\", \"bytes_read\": {}, \"bytes_written\": {}, \"muls\": {}}}",
            c.kind,
            c.bytes_read,
            c.bytes_written,
            or_null(c.muls)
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
    format!("{{\"at\": {}, \"binary\": {}, {work}}}", text(&f.at), text(&f.binary))
}

fn or_null(x: Option<impl ToString>) -> String {
    x.map_or("null".to_string(), |x| x.to_string())
}

fn text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}
