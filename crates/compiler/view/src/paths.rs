//! The text of an error can say where files are on the computer that ran the program. A page is shown to others, so it has only their names.

/// ```text
/// No such file: '/home/me/data/x.pt'  →  No such file: 'x.pt'
/// ```
pub fn without_folders(text: &str) -> String {
    let (mut out, mut rest, mut before) = (String::new(), text, None);
    while let Some(c) = rest.chars().next() {
        let taken = if begins(rest, before) {
            let path = &rest[..end(rest, before)];
            out.push_str(path.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or(path));
            path.len()
        } else {
            out.push(c);
            c.len_utf8()
        };
        before = rest[..taken].chars().next_back();
        rest = &rest[taken..];
    }
    out
}

/// `/home`, `~/x`, `file:///home` or `C:\x`, but not `3 / 4`, `data/x.pt` or `https://x`.
fn begins(text: &str, before: Option<char>) -> bool {
    let is_name = |c: char| c.is_alphanumeric() || "_-.~/\\".contains(c);
    // `</b>` is no path
    if before.is_some_and(|c| is_name(c) || ")]}<".contains(c)) {
        return false;
    }
    let folder = |rest: &str| rest.starts_with(is_name) && !rest.starts_with('/');
    let drive = |rest: &str| rest.strip_prefix(|c: char| c.is_ascii_alphabetic()).is_some_and(|r| r.starts_with(":\\") || r.starts_with(":/") && !r.starts_with("://"));
    ["/", "~/", "file:///"].iter().any(|root| text.strip_prefix(root).is_some_and(folder)) || drive(text)
}

/// Where the path that begins `text` ends. Only in quotes can it have a space.
fn end(text: &str, before: Option<char>) -> usize {
    let quoted = before.filter(|c| "'\"`".contains(*c)).and_then(|q| text.find(q));
    // the colon of `file:` and `C:` is in the first bytes
    let root = if text.starts_with("file:") { 5 } else if text[1..].starts_with(':') { 2 } else { 0 };
    quoted.unwrap_or_else(|| text[root..].find(|c: char| c.is_whitespace() || "'\"`()[]{}<>,;:|".contains(c)).map_or(text.len(), |k| root + k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("No such file: '/home/me/my data/x 1.pt'" => "No such file: 'x 1.pt'"; "in quotes")]
    #[test_case("/home/me/a.py:38: it's /tmp/b, and /c" => "a.py:38: it's b, and c"; "several")]
    #[test_case("open(path=/home/me/x.pt)" => "open(path=x.pt)"; "in brackets")]
    #[test_case("in ~/runs/ and file:///home/me/x and C:\\Users\\me\\x.pt" => "in runs and x and x.pt"; "other roots")]
    #[test_case("a 'b' it's /home/me/é.pt" => "a 'b' it's é.pt"; "a quote that does not close")]
    #[test_case("'/home/me/x" => "'x"; "a quote that is cut off")]
    #[test_case("3 / 4, 3/4, data/x.pt, ../x, https://a.b/c, </b> //" => "3 / 4, 3/4, data/x.pt, ../x, https://a.b/c, </b> //"; "no paths from the root")]
    fn names(text: &str) -> String {
        without_folders(text)
    }
}
