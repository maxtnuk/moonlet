//! Placements with mistakes, and what is said about them: one file for each subject, `tests/mistakes/<subject>.txt`.
//!
//! Each case begins with `--- <what is wrong>`. A comment under a line is what is said about that line. A case that does not
//! begin with `# model: ` gets the model and the topology that are named at the top of its file.
//!
//! `BLESS=1 cargo test -p moonlet-compile --test mistakes` writes the comments. Read the changes before you keep them.

mod common;
use common::*;
use moonlet::shapes::draw;
use moonlet_compile::Placement;
use std::path::Path;

/// The case with its comments.
fn with_comments(case: &Case, dir: &Path, warnings: bool) -> String {
    let (title, text) = (&case.title, format!("{}{}", case.named, case.lines));
    let (problems, wrong) = match check(dir, &text) {
        Ok((_, warnings)) => (warnings, false),
        Err(errors) => (errors, true),
    };
    assert!(!problems.is_empty(), "{title}: nothing is said");
    assert!(wrong != warnings && problems.iter().all(|p| p.warning == warnings), "{title}");
    let mut under = vec![String::new(); case.lines.lines().count()];
    for p in &problems {
        let at = p.pos.place(&text).unwrap_or_else(|| panic!("{title}: no place for {}", p.message));
        // the first column has the #
        let indent = " ".repeat(at.column.max(2) - 2);
        let said = &mut under[at.line - 1 - case.named.lines().count()];
        *said += &format!("#{indent}^ {}\n", p.message);
        draw(&p.shapes).lines().for_each(|l| *said += &format!("#{indent}| {}\n", &l[2..]));
        p.help.iter().for_each(|h| *said += &format!("#{indent}help: {h}\n"));
    }
    case.lines.lines().zip(under).map(|(line, said)| format!("{line}\n{said}")).collect()
}

#[test]
fn messages() {
    let dir = root().join("tests/mistakes");
    let mut n = 0;
    for path in files(&dir, ".txt") {
        let now = text(&path);
        let (top, all) = cases(&now);
        n += all.len();
        let warnings = path.ends_with("warnings.txt");
        let want = top + &all.iter().map(|c| format!("\n--- {}\n{}", c.title, with_comments(c, &dir, warnings))).collect::<String>();
        if std::env::var_os("BLESS").is_some() {
            std::fs::write(&path, want).unwrap();
        } else {
            assert!(now == want, "{} should be\n{want}", path.display());
        }
    }
    assert!(n >= 54, "{n} cases");
}

#[test]
fn an_empty_file() {
    let all = Placement::parse("# no lines\n").unwrap_err();
    assert_eq!(shown(&all, ""), "x: there is no line `place <function> on <topology>:`\n");
}
