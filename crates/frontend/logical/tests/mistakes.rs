//! Files with mistakes, and what is said about them: one file for each subject, `tests/mistakes/<subject>.txt`.
//!
//! Each case begins with `--- <what is wrong>`. A comment under a line is what is said about that line. A case that does not
//! begin with `dim` gets the dim and params lines at the top of its file.
//!
//! `BLESS=1 cargo test -p moonlet-logical --test mistakes` writes the comments. Read the changes before you keep them.

mod common;
use common::*;
use moonlet::shapes::draw;
use moonlet_logical::{flatten, File, Options, Place, Pos, Problem};

/// All that is said about a file, and whether these are errors.
fn check(text: &str) -> (Vec<Problem>, bool) {
    match File::parse(text).and_then(|f| flatten(&f, Options::default())) {
        Ok((_, warnings)) => (warnings, false),
        Err(errors) => (errors, true),
    }
}

/// The case with its comments.
fn with_comments(case: &Case, warnings: bool) -> String {
    let title = &case.title;
    let write = |lines: &str| {
        let text = format!("{}{lines}", case.shared);
        let (problems, wrong) = check(&text);
        assert!(!problems.is_empty(), "{title}: nothing is said");
        assert!(wrong != warnings && problems.iter().all(|p| p.warning == warnings), "{title}: {problems:?}");
        let mut under = vec![String::new(); lines.lines().count()];
        for p in &problems {
            let at = p.pos.place(&text).unwrap_or_else(|| panic!("{title}: no place for {}", p.message));
            // the first column has the #, so its mark is in the second one
            assert!(at.column != 2, "{title}: the mark would look like one for the first column");
            let indent = " ".repeat(at.column.max(2) - 2);
            let n = (at.line - 1).checked_sub(case.shared.lines().count()).unwrap_or_else(|| panic!("{title}: {} is said about the top of the file", p.message));
            under[n] += &format!("#{indent}^ {}\n", p.message);
            draw(&p.shapes).lines().for_each(|l| under[n] += &format!("#{indent}| {}\n", &l[2..]));
            p.help.iter().for_each(|h| under[n] += &format!("#{indent}help: {h}\n"));
            for (function, pos) in &p.calls {
                let line = text.lines().nth(pos.place(&text).unwrap().line - 1).unwrap();
                assert_eq!(text.lines().filter(|l| *l == line).count(), 1, "{title}: which line is {line}");
                under[n] += &format!("#{indent}in {function}, called in: {}\n", line.trim_start());
            }
        }
        under
    };
    let under = write(&case.lines);
    let all: String = case.lines.lines().zip(&under).map(|(line, said)| format!("{line}\n{said}")).collect();
    // the comments change nothing: the same is said about the same lines
    let again = write(&all);
    let mut lines = all.lines().zip(again);
    for (line, said) in case.lines.lines().zip(under) {
        assert_eq!(lines.next(), Some((line, said.clone())), "{title}");
        said.lines().for_each(|s| assert_eq!(lines.next(), Some((s, String::new())), "{title}"));
    }
    all
}

#[test]
fn messages() {
    let mut n = 0;
    for path in files(&root().join("tests/mistakes"), ".txt") {
        let now = text(&path);
        let (top, all) = cases(&now);
        n += all.len();
        let warnings = path.ends_with("warnings.txt");
        let want = top + &all.iter().map(|c| format!("\n--- {}\n{}", c.title, with_comments(c, warnings))).collect::<String>();
        if std::env::var_os("BLESS").is_some() {
            std::fs::write(&path, want).unwrap();
        } else {
            assert!(now == want, "{} should be\n{want}", path.display());
        }
    }
    assert!(n >= 79, "{n} cases");
}

/// The comments in the files leave out how a message looks where it is shown.
#[test]
fn shown() {
    let show = |text: &str| check(text).0.iter().map(|p| p.show("x", text)).collect::<String>();
    assert_eq!(show("dim tok:8\n"), "x: this file has no function\n");
    assert_eq!(
        show("f(a : {t:8}):\n  b = silu(a)\n  return a\n"),
        "x:2:3: warning: nothing reads `b`\n  | b = silu(a)\n  | ^\n"
    );
    assert_eq!(
        show("g(a):\n  return softmax(a, over=tt)\nf(a : {t:8, u:2}):\n  return g(a)\n"),
        "x:2:26: there is no axis `tt` in the value `{t, u}`\n  | return softmax(a, over=tt)\n  |                        ^\n  help: did you mean `t`?\n  in g, called in line 4: return g(a)\n"
    );
    assert_eq!(
        show("f(a : {t:8, u:2}, b : {t, v:4}):\n  return a + b\n"),
        concat!(
            "x:2:12: `u` and `v` do not match in `+`\n  | return a + b\n  |          ^\n",
            "  left    {t, u}\n              ^   not in the right side\n  right   {t, v}\n              ^   not in the left side\n",
            "  help: one side has to have all axes of the other\n"
        )
    );
}

#[test]
fn places_count_characters() {
    let text = "dim größe:4\nf(é : {größe}):\n  return é + größe_2\n";
    let at = |part: &str| Pos::at(text.rfind(part).unwrap()).place(text).unwrap();
    assert_eq!(at("größe_2"), Place { line: 3, column: 14, length: 7 });
    assert_eq!(at("+"), Place { line: 3, column: 12, length: 1 });
    assert_eq!(at("\n"), Place { line: 3, column: 21, length: 0 });
    // also inside of a character, and behind the end
    assert_eq!(Pos::at(text.find("é").unwrap() + 1).place(text), Some(Place { line: 2, column: 3, length: 1 }));
    assert_eq!(Pos::at(1000).place(text), Some(Place { line: 4, column: 1, length: 0 }));
    assert_eq!(Pos::NONE.place(text), None);

    let problems = File::parse(text).and_then(|f| flatten(&f, Options::default())).unwrap_err();
    assert_eq!(problems[0].pos.place(text), Some(at("größe_2")), "{problems:?}");
}
