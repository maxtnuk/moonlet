//! Files with mistakes, and what is said about them: `tests/invalid/<name>.moonlet` and `<name>.txt`.
//!
//! `BLESS=1 cargo test -p moonlet-logical --test problems` writes the `.txt` files. Read the changes before you keep them.

use moonlet_logical::{flatten, File, Options, Place, Pos, Problem};
use std::path::Path;

#[test]
fn messages() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/invalid");
    let bless = std::env::var_os("BLESS").is_some();
    let (mut n, mut wrong) = (0, vec![]);
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        if path.extension().is_none_or(|x| x != "moonlet") {
            continue;
        }
        n += 1;
        let name = path.file_name().unwrap().to_str().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let show = |all: Vec<Problem>| all.iter().map(|p| p.show(name, &text)).collect::<String>();
        let said = match File::parse(&text).and_then(|f| flatten(&f, Options::default())) {
            Ok((_, warnings)) => show(warnings),
            Err(errors) => show(errors),
        };
        assert!(!said.is_empty(), "{name}: nothing is said");
        let want = path.with_extension("txt");
        if bless {
            std::fs::write(&want, said).unwrap();
        } else if std::fs::read_to_string(&want).unwrap_or_default() != said {
            wrong.push(format!("--- {name}\n{said}"));
        }
    }
    assert!(n >= 34, "{n} files");
    assert!(wrong.is_empty(), "{}", wrong.concat());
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
