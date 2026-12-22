//! Files with mistakes, and what is said about them: `tests/invalid/<name>.moonlet` and `<name>.txt`.
//!
//! `BLESS=1 cargo test -p moonlet-logical --test problems` writes the `.txt` files. Read the changes before you keep them.

use moonlet_logical::{flatten, File, Options, Problem};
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
