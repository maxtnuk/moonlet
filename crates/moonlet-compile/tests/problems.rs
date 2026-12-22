//! Placements with mistakes, and what is said about them: `tests/invalid/<name>.place.moonlet` and `<name>.txt`.
//!
//! `BLESS=1 cargo test -p moonlet-compile --test problems` writes the `.txt` files. Read the changes before you keep them.

mod common;
use common::*;

#[test]
fn messages() {
    let dir = root().join("tests/invalid");
    let bless = std::env::var_os("BLESS").is_some();
    let (all, mut wrong) = (placements(&dir), vec![]);
    for path in &all {
        let file = path.file_name().unwrap().to_str().unwrap();
        let name = file.strip_suffix(".place.moonlet").unwrap();
        let text_of = text(path);
        let (problems, bad) = match check(&dir, &text_of) {
            Ok((_, warnings)) => (warnings, false),
            Err(errors) => (errors, true),
        };
        assert_eq!(bad, !name.starts_with("warn-"), "{name}");
        assert!(problems.iter().all(|p| p.warning != bad), "{name}");
        let said: String = problems.iter().map(|p| p.show(file, &text_of)).collect();
        assert!(!said.is_empty(), "{name}: nothing is said");
        let want = dir.join(format!("{name}.txt"));
        if bless {
            std::fs::write(&want, said).unwrap();
        } else if std::fs::read_to_string(&want).unwrap_or_default() != said {
            wrong.push(format!("--- {name}\n{said}"));
        }
    }
    assert!(all.len() >= 46, "{} files", all.len());
    assert!(wrong.is_empty(), "{}", wrong.concat());
}
