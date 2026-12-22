//! Reads the placements given as arguments and says which cannot be read, or change when written and read again.

use moonlet_compile::Placement;

fn main() {
    let (mut good, mut canonical) = (0, 0);
    for file in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
        match Placement::parse(&text) {
            Err(all) => all.iter().for_each(|p| print!("{}", p.show(&file, &text))),
            Ok(p) => {
                let written = p.to_string();
                assert_eq!(Placement::parse(&written).as_ref(), Ok(&p), "{file}");
                good += 1;
                canonical += (written == text) as usize;
            }
        }
    }
    println!("{good} read, {canonical} of them in canonical form");
}
