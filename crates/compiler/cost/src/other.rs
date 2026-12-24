use crate::facts::Ctx;
use crate::{CommFacts, Error, Work};
use moonlet::ops::Kind;
use moonlet::{BinaryName, Placed, System, SystemFile};

/// The facts of communication as if a line were in another link than the one that the text says, for whoever chooses the links of a plan.
pub struct OtherLinks(Ctx);

impl OtherLinks {
    /// The verifier is not asked, so that the plan can be one whose links are not decided yet.
    pub fn of(s: &System) -> Result<OtherLinks, Error> {
        let mut of = Ctx::new(&SystemFile::from(s.clone()), 0)?;
        of.loops = s.program.every().into_iter().filter_map(|p| if let Kind::Loop { rounds, .. } = p.instr.op.kind() { Some((rounds.name.clone(), rounds.count)) } else { None }).collect();
        Ok(OtherLinks(of))
    }

    /// `p` is a line of this plan. `None` if it is no communication.
    pub fn facts(&self, p: &Placed, link: &BinaryName) -> Result<Option<CommFacts>, Error> {
        if !matches!(p.instr.op.kind(), Kind::Collective(_) | Kind::Send { .. }) {
            return Ok(None);
        }
        let (work, _) = self.0.work(&Placed { binary: link.clone(), instr: p.instr.clone() })?;
        Ok(if let Work::Comm(f) = work { Some(f) } else { None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// 48 bytes for each other chip. The link of the text does not count, and lines in a loop are known too.
    #[test_case("nvlink" => Some(vec![("nvlink".to_string(), 6)]); "another link")]
    #[test_case("pcie" => Some(vec![("pcie".to_string(), 8)]); "that of the text")]
    fn a_line_over(link: &str) -> Option<Vec<(String, usize)>> {
        let text = "topology
  level chip device
  level node = chip × 4  pcie bw=64
  edge chip[0] — chip[1]  nvlink bw=900
  edge chip[1] — chip[2]  nvlink bw=900
  edge chip[2] — chip[3]  nvlink bw=900

program
  chip:ld1: load x ← ext → x : {t:4, h:4/chip} f64
  chip:lp1: loop i:2 → y : {t:4, h:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[t/i, h/chip] → p : {t:4/i, h:4/chip} f64
    pcie:ag1: all_gather p group=chip axis=h order=[0 1 2 3] → q : {t:4/i, h:4} f64 ^chip  after(chip:e1)
    yield q
  return y
";
        let s = System::parse("t", text).unwrap();
        let (all, of) = (s.program.every(), OtherLinks::of(&s).unwrap());
        let link = BinaryName::new(link).unwrap();
        assert!(all.iter().filter(|p| p.binary.as_str() == "chip").all(|p| of.facts(p, &link).unwrap().is_none()));
        let gather = all.iter().find(|p| p.binary.as_str() == "pcie").unwrap();
        let f = of.facts(gather, &link).unwrap()?;
        assert_eq!((f.bytes_in, f.bytes_out), (16, 64));
        Some(f.links.into_iter().map(|l| (l.kind, l.count)).collect())
    }
}
