//! The line that says which axis every device computes in pieces, one after the other.

use super::Binder;
use crate::error::Res;
use crate::placement::{LineKind, TIME};
use moonlet_logical::{Ident, Pos, MAX_PROBLEMS};

impl Binder<'_> {
    /// Only checks: the pass `time` reads the line again, because it changes the instructions and not what a device has.
    pub(super) fn time_all(&mut self) {
        let lines = self.placement.lines.iter().filter_map(|l| if let LineKind::Time { axis, pieces } = &l.kind { Some((axis, *pieces)) } else { None });
        for (k, (axis, pieces)) in lines.enumerate() {
            if self.errors.len() < MAX_PROBLEMS {
                let _ = if k == 0 { self.time(axis, pieces) } else { self.fail(axis.pos, format!("not supported yet: a second line {TIME}"), "compute only one axis in pieces, one after the other") };
            }
        }
    }

    fn time(&mut self, axis: &Ident, pieces: usize) -> Res<()> {
        if pieces == 0 {
            return self.fail(Pos::NONE, format!("a line was built with 0 pieces: {TIME}: {axis}:0"), "");
        }
        let id = self.find_axis(axis)?;
        if self.layer_axes.contains(&id) {
            return self.fail(axis.pos, format!("the entries of {axis} are computed one after the other already, because a repeat goes over them"), "name an axis that the values of a layer have");
        }
        let size = self.find_size(id, axis.pos)?;
        if pieces > size {
            return self.fail(axis.pos, format!("{axis} has {size} {}, so there are no {pieces} pieces of it", if size == 1 { "entry" } else { "entries" }), "");
        }
        if pieces == 1 {
            self.warn(axis.pos, format!("one piece is all of {axis}, so this changes nothing"));
        }
        Ok(())
    }
}
