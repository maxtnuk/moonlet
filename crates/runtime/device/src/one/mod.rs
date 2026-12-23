//! One device of a run.
//!
//! - `options`: the command line, for interpreted devices and executables
//! - `run`: [`run`](run()), everything around the program: the others, a recording, the files with the results
//! - `interpret`: a device that reads its program, with any backend. [`generated`](crate::generated) is the other kind

mod interpret;
mod options;
mod run;

pub use interpret::{interpret, interpret_args, interpret_with};
pub(crate) use options::{exit, named, Ended};
pub use options::{options, Options, CALLER, DEVICE, SOURCE};
pub(crate) use run::{stop_on_eof, LISTENS, STOP_ON_EOF};
pub use run::{piece, run, Folders, Others, Part, Returned};
