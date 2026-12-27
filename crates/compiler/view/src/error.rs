use moonlet::error::{FilledError, TopologyError, UnrollError};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum Error {
    #[error(transparent)]
    Facts(#[from] moonlet_cost::Error),
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    Unroll(#[from] UnrollError),
    #[error(transparent)]
    Memory(#[from] FilledError),
    #[error("the plan has {lines} lines if the rounds of its loops are written out, and a page can show at most {most}. For a page, compile the model with fewer layers")]
    TooLong { lines: usize, most: usize },
    #[error("the run has {lines} steps, and a page can show at most {most}. For a page, write the recording of a smaller run, such as one with fewer layers")]
    LongRun { lines: usize, most: usize },
    #[error("the file has a program without a name, which has a page as a plan")]
    Unnamed,
    #[error("`{line}` has no time: {why}")]
    NoTime { line: String, why: String },
    #[error("{} and {} are not plans of the same model: only {only} {what} `{name}`", .files[0], .files[1])]
    OtherModel { files: [String; 2], only: String, what: &'static str, name: String },
    #[error("the times in {file} do not go with this plan: it has several memories, and `moonlet run` only imitates them with the memory of one computer. Estimated times need the speeds of the devices")]
    Imitated { file: String },
    #[error("{file} has no times that a page can show\n  help: write them with `--json`: `moonlet run <plan> --times --random 1 --json > plan.times`")]
    NoTimes { file: String },
}

impl Error {
    /// Whether the text says which of several plans it is about, so that their names need not stand before it.
    pub fn names_plans(&self) -> bool {
        matches!(self, Error::OtherModel { .. })
    }
}
