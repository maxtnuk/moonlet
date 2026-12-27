//! What to do if the logs of a folder are not those of one run with a rank for each device.

use moonlet::code;
use std::collections::BTreeSet;

/// What the head of a log says, `rank 0 of 2`, and its file.
pub(crate) struct Head<'a> {
    pub(crate) file: &'a str,
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
}

/// `None` if there is no advice that is sure. `devices` is the number that the plan has.
///
/// ```text
/// rank0.rec: rank 0 of 2                          the log of rank 1 is missing …
/// rank0.rec: rank 0 of 2, rank3.rec: rank 3 of 4  neither run is whole: None
/// ```
pub(crate) fn repair(heads: &[Head], devices: Option<usize>) -> Option<String> {
    let runs: BTreeSet<usize> = heads.iter().map(|h| h.ranks).collect();
    let of = |ranks: usize| heads.iter().filter(move |h| h.ranks == ranks);
    let missing = |ranks: usize| {
        let there: BTreeSet<usize> = of(ranks).map(|h| h.rank).collect();
        (0..ranks).filter(|r| !there.contains(r)).collect::<Vec<_>>()
    };
    let whole = |ranks: &usize| of(*ranks).count() == *ranks && missing(*ranks).is_empty();
    if let [ranks] = runs.iter().copied().collect::<Vec<_>>()[..] {
        let missing = missing(ranks);
        return match devices {
            Some(n) if n != ranks => whole(&ranks).then(|| format!("compare them with a plan for {}, or run the program on {}, with a new folder for the recording", moonlet::counted(ranks, "device"), moonlet::counted(n, "rank"))),
            _ if missing.is_empty() => None,
            _ => Some(format!(
                "rank {} of this run wrote no file here. Every rank needs a `Recorder` around its call. If they ran on several computers, copy all files into one folder",
                missing.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" ")
            )),
        };
    }
    let mut all = runs.iter().filter(|n| devices.is_none_or(|d| d == **n) && whole(n));
    let (Some(ranks), None) = (all.next(), all.next()) else { return None };
    let mut others: Vec<&str> = heads.iter().filter(|h| h.ranks != *ranks).map(|h| h.file).collect();
    others.sort();
    Some(format!("remove {}, from a run with another number of ranks", others.iter().map(code).collect::<Vec<_>>().join(" and ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[(0, 2)], Some(2) => "rank 1 of this run wrote no file here"; "one is missing")]
    #[test_case(&[(1, 4), (2, 4)], None => "rank 0 3 of this run wrote no file here"; "two are missing, without a plan")]
    #[test_case(&[(0, 2), (1, 2)], Some(4) => "compare them with a plan for 2 devices, or run the program on 4 ranks, with a new folder for the recording"; "another plan")]
    #[test_case(&[(0, 2)], Some(4) => ""; "another plan, and one is missing")]
    #[test_case(&[(0, 2), (1, 2), (2, 4), (3, 4)], Some(2) => "remove `f2` and `f3`, from a run with another number of ranks"; "left from an older run")]
    #[test_case(&[(0, 2), (1, 2), (2, 4), (3, 4)], None => "remove `f2` and `f3`, from a run with another number of ranks"; "left from an older run, without a plan")]
    #[test_case(&[(0, 2), (1, 2), (2, 4), (3, 4)], Some(4) => ""; "the older run is the right one")]
    #[test_case(&[(0, 1), (0, 2), (1, 2)], None => ""; "two whole runs")]
    #[test_case(&[(0, 2), (0, 2)], Some(2) => "rank 1 of this run wrote no file here"; "one rank twice")]
    #[test_case(&[(0, 2), (1, 2), (1, 2)], Some(2) => ""; "one rank too often")]
    fn repairs(ranks: &[(usize, usize)], devices: Option<usize>) -> String {
        let files: Vec<String> = (0..ranks.len()).map(|k| format!("f{k}")).collect();
        let heads: Vec<Head> = files.iter().zip(ranks).map(|(file, &(rank, ranks))| Head { file, rank, ranks }).collect();
        repair(&heads, devices).map_or_else(String::new, |h| h.split(". ").next().unwrap().to_string())
    }
}
