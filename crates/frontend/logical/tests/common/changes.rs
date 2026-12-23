//! Texts with random mistakes, and how long the work on one takes. The tests of `moonlet-compile` use this file too.

use std::time::{Duration, Instant};

/// How long this thread computes. Unlike the time on a clock, that is about the same on a computer that is busy with other programs.
pub struct Work {
    cpu: Option<Duration>,
    clock: Instant,
}

impl Work {
    pub fn start() -> Work {
        Work { cpu: cpu(), clock: Instant::now() }
    }

    /// Since the start. Where the system does not say it like Linux, the time on the clock.
    pub fn so_far(&self) -> Duration {
        self.cpu.and_then(|start| cpu()?.checked_sub(start)).unwrap_or_else(|| self.clock.elapsed())
    }
}

/// The time that this thread had a CPU.
fn cpu() -> Option<Duration> {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let [ran, _, times] = text.split_whitespace().map(|n| n.parse::<u64>().ok()).collect::<Option<Vec<_>>>()?[..] else { return None };
    // how often it ran is 0 only on a system that does not count; the time can still be 0 in a thread that has just begun
    (times > 0).then(|| Duration::from_nanos(ran))
}

/// Pseudo-random numbers (splitmix64).
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n.max(1) as u64) as usize
    }
}

/// Changes a text in a few places, some of them to one of `pieces`.
pub fn change(text: &str, pieces: &[&str], r: &mut Random) -> String {
    let mut c: Vec<char> = text.chars().collect();
    // half of the texts get one other word only: most of them can still be read, so names, axes and sizes are checked
    let word = r.below(2) == 0;
    for _ in 0..if word { 1 } else { 1 + r.below(4) } {
        let (a, b) = (r.below(c.len() + 1), r.below(c.len() + 1));
        let piece: Vec<char> = pieces[r.below(pieces.len())].chars().collect();
        match if word { 7 } else { r.below(8) } {
            0 => c.truncate(a),
            1 | 2 => drop(c.splice(a..a, piece)),
            3 => drop(c.splice(a..(a + 1 + r.below(3)).min(c.len()), piece)),
            4 => drop(c.drain(a..(a + 1 + r.below(12)).min(c.len()))),
            5 => {
                let part: Vec<char> = c[a..(a + r.below(40)).min(c.len())].to_vec();
                c.splice(b..b, part);
            }
            // a word becomes another word of the file
            _ => {
                let s: String = c.iter().collect();
                let words: Vec<&str> = s.split(|x: char| !x.is_alphanumeric() && x != '_').filter(|w| !w.is_empty()).collect();
                if words.is_empty() {
                    continue;
                }
                let (old, new) = (words[r.below(words.len())], words[r.below(words.len())]);
                let from = old.as_ptr() as usize - s.as_ptr() as usize;
                c = format!("{}{new}{}", &s[..from], &s[from + old.len()..]).chars().collect();
            }
        }
    }
    c.into_iter().collect()
}
