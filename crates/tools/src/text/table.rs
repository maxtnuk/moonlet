//! A table for people.

use super::{cut, width, wrap};

/// A column of a [`Table`].
pub struct Column {
    pub head: String,
    pub cells: Vec<String>,
    pub right: bool,
}

/// What stands between the rows of a [`Table`].
pub enum Between {
    /// Over the whole width, with a text if there is one.
    Rule(String),
    /// Under a row, for what is not in a column.
    Under(String),
}

pub struct Table {
    pub columns: Vec<Column>,
    /// Before which row, in this order.
    pub between: Vec<(usize, Between)>,
}

impl Table {
    /// How wide the columns are, and how far apart.
    fn widths(&self, w: usize, name: usize) -> (Vec<usize>, usize) {
        /// A name is not cut any shorter.
        const NAME: usize = 12;
        let mut all: Vec<usize> = self.columns.iter().map(|c| c.cells.iter().chain([&c.head]).map(|s| width(s)).max().unwrap_or(0)).collect();
        let total = |all: &[usize], gap: usize| all.iter().sum::<usize>() + gap * (all.len() - 1);
        let gap = if total(&all, 2) <= w { 2 } else { 1 };
        let over = total(&all, gap).saturating_sub(w);
        all[name] = all[name].saturating_sub(over).max(NAME.min(all[name]));
        (all, gap)
    }

    /// Whether nothing has to be cut.
    pub fn fits(&self, w: usize) -> bool {
        let (all, gap) = self.widths(usize::MAX, 0);
        all.iter().sum::<usize>() + gap.min(1) * (all.len() - 1) <= w
    }

    /// Lines that are at most `w` wide. If they would be wider, column number `name` is cut, but not to nothing.
    pub fn lines(&self, w: usize, name: usize) -> Vec<String> {
        let (widths, gap) = self.widths(w, name);
        let row = |cells: Vec<&String>| {
            let each = cells.into_iter().zip(&self.columns).zip(&widths).map(|((s, c), &w)| {
                let s = cut(s, w);
                let blank = " ".repeat(w - width(&s));
                if c.right { blank + &s } else { s + &blank }
            });
            each.collect::<Vec<_>>().join(&" ".repeat(gap)).trim_end().to_string()
        };
        let mut out = vec![row(self.columns.iter().map(|c| &c.head).collect())];
        let mut between = self.between.iter().peekable();
        let rows = self.columns[0].cells.len();
        for k in 0..=rows {
            while let Some((_, b)) = between.next_if(|b| b.0 == k) {
                match b {
                    Between::Rule(text) if text.is_empty() => out.push("-".repeat(w)),
                    Between::Rule(text) => out.push(format!("{:-<w$}", format!("-- {text} "))),
                    Between::Under(text) => {
                        let start = widths[0] + gap;
                        out.extend(wrap(&format!("{}└", " ".repeat(start)), text.split(' ').map(String::from), start + 2, w));
                    }
                }
            }
            if k < rows {
                out.push(row(self.columns.iter().map(|c| &c.cells[k]).collect()));
            }
        }
        out
    }
}
