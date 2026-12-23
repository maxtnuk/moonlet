//! The words of `kernels.json`: operands, loops, and where the arguments of a kernel come from.

use moonlet_runtime::View;
use serde::Deserialize;

/// The name of a loop: a small letter.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct At(pub char);

impl std::fmt::Debug for At {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The cells of an operand are numbers of cells of another one, or of the result, along one axis. The kernel reads or writes there.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rows {
    pub operand: usize,
    pub of: Of,
    /// The attribute that names the axis.
    pub axis: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arg {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: Type,
    pub value: Value,
    #[serde(default = "one")]
    pub multiple: usize,
}

fn one() -> usize {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Type {
    Ptr,
    I32,
    I64,
    F32,
}

impl Type {
    pub fn bytes(self) -> usize {
        match self {
            Type::Ptr | Type::I64 => 8,
            Type::I32 | Type::F32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    #[serde(rename = "loop")]
    pub at: At,
    pub by: usize,
}

impl At {
    fn parse(text: &str) -> Option<At> {
        let mut letters = text.chars();
        letters.next().filter(|c| c.is_ascii_lowercase() && letters.next().is_none()).map(At)
    }
}

impl<'de> Deserialize<'de> for At {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<At, D::Error> {
        let text = String::deserialize(d)?;
        At::parse(&text).ok_or_else(|| serde::de::Error::custom(format!("the loop '{text}' is not one small letter")))
    }
}

/// Which axes a loop goes over, before the instruction is known.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "String")]
pub enum Over {
    /// Those in this attribute.
    Attr(String),
    /// Those that exactly these have.
    In(Vec<Of>),
    Rest,
}

impl TryFrom<String> for Over {
    type Error = String;

    fn try_from(text: String) -> Result<Over, String> {
        let words: Vec<&str> = text.split(' ').collect();
        let over = match &words[..] {
            ["rest"] => Some(Over::Rest),
            ["attr", key] => Some(Over::Attr(key.to_string())),
            ["in", these @ ..] if !these.is_empty() => these.iter().map(|of| Of::parse(of)).collect::<Option<_>>().map(Over::In),
            _ => None,
        };
        over.ok_or_else(|| format!("'{text}' does not say which axes a loop goes over"))
    }
}

/// Where an argument comes from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(try_from = "String")]
pub enum Value {
    /// The first cell of an operand, or of the result.
    Cells(Of),
    Size(At),
    Step(Of, At),
    Attr(String),
    /// The number, in the whole value, of the first cell of an operand or of the result that is here, along the axis in this attribute.
    First(Of, String),
    /// How many cells the whole axis in this attribute has in an operand or in the result, on all devices and without padding.
    Count(Of, String),
    /// An `i32` that is 0. The kernel makes it 1 if the type of the result, one of whole numbers, does not have what comes out.
    Wrong,
    Null,
}

/// An operand, or a result: `y` is the first, and `y1` the one after it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(try_from = "String")]
pub enum Of {
    X(usize),
    Y(usize),
}

impl std::fmt::Debug for Of {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Of::X(k) => write!(f, "x{k}"),
            Of::Y(0) => write!(f, "y"),
            Of::Y(k) => write!(f, "y{k}"),
        }
    }
}

impl Of {
    fn parse(text: &str) -> Option<Of> {
        if text == "y" {
            return Some(Of::Y(0));
        }
        let another = |n: &usize| *n > 0; // `y0` would be a second name for `y`
        text.strip_prefix('x').and_then(|n| n.parse().ok()).map(Of::X).or_else(|| text.strip_prefix('y')?.parse().ok().filter(another).map(Of::Y))
    }

    /// Its place in [`crate::loops::Loop::steps`], where the results come after the operands.
    pub fn index(self, inputs: usize) -> usize {
        match self {
            Of::X(k) => k,
            Of::Y(k) => inputs + k,
        }
    }

    /// Its view.
    pub fn among<'a>(self, x: &'a [View], y: &'a [View]) -> &'a View {
        match self {
            Of::X(k) => &x[k],
            Of::Y(k) => &y[k],
        }
    }
}

impl TryFrom<String> for Of {
    type Error = String;

    fn try_from(text: String) -> Result<Of, String> {
        Of::parse(&text).ok_or_else(|| format!("'{text}' is not an operand, such as x0, and not y"))
    }
}

impl TryFrom<String> for Value {
    type Error = String;

    fn try_from(text: String) -> Result<Value, String> {
        let words: Vec<&str> = text.split(' ').collect();
        let value = match words[..] {
            ["null"] => Some(Value::Null),
            ["wrong"] => Some(Value::Wrong),
            ["size", l] => At::parse(l).map(Value::Size),
            ["step", of, l] => Of::parse(of).zip(At::parse(l)).map(|(of, l)| Value::Step(of, l)),
            ["attr", key] => Some(Value::Attr(key.to_string())),
            ["count", of, key] => Of::parse(of).map(|of| Value::Count(of, key.to_string())),
            ["first", of, key] => Of::parse(of).map(|of| Value::First(of, key.to_string())),
            [of] => Of::parse(of).map(Value::Cells),
            _ => None,
        };
        value.ok_or_else(|| format!("'{text}' is not the value of an argument"))
    }
}
