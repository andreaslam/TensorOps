//! The one error type used by every pass. Anything we cannot do correctly becomes one of these;
//! nothing falls back to a guess.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The caller built something that makes no sense, such as adding mismatched shapes.
    Invalid(String),
    /// There is no C compiler to run.
    MissingCompiler(String),
    /// The C compiler rejected our generated code. This is a bug in this crate.
    Compile { source: String, stderr: String },
    /// A program was valid but failed while running, such as an index out of range.
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(m) | Error::MissingCompiler(m) | Error::Runtime(m) => f.write_str(m),
            Error::Compile { source, stderr } => {
                write!(f, "the C compiler failed:\n{stderr}\nGenerated source:\n{source}")
            }
        }
    }
}

impl std::error::Error for Error {}
