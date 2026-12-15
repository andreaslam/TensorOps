//! The one error type used by every pass. Anything we cannot do correctly becomes one of these;
//! nothing falls back to a guess.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};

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

/// Runs `f`, turning a panic into an ordinary error. A panic is a bug in this crate, but it must not
/// unwind into Python.
pub fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|panic| {
        let text = panic.downcast_ref::<String>().cloned();
        let text = text.or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(Error::Runtime(format!("internal error: {}", text.as_deref().unwrap_or("unknown panic"))))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_turns_a_panic_into_an_error() {
        let r: Result<()> = guard(|| panic!("boom"));
        let Err(Error::Runtime(m)) = r else { panic!("{r:?}") };
        assert!(m.contains("internal error") && m.contains("boom"), "{m}");
        assert_eq!(guard(|| Ok(3)), Ok(3));
    }
}
