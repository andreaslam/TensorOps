//! What a device must do: hold memory, compile loop nests, and run them. Nothing here knows about
//! individual operations, so adding an operation never means touching a device.

#[cfg(test)]
mod checks;
pub mod cpu;
#[cfg_attr(not(target_os = "macos"), path = "no_metal.rs")]
pub mod metal;

use crate::codegen::printer::{BAD_INDEX, DIVIDED_BY_ZERO};
use crate::error::{Error, Result};
use crate::lower::LoopNest;
use crate::split::SplitRules;

/// A handle to a piece of device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

pub trait Device {
    /// Compiled kernels, ready to run.
    type Executable;

    /// New memory, filled with zeros.
    fn alloc(&self, bytes: usize) -> Result<BufferId>;
    fn free(&self, b: BufferId);
    /// `src` must be exactly the size of the buffer.
    fn write(&self, dst: BufferId, src: &[u8]) -> Result<()>;
    /// `dst` must be exactly the size of the buffer.
    fn read(&self, src: BufferId, dst: &mut [u8]) -> Result<()>;
    /// Rewrites one kernel in whatever way suits this device. The nests returned run in its place, in
    /// order.
    fn optimise(&self, nest: LoopNest) -> Vec<LoopNest> {
        vec![nest]
    }
    /// When to split a long reduce in two, or `None` for never.
    fn split_rules(&self) -> Option<SplitRules> {
        None
    }
    /// How a nest will run, for people to read.
    fn describe(&self, _nest: &LoopNest) -> String {
        String::new()
    }
    /// The code that `compile` would build, for people to read.
    fn source(&self, nests: &[LoopNest]) -> String;
    fn compile(&self, nests: &[LoopNest]) -> Result<Self::Executable>;
    /// Runs every kernel in order. `buffers` is indexed by `NestBuf::slot`, and each buffer must be
    /// as large as the graph says it is.
    fn run(&self, exe: &Self::Executable, buffers: &[BufferId]) -> Result<()>;
}

/// What to tell the user when a kernel reports something other than 0.
fn kernel_error(code: i32, kernel: &str) -> Error {
    Error::Runtime(match code {
        BAD_INDEX => format!("Gather: an index is out of range, in kernel {kernel}"),
        DIVIDED_BY_ZERO => format!("integer division by zero, in kernel {kernel}"),
        _ => format!("kernel {kernel} returned unknown code {code}"),
    })
}
