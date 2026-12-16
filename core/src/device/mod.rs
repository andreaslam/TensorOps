//! What a device must do: hold memory, compile loop nests, and run them. Nothing here knows about
//! individual operations, so adding an operation never means touching a device.

pub mod cpu;

use crate::error::Result;
use crate::lower::LoopNest;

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
