//! TensorOps compiler core.
//!
//! A program starts as a graph of small primitive operations. The passes in this crate turn that
//! graph into a few fused kernels, and a device runs them.

pub mod autograd;
pub mod codegen;
pub mod device;
pub mod dtype;
pub mod engine;
pub mod error;
pub mod graph;
pub mod index;
pub mod interp;
pub mod lower;
pub mod matmul;
pub mod program;
#[cfg(feature = "python")]
mod python;
pub mod scalar_ops;
pub mod schedule;
pub mod simplify;
pub mod split;
pub mod team;
#[doc(hidden)]
pub mod testing;
pub mod threads;
pub mod tile;
