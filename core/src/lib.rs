//! TensorOps compiler core.
//!
//! A program starts as a graph of small primitive operations. The passes in this crate turn that
//! graph into a few fused kernels, and a device runs them.

pub mod dtype;
pub mod error;
pub mod graph;
#[doc(hidden)]
pub mod testing;
