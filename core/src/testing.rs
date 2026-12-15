//! Example graphs shared by the tests. Not part of the public API.

use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{BinaryOp, Graph, NodeId, ReduceOp};

/// `a @ b` for two matrices: stretch both to `[rows, cols, inner]`, multiply, then sum over `inner`.
pub fn matmul(g: &mut Graph, a: NodeId, b: NodeId) -> Result<NodeId> {
    let (sa, sb) = (g.node(a).shape.clone(), g.node(b).shape.clone());
    let (&[rows, inner], &[inner_b, cols]) = (&sa[..], &sb[..]) else {
        return Err(Error::Invalid(format!("matmul: expected two matrices, got {sa:?} and {sb:?}")));
    };
    if inner != inner_b {
        return Err(Error::Invalid(format!("matmul: inner sizes differ in {sa:?} and {sb:?}")));
    }
    let a = g.reshape(a, &[rows, 1, inner])?;
    let a = g.expand(a, &[rows, cols, inner])?;
    let b = g.permute(b, &[1, 0])?;
    let b = g.reshape(b, &[1, cols, inner])?;
    let b = g.expand(b, &[rows, cols, inner])?;
    let product = g.binary(BinaryOp::Mul, a, b)?;
    let sum = g.reduce(ReduceOp::Sum, product, &[2])?;
    g.reshape(sum, &[rows, cols])
}

/// `leaky_relu(x @ w + b)` with slope 0.01.
pub fn layer(g: &mut Graph, x: NodeId, w: NodeId, b: NodeId) -> Result<NodeId> {
    let product = matmul(g, x, w)?;
    let shape = g.node(product).shape.clone();
    let b = g.reshape(b, &[1, shape[1]])?;
    let b = g.expand(b, &shape)?;
    let t = g.binary(BinaryOp::Add, product, b)?;
    let zero = g.full(Scalar::zero(DType::F32), &shape)?;
    let slope = g.full(Scalar::F32(0.01), &shape)?;
    let positive = g.binary(BinaryOp::Lt, zero, t)?;
    let scaled = g.binary(BinaryOp::Mul, t, slope)?;
    g.where_(positive, t, scaled)
}
