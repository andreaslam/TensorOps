//! Reverse-mode gradients.
//!
//! `grad` walks the graph backwards from the loss and adds ordinary nodes that compute each gradient.
//! The result is just more graph, so it is optimised like everything else, and it can itself be
//! differentiated.

use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{BinaryOp, Graph, NodeId, Op, ReduceOp, UnaryOp};
use std::collections::HashMap;

/// The gradient of `loss` with respect to each node in `wrt`. A node the loss does not use gets zeros.
pub fn grad(g: &mut Graph, loss: NodeId, wrt: &[NodeId]) -> Result<Vec<NodeId>> {
    for &id in wrt.iter().chain([&loss]) {
        let dtype = g.node(id).dtype;
        if dtype != DType::F32 {
            return Err(Error::Invalid(format!("gradients need f32, got {}", dtype.name())));
        }
    }
    let shape = g.node(loss).shape.clone();
    if shape.iter().any(|&d| d != 1) {
        return Err(Error::Invalid(format!("the loss must have one element, got shape {shape:?}")));
    }

    // Only nodes that depend on something in `wrt` can pass a useful gradient down.
    let order = g.topo(&[loss]);
    let mut useful: HashMap<NodeId, bool> = HashMap::new();
    for id in &order {
        let below = g.node(*id).src.iter().any(|s| useful[s]);
        useful.insert(*id, below || wrt.contains(id));
    }

    let start = g.full(Scalar::F32(1.0), &shape)?;
    let mut grads = HashMap::from([(loss, start)]);
    for &id in order.iter().rev() {
        let Some(&out) = grads.get(&id) else { continue };
        if !g.node(id).src.iter().any(|s| useful[s]) {
            continue;
        }
        for (src, contribution) in inputs_gradients(g, id, out)? {
            if useful[&src] {
                let sum = match grads.get(&src) {
                    Some(&so_far) => g.binary(BinaryOp::Add, so_far, contribution)?,
                    None => contribution,
                };
                grads.insert(src, sum);
            }
        }
    }
    wrt.iter()
        .map(|w| match grads.get(w) {
            Some(&found) => Ok(found),
            None => filled_like(g, 0.0, *w),
        })
        .collect()
}

/// `v` repeated to the shape of `x`.
fn filled_like(g: &mut Graph, v: f32, x: NodeId) -> Result<NodeId> {
    let shape = g.node(x).shape.clone();
    g.full(Scalar::F32(v), &shape)
}

fn mul(g: &mut Graph, a: NodeId, b: NodeId) -> Result<NodeId> {
    g.binary(BinaryOp::Mul, a, b)
}

fn scale(g: &mut Graph, x: NodeId, by: f32) -> Result<NodeId> {
    let by = filled_like(g, by, x)?;
    mul(g, x, by)
}

/// Given the gradient `out` of node `id`, the gradient it passes to each of its inputs.
fn inputs_gradients(g: &mut Graph, id: NodeId, out: NodeId) -> Result<Vec<(NodeId, NodeId)>> {
    let node = g.node(id).clone();
    let src = node.src;
    // Every op that reaches the code below has an input, except the leaves, which have no one to pass to.
    let Some(&x) = src.first() else { return Ok(vec![]) };
    let shape = g.node(x).shape.clone();
    let gradient = match node.op {
        Op::Buffer { .. } | Op::Const(_) | Op::Range => return Ok(vec![]),
        Op::Binary(BinaryOp::Add) => return Ok(vec![(x, out), (src[1], out)]),
        Op::Binary(BinaryOp::Mul) => {
            let (a, b) = (mul(g, out, src[1])?, mul(g, out, x)?);
            return Ok(vec![(x, a), (src[1], b)]);
        }
        Op::Binary(BinaryOp::Div) => {
            let a = g.binary(BinaryOp::Div, out, src[1])?;
            let b = mul(g, a, id)?;
            return Ok(vec![(x, a), (src[1], scale(g, b, -1.0)?)]);
        }
        Op::Binary(BinaryOp::Max) => {
            let (a, b) = (share_of_max(g, x, src[1], out)?, share_of_max(g, src[1], x, out)?);
            return Ok(vec![(x, a), (src[1], b)]);
        }
        Op::Binary(_) => return Ok(vec![]),
        Op::Where => {
            let zero = filled_like(g, 0.0, out)?;
            let (a, b) = (g.where_(x, out, zero)?, g.where_(x, zero, out)?);
            return Ok(vec![(src[1], a), (src[2], b)]);
        }
        Op::Unary(op) => match op {
            UnaryOp::Exp => mul(g, out, id)?,
            UnaryOp::Log => {
                let inverse = g.unary(UnaryOp::Recip, x)?;
                mul(g, out, inverse)?
            }
            UnaryOp::Sin => {
                // cos(x) = sin(x + pi/2)
                let quarter_turn = filled_like(g, std::f32::consts::FRAC_PI_2, x)?;
                let shifted = g.binary(BinaryOp::Add, x, quarter_turn)?;
                let cos = g.unary(UnaryOp::Sin, shifted)?;
                mul(g, out, cos)?
            }
            UnaryOp::Sqrt => {
                let doubled = scale(g, id, 2.0)?;
                let inverse = g.unary(UnaryOp::Recip, doubled)?;
                mul(g, out, inverse)?
            }
            UnaryOp::Recip => {
                let squared = mul(g, id, id)?;
                let negative = scale(g, squared, -1.0)?;
                mul(g, out, negative)?
            }
            UnaryOp::Trunc => return Ok(vec![]),
        },
        // Rounding to an integer, or coming from one, has no useful slope.
        Op::Cast if g.node(x).dtype == DType::F32 && node.dtype == DType::F32 => out,
        Op::Cast | Op::Detach => return Ok(vec![]),
        Op::Reduce(ReduceOp::Sum, _) => g.expand(out, &shape)?,
        Op::Reduce(ReduceOp::Max, axes) => {
            let largest = g.expand(id, &shape)?;
            let differs = g.binary(BinaryOp::Ne, x, largest)?;
            let (zero, one) = (filled_like(g, 0.0, x)?, filled_like(g, 1.0, x)?);
            let is_max = g.where_(differs, zero, one)?;
            let ties = g.reduce(ReduceOp::Sum, is_max, &axes)?;
            let share = g.unary(UnaryOp::Recip, ties)?;
            let each = mul(g, out, share)?;
            let each = g.expand(each, &shape)?;
            mul(g, each, is_max)?
        }
        Op::Reduce(ReduceOp::Prod, axes) => {
            let others = product_of_others(g, x, &axes)?;
            let out = g.expand(out, &shape)?;
            mul(g, out, others)?
        }
        Op::Reshape => g.reshape(out, &shape)?,
        Op::Expand => {
            let grown: Vec<usize> = (0..shape.len()).filter(|&a| shape[a] != node.shape[a]).collect();
            g.reduce(ReduceOp::Sum, out, &grown)?
        }
        Op::Permute(order) => g.permute(out, &inverse_of(&order))?,
        Op::Pad(pads) => {
            let kept: Vec<_> =
                pads.iter().zip(&shape).map(|(&(before, _), &d)| (before, before + d)).collect();
            g.shrink(out, &kept)?
        }
        Op::Shrink(ranges) => {
            let pads: Vec<_> =
                ranges.iter().zip(&shape).map(|(&(start, end), &d)| (start, d - end)).collect();
            g.pad(out, &pads)?
        }
        Op::Stride(steps) => undo_stride(g, out, &steps, &shape)?,
        Op::Gather { axis } => undo_gather(g, out, axis, src[1], &shape)?,
        Op::Assign => return Err(Error::Invalid("Assign: cannot take a gradient through it".into())),
    };
    Ok(vec![(x, gradient)])
}

/// What `a` receives from `max(a, b)`: everything if it is larger, half if they are equal.
fn share_of_max(g: &mut Graph, a: NodeId, b: NodeId, out: NodeId) -> Result<NodeId> {
    let larger = g.binary(BinaryOp::Lt, b, a)?;
    let differs = g.binary(BinaryOp::Ne, a, b)?;
    let (zero, half) = (filled_like(g, 0.0, out)?, scale(g, out, 0.5)?);
    let otherwise = g.where_(differs, zero, half)?;
    g.where_(larger, out, otherwise)
}

/// For each element, the product of every other element along `axes`. Dividing the whole product by the
/// element would be quicker, but is 0/0 at zeros. This takes n * n steps for n elements, and can itself
/// be differentiated.
fn product_of_others(g: &mut Graph, x: NodeId, axes: &[usize]) -> Result<NodeId> {
    let shape = g.node(x).shape.clone();
    // Bring the axes to the end and treat them as one.
    let mut order: Vec<usize> = (0..shape.len()).filter(|a| !axes.contains(a)).collect();
    let rows = order.iter().map(|&a| shape[a]).product();
    order.extend(axes);
    let n = axes.iter().map(|&a| shape[a]).product();
    let moved = g.permute(x, &order)?;
    let moved_shape = g.node(moved).shape.clone();

    // One row of every element for each element, with that element itself replaced by 1.
    let all = [rows, n, n];
    let each = g.reshape(moved, &[rows, 1, n])?;
    let each = g.expand(each, &all)?;
    let position = g.range(n, DType::I64)?;
    let (row, column) = (g.reshape(position, &[1, n, 1])?, g.reshape(position, &[1, 1, n])?);
    let (row, column) = (g.expand(row, &all)?, g.expand(column, &all)?);
    let is_other = g.binary(BinaryOp::Ne, row, column)?;
    let one = filled_like(g, 1.0, each)?;
    let others = g.where_(is_other, each, one)?;
    let product = g.reduce(ReduceOp::Prod, others, &[2])?;

    let product = g.reshape(product, &moved_shape)?;
    g.permute(product, &inverse_of(&order))
}

/// The order that undoes a `Permute`.
fn inverse_of(order: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; order.len()];
    for (to, &from) in order.iter().enumerate() {
        inverse[from] = to;
    }
    inverse
}

/// Puts each element back where `Stride` took it from, with zeros in between.
fn undo_stride(g: &mut Graph, out: NodeId, steps: &[i64], shape: &[usize]) -> Result<NodeId> {
    let taken = g.node(out).shape.clone();
    // A step past the end picks one element, exactly like a step of the axis size.
    let gaps: Vec<usize> =
        steps.iter().zip(shape).map(|(k, &d)| (k.unsigned_abs() as usize).min(d.max(1))).collect();
    let pairs: Vec<usize> = taken.iter().flat_map(|&n| [n, 1]).collect();
    let pads: Vec<_> = gaps.iter().flat_map(|&k| [(0, 0), (0, k - 1)]).collect();
    let spread: Vec<usize> = taken.iter().zip(&gaps).map(|(n, k)| n * k).collect();
    let kept: Vec<_> = shape.iter().map(|&d| (0, d)).collect();
    let direction: Vec<i64> = steps.iter().map(|k| k.signum()).collect();

    let x = g.reshape(out, &pairs)?;
    let x = g.pad(x, &pads)?;
    let x = g.reshape(x, &spread)?;
    let x = g.shrink(x, &kept)?;
    g.stride(x, &direction)
}

/// Adds each picked element back onto the entry it came from. For every entry `d` of the axis, this
/// sums the elements whose index equals `d`.
fn undo_gather(g: &mut Graph, out: NodeId, axis: usize, index: NodeId, shape: &[usize]) -> Result<NodeId> {
    let picked: usize = g.node(index).shape.iter().product();
    let (before, after) = (&shape[..axis], &shape[axis + 1..]);
    let (entries, rank) = (shape[axis], shape.len() + 1);
    let all = [before, &[entries, picked], after].concat();
    // Stretches a list along one axis of `all`.
    let along = |g: &mut Graph, list: NodeId, at: usize| -> Result<NodeId> {
        let mut flat = vec![1; rank];
        flat[at] = all[at];
        let list = g.reshape(list, &flat)?;
        g.expand(list, &all)
    };
    let index_type = g.node(index).dtype;
    let entry = g.range(entries, index_type)?;
    let entry = along(g, entry, axis)?;
    let index = along(g, index, axis + 1)?;
    let differs = g.binary(BinaryOp::Ne, index, entry)?;

    let x = g.reshape(out, &[before, &[1, picked], after].concat())?;
    let x = g.expand(x, &all)?;
    let zero = filled_like(g, 0.0, x)?;
    let matching = g.where_(differs, zero, x)?;
    let sum = g.reduce(ReduceOp::Sum, matching, &[axis + 1])?;
    g.reshape(sum, shape)
}
