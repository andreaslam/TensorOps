//! Splits a long reduce into two shorter ones.
//!
//! A reduce with few outputs and a long sum leaves most of a GPU idle: each output gets one thread, and
//! that thread walks the whole sum alone. Cutting one reduced axis into `pieces` gives the first reduce
//! `pieces` times more outputs to work on at once, and a second, short reduce adds the pieces up.
//!
//! This changes the order of float additions, so devices that must round exactly as before never ask
//! for it.

use crate::error::Result;
use crate::graph::{Graph, NodeId, Op, ReduceOp};
use std::collections::HashMap;

/// When to split, chosen by the device.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitRules {
    /// With more outputs than this, the device is busy without splitting.
    pub max_outputs: usize,
    /// Shorter reduces are not worth a second kernel.
    pub min_steps: usize,
    /// The most pieces to cut one axis into. At least 8 are needed for a split to be worth it.
    pub pieces: usize,
}

/// Returns the new version of each root.
pub fn split_reduces(g: &mut Graph, roots: &[NodeId], rules: &SplitRules) -> Result<Vec<NodeId>> {
    let mut done: HashMap<NodeId, NodeId> = HashMap::new();
    // Inputs come first, so every input of a node is already rewritten when the node is reached.
    for id in g.topo(roots) {
        let src = g.node(id).src.iter().map(|s| done[s]).collect();
        let current = g.with_inputs(id, src)?;
        let new = match g.node(current).op.clone() {
            Op::Reduce(op, axes) => split(g, current, op, &axes, rules)?,
            _ => current,
        };
        done.insert(id, new);
    }
    Ok(roots.iter().map(|r| done[r]).collect())
}

/// Cuts the outermost reduced axis that has a good divisor, or returns `id` unchanged.
fn split(g: &mut Graph, id: NodeId, op: ReduceOp, axes: &[usize], rules: &SplitRules) -> Result<NodeId> {
    let x = g.node(id).src[0];
    let shape = g.node(x).shape.clone();
    let result_shape = g.node(id).shape.clone();
    let outputs: usize = result_shape.iter().product();
    let steps: usize = axes.iter().map(|&a| shape[a]).product();
    if outputs > rules.max_outputs || steps < rules.min_steps {
        return Ok(id);
    }
    for &a in axes {
        let Some(pieces) = (8..=rules.pieces).rev().find(|p| shape[a] % p == 0) else { continue };
        let mut cut = shape.clone();
        cut.splice(a..=a, [pieces, shape[a] / pieces]);
        let cut_x = g.reshape(x, &cut)?;
        // Axis `a` is now the pieces, and every reduced axis from `a` on moved one further out.
        let first: Vec<usize> = axes.iter().map(|&b| if b < a { b } else { b + 1 }).collect();
        // The first reduce may still have few outputs and long sums, as when a whole array is summed into
        // one number, so it is split again until the rules say stop.
        let parts = g.reduce(op, cut_x, &first)?;
        let parts = split(g, parts, op, &first, rules)?;
        let whole = g.reduce(op, parts, &[a])?;
        return g.reshape(whole, &result_shape);
    }
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{DType, Scalar};
    use crate::interp::{eval, HostTensor};

    const RULES: SplitRules = SplitRules { max_outputs: 65536, min_steps: 4096, pieces: 32 };

    fn graph_with_buffer(shape: &[usize]) -> (Graph, NodeId) {
        let mut g = Graph::new();
        let x = g.buffer(shape, DType::F32).unwrap();
        (g, x)
    }

    fn count_reduces(g: &Graph, root: NodeId) -> usize {
        g.topo(&[root]).into_iter().filter(|&id| matches!(g.node(id).op, Op::Reduce(..))).count()
    }

    /// Small whole numbers, so that every order of adding gives exactly the same float.
    fn ramp(shape: &[usize]) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor::f32s(shape, &(0..n).map(|i| (i % 7) as f32).collect::<Vec<_>>())
    }

    fn values(g: &Graph, root: NodeId, input: &HostTensor) -> Vec<Scalar> {
        let inputs = HashMap::from([(0, input.clone())]);
        eval(g, &[root], &inputs).unwrap().outputs.remove(0).data
    }

    #[test]
    fn a_long_sum_becomes_two() {
        let (mut g, x) = graph_with_buffer(&[4, 65536]);
        let r = g.reduce(ReduceOp::Sum, x, &[1]).unwrap();
        let roots = split_reduces(&mut g, &[r], &RULES).unwrap();
        assert_eq!(g.node(roots[0]).shape, vec![4, 1]);
        assert_eq!(count_reduces(&g, roots[0]), 2);
        let input = ramp(&[4, 65536]);
        assert_eq!(values(&g, roots[0], &input), values(&g, r, &input));
    }

    #[test]
    fn several_reduced_axes_and_max_keep_their_answers() {
        // Like a convolution's weight gradient: three reduced axes, and a kept axis between them.
        let (mut g, x) = graph_with_buffer(&[64, 3, 24, 24]);
        for op in [ReduceOp::Sum, ReduceOp::Max] {
            let r = g.reduce(op, x, &[0, 2, 3]).unwrap();
            let roots = split_reduces(&mut g, &[r], &RULES).unwrap();
            assert_eq!(g.node(roots[0]).shape, vec![1, 3, 1, 1]);
            assert_eq!(count_reduces(&g, roots[0]), 2);
            let input = ramp(&[64, 3, 24, 24]);
            assert_eq!(values(&g, roots[0], &input), values(&g, r, &input));
        }
    }

    #[test]
    fn a_sum_to_one_number_is_split_until_it_has_enough_outputs() {
        let (mut g, x) = graph_with_buffer(&[10_000_000]);
        let r = g.reduce(ReduceOp::Sum, x, &[0]).unwrap();
        let roots = split_reduces(&mut g, &[r], &RULES).unwrap();
        // 10,000,000 = 32 x 25 x 25 x 500: three cuts, and 500 is too short to cut again.
        assert_eq!(count_reduces(&g, roots[0]), 4);
        // Adding ten million floats one by one loses most of the low digits, so compare with the exact
        // total, 29,999,994, rather than with the unsplit sum. Floats this large are 2 apart.
        let Scalar::F32(total) = values(&g, roots[0], &ramp(&[10_000_000]))[0] else { panic!() };
        assert!((total - 29_999_994.0).abs() <= 8.0, "{total}");
    }

    #[test]
    fn many_outputs_or_short_sums_stay_whole() {
        // Too many outputs, too short, and no divisor in 8..=32.
        for (shape, axis) in [(vec![100000, 4096], 1), (vec![4, 1000], 1), (vec![4, 4099], 1)] {
            let (mut g, x) = graph_with_buffer(&shape);
            let r = g.reduce(ReduceOp::Sum, x, &[axis]).unwrap();
            let roots = split_reduces(&mut g, &[r], &RULES).unwrap();
            assert_eq!(count_reduces(&g, roots[0]), 1, "{shape:?}");
        }
    }
}
