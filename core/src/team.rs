//! Teams: several GPU threads that work on one sum.
//!
//! On a GPU, every output normally gets one thread. That is perfect for a large matmul, but the sum of a
//! whole array is a single output, so one slow thread would do everything. Instead, a team of threads
//! each add up a part, and then one of them adds the parts together.
//!
//! This changes the order of the additions, so the rounding can differ.

use crate::dtype::DType;
use crate::graph::BinaryOp;
use crate::lower::{expressions, Expr, ExprRef, LoopNest, LoopVar};

/// When to use a team, chosen by the device.
#[derive(Debug, Clone, PartialEq)]
pub struct TeamRules {
    /// The most threads in one team.
    pub size: usize,
    /// With more outputs than this, the GPU is busy without teams.
    pub max_outputs: usize,
    /// Shorter sums are not worth the trouble.
    pub min_steps: usize,
    /// Never add floats in another order.
    pub exact: bool,
}

/// Moves the longest loop of the reduce to the front and lets a team share it, if that is allowed and
/// helps.
pub fn team_up(mut nest: LoopNest, rules: &TeamRules) -> LoopNest {
    let turns = |loops: &[LoopVar]| loops.iter().fold(1, |n: usize, l| n.saturating_mul(l.size));
    if turns(&nest.loops) > rules.max_outputs {
        return nest;
    }
    let Some(reduce) = &mut nest.reduce else { return nest };
    let reordering_shows = rules.exact && reduce.start.dtype() == DType::F32;
    let [pass] = &mut reduce.passes[..] else { return nest };
    if reordering_shows || turns(&pass.loops) < rules.min_steps || can_stop(&pass.value) {
        return nest;
    }
    let Some(longest) = (0..pass.loops.len()).rev().max_by_key(|&i| pass.loops[i].size) else { return nest };
    pass.loops[..=longest].rotate_right(1);
    nest.team = pass.loops[0].size.min(rules.size);
    nest
}

/// Whether computing this can find an error. A thread that stops because of one would leave the rest of
/// its team waiting forever.
fn can_stop(value: &ExprRef) -> bool {
    let stops =
        |e: &ExprRef| matches!(**e, Expr::Gather { .. } | Expr::Binary(BinaryOp::IDiv | BinaryOp::Mod, ..));
    expressions([value]).into_iter().any(stops)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Graph, NodeId, ReduceOp};
    use crate::lower::lower;
    use crate::schedule::schedule;
    use crate::testing::matmul;

    const RULES: TeamRules = TeamRules { size: 256, max_outputs: 2048, min_steps: 256, exact: false };

    fn nest(g: &Graph, target: NodeId, rules: &TeamRules) -> LoopNest {
        let s = schedule(g, &[target], true).unwrap();
        let slot = |n: NodeId| n.0 as usize;
        team_up(lower(g, s.kernels.last().unwrap(), "k0", slot(target), &slot), rules)
    }

    /// The team, and the sizes of the reduce's loops.
    fn sum(shape: &[usize], dtype: DType, axes: &[usize], rules: &TeamRules) -> (usize, Vec<usize>) {
        let mut g = Graph::new();
        let x = g.buffer(shape, dtype).unwrap();
        let y = g.reduce(ReduceOp::Sum, x, axes).unwrap();
        let nest = nest(&g, y, rules);
        (nest.team, nest.reduce.unwrap().passes[0].loops.iter().map(|l| l.size).collect())
    }

    #[test]
    fn long_sums_are_shared() {
        assert_eq!(sum(&[10_000], DType::F32, &[0], &RULES), (256, vec![10_000]));
        assert_eq!(sum(&[100], DType::F32, &[0], &RULES), (1, vec![100]));
        assert_eq!(sum(&[60, 10], DType::F32, &[0, 1], &RULES), (60, vec![60, 10]));
    }

    #[test]
    fn the_longest_loop_is_shared() {
        assert_eq!(sum(&[4, 10_000], DType::F32, &[0, 1], &RULES), (256, vec![10_000, 4]));
    }

    #[test]
    fn many_outputs_need_no_teams() {
        assert_eq!(sum(&[4096, 1000], DType::F32, &[1], &RULES).0, 1);
        let mut g = Graph::new();
        let x = g.buffer(&[1024, 784], DType::F32).unwrap();
        let w = g.buffer(&[784, 256], DType::F32).unwrap();
        let y = matmul(&mut g, x, w).unwrap();
        assert_eq!(nest(&g, y, &RULES).team, 1);
    }

    #[test]
    fn exact_float_sums_keep_their_order() {
        let exact = TeamRules { exact: true, ..RULES };
        assert_eq!(sum(&[10_000], DType::F32, &[0], &exact).0, 1);
        assert_eq!(sum(&[10_000], DType::I32, &[0], &exact).0, 256);
    }

    #[test]
    fn a_sum_that_can_stop_early_is_not_shared() {
        let mut g = Graph::new();
        let x = g.buffer(&[10_000], DType::I32).unwrap();
        let by = g.buffer(&[10_000], DType::I32).unwrap();
        for y in [
            g.gather(x, 0, by).unwrap(),
            g.binary(BinaryOp::IDiv, x, by).unwrap(),
            g.binary(BinaryOp::Mod, x, by).unwrap(),
        ] {
            let y = g.reduce(ReduceOp::Sum, y, &[0]).unwrap();
            assert_eq!(nest(&g, y, &RULES).team, 1);
        }
    }
}
