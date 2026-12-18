//! Tiling: computing a small block of outputs at once.
//!
//! A plain matrix multiply finishes one output before it starts the next. That uses one number of each
//! vector register, and jumps through memory. Cutting the output into blocks, such as 4 rows by 16
//! columns, and moving the loops over a block inside the sum fixes both: 64 running totals stay in
//! registers, and each row is read in order.
//!
//! Every output still adds up the same numbers in the same order, so the answers do not change.
//!
//! Sometimes neighbouring outputs read numbers far apart, as in `d @ w^T`, but the numbers inside one
//! sum are neighbours. Then each sum is split into a few lanes: separate totals for every fourth number,
//! added together at the end. That does change the order, so the rounding can differ.

use crate::dtype::DType;
use crate::index::Idx;
use crate::lower::{expressions, Expr, ExprRef, LoopNest, LoopVar, ReduceNest, ReducePass};
use std::collections::HashMap;
use std::rc::Rc;

/// The size of a block, chosen by the device.
#[derive(Debug, Clone, PartialEq)]
pub struct TileRules {
    /// How many rows of output to compute at once.
    pub rows: usize,
    /// How many neighbours within a row. A shorter row is cut by a half or a quarter of this.
    pub columns: usize,
    /// How many rows and columns to compute at once when the sums are split into lanes.
    pub square: usize,
    pub lanes: usize,
    /// Never add floats in another order.
    pub exact: bool,
}

/// Cuts a kernel into blocks if that helps. What does not fill a block gets loops of its own, so the
/// result is one or more nests that together store every output exactly once.
pub fn tile(nest: LoopNest, rules: &TileRules) -> Vec<LoopNest> {
    let Some(loads) = blockable_loads(&nest) else { return vec![nest] };
    let widths = [rules.columns, rules.columns / 2, rules.columns / 4];
    let column = longest(nest.loops.iter().filter(|l| reads_neighbours(&loads, l)));
    let width = column.and_then(|c| widths.into_iter().find(|&w| w > 1 && w <= c.size));
    let (nest, cuts) = match (column, width) {
        (Some(column), Some(width)) => {
            let row = longest(nest.loops.iter().filter(|l| l.id != column.id && l.size >= rules.rows));
            let cuts = row.map(|row| (row.clone(), rules.rows)).into_iter().chain([(column.clone(), width)]);
            let cuts: Vec<_> = cuts.collect();
            (nest, cuts)
        }
        _ => {
            let Some(split) = split_into_lanes(&nest, &loads, rules) else { return vec![nest] };
            let mut large: Vec<&LoopVar> = nest.loops.iter().filter(|l| l.size >= rules.square).collect();
            large.sort_by_key(|l| std::cmp::Reverse(l.size));
            let cuts = large.into_iter().take(2).map(|l| (l.clone(), rules.square)).collect();
            (split, cuts)
        }
    };
    let mut parts = vec![nest.clone()];
    for (axis, by) in cuts {
        parts = parts.iter().flat_map(|part| cut(part, &axis, by)).collect();
    }
    for (i, part) in parts.iter_mut().enumerate().skip(1) {
        part.name = format!("{}_{i}", nest.name);
    }
    parts
}

fn longest<'a>(loops: impl Iterator<Item = &'a LoopVar>) -> Option<&'a LoopVar> {
    loops.max_by_key(|l| l.size)
}

/// Whether neighbours along this loop can be read as one vector: every load stays put or moves to the
/// next element, and at least one moves.
fn reads_neighbours(loads: &[Idx], l: &LoopVar) -> bool {
    let steps: Vec<_> = loads.iter().map(|at| at.step(l.id)).collect();
    steps.contains(&Some(1)) && steps.iter().all(|s| matches!(s, Some(0 | 1)))
}

/// Splits the innermost loop of the reduce into lanes, if that is allowed and helps.
fn split_into_lanes(nest: &LoopNest, loads: &[Idx], rules: &TileRules) -> Option<LoopNest> {
    let mut nest = nest.clone();
    let reduce = nest.reduce.as_mut()?;
    let [pass] = &reduce.passes[..] else { return None };
    let inner = pass.loops.last()?.clone();
    let whole = inner.size / rules.lanes;
    // Even the largest of several floats depends on the order, when 0.0 and -0.0 tie.
    let reordering_shows = rules.exact && reduce.start.dtype() == DType::F32;
    if reordering_shows || whole == 0 || !reads_neighbours(loads, &inner) {
        return None;
    }
    let pass_over = |id: u32, size: usize, at: Idx, lanes: Option<LoopVar>| {
        let mut loops = pass.loops[..pass.loops.len() - 1].to_vec();
        if size != 1 {
            loops.push(LoopVar { id, size });
        }
        let mut change = Substitution { id: inner.id, at: &at, done: HashMap::new() };
        ReducePass { loops, lanes, value: change.expr(&pass.value) }
    };
    let (outer, lane, rest) = (nest.next_var, nest.next_var + 1, nest.next_var + 2);
    let at = Idx::var(outer, whole).scale(rules.lanes as i64).add(&Idx::var(lane, rules.lanes));
    let mut passes = vec![pass_over(outer, whole, at, Some(LoopVar { id: lane, size: rules.lanes }))];
    let done = whole * rules.lanes;
    if done < inner.size {
        let at = Idx::var(rest, inner.size - done).add(&Idx::constant(done as i64));
        passes.push(pass_over(rest, inner.size - done, at, None));
    }
    reduce.passes = passes;
    nest.next_var += 3;
    Some(nest)
}

/// Moves a loop with a turn for each thread to the outside, where it can be shared out. Outputs do not
/// depend on each other, so the order of these loops never matters.
pub fn share(mut nest: LoopNest, threads: usize) -> LoopNest {
    let enough = nest.loops.iter().position(|l| l.size >= threads);
    let best = enough.or_else(|| (0..nest.loops.len()).rev().max_by_key(|&i| nest.loops[i].size));
    if let Some(i) = best {
        nest.loops[..=i].rotate_right(1);
    }
    nest
}

/// The index of every load inside the reduce, if the reduce can run in blocks.
fn blockable_loads(nest: &LoopNest) -> Option<Vec<Idx>> {
    let mut loads = vec![];
    for e in expressions(nest.reduce.as_ref()?.passes.iter().map(|p| &p.value)) {
        match &**e {
            Expr::Load { at, .. } => loads.push(at.clone()),
            // These branch for each element, which vectors cannot do.
            Expr::Gate { .. } | Expr::Gather { .. } => return None,
            _ => {}
        }
    }
    Some(loads)
}

/// Splits one output loop into blocks of `by`, and a second nest for what is left over.
fn cut(nest: &LoopNest, axis: &LoopVar, by: usize) -> Vec<LoopNest> {
    let (outer, inner) = (nest.next_var, nest.next_var + 1);
    let whole = axis.size / by;
    let mut out = vec![];
    if whole > 0 {
        let at = Idx::var(outer, whole).scale(by as i64).add(&Idx::var(inner, by));
        let mut part = replace(nest, axis.id, LoopVar { id: outer, size: whole }, &at);
        part.block.push(LoopVar { id: inner, size: by });
        out.push(part);
    }
    let rest = axis.size - whole * by;
    if rest > 0 {
        let at = Idx::var(outer, rest).add(&Idx::constant((whole * by) as i64));
        out.push(replace(nest, axis.id, LoopVar { id: outer, size: rest }, &at));
    }
    out
}

/// Replaces loop `id` with `new`, and its variable with `at` everywhere.
fn replace(nest: &LoopNest, id: u32, new: LoopVar, at: &Idx) -> LoopNest {
    let mut change = Substitution { id, at, done: HashMap::new() };
    let reduce = nest.reduce.as_ref().map(|r| ReduceNest {
        op: r.op,
        start: r.start,
        passes: r.passes.iter().map(|p| ReducePass { value: change.expr(&p.value), ..p.clone() }).collect(),
    });
    LoopNest {
        name: nest.name.clone(),
        bufs: nest.bufs.clone(),
        // A loop that runs once is not needed.
        loops: (nest.loops.iter())
            .map(|l| if l.id == id { new.clone() } else { l.clone() })
            .filter(|l| l.size != 1)
            .collect(),
        block: nest.block.clone(),
        reduce,
        store_at: nest.store_at.substitute(id, at),
        value: change.expr(&nest.value),
        team: nest.team,
        matmul: nest.matmul.clone(),
        next_var: nest.next_var + 2,
    }
}

struct Substitution<'a> {
    id: u32,
    at: &'a Idx,
    /// Keeps shared expressions shared.
    done: HashMap<*const Expr, ExprRef>,
}

impl Substitution<'_> {
    fn expr(&mut self, e: &ExprRef) -> ExprRef {
        let key = Rc::as_ptr(e);
        if let Some(found) = self.done.get(&key) {
            return found.clone();
        }
        let new = Rc::new(match &**e {
            Expr::Const(_) | Expr::Acc(_) => return e.clone(),
            Expr::Index(at, dtype) => Expr::Index(at.substitute(self.id, self.at), *dtype),
            Expr::Load { buf, dtype, at } => {
                Expr::Load { buf: *buf, dtype: *dtype, at: at.substitute(self.id, self.at) }
            }
            Expr::Cast(to, a) => Expr::Cast(*to, self.expr(a)),
            Expr::Unary(op, a) => Expr::Unary(*op, self.expr(a)),
            Expr::Binary(op, a, b) => Expr::Binary(*op, self.expr(a), self.expr(b)),
            Expr::Where(c, a, b) => Expr::Where(self.expr(c), self.expr(a), self.expr(b)),
            Expr::Gate { valid, value } => {
                let mut valid = valid.clone();
                for check in &mut valid {
                    check.idx = check.idx.substitute(self.id, self.at);
                }
                Expr::Gate { valid, value: self.expr(value) }
            }
            Expr::Gather { var, size, index, value } => {
                Expr::Gather { var: *var, size: *size, index: self.expr(index), value: self.expr(value) }
            }
        });
        self.done.insert(key, new.clone());
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{BinaryOp, Graph, NodeId, ReduceOp};
    use crate::lower::lower;
    use crate::schedule::schedule;
    use crate::testing::{layer, matmul};

    const RULES: TileRules = TileRules { rows: 4, columns: 16, square: 4, lanes: 4, exact: false };

    /// The loops of the one kernel that computes `target`, tiled.
    fn tiled(g: &Graph, target: NodeId, rules: &TileRules) -> Vec<LoopNest> {
        let s = schedule(g, &[target], true).unwrap();
        assert_eq!(s.kernels.len(), 1);
        let slot = |n: NodeId| n.0 as usize;
        tile(lower(g, &s.kernels[0], "k0", slot(target), &slot), rules)
    }

    fn product(rows: usize, inner: usize, columns: usize) -> Vec<LoopNest> {
        let mut g = Graph::new();
        let x = g.buffer(&[rows, inner], DType::F32).unwrap();
        let w = g.buffer(&[inner, columns], DType::F32).unwrap();
        let y = matmul(&mut g, x, w).unwrap();
        tiled(&g, y, &RULES)
    }

    fn sizes(loops: &[LoopVar]) -> Vec<usize> {
        loops.iter().map(|l| l.size).collect()
    }

    /// How often each output position is stored.
    fn stores(nests: &[LoopNest], outputs: usize) -> Vec<usize> {
        let mut count = vec![0; outputs];
        for nest in nests {
            let loops: Vec<&LoopVar> = nest.loops.iter().chain(&nest.block).collect();
            for mut n in 0..loops.iter().map(|l| l.size).product() {
                let mut at = HashMap::new();
                for l in &loops {
                    at.insert(l.id, (n % l.size) as i64);
                    n /= l.size;
                }
                count[nest.store_at.eval(&|id| at[&id]) as usize] += 1;
            }
        }
        count
    }

    #[test]
    fn a_product_is_computed_in_blocks() {
        let nests = product(1024, 784, 256);
        assert_eq!(nests.len(), 1);
        assert_eq!(sizes(&nests[0].loops), [256, 16]);
        assert_eq!(sizes(&nests[0].block), [4, 16]);
    }

    #[test]
    fn leftovers_get_their_own_loops() {
        let nests = product(5, 7, 18);
        let names: Vec<_> = nests.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["k0", "k0_1", "k0_2", "k0_3"]);
        let blocks: Vec<_> = nests.iter().map(|n| sizes(&n.block)).collect();
        assert_eq!(blocks, [vec![4, 16], vec![4], vec![16], vec![]]);
    }

    #[test]
    fn every_output_is_stored_exactly_once() {
        for columns in 1..=35 {
            for rows in 1..=9 {
                let count = stores(&product(rows, 3, columns), rows * columns);
                assert!(count.iter().all(|&n| n == 1), "{rows} x {columns}: {count:?}");
            }
        }
    }

    #[test]
    fn a_whole_layer_stays_one_kernel() {
        let mut g = Graph::new();
        let [x, w, b] = [&[8, 6][..], &[6, 32], &[32]].map(|s| g.buffer(s, DType::F32).unwrap());
        let y = layer(&mut g, x, w, b).unwrap();
        let nests = tiled(&g, y, &RULES);
        assert_eq!(nests.len(), 1);
        assert_eq!(nests[0].bufs.len(), 4);
        assert_eq!(stores(&nests, 8 * 32), vec![1; 8 * 32]);
    }

    /// `d @ w^T`, whose neighbouring outputs read numbers far apart.
    fn turned(dtype: DType, rows: usize, inner: usize, columns: usize, rules: &TileRules) -> Vec<LoopNest> {
        let mut g = Graph::new();
        let d = g.buffer(&[rows, inner], dtype).unwrap();
        let w = g.buffer(&[columns, inner], dtype).unwrap();
        let w = g.permute(w, &[1, 0]).unwrap();
        let y = matmul(&mut g, d, w).unwrap();
        tiled(&g, y, rules)
    }

    fn lanes(nest: &LoopNest) -> Vec<usize> {
        nest.reduce.iter().flat_map(|r| &r.passes).map(|p| p.lanes.as_ref().map_or(1, |l| l.size)).collect()
    }

    #[test]
    fn sums_over_neighbours_are_split_into_lanes() {
        let nests = turned(DType::F32, 1024, 256, 256, &RULES);
        assert_eq!(nests.len(), 1);
        assert_eq!(sizes(&nests[0].loops), [256, 64]);
        assert_eq!(sizes(&nests[0].block), [4, 4]);
        assert_eq!(lanes(&nests[0]), [4]);
        assert_eq!(sizes(&nests[0].reduce.as_ref().unwrap().passes[0].loops), [64]);
    }

    #[test]
    fn what_does_not_fill_the_lanes_gets_a_second_pass() {
        let nests = turned(DType::F32, 8, 10, 8, &RULES);
        assert_eq!(lanes(&nests[0]), [4, 1]);
        let passes = &nests[0].reduce.as_ref().unwrap().passes;
        assert_eq!([sizes(&passes[0].loops), sizes(&passes[1].loops)], [[2], [2]]);
    }

    #[test]
    fn the_shared_loop_has_enough_turns() {
        let shared = |sizes: &[usize]| {
            let mut g = Graph::new();
            let x = g.buffer(sizes, DType::F32).unwrap();
            let y = g.binary(BinaryOp::Add, x, x).unwrap();
            super::tests::sizes(&share(tiled(&g, y, &RULES).remove(0), 8).loops)
        };
        assert_eq!(shared(&[16, 100, 3]), [16, 100, 3]);
        assert_eq!(shared(&[2, 3, 100, 200]), [100, 2, 3, 200]);
        assert_eq!(shared(&[2, 5, 3]), [5, 2, 3]);
        assert_eq!(shared(&[4, 4]), [4, 4]);
        assert!(shared(&[]).is_empty());
    }

    #[test]
    fn exact_mode_never_reorders_floats() {
        let exact = TileRules { exact: true, ..RULES };
        assert_eq!(lanes(&turned(DType::F32, 8, 8, 8, &exact)[0]), [1]);
        assert_eq!(lanes(&turned(DType::I32, 8, 8, 8, &exact)[0]), [4]);
    }

    #[test]
    fn kernels_that_gain_nothing_are_left_alone() {
        let mut g = Graph::new();
        let x = g.buffer(&[64, 64], DType::F32).unwrap();
        let no_reduce = g.binary(BinaryOp::Add, x, x).unwrap();
        // Reads under a padding check cannot be done in blocks.
        let padded = g.pad(x, &[(1, 1), (0, 0)]).unwrap();
        let padded = g.reduce(ReduceOp::Sum, padded, &[0]).unwrap();
        for target in [no_reduce, padded] {
            let nests = tiled(&g, target, &RULES);
            assert_eq!(nests.len(), 1);
            assert!(nests[0].block.is_empty());
        }
    }
}
