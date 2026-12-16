//! Tiling: computing a small block of outputs at once.
//!
//! A plain matrix multiply finishes one output before it starts the next. That uses one number of each
//! vector register, and jumps through memory. Cutting the output into blocks, such as 4 rows by 16
//! columns, and moving the loops over a block inside the sum fixes both: 64 running totals stay in
//! registers, and each row is read in order.
//!
//! Every output still adds up the same numbers in the same order, so the answers do not change.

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
}

/// Cuts a kernel into blocks if that helps. What does not fill a block gets loops of its own, so the
/// result is one or more nests that together store every output exactly once.
pub fn tile(nest: LoopNest, rules: &TileRules) -> Vec<LoopNest> {
    let Some(loads) = blockable_loads(&nest) else { return vec![nest] };
    // Vectors need neighbours: each load must stay put or move to the next element.
    let neighbours = |l: &&LoopVar| {
        let steps: Vec<_> = loads.iter().map(|at| at.step(l.id)).collect();
        steps.contains(&Some(1)) && steps.iter().all(|s| matches!(s, Some(0 | 1)))
    };
    let longest = |loops: &mut dyn Iterator<Item = &LoopVar>| loops.max_by_key(|l| l.size).cloned();
    let Some(column) = longest(&mut nest.loops.iter().filter(neighbours)) else { return vec![nest] };
    let widths = [rules.columns, rules.columns / 2, rules.columns / 4];
    let Some(width) = widths.into_iter().find(|&w| w > 1 && w <= column.size) else { return vec![nest] };
    let row = longest(&mut nest.loops.iter().filter(|l| l.id != column.id && l.size >= rules.rows));

    let mut parts = match row {
        Some(row) => cut(&nest, &row, rules.rows),
        None => vec![nest.clone()],
    };
    parts = parts.iter().flat_map(|part| cut(part, &column, width)).collect();
    for (i, part) in parts.iter_mut().enumerate().skip(1) {
        part.name = format!("{}_{i}", nest.name);
    }
    parts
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
        passes: r
            .passes
            .iter()
            .map(|p| ReducePass { loops: p.loops.clone(), value: change.expr(&p.value) })
            .collect(),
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
    use crate::dtype::DType;
    use crate::graph::{BinaryOp, Graph, NodeId, ReduceOp};
    use crate::lower::lower;
    use crate::schedule::schedule;
    use crate::testing::{layer, matmul};

    const RULES: TileRules = TileRules { rows: 4, columns: 16 };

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
