//! Finds kernels that are matrix multiplications.
//!
//! A GPU with matrix units multiplies whole tiles of two matrices at once, far faster than one thread per
//! output can. A kernel qualifies when its reduce is a sum of `left[...] * right[...]` and both can be
//! read as matrices: every index is a plain sum of `variable * stride`, and the variables that pick a row,
//! a column or a step of the sum can each be walked with a single stride.
//!
//! The rest of the kernel, such as a bias and an activation applied to the sum, stays as it is: the device
//! computes it for each element of the result before storing it.

use crate::dtype::DType;
use crate::graph::{BinaryOp, ReduceOp};
use crate::index::{Atom, Idx};
use crate::lower::{Expr, LoopNest, LoopVar};

/// Loop variables that walk one axis of a matrix together, outermost first.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub vars: Vec<LoopVar>,
    pub size: usize,
}

/// Where an operand lives. `base` is its index with every m, n and k variable set to 0, so it still
/// depends on batch and outer-k variables. `strides` are for (m, k) on the left, (k, n) on the right.
#[derive(Debug, Clone, PartialEq)]
pub struct Side {
    pub buf: usize,
    pub base: Idx,
    pub strides: [i64; 2],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Matmul {
    pub left: Side,
    pub right: Side,
    pub m: Group,
    pub n: Group,
    pub k: Group,
    /// Output variables outside m and n: one batch of the grid for each combination.
    pub batch: Vec<LoopVar>,
    /// Reduce variables outside k: the kernel loops over them and adds to the same results.
    pub outer_k: Vec<LoopVar>,
}

/// The smallest matrices worth sending to the matrix units, chosen by the device.
#[derive(Debug, Clone, PartialEq)]
pub struct MatmulRules {
    pub min_m: usize,
    pub min_n: usize,
    pub min_k: usize,
}

pub fn find_matmul(nest: &LoopNest, rules: &MatmulRules) -> Option<Matmul> {
    let reduce = nest.reduce.as_ref()?;
    if reduce.op != ReduceOp::Sum || reduce.start.dtype() != DType::F32 {
        return None;
    }
    if !nest.block.is_empty() || nest.team != 1 {
        return None;
    }
    let [pass] = &reduce.passes[..] else { return None };
    if pass.lanes.is_some() {
        return None;
    }
    let Expr::Binary(BinaryOp::Mul, a, b) = &*pass.value else { return None };
    let (left_buf, left_at) = plain_load(a)?;
    let (right_buf, right_at) = plain_load(b)?;
    let stride = |at: &Idx, v: &LoopVar| at.step(v.id).expect("only plain variables");

    // Which operand picks each output: the left one picks rows, the right one columns. A variable both
    // or neither use, such as the image in a batch of matrix products, is a batch of its own.
    let (mut m, mut n, mut batch) = (vec![], vec![], vec![]);
    for v in &nest.loops {
        match (stride(left_at, v) != 0, stride(right_at, v) != 0) {
            _ if v.size == 1 => batch.push(v.clone()),
            (true, false) => m.push(v.clone()),
            (false, true) => n.push(v.clone()),
            _ => batch.push(v.clone()),
        }
    }
    let mut k = vec![];
    for v in &pass.loops {
        if v.size > 1 && (stride(left_at, v) == 0 || stride(right_at, v) == 0) {
            return None; // A step of the sum that only one side moves along is not a matrix product.
        }
        k.push(v.clone());
    }

    let (m, rest) = merge(&m, &[left_at]);
    batch.extend(rest);
    let (n, rest) = merge(&n, &[right_at]);
    batch.extend(rest);
    let (k, outer_k) = merge(&k, &[left_at, right_at]);
    let order = |vars: &mut Vec<LoopVar>, all: &[LoopVar]| {
        vars.sort_by_key(|v| all.iter().position(|w| w.id == v.id));
    };
    let mut outer_k = outer_k;
    order(&mut batch, &nest.loops);
    order(&mut outer_k, &pass.loops);
    if m.size < rules.min_m || n.size < rules.min_n || k.size < rules.min_k {
        return None;
    }

    let innermost = |g: &Group, at: &Idx| g.vars.last().map_or(0, |v| stride(at, v));
    let left_strides = [innermost(&m, left_at), innermost(&k, left_at)];
    let right_strides = [innermost(&k, right_at), innermost(&n, right_at)];
    // The matrix units read one of the two directions of each operand from consecutive memory.
    // Apple does not say that the matrix units take a negative step, as a reversed axis gives.
    let backwards = left_strides.iter().chain(&right_strides).any(|&s| s <= 0);
    if backwards || !left_strides.contains(&1) || !right_strides.contains(&1) {
        return None;
    }
    let base = |at: &Idx| {
        let walked = m.vars.iter().chain(&n.vars).chain(&k.vars);
        walked.fold(at.clone(), |at, v| at.substitute(v.id, &Idx::constant(0)))
    };
    Some(Matmul {
        left: Side { buf: left_buf, base: base(left_at), strides: left_strides },
        right: Side { buf: right_buf, base: base(right_at), strides: right_strides },
        m,
        n,
        k,
        batch,
        outer_k,
    })
}

/// A load of f32 whose index is a plain sum of variables times numbers.
fn plain_load(e: &Expr) -> Option<(usize, &Idx)> {
    let Expr::Load { buf, dtype: DType::F32, at } = e else { return None };
    at.terms.iter().all(|(atom, _)| matches!(atom, Atom::Var { .. })).then_some((*buf, at))
}

/// The longest run of `vars` that walks every index in `ats` with one stride, starting from the variable
/// with the smallest stride in the first, and the variables left over.
fn merge(vars: &[LoopVar], ats: &[&Idx]) -> (Group, Vec<LoopVar>) {
    let stride = |at: &Idx, v: &LoopVar| at.step(v.id).expect("only plain variables");
    let mut sorted: Vec<LoopVar> = vars.iter().filter(|v| v.size > 1).cloned().collect();
    sorted.sort_by_key(|v| stride(ats[0], v).abs());
    let mut run: Vec<LoopVar> = vec![];
    let mut rest: Vec<LoopVar> = vars.iter().filter(|v| v.size == 1).cloned().collect();
    for v in sorted {
        let continues = match run.last() {
            None => true,
            Some(last) => ats.iter().all(|at| stride(at, &v) == stride(at, last) * last.size as i64),
        };
        if continues && rest.iter().all(|r| r.size == 1) {
            run.push(v);
        } else {
            rest.push(v);
        }
    }
    run.reverse(); // Outermost first.
    let size = run.iter().map(|v| v.size).product();
    (Group { vars: run, size }, rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Graph, NodeId};
    use crate::lower::lower;
    use crate::schedule::schedule;
    use crate::dtype::Scalar;
    use crate::testing::matmul;
    use std::rc::Rc;

    const RULES: MatmulRules = MatmulRules { min_m: 32, min_n: 32, min_k: 32 };

    /// The nest of the one kernel that has a reduce.
    fn reduce_nest(g: &Graph, target: NodeId) -> LoopNest {
        let s = schedule(g, &[target], true).unwrap();
        let slot = |n: NodeId| n.0 as usize;
        let mut nests = s.kernels.iter().map(|k| lower(g, k, "k", slot(k.root), &slot));
        nests.find(|n| n.reduce.is_some()).expect("a kernel with a reduce")
    }

    fn product(left: &[usize], right: &[usize], dtype: DType, transposed: bool) -> Option<Matmul> {
        let mut g = Graph::new();
        let a = g.buffer(left, dtype).unwrap();
        let b = g.buffer(right, dtype).unwrap();
        let a = if transposed { g.permute(a, &[1, 0]).unwrap() } else { a };
        let y = matmul(&mut g, a, b).unwrap();
        find_matmul(&reduce_nest(&g, y), &RULES)
    }

    fn find(left: &[usize], right: &[usize]) -> Option<Matmul> {
        product(left, right, DType::F32, false)
    }

    fn sizes(vars: &[LoopVar]) -> usize {
        vars.iter().map(|v| v.size).product()
    }

    #[test]
    fn a_plain_matmul() {
        let mm = find(&[64, 96], &[96, 48]).expect("a matmul");
        assert_eq!((mm.m.size, mm.n.size, mm.k.size), (64, 48, 96));
        assert_eq!((mm.left.strides, mm.right.strides), ([96, 1], [48, 1]));
        assert_eq!((sizes(&mm.batch), sizes(&mm.outer_k)), (1, 1));
    }

    #[test]
    fn reversed_rows_are_refused() {
        // A negative step, as an ONNX Slice gives. Apple does not say that the matrix units take one.
        let mut g = Graph::new();
        let a = g.buffer(&[64, 96], DType::F32).unwrap();
        let b = g.buffer(&[96, 48], DType::F32).unwrap();
        let a = g.stride(a, &[-1, 1]).unwrap();
        let y = matmul(&mut g, a, b).unwrap();
        assert_eq!(find_matmul(&reduce_nest(&g, y), &RULES), None);
    }

    #[test]
    fn transposed_inputs_are_read_in_place() {
        // a.T @ b, with a stored as [96, 64].
        let mm = product(&[96, 64], &[96, 48], DType::F32, true).expect("a matmul");
        assert_eq!(mm.left.strides, [1, 64]);
    }

    #[test]
    fn a_batched_matmul() {
        // [5, 40, 48] @ [5, 48, 33]
        let mut g = Graph::new();
        let a = g.buffer(&[5, 40, 48], DType::F32).unwrap();
        let b = g.buffer(&[5, 48, 33], DType::F32).unwrap();
        let a = g.reshape(a, &[5, 40, 1, 48]).unwrap();
        let a = g.expand(a, &[5, 40, 33, 48]).unwrap();
        let b = g.permute(b, &[0, 2, 1]).unwrap();
        let b = g.reshape(b, &[5, 1, 33, 48]).unwrap();
        let b = g.expand(b, &[5, 40, 33, 48]).unwrap();
        let ab = g.binary(BinaryOp::Mul, a, b).unwrap();
        let y = g.reduce(ReduceOp::Sum, ab, &[3]).unwrap();
        let mm = find_matmul(&reduce_nest(&g, y), &RULES).expect("a matmul");
        assert_eq!((mm.m.size, mm.n.size, mm.k.size, sizes(&mm.batch)), (40, 33, 48, 5));
    }

    #[test]
    fn an_unmergeable_m_becomes_batch() {
        // Like a convolution's input gradient: out[b, y, x, i] = sum over o of dy[b, o, y, x] * w[o, i].
        let mut g = Graph::new();
        let dy = g.buffer(&[64, 64, 24, 24], DType::F32).unwrap();
        let w = g.buffer(&[64, 32], DType::F32).unwrap();
        let dy = g.reshape(dy, &[64, 64, 24, 24, 1]).unwrap();
        let dy = g.expand(dy, &[64, 64, 24, 24, 32]).unwrap();
        let w = g.reshape(w, &[1, 64, 1, 1, 32]).unwrap();
        let w = g.expand(w, &[64, 64, 24, 24, 32]).unwrap();
        let product = g.binary(BinaryOp::Mul, dy, w).unwrap();
        let y = g.reduce(ReduceOp::Sum, product, &[1]).unwrap();
        let mm = find_matmul(&reduce_nest(&g, y), &RULES).expect("a matmul");
        assert_eq!((mm.m.size, mm.n.size, mm.k.size, sizes(&mm.batch)), (576, 32, 64, 64));
        assert_eq!(mm.left.strides, [1, 576]);
    }

    #[test]
    fn refuses_whole_numbers_small_sizes_and_gathers() {
        assert!(product(&[64, 96], &[96, 48], DType::I32, false).is_none());
        assert!(find(&[8, 8], &[8, 8]).is_none());

        // The scheduler stores gathered rows before a matmul reads them, so build the two forms that must
        // be refused by hand: a sum that reads through Gather, and an index with a remainder in it.
        let mut g = Graph::new();
        let x = g.buffer(&[64, 96], DType::F32).unwrap();
        let w = g.buffer(&[96, 48], DType::F32).unwrap();
        let y = matmul(&mut g, x, w).unwrap();
        let plain = reduce_nest(&g, y);
        let with_value = |value: Expr| {
            let mut nest = plain.clone();
            nest.reduce.as_mut().unwrap().passes[0].value = Rc::new(value);
            find_matmul(&nest, &RULES)
        };
        let Expr::Binary(_, a, b) = &*plain.reduce.as_ref().unwrap().passes[0].value else { panic!() };
        let gathered = Expr::Gather { var: 99, size: 64, index: Rc::new(Expr::Const(Scalar::I32(0))), value: a.clone() };
        assert!(with_value(Expr::Binary(BinaryOp::Mul, Rc::new(gathered), b.clone())).is_none());
        let Expr::Load { buf, dtype, at } = &**a else { panic!() };
        let wrapped = Expr::Load { buf: *buf, dtype: *dtype, at: at.modulo(1000) };
        let modulo = Expr::Binary(BinaryOp::Mul, Rc::new(wrapped), b.clone());
        assert_ne!(at.modulo(1000), *at, "the remainder must survive simplifying");
        assert!(with_value(modulo).is_none());
    }
}
