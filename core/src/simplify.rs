//! Makes a graph smaller without changing any answer.
//!
//! Every rule here holds exactly, bit for bit, which is why some familiar ones are missing: `x * 0.0`
//! is not always zero for floats. One thing can change: an error in a value that turns out not to
//! matter, such as `(1 / 0) * 0` on integers, is no longer reported. An `Assign` in such a value is
//! dropped too, so callers must list the assigns they want among the roots.

use crate::dtype::Scalar;
use crate::error::Result;
use crate::graph::{BinaryOp, Graph, Node, NodeId, Op};
use crate::scalar_ops;
use std::collections::HashMap;

/// Returns the simplified version of each root.
pub fn simplify(g: &mut Graph, roots: &[NodeId]) -> Result<Vec<NodeId>> {
    let mut done = HashMap::new();
    // Inputs come first, so `visit` only ever recurses into the few nodes a rule has just created.
    for id in g.topo(roots) {
        visit(g, id, &mut done)?;
    }
    Ok(roots.iter().map(|r| done[r]).collect())
}

fn visit(g: &mut Graph, id: NodeId, done: &mut HashMap<NodeId, NodeId>) -> Result<NodeId> {
    if let Some(&simpler) = done.get(&id) {
        return Ok(simpler);
    }
    let src = g.node(id).src.clone().into_iter().map(|s| visit(g, s, done)).collect::<Result<Vec<_>>>()?;
    let current = g.with_inputs(id, src)?;
    let simpler = match rewrite(g, current)? {
        Some(next) => visit(g, next, done)?,
        None => current,
    };
    done.insert(id, simpler);
    done.insert(simpler, simpler);
    Ok(simpler)
}

/// The value of a node that is one constant repeated.
fn constant(g: &Graph, mut id: NodeId) -> Option<Scalar> {
    loop {
        let n = g.node(id);
        match n.op {
            Op::Const(v) => return Some(v),
            Op::Reshape | Op::Expand => id = n.src[0],
            _ => return None,
        }
    }
}

/// Applies one rule to a node whose inputs are already simple, or returns `None` if none applies.
fn rewrite(g: &mut Graph, id: NodeId) -> Result<Option<NodeId>> {
    let n = g.node(id).clone();
    if let Some(v) = fold(g, &n) {
        return g.full(v, &n.shape).map(Some);
    }
    let Some(&x) = n.src.first() else { return Ok(None) };
    let inner = g.node(x).clone();
    let unchanged = inner.shape == n.shape;

    Ok(match &n.op {
        Op::Binary(op) => identity(g, *op, x, n.src[1]),
        Op::Where => match constant(g, x) {
            Some(Scalar::Bool(true)) => Some(n.src[1]),
            Some(_) => Some(n.src[2]),
            None => (n.src[1] == n.src[2]).then_some(n.src[1]),
        },
        // It only matters to gradients, which are worked out before this.
        Op::Detach => Some(x),
        Op::Cast => (inner.dtype == n.dtype).then_some(x),
        Op::Reduce(op, axes) => {
            let real: Vec<usize> = axes.iter().copied().filter(|&a| inner.shape[a] != 1).collect();
            match real.len() {
                0 => Some(x),
                same if same == axes.len() => None,
                _ => Some(g.reduce(*op, x, &real)?),
            }
        }

        Op::Reshape | Op::Expand if unchanged => Some(x),
        Op::Permute(order) if order.iter().enumerate().all(|(i, &a)| i == a) => Some(x),
        Op::Pad(_) | Op::Shrink(_) if unchanged => Some(x),
        Op::Stride(steps) if steps.iter().zip(&inner.shape).all(|(&k, &d)| k == 1 || d <= 1) => Some(x),

        Op::Reshape if inner.op == Op::Reshape => Some(g.reshape(inner.src[0], &n.shape)?),
        Op::Expand if inner.op == Op::Expand => Some(g.expand(inner.src[0], &n.shape)?),
        Op::Permute(second) => {
            let Op::Permute(first) = &inner.op else { return Ok(None) };
            let both: Vec<usize> = second.iter().map(|&a| first[a]).collect();
            Some(g.permute(inner.src[0], &both)?)
        }
        Op::Pad(second) => {
            let Op::Pad(first) = &inner.op else { return Ok(None) };
            let both: Vec<_> = first.iter().zip(second).map(|(a, b)| (a.0 + b.0, a.1 + b.1)).collect();
            Some(g.pad(inner.src[0], &both)?)
        }
        Op::Shrink(second) => {
            let Op::Shrink(first) = &inner.op else { return Ok(None) };
            let both: Vec<_> = first.iter().zip(second).map(|(a, b)| (a.0 + b.0, a.0 + b.1)).collect();
            Some(g.shrink(inner.src[0], &both)?)
        }
        _ => None,
    })
}

/// The value of an elementwise op whose inputs are all constants. Dividing by zero is left in place,
/// so that running the program still reports it.
fn fold(g: &Graph, n: &Node) -> Option<Scalar> {
    let input = |i: usize| constant(g, n.src[i]);
    match n.op {
        Op::Cast => Some(scalar_ops::cast(input(0)?, n.dtype)),
        Op::Unary(op) => Some(scalar_ops::unary(op, input(0)?)),
        Op::Binary(op) => scalar_ops::binary(op, input(0)?, input(1)?).ok(),
        _ => None,
    }
}

/// Binary ops where one constant input, or two equal inputs, settle the answer.
fn identity(g: &Graph, op: BinaryOp, a: NodeId, b: NodeId) -> Option<NodeId> {
    if op == BinaryOp::Max && a == b {
        return Some(a);
    }
    let dtype = g.node(a).dtype;
    let (zero, one) = (Scalar::zero(dtype), Scalar::one(dtype));
    if matches!(op, BinaryOp::Div | BinaryOp::IDiv) {
        return (constant(g, b) == Some(one)).then_some(a);
    }
    for (x, c) in [(a, b), (b, a)] {
        let Some(v) = constant(g, c) else { continue };
        match op {
            BinaryOp::Mul if v == one => return Some(x),
            BinaryOp::Mul if v == zero && dtype.is_int() => return Some(c),
            BinaryOp::Add if v == zero && dtype.is_int() => return Some(x),
            // Not 0.0: that would turn -0.0 into 0.0.
            BinaryOp::Add if v == Scalar::F32(-0.0) => return Some(x),
            BinaryOp::And if v == Scalar::Bool(true) => return Some(x),
            BinaryOp::And if v == Scalar::Bool(false) => return Some(c),
            BinaryOp::Or if v == Scalar::Bool(false) => return Some(x),
            BinaryOp::Or if v == Scalar::Bool(true) => return Some(c),
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad;
    use crate::dtype::DType::{self, *};
    use crate::graph::ReduceOp;
    use crate::graph::UnaryOp;
    use crate::interp::{eval, HostTensor};
    use crate::testing::layer;
    use std::collections::HashMap;
    use BinaryOp::*;

    /// Simplifies one node.
    fn simple(g: &mut Graph, id: NodeId) -> NodeId {
        simplify(g, &[id]).unwrap()[0]
    }

    /// `v` in shape `[2, 3]`, already in its simplest form.
    fn filled(g: &mut Graph, v: Scalar) -> NodeId {
        g.full(v, &[2, 3]).unwrap()
    }

    fn input(g: &mut Graph, dtype: DType) -> NodeId {
        g.buffer(&[2, 3], dtype).unwrap()
    }

    #[test]
    fn constants_are_computed() {
        let mut g = Graph::new();
        let (two, three) = (filled(&mut g, Scalar::F32(2.0)), filled(&mut g, Scalar::F32(3.0)));
        let product = g.binary(Mul, two, three).unwrap();
        let root = g.unary(UnaryOp::Sqrt, product).unwrap();
        let less = g.binary(Lt, root, two).unwrap();
        let number = g.cast(less, I32).unwrap();
        for (node, want) in [
            (product, Scalar::F32(6.0)),
            (root, Scalar::F32(6f32.sqrt())),
            (less, Scalar::Bool(false)),
            (number, Scalar::I32(0)),
        ] {
            let want = filled(&mut g, want);
            assert_eq!(simple(&mut g, node), want);
        }
    }

    #[test]
    fn scalar_constants_stay_scalar() {
        let mut g = Graph::new();
        let two = g.constant(Scalar::I32(2));
        let four = g.binary(Add, two, two).unwrap();
        let want = g.constant(Scalar::I32(4));
        assert_eq!(simple(&mut g, four), want);
    }

    #[test]
    fn identities_on_either_side() {
        let mut g = Graph::new();
        let (f, i, b) = (input(&mut g, F32), input(&mut g, I32), input(&mut g, Bool));
        for (op, x, v) in [
            (Mul, f, Scalar::F32(1.0)),
            (Mul, i, Scalar::I32(1)),
            (Add, i, Scalar::I32(0)),
            (Add, f, Scalar::F32(-0.0)),
            (And, b, Scalar::Bool(true)),
            (Or, b, Scalar::Bool(false)),
        ] {
            let c = filled(&mut g, v);
            let (left, right) = (g.binary(op, c, x).unwrap(), g.binary(op, x, c).unwrap());
            assert_eq!([simple(&mut g, left), simple(&mut g, right)], [x, x], "{op:?} {v:?}");
        }
    }

    #[test]
    fn constants_that_decide_the_answer() {
        let mut g = Graph::new();
        let (i, b) = (input(&mut g, I32), input(&mut g, Bool));
        for (op, x, v) in
            [(Mul, i, Scalar::I32(0)), (And, b, Scalar::Bool(false)), (Or, b, Scalar::Bool(true))]
        {
            let c = filled(&mut g, v);
            let (left, right) = (g.binary(op, c, x).unwrap(), g.binary(op, x, c).unwrap());
            assert_eq!([simple(&mut g, left), simple(&mut g, right)], [c, c], "{op:?} {v:?}");
        }
    }

    #[test]
    fn divide_by_one_and_max_with_itself() {
        let mut g = Graph::new();
        let (f, i) = (input(&mut g, F32), input(&mut g, I32));
        let one = filled(&mut g, Scalar::I32(1));
        let over_one = g.binary(IDiv, i, one).unwrap();
        assert_eq!(simple(&mut g, over_one), i);
        let one_over = g.binary(IDiv, one, i).unwrap();
        assert_eq!(simple(&mut g, one_over), one_over);
        let max = g.binary(Max, f, f).unwrap();
        assert_eq!(simple(&mut g, max), f);
    }

    #[test]
    fn where_with_a_known_answer() {
        let mut g = Graph::new();
        let (a, b, c) = (input(&mut g, F32), input(&mut g, F32), input(&mut g, Bool));
        let (yes, no) = (filled(&mut g, Scalar::Bool(true)), filled(&mut g, Scalar::Bool(false)));
        for (cond, x, y, want) in [(yes, a, b, a), (no, a, b, b), (c, a, a, a)] {
            let w = g.where_(cond, x, y).unwrap();
            assert_eq!(simple(&mut g, w), want);
        }
    }

    #[test]
    fn cast_to_the_same_type() {
        let mut g = Graph::new();
        let a = input(&mut g, F32);
        let c = g.cast(a, F32).unwrap();
        assert_eq!(simple(&mut g, c), a);
    }

    #[test]
    fn movement_that_changes_nothing() {
        let mut g = Graph::new();
        let a = g.buffer(&[2, 1], F32).unwrap();
        let all = [
            g.reshape(a, &[2, 1]).unwrap(),
            g.expand(a, &[2, 1]).unwrap(),
            g.permute(a, &[0, 1]).unwrap(),
            g.pad(a, &[(0, 0), (0, 0)]).unwrap(),
            g.shrink(a, &[(0, 2), (0, 1)]).unwrap(),
            g.stride(a, &[1, -3]).unwrap(),
        ];
        for id in all {
            assert_eq!(simple(&mut g, id), a, "{:?}", g.node(id).op);
        }
        let reversed = g.stride(a, &[-1, 1]).unwrap();
        assert_eq!(simple(&mut g, reversed), reversed);
    }

    #[test]
    fn neighbouring_movement_is_merged() {
        let mut g = Graph::new();
        let a = g.buffer(&[2, 3, 4], F32).unwrap();

        let first = g.reshape(a, &[6, 4]).unwrap();
        let second = g.reshape(first, &[24]).unwrap();
        let want = g.reshape(a, &[24]).unwrap();
        assert_eq!(simple(&mut g, second), want);

        let first = g.permute(a, &[1, 2, 0]).unwrap();
        let second = g.permute(first, &[0, 2, 1]).unwrap();
        let want = g.permute(a, &[1, 0, 2]).unwrap();
        assert_eq!(simple(&mut g, second), want);

        let first = g.pad(a, &[(1, 0), (0, 2), (0, 0)]).unwrap();
        let second = g.pad(first, &[(3, 1), (0, 1), (2, 0)]).unwrap();
        let want = g.pad(a, &[(4, 1), (0, 3), (2, 0)]).unwrap();
        assert_eq!(simple(&mut g, second), want);

        let first = g.shrink(a, &[(0, 2), (1, 3), (1, 4)]).unwrap();
        let second = g.shrink(first, &[(1, 2), (0, 1), (1, 3)]).unwrap();
        let want = g.shrink(a, &[(1, 2), (1, 2), (2, 4)]).unwrap();
        assert_eq!(simple(&mut g, second), want);

        let thin = g.buffer(&[1, 1], F32).unwrap();
        let first = g.expand(thin, &[1, 3]).unwrap();
        let second = g.expand(first, &[2, 3]).unwrap();
        let want = g.expand(thin, &[2, 3]).unwrap();
        assert_eq!(simple(&mut g, second), want);
    }

    #[test]
    fn movement_there_and_back_disappears() {
        let mut g = Graph::new();
        let a = g.buffer(&[2, 3, 4], F32).unwrap();
        let there = g.permute(a, &[1, 2, 0]).unwrap();
        let back = g.permute(there, &[2, 0, 1]).unwrap();
        assert_eq!(simple(&mut g, back), a);
    }

    #[test]
    fn reduce_ignores_axes_of_size_one() {
        let mut g = Graph::new();
        let a = g.buffer(&[1, 3, 1], F32).unwrap();
        let some = g.reduce(ReduceOp::Sum, a, &[0, 1]).unwrap();
        let want = g.reduce(ReduceOp::Sum, a, &[1]).unwrap();
        assert_eq!(simple(&mut g, some), want);
        let none = g.reduce(ReduceOp::Max, a, &[0, 2]).unwrap();
        assert_eq!(simple(&mut g, none), a);
    }

    #[test]
    fn float_zero_rules() {
        // x * 0.0 is nan when x is nan or infinite, and -0.0 + 0.0 is 0.0, not -0.0.
        let mut g = Graph::new();
        let x = input(&mut g, F32);
        let zero = filled(&mut g, Scalar::F32(0.0));
        for op in [Mul, Add] {
            let y = g.binary(op, x, zero).unwrap();
            assert_eq!(simple(&mut g, y), y, "{op:?}");
        }
    }

    #[test]
    fn division_by_zero_is_kept() {
        let mut g = Graph::new();
        let (one, zero) = (g.constant(Scalar::I32(1)), g.constant(Scalar::I32(0)));
        let d = g.binary(IDiv, one, zero).unwrap();
        assert_eq!(simple(&mut g, d), d);
    }

    /// `layer`, a loss on top of it, and the loss's gradients.
    fn training_graph() -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
        let mut g = Graph::new();
        let shapes: [&[usize]; 3] = [&[4, 3], &[3, 5], &[5]];
        let ids = shapes.map(|s| g.buffer(s, F32).unwrap());
        let y = layer(&mut g, ids[0], ids[1], ids[2]).unwrap();
        let squared = g.binary(Mul, y, y).unwrap();
        let loss = g.reduce(ReduceOp::Sum, squared, &[0, 1]).unwrap();
        let mut roots = vec![y, loss];
        roots.extend(grad(&mut g, loss, &ids).unwrap());
        let data = |s: &[usize], salt: usize| {
            let n = s.iter().product();
            let values: Vec<f32> = (0..n).map(|i| ((i * 37 + salt) % 23) as f32 * 0.17 - 1.9).collect();
            HostTensor::f32s(s, &values)
        };
        let inputs = shapes.iter().enumerate().map(|(i, s)| (i as u32, data(s, i * 5))).collect();
        (g, roots, inputs)
    }

    #[test]
    fn values_do_not_change() {
        let (mut g, roots, inputs) = training_graph();
        let before = eval(&g, &roots, &inputs).unwrap();
        let simpler = simplify(&mut g, &roots).unwrap();
        assert!(g.topo(&simpler).len() < g.topo(&roots).len());
        assert_eq!(eval(&g, &simpler, &inputs).unwrap(), before);
    }

    #[test]
    fn runs_until_stable() {
        let (mut g, roots, _) = training_graph();
        let once = simplify(&mut g, &roots).unwrap();
        assert_eq!(simplify(&mut g, &once).unwrap(), once);
    }

    #[test]
    fn long_chains_do_not_overflow_the_stack() {
        let mut g = Graph::new();
        let x = g.buffer(&[1], F32).unwrap();
        let end = (0..50_000).fold(x, |y, _| g.binary(Add, y, x).unwrap());
        assert_eq!(simple(&mut g, end), end);
    }
}
