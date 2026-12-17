//! The primitive graph: what a program computes, before anything decides how.
//!
//! Nodes never change once built, and two identical nodes are stored once. Every builder checks
//! shapes and types immediately, so a mistake is reported where it was made.

use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Exp,
    Log,
    Sin,
    Sqrt,
    Recip,
    Trunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Mul,
    Max,
    /// For f32. Rounds once, which multiplying by `Recip` does not.
    Div,
    /// For integers. Rounds towards 0.
    IDiv,
    Mod,
    Lt,
    Ne,
    And,
    Or,
    Xor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    Prod,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Op {
    /// Memory filled in by the caller. The slot tells two buffers of the same shape apart.
    Buffer {
        slot: u32,
    },
    /// One value, with shape `[]`.
    Const(Scalar),
    /// `0, 1, 2, ...`
    Range,
    Cast,
    /// The same value, but no gradient passes through it.
    Detach,
    Unary(UnaryOp),
    Binary(BinaryOp),
    /// Inputs: condition, value if true, value if false.
    Where,
    /// Reduced axes stay, with size 1.
    Reduce(ReduceOp, Vec<usize>),
    Reshape,
    /// Repeats axes of size 1.
    Expand,
    Permute(Vec<usize>),
    /// `(before, after)` zeros for each axis.
    Pad(Vec<(usize, usize)>),
    /// `(start, end)` to keep for each axis.
    Shrink(Vec<(usize, usize)>),
    /// Keep every k-th element. A negative step starts from the last element.
    Stride(Vec<i64>),
    /// Inputs: data, index.
    Gather {
        axis: usize,
    },
    /// Inputs: target buffer, new value. Its own value is the new value.
    Assign,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Node {
    pub op: Op,
    pub src: Vec<NodeId>,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Debug, Default, Clone)]
pub struct Graph {
    nodes: Vec<Node>,
    ids: HashMap<Node, NodeId>,
    next_slot: u32,
}

fn invalid<T>(message: String) -> Result<T> {
    Err(Error::Invalid(message))
}

impl Graph {
    pub fn new() -> Graph {
        Graph::default()
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn push(&mut self, op: Op, src: Vec<NodeId>, dtype: DType, shape: Vec<usize>) -> Result<NodeId> {
        // Count size-0 axes as 1, so that index arithmetic cannot overflow on them either.
        let bytes = shape.iter().try_fold(dtype.size(), |n, &d| n.checked_mul(d.max(1)));
        if bytes.is_none_or(|b| b > isize::MAX as usize) {
            return invalid(format!("{op:?}: shape {shape:?} is too large"));
        }
        let node = Node { op, src, dtype, shape };
        if let Some(&id) = self.ids.get(&node) {
            return Ok(id);
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node.clone());
        self.ids.insert(node, id);
        Ok(id)
    }

    /// The same operation on other inputs. They must match the old ones in shape and type.
    pub(crate) fn with_inputs(&mut self, id: NodeId, src: Vec<NodeId>) -> Result<NodeId> {
        let old = self.node(id).clone();
        debug_assert!(old.src.len() == src.len());
        debug_assert!(old.src.iter().zip(&src).all(|(&a, &b)| {
            let (a, b) = (self.node(a), self.node(b));
            a.shape == b.shape && a.dtype == b.dtype
        }));
        self.push(old.op, src, old.dtype, old.shape)
    }

    /// A new buffer. Each call returns a different one.
    pub fn buffer(&mut self, shape: &[usize], dtype: DType) -> Result<NodeId> {
        let id = self.push(Op::Buffer { slot: self.next_slot }, vec![], dtype, shape.to_vec())?;
        self.next_slot += 1;
        Ok(id)
    }

    pub fn constant(&mut self, v: Scalar) -> NodeId {
        self.push(Op::Const(v), vec![], v.dtype(), vec![]).expect("a constant always fits in memory")
    }

    pub fn range(&mut self, n: usize, dtype: DType) -> Result<NodeId> {
        let max = match dtype {
            DType::I32 => i32::MAX as usize,
            DType::U32 => u32::MAX as usize,
            DType::I64 => i64::MAX as usize,
            _ => return invalid(format!("Range: needs an integer type, got {}", dtype.name())),
        };
        if n > max {
            return invalid(format!("Range: {n} does not fit in {}", dtype.name()));
        }
        self.push(Op::Range, vec![], dtype, vec![n])
    }

    pub fn cast(&mut self, x: NodeId, to: DType) -> Result<NodeId> {
        let shape = self.node(x).shape.clone();
        self.push(Op::Cast, vec![x], to, shape)
    }

    pub fn detach(&mut self, x: NodeId) -> Result<NodeId> {
        let Node { dtype, shape, .. } = self.node(x).clone();
        self.push(Op::Detach, vec![x], dtype, shape)
    }

    pub fn unary(&mut self, op: UnaryOp, x: NodeId) -> Result<NodeId> {
        let Node { dtype, shape, .. } = self.node(x).clone();
        if dtype != DType::F32 {
            return invalid(format!("{op:?}: needs f32, got {}", dtype.name()));
        }
        self.push(Op::Unary(op), vec![x], dtype, shape)
    }

    /// Both inputs must agree on shape and type. Returns them.
    fn matching(&self, name: &str, a: NodeId, b: NodeId) -> Result<(Vec<usize>, DType)> {
        let (na, nb) = (self.node(a), self.node(b));
        if na.shape != nb.shape {
            return invalid(format!("{name}: shapes {:?} and {:?} differ", na.shape, nb.shape));
        }
        if na.dtype != nb.dtype {
            return invalid(format!("{name}: types {} and {} differ", na.dtype.name(), nb.dtype.name()));
        }
        Ok((na.shape.clone(), na.dtype))
    }

    pub fn binary(&mut self, op: BinaryOp, a: NodeId, b: NodeId) -> Result<NodeId> {
        use BinaryOp::*;
        let (shape, dtype) = self.matching(&format!("{op:?}"), a, b)?;
        let allowed = match op {
            Add | Mul | Max | Lt => dtype != DType::Bool,
            Div => dtype == DType::F32,
            IDiv | Mod => dtype.is_int(),
            And | Or | Xor => dtype != DType::F32,
            Ne => true,
        };
        if !allowed {
            return invalid(format!("{op:?}: does not work on {}", dtype.name()));
        }
        let out = if matches!(op, Lt | Ne) { DType::Bool } else { dtype };
        self.push(Op::Binary(op), vec![a, b], out, shape)
    }

    pub fn where_(&mut self, cond: NodeId, a: NodeId, b: NodeId) -> Result<NodeId> {
        let (shape, dtype) = self.matching("Where", a, b)?;
        let c = self.node(cond);
        if c.dtype != DType::Bool {
            return invalid(format!("Where: the condition must be bool, got {}", c.dtype.name()));
        }
        if c.shape != shape {
            return invalid(format!("Where: shapes {:?} and {shape:?} differ", c.shape));
        }
        self.push(Op::Where, vec![cond, a, b], dtype, shape)
    }

    pub fn reduce(&mut self, op: ReduceOp, x: NodeId, axes: &[usize]) -> Result<NodeId> {
        let Node { dtype, mut shape, .. } = self.node(x).clone();
        let name = format!("Reduce{op:?}");
        if dtype == DType::Bool {
            return invalid(format!("{name}: does not work on bool"));
        }
        let mut axes = axes.to_vec();
        axes.sort_unstable();
        if axes.windows(2).any(|w| w[0] == w[1]) || axes.last().is_some_and(|&a| a >= shape.len()) {
            return invalid(format!("{name}: bad axes {axes:?} for shape {shape:?}"));
        }
        for &a in &axes {
            shape[a] = 1;
        }
        self.push(Op::Reduce(op, axes), vec![x], dtype, shape)
    }

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> Result<NodeId> {
        let n = self.node(x);
        let count = |s: &[usize]| s.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if count(&n.shape) != count(shape) {
            return invalid(format!(
                "Reshape: {:?} and {shape:?} hold different numbers of elements",
                n.shape
            ));
        }
        let dtype = n.dtype;
        self.push(Op::Reshape, vec![x], dtype, shape.to_vec())
    }

    pub fn expand(&mut self, x: NodeId, shape: &[usize]) -> Result<NodeId> {
        let n = self.node(x);
        let fits = n.shape.len() == shape.len() && n.shape.iter().zip(shape).all(|(&a, &b)| a == b || a == 1);
        if !fits {
            return invalid(format!("Expand: cannot stretch {:?} to {shape:?}", n.shape));
        }
        let dtype = n.dtype;
        self.push(Op::Expand, vec![x], dtype, shape.to_vec())
    }

    pub fn permute(&mut self, x: NodeId, order: &[usize]) -> Result<NodeId> {
        let n = self.node(x);
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(0..n.shape.len()) {
            return invalid(format!("Permute: bad order {order:?} for shape {:?}", n.shape));
        }
        let shape = order.iter().map(|&a| n.shape[a]).collect();
        let dtype = n.dtype;
        self.push(Op::Permute(order.to_vec()), vec![x], dtype, shape)
    }

    /// Movement ops take one argument per axis.
    fn one_per_axis(&self, name: &str, x: NodeId, given: usize) -> Result<()> {
        let shape = &self.node(x).shape;
        if shape.len() != given {
            return invalid(format!("{name}: got {given} arguments for shape {shape:?}"));
        }
        Ok(())
    }

    pub fn pad(&mut self, x: NodeId, pads: &[(usize, usize)]) -> Result<NodeId> {
        self.one_per_axis("Pad", x, pads.len())?;
        let n = self.node(x);
        let shape: Option<Vec<usize>> =
            n.shape.iter().zip(pads).map(|(&d, &(lo, hi))| d.checked_add(lo)?.checked_add(hi)).collect();
        let Some(shape) = shape else {
            return invalid(format!("Pad: {pads:?} is too large for shape {:?}", n.shape));
        };
        let dtype = n.dtype;
        self.push(Op::Pad(pads.to_vec()), vec![x], dtype, shape)
    }

    pub fn shrink(&mut self, x: NodeId, ranges: &[(usize, usize)]) -> Result<NodeId> {
        self.one_per_axis("Shrink", x, ranges.len())?;
        let n = self.node(x);
        if n.shape.iter().zip(ranges).any(|(&d, &(start, end))| start > end || end > d) {
            return invalid(format!("Shrink: bad ranges {ranges:?} for shape {:?}", n.shape));
        }
        let shape = ranges.iter().map(|&(start, end)| end - start).collect();
        let dtype = n.dtype;
        self.push(Op::Shrink(ranges.to_vec()), vec![x], dtype, shape)
    }

    pub fn stride(&mut self, x: NodeId, steps: &[i64]) -> Result<NodeId> {
        self.one_per_axis("Stride", x, steps.len())?;
        let n = self.node(x);
        if steps.contains(&0) {
            return invalid(format!("Stride: steps {steps:?} contain 0"));
        }
        let shape = n.shape.iter().zip(steps).map(|(&d, &k)| d.div_ceil(k.unsigned_abs() as usize)).collect();
        let dtype = n.dtype;
        self.push(Op::Stride(steps.to_vec()), vec![x], dtype, shape)
    }

    /// Picks entries of `data` along `axis`. The index shape replaces that axis.
    pub fn gather(&mut self, data: NodeId, axis: usize, index: NodeId) -> Result<NodeId> {
        let (d, i) = (self.node(data), self.node(index));
        if !matches!(i.dtype, DType::I32 | DType::I64) {
            return invalid(format!("Gather: the index must be i32 or i64, got {}", i.dtype.name()));
        }
        if axis >= d.shape.len() {
            return invalid(format!("Gather: axis {axis} is out of range for shape {:?}", d.shape));
        }
        let shape = [&d.shape[..axis], &i.shape[..], &d.shape[axis + 1..]].concat();
        let dtype = d.dtype;
        self.push(Op::Gather { axis }, vec![data, index], dtype, shape)
    }

    pub fn assign(&mut self, target: NodeId, value: NodeId) -> Result<NodeId> {
        if !matches!(self.node(target).op, Op::Buffer { .. }) {
            return invalid(format!("Assign: the target must be a buffer, got {:?}", self.node(target).op));
        }
        let (shape, dtype) = self.matching("Assign", target, value)?;
        self.push(Op::Assign, vec![target, value], dtype, shape)
    }

    /// `v` repeated to fill `shape`.
    pub fn full(&mut self, v: Scalar, shape: &[usize]) -> Result<NodeId> {
        let c = self.constant(v);
        let c = self.reshape(c, &vec![1; shape.len()])?;
        self.expand(c, shape)
    }

    /// Every node the roots depend on, inputs first. A node can only use nodes built before it, so
    /// the order they were built in is already a valid order to run them.
    pub fn topo(&self, roots: &[NodeId]) -> Vec<NodeId> {
        let mut needed = vec![false; self.nodes.len()];
        let mut stack = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !std::mem::replace(&mut needed[id.0 as usize], true) {
                stack.extend(&self.node(id).src);
            }
        }
        (0..self.nodes.len() as u32).map(NodeId).filter(|id| needed[id.0 as usize]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType::*;
    use crate::error::Error;
    use crate::testing::{layer, matmul};
    use BinaryOp::*;
    use ReduceOp::Sum;

    fn shape(g: &Graph, n: NodeId) -> Vec<usize> {
        g.node(n).shape.clone()
    }

    #[test]
    fn same_node_is_stored_once() {
        let mut g = Graph::new();
        let a = g.buffer(&[2], F32).unwrap();
        assert_eq!(g.binary(Add, a, a).unwrap(), g.binary(Add, a, a).unwrap());
        assert_ne!(g.buffer(&[2], F32).unwrap(), a);
    }

    #[test]
    fn constants_differ_by_bits() {
        let mut g = Graph::new();
        let zero = g.constant(Scalar::F32(0.0));
        assert_ne!(zero, g.constant(Scalar::F32(-0.0)));
        assert_eq!(zero, g.constant(Scalar::F32(0.0)));
        assert_eq!(g.constant(Scalar::F32(f32::NAN)), g.constant(Scalar::F32(f32::NAN)));
        assert_ne!(zero, g.constant(Scalar::I32(0)));
    }

    #[test]
    fn mismatch_names_op_and_both_shapes() {
        let mut g = Graph::new();
        let a = g.buffer(&[2, 3], F32).unwrap();
        let b = g.buffer(&[3, 2], F32).unwrap();
        let Err(Error::Invalid(m)) = g.binary(Add, a, b) else { panic!() };
        assert!(m.contains("Add") && m.contains("[2, 3]") && m.contains("[3, 2]"), "{m}");
    }

    #[test]
    fn output_shapes() {
        let mut g = Graph::new();
        let a = g.buffer(&[5, 4], F32).unwrap();
        let ix = g.buffer(&[2, 3], I64).unwrap();
        let n = g.reduce(Sum, a, &[0]).unwrap();
        assert_eq!(shape(&g, n), [1, 4]);
        let n = g.stride(a, &[-2, 3]).unwrap();
        assert_eq!(shape(&g, n), [3, 2]);
        let n = g.pad(a, &[(1, 2), (0, 0)]).unwrap();
        assert_eq!(shape(&g, n), [8, 4]);
        let n = g.shrink(a, &[(1, 3), (0, 4)]).unwrap();
        assert_eq!(shape(&g, n), [2, 4]);
        let n = g.gather(a, 1, ix).unwrap();
        assert_eq!(shape(&g, n), [5, 2, 3]);
        let n = g.permute(a, &[1, 0]).unwrap();
        assert_eq!(shape(&g, n), [4, 5]);
        let n = g.full(Scalar::F32(2.0), &[3, 4]).unwrap();
        assert_eq!(shape(&g, n), [3, 4]);
    }

    #[test]
    fn result_types() {
        let mut g = Graph::new();
        let a = g.buffer(&[2], F32).unwrap();
        let lt = g.binary(Lt, a, a).unwrap();
        assert_eq!(g.node(lt).dtype, Bool);
        let ne = g.binary(Ne, lt, lt).unwrap();
        assert_eq!(g.node(ne).dtype, Bool);
        let w = g.where_(lt, a, a).unwrap();
        assert_eq!(g.node(w).dtype, F32);
        let c = g.cast(a, I64).unwrap();
        assert_eq!(g.node(c).dtype, I64);
    }

    #[test]
    fn example_graphs_have_the_right_shapes() {
        let mut g = Graph::new();
        let x = g.buffer(&[7, 3], F32).unwrap();
        let w = g.buffer(&[3, 5], F32).unwrap();
        let b = g.buffer(&[5], F32).unwrap();
        let m = matmul(&mut g, x, w).unwrap();
        assert_eq!(shape(&g, m), [7, 5]);
        let y = layer(&mut g, x, w, b).unwrap();
        assert_eq!(shape(&g, y), [7, 5]);
        assert!(matches!(matmul(&mut g, x, x), Err(Error::Invalid(_))));
    }

    #[test]
    fn topo_puts_inputs_first() {
        let mut g = Graph::new();
        let a = g.buffer(&[2], F32).unwrap();
        let _unused = g.buffer(&[2], F32).unwrap();
        let b = g.binary(Add, a, a).unwrap();
        let c = g.binary(Mul, b, a).unwrap();
        assert_eq!(g.topo(&[c, b]), [a, b, c]);
    }

    #[test]
    fn bad_inputs_are_rejected() {
        let mut g = Graph::new();
        let f = g.buffer(&[5, 4], F32).unwrap();
        let i = g.buffer(&[5, 4], I32).unwrap();
        let b = g.buffer(&[5, 4], Bool).unwrap();
        let results = [
            ("add mixed types", g.binary(Add, f, i)),
            ("add bool", g.binary(Add, b, b)),
            ("idiv f32", g.binary(IDiv, f, f)),
            ("div i32", g.binary(Div, i, i)),
            ("and f32", g.binary(And, f, f)),
            ("exp i32", g.unary(UnaryOp::Exp, i)),
            ("where on f32 condition", g.where_(f, f, f)),
            ("range f32", g.range(3, F32)),
            ("reduce bool", g.reduce(Sum, b, &[0])),
            ("reshape", g.reshape(f, &[3, 7])),
            ("expand", g.expand(f, &[5, 8])),
            ("expand rank", g.expand(f, &[1, 5, 4])),
            ("permute", g.permute(f, &[0, 0])),
            ("repeated axis", g.reduce(Sum, f, &[1, 1])),
            ("axis out of range", g.reduce(Sum, f, &[2])),
            ("shrink backwards", g.shrink(f, &[(3, 2), (0, 4)])),
            ("shrink too far", g.shrink(f, &[(0, 6), (0, 4)])),
            ("pad rank", g.pad(f, &[(0, 0)])),
            ("pad overflow", g.pad(f, &[(usize::MAX, 1), (0, 0)])),
            ("stride 0", g.stride(f, &[0, 1])),
            ("gather index type", g.gather(f, 0, f)),
            ("gather axis", g.gather(f, 2, i)),
            ("assign to non-buffer", {
                let s = g.binary(Add, f, f).unwrap();
                g.assign(s, f)
            }),
            ("assign wrong type", g.assign(f, i)),
            ("too many elements", g.buffer(&[usize::MAX, 2], F32)),
            ("too many bytes", g.buffer(&[usize::MAX / 2], F32)),
        ];
        for (what, r) in results {
            assert!(matches!(r, Err(Error::Invalid(_))), "{what}: {r:?}");
        }
    }
}
