//! Lowering: turning a kernel into loops.
//!
//! A kernel becomes one loop per output axis, an optional inner loop for its reduce, and a single
//! expression for the value to store. Movement ops disappear here: they only change the index that
//! each load uses.

use crate::dtype::{DType, Scalar};
use crate::graph::{BinaryOp, Graph, NodeId, Op, ReduceOp, UnaryOp};
use crate::index::{flatten, through_movement, Idx, InRange};
use crate::matmul::Matmul;
use crate::scalar_ops::reduce_start;
use crate::schedule::{value_of, KernelSpec};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Shared, so that a value used twice is only computed once.
pub type ExprRef = Rc<Expr>;

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Const(Scalar),
    /// The index itself, as a value.
    Index(Idx, DType),
    /// `buf` is a position in `LoopNest::bufs`.
    Load {
        buf: usize,
        dtype: DType,
        at: Idx,
    },
    Cast(DType, ExprRef),
    Unary(UnaryOp, ExprRef),
    Binary(BinaryOp, ExprRef, ExprRef),
    Where(ExprRef, ExprRef, ExprRef),
    /// `value` if every check holds, otherwise zero. `value` must not be computed otherwise, because
    /// its loads would be out of range.
    Gate {
        valid: Vec<InRange>,
        value: ExprRef,
    },
    /// Checks that `index` is in `0..size`, then uses it as variable `var` inside `value`.
    Gather {
        var: u32,
        size: usize,
        index: ExprRef,
        value: ExprRef,
    },
    /// The result of the kernel's reduce.
    Acc(DType),
}

impl Expr {
    pub fn dtype(&self) -> DType {
        match self {
            Expr::Const(v) => v.dtype(),
            Expr::Index(_, dtype) | Expr::Load { dtype, .. } | Expr::Cast(dtype, _) | Expr::Acc(dtype) => {
                *dtype
            }
            Expr::Unary(..) => DType::F32,
            Expr::Binary(BinaryOp::Lt | BinaryOp::Ne, ..) => DType::Bool,
            Expr::Binary(_, a, _) | Expr::Where(_, a, _) => a.dtype(),
            Expr::Gate { value, .. } | Expr::Gather { value, .. } => value.dtype(),
        }
    }

    fn children(&self) -> Vec<&ExprRef> {
        match self {
            Expr::Const(_) | Expr::Index(..) | Expr::Load { .. } | Expr::Acc(_) => vec![],
            Expr::Cast(_, a) | Expr::Unary(_, a) | Expr::Gate { value: a, .. } => vec![a],
            Expr::Binary(_, a, b) | Expr::Gather { index: a, value: b, .. } => vec![a, b],
            Expr::Where(a, b, c) => vec![a, b, c],
        }
    }
}

/// Every distinct expression needed for `roots`, shared ones once.
pub fn expressions<'a>(roots: impl IntoIterator<Item = &'a ExprRef>) -> Vec<&'a ExprRef> {
    let mut stack: Vec<_> = roots.into_iter().collect();
    let (mut seen, mut out) = (HashSet::new(), vec![]);
    while let Some(e) = stack.pop() {
        if seen.insert(Rc::as_ptr(e)) {
            out.push(e);
            stack.extend(e.children());
        }
    }
    out
}

/// `for v{id} in 0..size`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopVar {
    pub id: u32,
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReduceNest {
    pub op: ReduceOp,
    pub start: Scalar,
    /// Run one after another, all adding to the same running totals.
    pub passes: Vec<ReducePass>,
}

/// Adds `value` to the running total at each position of `loops`.
///
/// `lanes` is one more small loop inside the block, whose positions each have their own total. These
/// are added together once every pass is done. A pass without lanes adds to the first one.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducePass {
    pub loops: Vec<LoopVar>,
    pub lanes: Option<LoopVar>,
    pub value: ExprRef,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NestBuf {
    /// Position in the program's list of buffers.
    pub slot: usize,
    pub dtype: DType,
}

/// For each position of `loops`: run the reduce if there is one, then store `value` at `store_at`.
///
/// `block` holds small loops of fixed size that split this further. They run inside the reduce, with a
/// running total for each position, and again around the store. So a block of outputs is computed in
/// one go, which clang turns into vector instructions.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopNest {
    pub name: String,
    /// The first is the output. It is never also an input.
    pub bufs: Vec<NestBuf>,
    pub loops: Vec<LoopVar>,
    pub block: Vec<LoopVar>,
    pub reduce: Option<ReduceNest>,
    pub store_at: Idx,
    pub value: ExprRef,
    /// How many GPU threads share the first loop of the reduce. Each adds up its own part. 1 means that
    /// nothing is shared.
    pub team: usize,
    /// Set by a device that runs this kernel as a matrix multiplication on its matrix units.
    pub matmul: Option<Matmul>,
    /// The first number that no variable uses yet.
    pub next_var: u32,
}

impl LoopNest {
    /// Roughly how many operations this takes, counting everything that is computed or read.
    pub fn work(&self) -> usize {
        self.count(&|value| expressions([value]).len(), 0)
    }

    /// How many additions and multiplications this takes. Each step of a reduce is one.
    pub fn flops(&self) -> usize {
        let arithmetic = |e: &&ExprRef| matches!(***e, Expr::Binary(BinaryOp::Add | BinaryOp::Mul, ..));
        self.count(&|value| expressions([value]).into_iter().filter(arithmetic).count(), 1)
    }

    /// Adds up `once` for every time a value is computed, plus `step` for each step of the reduce.
    fn count(&self, once: &dyn Fn(&ExprRef) -> usize, step: usize) -> usize {
        let turns = |loops: &[LoopVar]| loops.iter().fold(1, |n: usize, l| n.saturating_mul(l.size));
        let reduce = self.reduce.iter().flat_map(|r| &r.passes).map(|pass| {
            turns(&pass.loops)
                .saturating_mul(turns(pass.lanes.as_slice()))
                .saturating_mul(once(&pass.value) + step)
        });
        let each = reduce.fold(once(&self.value), usize::saturating_add);
        turns(&self.loops).saturating_mul(turns(&self.block)).saturating_mul(each)
    }
}

/// `output` is the slot to write to, and `slot_of` gives the slot of each input.
pub fn lower(
    g: &Graph,
    k: &KernelSpec,
    name: &str,
    output: usize,
    slot_of: &dyn Fn(NodeId) -> usize,
) -> LoopNest {
    let root = g.node(k.root);
    let mut bufs = vec![NestBuf { slot: output, dtype: root.dtype }];
    bufs.extend(k.inputs.iter().map(|&i| NestBuf { slot: slot_of(i), dtype: g.node(i).dtype }));
    let mut state = Lowering { g, k, next_var: 0, reduce: None, done: HashMap::new() };
    let (loops, at) = state.new_loops(&root.shape);
    let value = state.expr(k.root, at.clone());
    LoopNest {
        name: name.to_string(),
        bufs,
        loops,
        block: vec![],
        reduce: state.reduce,
        store_at: flatten(&root.shape, &at),
        value,
        team: 1,
        matmul: None,
        next_var: state.next_var,
    }
}

struct Lowering<'a> {
    g: &'a Graph,
    k: &'a KernelSpec,
    next_var: u32,
    reduce: Option<ReduceNest>,
    /// Expressions already built. One node read at two different indices is two expressions.
    done: HashMap<(NodeId, Vec<Idx>), ExprRef>,
}

impl Lowering<'_> {
    fn new_var(&mut self, size: usize) -> (u32, Idx) {
        let id = self.next_var;
        self.next_var += 1;
        (id, Idx::var(id, size))
    }

    /// One variable per axis. Axes of size 1 need no loop.
    fn new_loops(&mut self, shape: &[usize]) -> (Vec<LoopVar>, Vec<Idx>) {
        let (mut loops, mut at) = (vec![], vec![]);
        for &size in shape {
            let (id, idx) = self.new_var(size);
            at.push(idx);
            if size != 1 {
                loops.push(LoopVar { id, size });
            }
        }
        (loops, at)
    }

    /// The value of element `at` of a node.
    fn expr(&mut self, id: NodeId, at: Vec<Idx>) -> ExprRef {
        let id = value_of(self.g, id);
        let key = (id, at);
        if let Some(found) = self.done.get(&key) {
            return found.clone();
        }
        let built = self.build(id, &key.1);
        self.done.insert(key, built.clone());
        built
    }

    fn build(&mut self, id: NodeId, at: &[Idx]) -> ExprRef {
        let g = self.g;
        let n = g.node(id);
        if let Some(i) = self.k.inputs.iter().position(|&input| input == id) {
            // The output comes first in the list of buffers.
            return Rc::new(Expr::Load { buf: i + 1, dtype: n.dtype, at: flatten(&n.shape, at) });
        }
        let mut same = |i: usize| self.expr(n.src[i], at.to_vec());
        Rc::new(match &n.op {
            Op::Buffer { .. } | Op::Assign => {
                unreachable!("buffers are inputs, and assigns are looked through")
            }
            Op::Detach => unreachable!("the simplifier removes it"),
            Op::Const(v) => Expr::Const(*v),
            Op::Range => Expr::Index(at[0].clone(), n.dtype),
            Op::Cast => Expr::Cast(n.dtype, same(0)),
            Op::Unary(op) => Expr::Unary(*op, same(0)),
            Op::Binary(op) => Expr::Binary(*op, same(0), same(1)),
            Op::Where => Expr::Where(same(0), same(1), same(2)),
            Op::Reduce(op, axes) => {
                assert!(self.reduce.is_none(), "a kernel has one reduce, read at one index");
                let input = &g.node(n.src[0]).shape;
                let sizes: Vec<usize> = axes.iter().map(|&a| input[a]).collect();
                let (loops, vars) = self.new_loops(&sizes);
                let mut inner = at.to_vec();
                for (&axis, var) in axes.iter().zip(vars) {
                    inner[axis] = var;
                }
                let value = self.expr(n.src[0], inner);
                let start = reduce_start(*op, n.dtype, sizes.contains(&0));
                self.reduce = Some(ReduceNest {
                    op: *op,
                    start,
                    passes: vec![ReducePass { loops, lanes: None, value }],
                });
                Expr::Acc(n.dtype)
            }
            Op::Gather { axis } => {
                let (data, index) = (g.node(n.src[0]), g.node(n.src[1]));
                let end = axis + index.shape.len();
                let index = self.expr(n.src[1], at[*axis..end].to_vec());
                let size = data.shape[*axis];
                let (var, picked) = self.new_var(size);
                let inner = [&at[..*axis], &[picked], &at[end..]].concat();
                Expr::Gather { var, size, index, value: self.expr(n.src[0], inner) }
            }
            Op::Reshape | Op::Expand | Op::Permute(_) | Op::Pad(_) | Op::Shrink(_) | Op::Stride(_) => {
                let view = through_movement(&n.op, &g.node(n.src[0]).shape, &n.shape, at);
                let value = self.expr(n.src[0], view.idx);
                if view.valid.is_empty() {
                    return value;
                }
                Expr::Gate { valid: view.valid, value }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad;
    use crate::index::Atom;
    use crate::schedule::schedule;
    use crate::simplify::simplify;
    use crate::testing::layer;

    /// Schedules and lowers. Each node's slot is simply its number.
    fn lower_all(g: &Graph, targets: &[NodeId]) -> Vec<LoopNest> {
        let s = schedule(g, targets, true).unwrap();
        let slot = |n: NodeId| n.0 as usize;
        s.kernels.iter().map(|k| lower(g, k, "k", slot(k.root), &slot)).collect()
    }

    fn lower_one(g: &Graph, target: NodeId) -> LoopNest {
        let mut all = lower_all(g, &[target]);
        assert_eq!(all.len(), 1);
        all.remove(0)
    }

    /// Every distinct expression in a kernel.
    fn expressions(nest: &LoopNest) -> Vec<&ExprRef> {
        let passes = nest.reduce.iter().flat_map(|r| &r.passes);
        super::expressions(passes.map(|p| &p.value).chain([&nest.value]))
    }

    /// `(slot, index)` of every load, sorted.
    fn loads(nest: &LoopNest) -> Vec<(usize, String)> {
        let mut out: Vec<_> = expressions(nest)
            .into_iter()
            .filter_map(|e| match &**e {
                Expr::Load { buf, at, .. } => Some((nest.bufs[*buf].slot, at.to_string())),
                _ => None,
            })
            .collect();
        out.sort();
        out
    }

    fn sizes(loops: &[LoopVar]) -> Vec<(u32, usize)> {
        loops.iter().map(|l| (l.id, l.size)).collect()
    }

    fn mnist_layer(g: &mut Graph) -> ([NodeId; 3], NodeId) {
        let shapes: [&[usize]; 3] = [&[1024, 784], &[784, 256], &[256]];
        let ids = shapes.map(|s| g.buffer(s, DType::F32).unwrap());
        let y = layer(g, ids[0], ids[1], ids[2]).unwrap();
        (ids, y)
    }

    #[test]
    fn layer_loads_plain_indices() {
        let mut g = Graph::new();
        let (_, y) = mnist_layer(&mut g);
        let nest = lower_one(&g, y);
        assert_eq!(sizes(&nest.loops), [(0, 1024), (1, 256)]);
        assert_eq!(nest.store_at.to_string(), "256*v0 + v1");
        assert_eq!(nest.bufs[0].slot, y.0 as usize);
        let reduce = nest.reduce.as_ref().unwrap();
        assert_eq!(sizes(&reduce.passes[0].loops), [(2, 784)]);
        assert_eq!((reduce.op, reduce.start), (ReduceOp::Sum, Scalar::F32(-0.0)));
        let want = [(0, "784*v0 + v2"), (1, "v1 + 256*v2"), (2, "v1")].map(|(s, at)| (s, at.to_string()));
        assert_eq!(loads(&nest), want);
    }

    fn divides(e: &Idx) -> bool {
        e.terms.iter().any(|(atom, _)| match atom {
            Atom::Var { .. } => false,
            Atom::Div(..) | Atom::Mod(..) => true,
            Atom::Assume { inner, .. } => divides(inner),
        })
    }

    #[test]
    fn transposed_weights_need_no_division() {
        let mut g = Graph::new();
        let (ids, y) = mnist_layer(&mut g);
        let loss = g.reduce(ReduceOp::Sum, y, &[0, 1]).unwrap();
        let grads = grad(&mut g, loss, &ids).unwrap();
        let grads = simplify(&mut g, &grads).unwrap();
        let nests = lower_all(&g, &grads);
        assert!(nests.len() >= 3);
        for nest in &nests {
            for e in expressions(nest) {
                assert!(!matches!(&**e, Expr::Load { at, .. } if divides(at)), "{e:?}");
            }
        }
    }

    #[test]
    fn shared_nodes_stay_shared() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let y = (0..40).fold(x, |x, _| g.binary(BinaryOp::Add, x, x).unwrap());
        assert_eq!(expressions(&lower_one(&g, y)).len(), 41);
    }

    #[test]
    fn a_value_reached_through_a_reshape_is_still_shared() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let e = g.unary(UnaryOp::Exp, x).unwrap();
        let there = g.reshape(e, &[2, 2]).unwrap();
        let back = g.reshape(there, &[4]).unwrap();
        let sum = g.binary(BinaryOp::Add, e, back).unwrap();
        // One load, one exp, one add.
        let k = KernelSpec { root: sum, reduce: None, inputs: vec![x] };
        assert_eq!(expressions(&lower(&g, &k, "k", 0, &|_| 1)).len(), 3);
    }

    #[test]
    fn pad_becomes_gate() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let y = g.pad(x, &[(1, 2)]).unwrap();
        let nest = lower_one(&g, y);
        let Expr::Gate { valid, value } = &*nest.value else { panic!("{:?}", nest.value) };
        let checks: Vec<_> = valid.iter().map(|r| (r.idx.to_string(), r.lo, r.hi)).collect();
        assert_eq!(checks, [("v0 - 1".to_string(), 0, 4)]);
        assert!(matches!(&**value, Expr::Load { .. }));
        assert_eq!(loads(&nest), [(0, "v0 - 1".to_string())]);
    }

    #[test]
    fn pad_that_is_shrunk_away_has_no_gate() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let y = g.pad(x, &[(1, 2)]).unwrap();
        let y = g.shrink(y, &[(1, 5)]).unwrap();
        let nest = lower_one(&g, y);
        assert!(matches!(&*nest.value, Expr::Load { .. }), "{:?}", nest.value);
        assert_eq!(loads(&nest), [(0, "v0".to_string())]);
    }

    #[test]
    fn axes_of_size_one_get_no_loop() {
        let mut g = Graph::new();
        let x = g.buffer(&[5, 1, 3, 1], DType::I32).unwrap();
        let y = g.reduce(ReduceOp::Max, x, &[2, 3]).unwrap();
        let nest = lower_one(&g, y);
        assert_eq!(sizes(&nest.loops), [(0, 5)]);
        let reduce = nest.reduce.as_ref().unwrap();
        assert_eq!(sizes(&reduce.passes[0].loops), [(4, 3)]);
        assert_eq!(reduce.start, Scalar::I32(i32::MIN));
        assert!(matches!(*nest.value, Expr::Acc(DType::I32)));
        assert_eq!(loads(&nest), [(0, "3*v0 + v4".to_string())]);
    }

    #[test]
    fn an_empty_sum_starts_from_plain_zero() {
        let mut g = Graph::new();
        let x = g.buffer(&[0, 3], DType::F32).unwrap();
        let y = g.reduce(ReduceOp::Sum, x, &[0]).unwrap();
        assert_eq!(lower_one(&g, y).reduce.unwrap().start, Scalar::F32(0.0));
    }

    #[test]
    fn gather_names_its_index() {
        let mut g = Graph::new();
        let x = g.buffer(&[5, 3], DType::F32).unwrap();
        let i = g.buffer(&[2], DType::I64).unwrap();
        let y = g.gather(x, 0, i).unwrap();
        let nest = lower_one(&g, y);
        let Expr::Gather { var, size, index, value } = &*nest.value else { panic!("{:?}", nest.value) };
        assert_eq!((*var, *size), (2, 5));
        assert_eq!((index.dtype(), value.dtype(), nest.value.dtype()), (DType::I64, DType::F32, DType::F32));
        assert_eq!(loads(&nest), [(0, "v1 + 3*v2".to_string()), (1, "v0".to_string())]);
    }

    #[test]
    fn copying_a_buffer_reads_one_slot_and_writes_another() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let s = schedule(&g, &[x], true).unwrap();
        let nest = lower(&g, &s.kernels[0], "copy", 9, &|n| n.0 as usize);
        assert_eq!(nest.bufs.iter().map(|b| b.slot).collect::<Vec<_>>(), [9, 0]);
        assert_eq!(loads(&nest), [(0, "v0".to_string())]);
    }

    #[test]
    fn result_types() {
        let mut g = Graph::new();
        let r = g.range(4, DType::I32).unwrap();
        let less = g.binary(BinaryOp::Lt, r, r).unwrap();
        let nest = lower_one(&g, less);
        assert_eq!(nest.value.dtype(), DType::Bool);
        assert_eq!(nest.bufs[0].dtype, DType::Bool);
        let Expr::Binary(_, a, _) = &*nest.value else { panic!() };
        assert!(matches!(&**a, Expr::Index(at, DType::I32) if at.to_string() == "v0"));
    }
}
