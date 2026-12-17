//! Example graphs shared by the tests. Not part of the public API.

use crate::autograd::grad;
use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{BinaryOp, Graph, Node, NodeId, Op, ReduceOp, UnaryOp};
use crate::interp::{eval, HostTensor};
use std::collections::{HashMap, HashSet};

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

/// A small random number generator, so that tests need no extra packages and always repeat exactly.
pub struct Rng(pub u64);

impl Rng {
    /// A number in `0..below`. The seed must not be 0.
    pub fn next(&mut self, below: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 16) % below as u64) as usize
    }
}

/// The largest tensor a random graph may contain.
const MAX_ELEMENTS: usize = 2000;

/// A random valid program with its inputs. It should always run without an error: divisors are never
/// zero, and `Gather` indices are always in range. Same seed, same graph.
pub fn random_graph(rng: &mut Rng) -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
    build(rng, true)
}

/// What `random_graph` made from a seed before there was a `Div`. Some of those seeds once found a bug.
pub fn random_graph_without_div(rng: &mut Rng) -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
    build(rng, false)
}

fn build(rng: &mut Rng, div: bool) -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
    let mut b = Builder { g: Graph::new(), rng, div };
    let mut pool = vec![];
    let mut inputs = HashMap::new();
    for slot in 0..b.rng.next(3) as u32 + 2 {
        // Half of the inputs are floats.
        let dtype = if b.rng.next(2) == 0 { DType::F32 } else { b.any_type() };
        let shape = b.shape(4);
        let data = (0..shape.iter().product()).map(|_| b.value(dtype)).collect();
        pool.push(b.g.buffer(&shape, dtype).expect("small shapes are valid"));
        inputs.insert(slot, HostTensor { dtype, shape, data });
    }
    let wanted = pool.len() + b.rng.next(21) + 5;
    while pool.len() < wanted {
        // `None` means that the op picked does not fit here, so try another.
        if let Some(node) = b.op(&pool).expect("the builder only makes valid graphs") {
            pool.push(node);
        }
    }
    let count = b.rng.next(3) + 1;
    let mut targets: Vec<NodeId> = (0..count).map(|_| b.recent(&pool)).collect();
    if b.rng.next(4) == 0 {
        // Overwrite the first input, which other nodes may still read.
        let value = targets[0];
        let like = b.g.node(pool[0]).clone();
        let value = b.fit(value, &like.shape, like.dtype).expect("any tensor can be made to fit");
        targets.push(b.g.assign(pool[0], value).expect("shape and type match"));
    }
    (b.g, targets, inputs)
}

struct Builder<'a> {
    g: Graph,
    rng: &'a mut Rng,
    div: bool,
}

impl Builder<'_> {
    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.rng.next(from.len())]
    }

    /// Any node, but usually one of the newest, so that chains grow long.
    fn recent(&mut self, pool: &[NodeId]) -> NodeId {
        let from = if self.rng.next(3) == 0 { 0 } else { pool.len().saturating_sub(4) };
        self.pick(&pool[from..])
    }

    fn any_type(&mut self) -> DType {
        self.pick(&DType::ALL)
    }

    fn shape(&mut self, max_rank: usize) -> Vec<usize> {
        (0..self.rng.next(max_rank + 1)).map(|_| self.rng.next(5) + 1).collect()
    }

    fn value(&mut self, dtype: DType) -> Scalar {
        match dtype {
            DType::F32 => Scalar::F32(self.pick(&[
                0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.0, 0.1, 7.3, 1e-3, -1e-30, 1e-40, 1e20, -1e20, 3e9,
            ])),
            DType::I32 => Scalar::I32(self.pick(&[0, 1, -1, 2, 5, -7, 100, i32::MAX, i32::MIN])),
            DType::U32 => Scalar::U32(self.pick(&[0, 1, 2, 5, 7, 100, u32::MAX])),
            DType::I64 => Scalar::I64(self.pick(&[0, 1, -1, 2, 5, -7, 1 << 33, i64::MAX, i64::MIN])),
            DType::Bool => Scalar::Bool(self.pick(&[false, true])),
        }
    }

    fn cast(&mut self, x: NodeId, to: DType) -> Result<NodeId> {
        if self.g.node(x).dtype == to {
            return Ok(x);
        }
        self.g.cast(x, to)
    }

    /// Turns any tensor into one of this shape and type, repeating or dropping elements.
    fn fit(&mut self, x: NodeId, shape: &[usize], dtype: DType) -> Result<NodeId> {
        let x = self.cast(x, dtype)?;
        let have = self.g.node(x).shape.clone();
        if have == shape {
            return Ok(x);
        }
        if have.len() == shape.len() && have.iter().zip(shape).all(|(&a, &b)| a == b || a == 1) {
            return self.g.expand(x, shape);
        }
        let (n, want): (usize, usize) = (have.iter().product(), shape.iter().product());
        let copies = want.div_ceil(n);
        let x = self.g.reshape(x, &[1, n])?;
        let x = self.g.expand(x, &[copies, n])?;
        let x = self.g.reshape(x, &[copies * n])?;
        let x = self.g.shrink(x, &[(0, want)])?;
        self.g.reshape(x, shape)
    }

    /// `v` in the shape of `x`.
    fn filled(&mut self, v: Scalar, x: NodeId) -> Result<NodeId> {
        let shape = self.g.node(x).shape.clone();
        self.g.full(v, &shape)
    }

    /// A random op on random nodes, or `None` if its result would be too large.
    fn op(&mut self, pool: &[NodeId]) -> Result<Option<NodeId>> {
        use BinaryOp::*;
        let x = self.recent(pool);
        let Node { shape, dtype, .. } = self.g.node(x).clone();
        let rank = shape.len();
        let small = |shape: &[usize]| shape.len() <= 4 && shape.iter().product::<usize>() <= MAX_ELEMENTS;
        let ints = [DType::I32, DType::U32, DType::I64];
        let numbers = [DType::F32, DType::F32, DType::I32, DType::U32, DType::I64];

        Ok(Some(match self.rng.next(22) {
            0..=2 => {
                use UnaryOp::*;
                let op = self.pick(&[Exp, Log, Sin, Sqrt, Recip, Trunc]);
                let x = self.cast(x, DType::F32)?;
                self.g.unary(op, x)?
            }
            3..=8 => {
                let op = if self.div {
                    self.pick(&[Add, Add, Mul, Mul, Max, Div, IDiv, Mod, Lt, Ne, And, Or, Xor])
                } else {
                    self.pick(&[Add, Add, Mul, Mul, Max, IDiv, Mod, Lt, Ne, And, Or, Xor])
                };
                // Keep the type if the op allows it, so that casts do not dominate.
                let (allowed, other) = match op {
                    Add | Mul | Max | Lt => (dtype != DType::Bool, self.pick(&numbers)),
                    Div => (dtype == DType::F32, DType::F32),
                    IDiv | Mod => (dtype.is_int(), self.pick(&ints)),
                    And | Or | Xor => (dtype != DType::F32, self.pick(&ints)),
                    Ne => (true, dtype),
                };
                let dtype = if allowed { dtype } else { other };
                let x = self.cast(x, dtype)?;
                let y = self.recent(pool);
                let mut y = self.fit(y, &shape, dtype)?;
                if matches!(op, IDiv | Mod) {
                    let (zero, one) =
                        (self.filled(Scalar::zero(dtype), y)?, self.filled(Scalar::one(dtype), y)?);
                    let nonzero = self.g.binary(Ne, y, zero)?;
                    y = self.g.where_(nonzero, y, one)?;
                }
                self.g.binary(op, x, y)?
            }
            9 => {
                let (cond, y) = (self.recent(pool), self.recent(pool));
                let cond = self.fit(cond, &shape, DType::Bool)?;
                let y = self.fit(y, &shape, dtype)?;
                self.g.where_(cond, x, y)?
            }
            10 | 11 => {
                let op = self.pick(&[ReduceOp::Sum, ReduceOp::Sum, ReduceOp::Max, ReduceOp::Prod]);
                let axes: Vec<usize> = (0..rank).filter(|_| self.rng.next(2) == 0).collect();
                let x = if dtype == DType::Bool { self.g.cast(x, DType::I32)? } else { x };
                self.g.reduce(op, x, &axes)?
            }
            12 => {
                let mut left: usize = shape.iter().product();
                let mut new = vec![];
                for _ in 0..self.rng.next(4) {
                    let divisors: Vec<usize> = (1..=left).filter(|d| left.is_multiple_of(*d)).collect();
                    let d = self.pick(&divisors);
                    new.push(d);
                    left /= d;
                }
                new.push(left);
                self.g.reshape(x, &new)?
            }
            13 => {
                // Make sure there is an axis to repeat.
                let mut with_one = shape.clone();
                with_one.insert(self.rng.next(rank + 1), 1);
                let repeat = |d: usize, rng: &mut Rng| if d == 1 { rng.next(4) + 1 } else { d };
                let wide: Vec<usize> = with_one.iter().map(|&d| repeat(d, self.rng)).collect();
                if !small(&wide) {
                    return Ok(None);
                }
                let x = self.g.reshape(x, &with_one)?;
                self.g.expand(x, &wide)?
            }
            14 => {
                let mut order: Vec<usize> = (0..rank).collect();
                for i in (1..rank).rev() {
                    order.swap(i, self.rng.next(i + 1));
                }
                self.g.permute(x, &order)?
            }
            15 => {
                let pads: Vec<_> = shape.iter().map(|_| (self.rng.next(3), self.rng.next(3))).collect();
                let wide: Vec<usize> = shape.iter().zip(&pads).map(|(d, p)| d + p.0 + p.1).collect();
                if !small(&wide) {
                    return Ok(None);
                }
                self.g.pad(x, &pads)?
            }
            16 => {
                let part = |d: usize, rng: &mut Rng| {
                    let start = rng.next(d);
                    (start, start + 1 + rng.next(d - start))
                };
                let ranges: Vec<_> = shape.iter().map(|&d| part(d, self.rng)).collect();
                self.g.shrink(x, &ranges)?
            }
            17 => {
                let steps: Vec<i64> = shape.iter().map(|_| self.pick(&[1, -1, 2, -2, 3])).collect();
                self.g.stride(x, &steps)?
            }
            18 | 19 => {
                if rank == 0 {
                    return Ok(None);
                }
                let axis = self.rng.next(rank);
                let index_shape = self.shape(2);
                if !small(&[&shape[..axis], &index_shape, &shape[axis + 1..]].concat()) {
                    return Ok(None);
                }
                let index_type = self.pick(&[DType::I32, DType::I64]);
                let index = self.recent(pool);
                let index = self.fit(index, &index_shape, index_type)?;
                // ((index % n) + n) % n is always in 0..n, even for negative numbers.
                let n = self.filled(Scalar::from_f64(shape[axis] as f64, index_type), index)?;
                let index = self.g.binary(Mod, index, n)?;
                let index = self.g.binary(Add, index, n)?;
                let index = self.g.binary(Mod, index, n)?;
                self.g.gather(x, axis, index)?
            }
            20 if self.rng.next(3) == 0 => self.g.detach(x)?,
            20 => {
                let to = self.any_type();
                self.g.cast(x, to)?
            }
            _ if self.rng.next(2) == 0 => {
                let (shape, dtype) = (self.shape(3), self.any_type());
                let v = self.value(dtype);
                self.g.full(v, &shape)?
            }
            _ => {
                let (n, dtype) = (self.rng.next(5) + 1, self.pick(&ints));
                self.g.range(n, dtype)?
            }
        }))
    }
}

/// Every result of `random_whole_number_graph` stays below this, so that `f32` holds it exactly.
const EXACT: f64 = (1 << 24) as f64;

/// Whether a tiny rounding error could change an answer a lot: a result of `exp`, `log` or `sin`, which
/// devices round differently, reaches a step that jumps, such as a cast to a whole number. Or one that
/// makes the error larger: 1096.6332 and 1096.6333 have a clearly different `sin`, and after a sum that is
/// almost 0, dividing by it.
pub fn rounding_can_jump(g: &Graph, targets: &[NodeId]) -> bool {
    let (mut rounded, mut summed) = (HashSet::new(), HashSet::new());
    for id in g.topo(targets) {
        let node = g.node(id);
        let from_summed = node.src.iter().any(|s| summed.contains(s));
        let from_rounded = node.src.iter().any(|s| rounded.contains(s));
        let jumps = match node.op {
            Op::Cast => node.dtype != DType::F32,
            Op::Unary(UnaryOp::Trunc | UnaryOp::Sin | UnaryOp::Exp) => true,
            Op::Binary(BinaryOp::Lt | BinaryOp::Ne) => true,
            Op::Unary(UnaryOp::Recip) | Op::Binary(BinaryOp::Div) => from_summed,
            _ => false,
        };
        if from_summed || from_rounded && matches!(node.op, Op::Binary(BinaryOp::Add) | Op::Reduce(ReduceOp::Sum, _))
        {
            summed.insert(id);
        }
        if from_rounded && jumps {
            return true;
        }
        if from_rounded || matches!(node.op, Op::Unary(UnaryOp::Exp | UnaryOp::Log | UnaryOp::Sin)) {
            rounded.insert(id);
        }
    }
    false
}

/// Whether a step has a result that is too small for `f32` to hold exactly, which some devices turn into 0.
/// Dividing by it, or multiplying it by inf, then gives a completely different answer.
pub fn makes_tiny_numbers(g: &Graph, targets: &[NodeId], inputs: &HashMap<u32, HostTensor>) -> bool {
    let tiny = |v: &Scalar| matches!(v, Scalar::F32(v) if v.is_subnormal());
    let steps = g.topo(targets);
    let Ok(results) = eval(g, &steps, inputs) else { return false };
    let values: HashMap<_, _> = steps.iter().zip(&results.outputs).collect();
    // A long product can be tiny on the way to its result.
    let shrinks = |id: &NodeId| {
        let small = |v: &Scalar| match v {
            Scalar::F32(v) if *v != 0.0 && v.abs() < 1.0 => v.abs() as f64,
            _ => 1.0,
        };
        let smallest = || values[&g.node(*id).src[0]].data.iter().map(small).product::<f64>();
        matches!(g.node(*id).op, Op::Reduce(ReduceOp::Prod, _)) && smallest() < f32::MIN_POSITIVE as f64
    };
    results.outputs.iter().flat_map(|t| &t.data).any(tiny) || steps.iter().any(shrinks)
}

/// Replaces numbers that are too small for `f32` to hold exactly, which some devices turn into 0.
pub fn without_tiny_numbers(
    (mut g, targets, mut inputs): (Graph, Vec<NodeId>, HashMap<u32, HostTensor>),
) -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
    let tiny = |v: &Scalar| matches!(v, Scalar::F32(v) if v.is_subnormal());
    let instead = Scalar::F32(0.25);
    for v in inputs.values_mut().flat_map(|t| &mut t.data).filter(|v| tiny(v)) {
        *v = instead;
    }
    let mut new = vec![];
    for id in 0..g.len() as u32 {
        let src = g.node(NodeId(id)).src.iter().map(|s| new[s.0 as usize]).collect();
        new.push(match g.node(NodeId(id)).op {
            Op::Const(v) if tiny(&v) => g.constant(instead),
            _ => g.with_inputs(NodeId(id), src).expect("the shapes are the same"),
        });
    }
    (g, targets.iter().map(|t| new[t.0 as usize]).collect(), inputs)
}

/// A random valid program on small whole numbers stored as `f32`. Adding them in another order, or
/// with fewer roundings, cannot change the answer. Axes can have size 0, and can be long enough to
/// fill a block with some left over.
pub fn random_whole_number_graph(rng: &mut Rng) -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
    let (g, pool, inputs) = whole_numbers(rng, 8, true);
    let targets = (0..rng.next(3) + 1).map(|_| pool[pool.len() - 1 - rng.next(4)].0).collect();
    (g, targets, inputs)
}

/// The sum of a random program on whole numbers, and its gradient for every input.
pub fn random_gradient_graph(rng: &mut Rng) -> (Graph, Vec<NodeId>, HashMap<u32, HostTensor>) {
    loop {
        // Without any maximum, because its gradient divides by the number of ties.
        let (mut g, pool, inputs) = whole_numbers(rng, 2, false);
        let last = pool.last().expect("there are always inputs").0;
        let axes: Vec<usize> = (0..g.node(last).shape.len()).collect();
        let loss = g.reduce(ReduceOp::Sum, last, &axes).expect("f32 can be summed");
        let loss = g.reshape(loss, &[]).expect("one element");
        let wrt: Vec<NodeId> = pool[..3].iter().map(|(id, _)| *id).collect();
        let mut targets = vec![loss];
        targets.extend(grad(&mut g, loss, &wrt).expect("every op here has a gradient"));
        // Gradients can be much larger than the values they come from.
        if largest_values(&g, &targets, 2.0).into_iter().all(|v| v < EXACT) {
            return (g, targets, inputs);
        }
    }
}

/// The largest magnitude that each node the targets need could have, given that of the inputs.
fn largest_values(g: &Graph, targets: &[NodeId], input: f64) -> Vec<f64> {
    let mut largest: HashMap<NodeId, f64> = HashMap::new();
    for id in g.topo(targets) {
        let n = g.node(id);
        let of = |i: usize| largest[&n.src[i]];
        let value = match &n.op {
            Op::Buffer { .. } => input,
            Op::Const(Scalar::F32(v)) => v.abs() as f64,
            Op::Binary(BinaryOp::Add) => of(0) + of(1),
            Op::Binary(BinaryOp::Mul) => of(0) * of(1),
            Op::Binary(BinaryOp::Lt) => 1.0,
            Op::Where => of(1).max(of(2)),
            Op::Reduce(ReduceOp::Sum, axes) => {
                let count: usize = axes.iter().map(|&a| g.node(n.src[0]).shape[a]).product();
                of(0) * count.max(1) as f64
            }
            Op::Reshape | Op::Expand | Op::Permute(_) | Op::Pad(_) | Op::Shrink(_) => of(0),
            op => panic!("{op:?} is not expected here"),
        };
        largest.insert(id, value);
    }
    largest.into_values().collect()
}

/// Nodes, each with the largest magnitude it can have. The first three are the inputs.
type Pool = Vec<(NodeId, f64)>;

/// Random ops on three inputs that hold whole numbers from `-input` to `input`.
fn whole_numbers(rng: &mut Rng, input: usize, max: bool) -> (Graph, Pool, HashMap<u32, HostTensor>) {
    let mut g = Graph::new();
    // All shapes are made from a few sizes, so that many of them fit together.
    let empty = rng.next(12) == 0;
    let mut size = |i: usize| match i {
        0 if empty => 0,
        _ => [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 20][rng.next(11)],
    };
    let sizes = [size(0), size(1), size(2)];
    let mut inputs = HashMap::new();
    let mut pool: Pool = vec![];
    for slot in 0..3 {
        let rank = rng.next(2) + 1 + (slot == 0) as usize;
        let shape: Vec<usize> = (0..rank).map(|_| sizes[rng.next(3)]).collect();
        let mut value = || Scalar::F32(rng.next(2 * input + 1) as f32 - input as f32);
        let data = (0..shape.iter().product()).map(|_| value()).collect();
        pool.push((g.buffer(&shape, DType::F32).expect("small shapes are valid"), input as f64));
        inputs.insert(slot, HostTensor { dtype: DType::F32, shape, data });
    }
    let wanted = pool.len() + rng.next(10) + 3;
    while pool.len() < wanted {
        let picked = pool[pool.len() - 1 - rng.next(pool.len().min(4))];
        let new = whole_number_op(&mut g, rng, &pool, picked, max).expect("only valid graphs are made");
        let small = |id| g.node(id).shape.iter().product::<usize>() <= 3 * MAX_ELEMENTS;
        pool.extend(new.filter(|&(id, largest)| largest < EXACT && small(id)));
    }
    (g, pool, inputs)
}

/// One more op on `x`, whose numbers are at most `largest`. `None` if the op picked does not fit.
fn whole_number_op(
    g: &mut Graph,
    rng: &mut Rng,
    pool: &[(NodeId, f64)],
    (x, largest): (NodeId, f64),
    max: bool,
) -> Result<Option<(NodeId, f64)>> {
    let shape = g.node(x).shape.clone();
    let rank = shape.len();
    let elements: usize = shape.iter().product();
    let axes: Vec<usize> = (0..rank).filter(|_| rng.next(2) == 0).collect();
    Ok(Some(match rng.next(12) {
        0..=2 => {
            let alike: Vec<_> = pool.iter().filter(|(y, _)| g.node(*y).shape == shape).copied().collect();
            let (y, other) = alike[rng.next(alike.len())];
            match rng.next(4) {
                0 => (g.binary(BinaryOp::Add, x, y)?, largest + other),
                1 => (g.binary(BinaryOp::Mul, x, y)?, largest * other),
                2 if max => (g.binary(BinaryOp::Max, x, y)?, largest.max(other)),
                _ => {
                    let less = g.binary(BinaryOp::Lt, x, y)?;
                    (g.where_(less, y, x)?, largest.max(other))
                }
            }
        }
        3..=5 => {
            // A matrix multiply, with each side turned if that is what makes it fit.
            let (other, size) = pool[rng.next(pool.len())];
            let (a, b) = (shape, g.node(other).shape.clone());
            if a.len() != 2 || b.len() != 2 {
                return Ok(None);
            }
            let fits: Vec<(bool, bool)> = [(false, false), (false, true), (true, false), (true, true)]
                .into_iter()
                .filter(|&(turn_a, turn_b)| a[!turn_a as usize] == b[turn_b as usize])
                .collect();
            if fits.is_empty() {
                return Ok(None);
            }
            let (turn_a, turn_b) = fits[rng.next(fits.len())];
            let left = if turn_a { g.permute(x, &[1, 0])? } else { x };
            let right = if turn_b { g.permute(other, &[1, 0])? } else { other };
            (matmul(g, left, right)?, largest * size * a[!turn_a as usize] as f64)
        }
        6 | 7 => {
            let count: usize = axes.iter().map(|&a| shape[a]).product();
            // The largest of nothing is minus infinity, which is not a whole number.
            if max && rng.next(3) == 0 && count > 0 {
                (g.reduce(ReduceOp::Max, x, &axes)?, largest)
            } else {
                (g.reduce(ReduceOp::Sum, x, &axes)?, largest * count.max(1) as f64)
            }
        }
        8 => {
            let order: Vec<usize> = (0..rank).rev().collect();
            (g.permute(x, &order)?, largest)
        }
        9 => {
            let n = rng.next(20) + 1;
            if rank > 3 || elements * n > 3 * MAX_ELEMENTS {
                return Ok(None);
            }
            let x = g.reshape(x, &[&[1], &shape[..]].concat())?;
            (g.expand(x, &[&[n], &shape[..]].concat())?, largest)
        }
        10 => {
            let mut ranges: Vec<(usize, usize)> = shape.iter().map(|&d| (0, d)).collect();
            for &a in &axes {
                let start = rng.next(shape[a] + 1);
                ranges[a] = (start, start + rng.next(shape[a] - start + 1));
            }
            if rng.next(2) == 0 {
                let pads: Vec<_> = shape.iter().map(|_| (rng.next(2), rng.next(2))).collect();
                (g.pad(x, &pads)?, largest)
            } else {
                (g.shrink(x, &ranges)?, largest)
            }
        }
        _ => (g.reshape(x, &[1, elements])?, largest),
    }))
}
