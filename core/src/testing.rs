//! Example graphs shared by the tests. Not part of the public API.

use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{BinaryOp, Graph, Node, NodeId, ReduceOp, UnaryOp};
use crate::interp::HostTensor;
use std::collections::HashMap;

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
    let mut b = Builder { g: Graph::new(), rng };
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
                let op = self.pick(&[Add, Add, Mul, Mul, Max, IDiv, Mod, Lt, Ne, And, Or, Xor]);
                // Keep the type if the op allows it, so that casts do not dominate.
                let (allowed, other) = match op {
                    Add | Mul | Max | Lt => (dtype != DType::Bool, self.pick(&numbers)),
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
