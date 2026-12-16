//! The reference interpreter: the slow, obvious way to run a graph.
//!
//! It computes every node in full, one value at a time, with no optimisation. Its answers define
//! what the fast generated code must produce.

use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{Graph, NodeId, Op};
use crate::scalar_ops;
use std::collections::HashMap;

/// A tensor held in ordinary memory, in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<Scalar>,
}

impl HostTensor {
    pub fn from_bytes(dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<HostTensor> {
        let want = shape.iter().product::<usize>() * dtype.size();
        if bytes.len() != want {
            return Err(Error::Invalid(format!(
                "a {} tensor of shape {shape:?} needs {want} bytes, got {}",
                dtype.name(),
                bytes.len()
            )));
        }
        let data = bytes.chunks_exact(dtype.size()).map(|b| Scalar::from_bytes(dtype, b)).collect();
        Ok(HostTensor { dtype, shape: shape.to_vec(), data })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.data.iter().flat_map(|v| v.to_bytes()).collect()
    }

    pub fn f32s(shape: &[usize], values: &[f32]) -> HostTensor {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let data = values.iter().map(|&v| Scalar::F32(v)).collect();
        HostTensor { dtype: DType::F32, shape: shape.to_vec(), data }
    }

    fn at(&self, position: &[usize]) -> Scalar {
        self.data[offset(&self.shape, position)]
    }
}

/// What a run produced: one tensor per target, and the new value of each assigned buffer slot.
#[derive(Clone, Debug, PartialEq)]
pub struct RunResult {
    pub outputs: Vec<HostTensor>,
    pub assigns: Vec<(u32, HostTensor)>,
}

fn offset(shape: &[usize], position: &[usize]) -> usize {
    shape.iter().zip(position).fold(0, |n, (&d, &p)| n * d + p)
}

/// Every position in a tensor of this shape, in row-major order.
fn positions(shape: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    (0..shape.iter().product::<usize>()).map(move |mut n| {
        let mut p = vec![0; shape.len()];
        for axis in (0..shape.len()).rev() {
            p[axis] = n % shape[axis];
            n /= shape[axis];
        }
        p
    })
}

/// Finds the input for a buffer and checks that it fits.
pub fn bound<'a>(
    inputs: &'a HashMap<u32, HostTensor>,
    slot: u32,
    dtype: DType,
    shape: &[usize],
) -> Result<&'a HostTensor> {
    let Some(t) = inputs.get(&slot) else {
        return Err(Error::Invalid(format!("buffer {slot} with shape {shape:?} was given no data")));
    };
    if t.dtype != dtype || t.shape != shape {
        return Err(Error::Invalid(format!(
            "buffer {slot} is {} {shape:?}, but its data is {} {:?}",
            dtype.name(),
            t.dtype.name(),
            t.shape
        )));
    }
    Ok(t)
}

pub fn eval(g: &Graph, targets: &[NodeId], inputs: &HashMap<u32, HostTensor>) -> Result<RunResult> {
    let mut values: HashMap<NodeId, HostTensor> = HashMap::new();
    let mut assigns: Vec<(u32, HostTensor)> = vec![];
    for id in g.topo(targets) {
        let n = g.node(id);
        let src: Vec<&HostTensor> = n.src.iter().map(|s| &values[s]).collect();
        let data: Vec<Scalar> = match &n.op {
            Op::Buffer { slot } => bound(inputs, *slot, n.dtype, &n.shape)?.data.clone(),
            Op::Const(v) => vec![*v],
            Op::Range => (0..n.shape[0]).map(|i| scalar_ops::cast(Scalar::I64(i as i64), n.dtype)).collect(),
            Op::Cast => src[0].data.iter().map(|&v| scalar_ops::cast(v, n.dtype)).collect(),
            Op::Unary(op) => src[0].data.iter().map(|&v| scalar_ops::unary(*op, v)).collect(),
            Op::Binary(op) => {
                let pairs = src[0].data.iter().zip(&src[1].data);
                pairs.map(|(&a, &b)| scalar_ops::binary(*op, a, b)).collect::<Result<_>>()?
            }
            Op::Where => (0..src[0].data.len())
                .map(|i| if src[0].data[i] == Scalar::Bool(true) { src[1].data[i] } else { src[2].data[i] })
                .collect(),
            Op::Reduce(op, axes) => {
                let empty = axes.iter().any(|&a| src[0].shape[a] == 0);
                let mut out = vec![scalar_ops::reduce_start(*op, n.dtype, empty); n.shape.iter().product()];
                for mut p in positions(&src[0].shape) {
                    let x = src[0].at(&p);
                    for &a in axes {
                        p[a] = 0;
                    }
                    let acc = &mut out[offset(&n.shape, &p)];
                    *acc = scalar_ops::reduce_step(*op, *acc, x);
                }
                out
            }
            Op::Reshape | Op::Detach => src[0].data.clone(),
            Op::Expand => positions(&n.shape)
                .map(|p| {
                    src[0].at(&p.iter().zip(&src[0].shape).map(|(&p, &d)| p.min(d - 1)).collect::<Vec<_>>())
                })
                .collect(),
            Op::Permute(order) => positions(&n.shape)
                .map(|p| {
                    let mut from = vec![0; p.len()];
                    for (&axis, &p) in order.iter().zip(&p) {
                        from[axis] = p;
                    }
                    src[0].at(&from)
                })
                .collect(),
            Op::Pad(pads) => positions(&n.shape)
                .map(|p| {
                    let inside = |((&p, &(before, _)), &d): ((&usize, &(usize, usize)), &usize)| {
                        p.checked_sub(before).filter(|&p| p < d)
                    };
                    let from: Option<Vec<usize>> =
                        p.iter().zip(pads).zip(&src[0].shape).map(inside).collect();
                    from.map_or(Scalar::zero(n.dtype), |from| src[0].at(&from))
                })
                .collect(),
            Op::Shrink(ranges) => positions(&n.shape)
                .map(|p| src[0].at(&p.iter().zip(ranges).map(|(p, r)| p + r.0).collect::<Vec<_>>()))
                .collect(),
            Op::Stride(steps) => positions(&n.shape)
                .map(|p| {
                    let along = |((&p, &k), &d): ((&usize, &i64), &usize)| {
                        let distance = p * k.unsigned_abs() as usize;
                        if k > 0 {
                            distance
                        } else {
                            d - 1 - distance
                        }
                    };
                    src[0].at(&p.iter().zip(steps).zip(&src[0].shape).map(along).collect::<Vec<_>>())
                })
                .collect(),
            Op::Gather { axis } => {
                let (axis, index_rank) = (*axis, src[1].shape.len());
                positions(&n.shape)
                    .map(|p| {
                        let picked = match src[1].at(&p[axis..axis + index_rank]) {
                            Scalar::I32(v) => v as i64,
                            Scalar::I64(v) => v,
                            _ => unreachable!("the graph only builds Gather with i32 or i64 indices"),
                        };
                        let size = src[0].shape[axis];
                        if picked < 0 || picked >= size as i64 {
                            return Err(Error::Runtime(format!(
                                "Gather: index {picked} is out of range for an axis of size {size}"
                            )));
                        }
                        Ok(src[0].at(&[&p[..axis], &[picked as usize], &p[axis + index_rank..]].concat()))
                    })
                    .collect::<Result<_>>()?
            }
            Op::Assign => {
                let Op::Buffer { slot } = g.node(n.src[0]).op else { unreachable!("checked when built") };
                if assigns.iter().any(|(s, _)| *s == slot) {
                    return Err(Error::Invalid(format!("Assign: buffer {slot} is assigned twice")));
                }
                assigns.push((slot, src[1].clone()));
                src[1].data.clone()
            }
        };
        let (dtype, shape) = (n.dtype, n.shape.clone());
        values.insert(id, HostTensor { dtype, shape, data });
    }
    Ok(RunResult { outputs: targets.iter().map(|t| values[t].clone()).collect(), assigns })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{BinaryOp, ReduceOp, UnaryOp};
    use crate::testing::{layer, matmul};

    /// Builds a graph over one buffer per input and returns its single output.
    fn run(
        inputs: &[HostTensor],
        build: impl Fn(&mut Graph, &[NodeId]) -> Result<NodeId>,
    ) -> Result<HostTensor> {
        let mut g = Graph::new();
        let ids: Vec<NodeId> = inputs.iter().map(|t| g.buffer(&t.shape, t.dtype).unwrap()).collect();
        let out = build(&mut g, &ids)?;
        let inputs = inputs.iter().cloned().enumerate().map(|(i, t)| (i as u32, t)).collect();
        Ok(eval(&g, &[out], &inputs)?.outputs.remove(0))
    }

    fn i64s(shape: &[usize], v: &[i64]) -> HostTensor {
        HostTensor {
            dtype: DType::I64,
            shape: shape.to_vec(),
            data: v.iter().map(|&v| Scalar::I64(v)).collect(),
        }
    }

    fn counting() -> HostTensor {
        HostTensor::f32s(&[2, 3], &[0., 1., 2., 3., 4., 5.])
    }

    #[test]
    fn matrix_multiply_and_layer() {
        let a = HostTensor::f32s(&[2, 2], &[1., 2., 3., 4.]);
        let b = HostTensor::f32s(&[2, 2], &[5., 6., 7., 8.]);
        let out = run(&[a.clone(), b.clone()], |g, n| matmul(g, n[0], n[1])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[2, 2], &[19., 22., 43., 50.]));
        let bias = HostTensor::f32s(&[2], &[-20., 0.]);
        let out = run(&[a, b, bias], |g, n| layer(g, n[0], n[1], n[2])).unwrap();
        for (got, want) in out.data.iter().zip([-0.01, 22., 23., 50.]) {
            let Scalar::F32(got) = got else { panic!() };
            assert!((got - want).abs() < 1e-6, "{out:?}");
        }
    }

    #[test]
    fn movement() {
        let out = run(&[counting()], |g, n| g.permute(n[0], &[1, 0])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[3, 2], &[0., 3., 1., 4., 2., 5.]));
        let out = run(&[counting()], |g, n| g.stride(n[0], &[1, -2])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[2, 2], &[2., 0., 5., 3.]));
        let out = run(&[counting()], |g, n| g.pad(n[0], &[(0, 0), (1, 0)])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[2, 4], &[0., 0., 1., 2., 0., 3., 4., 5.]));
        let out = run(&[counting()], |g, n| g.shrink(n[0], &[(1, 2), (1, 3)])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[1, 2], &[4., 5.]));
        let out = run(&[counting()], |g, n| {
            let first = g.shrink(n[0], &[(0, 2), (2, 3)])?;
            g.expand(first, &[2, 2])
        });
        assert_eq!(out.unwrap(), HostTensor::f32s(&[2, 2], &[2., 2., 5., 5.]));
    }

    #[test]
    fn reduces() {
        let out = run(&[counting()], |g, n| g.reduce(ReduceOp::Sum, n[0], &[0])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[1, 3], &[3., 5., 7.]));
        let out = run(&[counting()], |g, n| g.reduce(ReduceOp::Prod, n[0], &[1])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[2, 1], &[0., 60.]));
        let with_nan = HostTensor::f32s(&[3], &[1., f32::NAN, 2.]);
        let out = run(&[with_nan], |g, n| g.reduce(ReduceOp::Max, n[0], &[0])).unwrap();
        assert!(matches!(out.data[0], Scalar::F32(v) if v.is_nan()));
    }

    #[test]
    fn empty_dimension() {
        let empty = HostTensor::f32s(&[0, 3], &[]);
        let out = run(std::slice::from_ref(&empty), |g, n| g.reduce(ReduceOp::Sum, n[0], &[0])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[1, 3], &[0.; 3]));
        let out = run(std::slice::from_ref(&empty), |g, n| g.reduce(ReduceOp::Prod, n[0], &[0])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[1, 3], &[1.; 3]));
        let out = run(&[empty], |g, n| g.reshape(n[0], &[3, 0])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[3, 0], &[]));
    }

    #[test]
    fn gather_picks_rows_and_columns() {
        let ix = i64s(&[2], &[1, 0]);
        let out = run(&[counting(), ix.clone()], |g, n| g.gather(n[0], 0, n[1])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[2, 3], &[3., 4., 5., 0., 1., 2.]));
        let out = run(&[counting(), ix], |g, n| g.gather(n[0], 1, n[1])).unwrap();
        assert_eq!(out, HostTensor::f32s(&[2, 2], &[1., 0., 4., 3.]));
    }

    #[test]
    fn gather_out_of_range() {
        for bad in [-1, 5] {
            let data = HostTensor::f32s(&[5], &[0.; 5]);
            let r = run(&[data, i64s(&[1], &[bad])], |g, n| g.gather(n[0], 0, n[1]));
            let Err(Error::Runtime(m)) = r else { panic!("{r:?}") };
            assert!(m.contains("Gather") && m.contains(&bad.to_string()) && m.contains('5'), "{m}");
        }
    }

    #[test]
    fn division_by_zero_stops_the_run() {
        let r = run(&[i64s(&[2], &[4, 6]), i64s(&[2], &[2, 0])], |g, n| g.binary(BinaryOp::IDiv, n[0], n[1]));
        assert!(matches!(r, Err(Error::Runtime(_))), "{r:?}");
    }

    #[test]
    fn range_cast_where_and_unary() {
        let out = run(&[], |g, _| {
            let r = g.range(4, DType::I64)?;
            let two = g.full(Scalar::I64(2), &[4])?;
            let small = g.binary(BinaryOp::Lt, r, two)?;
            let x = g.cast(r, DType::F32)?;
            let root = g.unary(UnaryOp::Sqrt, x)?;
            let zero = g.full(Scalar::F32(0.0), &[4])?;
            g.where_(small, zero, root)
        });
        assert_eq!(out.unwrap(), HostTensor::f32s(&[4], &[0., 0., 2f32.sqrt(), 3f32.sqrt()]));
    }

    #[test]
    fn assign_swap() {
        let mut g = Graph::new();
        let a = g.buffer(&[1], DType::F32).unwrap();
        let b = g.buffer(&[1], DType::F32).unwrap();
        let (one, two) = (HostTensor::f32s(&[1], &[1.]), HostTensor::f32s(&[1], &[2.]));
        let inputs = HashMap::from([(0, one.clone()), (1, two.clone())]);
        let ab = g.assign(a, b).unwrap();
        let ba = g.assign(b, a).unwrap();
        let r = eval(&g, &[ab, ba], &inputs).unwrap();
        assert_eq!(r.assigns, [(0, two.clone()), (1, one.clone())]);
        assert_eq!(r.outputs, [two, one]);
        // An assign that is only reached through another node still runs.
        let sum = g.binary(BinaryOp::Add, ab, ab).unwrap();
        assert_eq!(eval(&g, &[sum], &inputs).unwrap().assigns.len(), 1);
        let doubled = g.binary(BinaryOp::Add, a, a).unwrap();
        let again = g.assign(a, doubled).unwrap();
        assert!(matches!(eval(&g, &[ab, again], &inputs), Err(Error::Invalid(_))));
    }

    #[test]
    fn bad_bindings_are_rejected() {
        let mut g = Graph::new();
        let a = g.buffer(&[2], DType::F32).unwrap();
        let cases = [
            HashMap::new(),
            HashMap::from([(0, HostTensor::f32s(&[3], &[0.; 3]))]),
            HashMap::from([(0, i64s(&[2], &[0, 0]))]),
        ];
        for inputs in cases {
            assert!(matches!(eval(&g, &[a], &inputs), Err(Error::Invalid(_))));
        }
    }

    #[test]
    fn bytes_round_trip() {
        let t = counting();
        assert_eq!(HostTensor::from_bytes(DType::F32, &[2, 3], &t.to_bytes()).unwrap(), t);
        assert!(matches!(HostTensor::from_bytes(DType::F32, &[2, 3], &[0; 23]), Err(Error::Invalid(_))));
    }
}
