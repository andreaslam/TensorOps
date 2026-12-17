//! Tests that every device must pass.

use super::{BufferId, Device};
use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{BinaryOp, Graph, NodeId, Op, ReduceOp};
use crate::interp::{eval, HostTensor};
use crate::lower::lower;
use crate::scalar_ops;
use crate::schedule::schedule;
use crate::testing::layer;
use std::collections::HashMap;

/// Makes a test of each check. `$make` turns the test's name into a device and something to keep until
/// the test ends.
macro_rules! device_checks {
    (@one $name:ident, $make:expr $(, $attr:meta)?) => {
        #[test]
        $(#[$attr])?
        fn $name() {
            let (device, _keep) = $make(stringify!($name));
            $crate::device::checks::$name(&device);
        }
    };
    ($make:expr $(, $attr:meta)?) => {
        device_checks!(@one layer_matches_interpreter, $make $(, $attr)?);
        device_checks!(@one constants_survive, $make $(, $attr)?);
        device_checks!(@one number_edges, $make $(, $attr)?);
        device_checks!(@one the_compiler_knows_integers_wrap, $make $(, $attr)?);
        device_checks!(@one gather_out_of_range, $make $(, $attr)?);
        device_checks!(@one division_by_zero, $make $(, $attr)?);
        device_checks!(@one gather_inside_padding_is_not_checked, $make $(, $attr)?);
        device_checks!(@one sums_over_padding, $make $(, $attr)?);
        device_checks!(@one one_row_of_padding, $make $(, $attr)?);
        device_checks!(@one dividing_a_large_constant, $make $(, $attr)?);
        device_checks!(@one forty_doublings, $make $(, $attr)?);
        device_checks!(@one reading_or_writing_the_wrong_size, $make $(, $attr)?);
        device_checks!(@one running_with_the_wrong_buffers, $make $(, $attr)?);
        device_checks!(@one impossible_allocation, $make $(, $attr)?);
    };
}
pub(crate) use device_checks;

pub fn list(data: Vec<Scalar>) -> HostTensor {
    HostTensor { dtype: data[0].dtype(), shape: vec![data.len()], data }
}

pub fn same(a: Scalar, b: Scalar) -> bool {
    let nan = |v| matches!(v, Scalar::F32(v) if v.is_nan());
    a == b || (nan(a) && nan(b) && a.dtype() == b.dtype())
}

/// Runs a graph. `inputs[i]` fills buffer slot `i`.
pub fn run(d: &impl Device, g: &Graph, targets: &[NodeId], inputs: &[HostTensor]) -> Result<Vec<HostTensor>> {
    let s = schedule(g, targets, true)?;
    let is_buffer = |n: NodeId| matches!(g.node(n).op, Op::Buffer { .. });
    // Inputs first, then one slot per kernel.
    let slot_of = |n: NodeId| match g.node(n).op {
        Op::Buffer { slot } => slot as usize,
        _ => inputs.len() + s.kernels.iter().position(|k| k.root == n).unwrap(),
    };
    let nests: Vec<_> = (0..s.kernels.len())
        .map(|i| lower(g, &s.kernels[i], &format!("k{i}"), inputs.len() + i, &slot_of))
        .flat_map(|nest| d.optimise(nest))
        .collect();
    let exe = d.compile(&nests)?;
    let mut buffers = vec![];
    for t in inputs {
        let bytes = t.to_bytes();
        buffers.push(d.alloc(bytes.len())?);
        d.write(*buffers.last().unwrap(), &bytes)?;
    }
    let bytes_of = |n: NodeId| g.node(n).shape.iter().product::<usize>() * g.node(n).dtype.size();
    for k in &s.kernels {
        buffers.push(d.alloc(bytes_of(k.root))?);
    }
    d.run(&exe, &buffers)?;
    let outputs = s.outputs.iter().map(|&n| {
        assert!(!is_buffer(n), "these tests do not copy plain buffers");
        let mut bytes = vec![0; bytes_of(n)];
        d.read(buffers[slot_of(n)], &mut bytes)?;
        HostTensor::from_bytes(g.node(n).dtype, &g.node(n).shape, &bytes)
    });
    outputs.collect()
}

pub fn small_layer() -> (Graph, NodeId, Vec<HostTensor>) {
    let mut g = Graph::new();
    let shapes: [&[usize]; 3] = [&[3, 5], &[5, 4], &[4]];
    let ids = shapes.map(|s| g.buffer(s, DType::F32).unwrap());
    let y = layer(&mut g, ids[0], ids[1], ids[2]).unwrap();
    let data = shapes.map(|s| {
        let values: Vec<f32> = (0..s.iter().product()).map(|i| (i * 7 % 11) as f32 * 0.3 - 1.4).collect();
        HostTensor::f32s(s, &values)
    });
    (g, y, data.to_vec())
}

pub fn layer_matches_interpreter(d: &impl Device) {
    let (g, y, inputs) = small_layer();
    let got = run(d, &g, &[y], &inputs).unwrap().remove(0);
    let by_slot: HashMap<u32, HostTensor> = (0..).zip(inputs).collect();
    let want = eval(&g, &[y], &by_slot).unwrap().outputs.remove(0);
    for (a, b) in got.data.iter().zip(&want.data) {
        let (Scalar::F32(a), Scalar::F32(b)) = (a, b) else { panic!() };
        assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{got:?}\n{want:?}");
    }
}

pub fn constants_survive(d: &impl Device) {
    let mut g = Graph::new();
    let floats = [0.1, 1e-45, f32::MAX, f32::MIN_POSITIVE, -0.0, 1.0, 1e16, f32::INFINITY, f32::NEG_INFINITY];
    let mut values: Vec<Scalar> = floats.map(Scalar::F32).to_vec();
    values.extend([Scalar::F32(f32::NAN), Scalar::Bool(true), Scalar::Bool(false), Scalar::U32(u32::MAX)]);
    values.extend([i32::MIN, i32::MAX, -1].map(Scalar::I32));
    values.extend([i64::MIN, i64::MAX, -1].map(Scalar::I64));
    let targets: Vec<NodeId> = values.iter().map(|&v| g.constant(v)).collect();
    let got = run(d, &g, &targets, &[]).unwrap();
    for (got, want) in got.iter().zip(values) {
        assert!(same(got.data[0], want), "{got:?} should be {want:?}");
    }
}

/// Interesting values of each type.
fn edges(dtype: DType) -> Vec<Scalar> {
    match dtype {
        DType::F32 => {
            let big = [3e10, -3e10, 1e20, -1e20, 2147483648.0, 4294967296.0, 9.223372e18];
            let small = [0.0, -0.0, 0.5, -0.5, -1.0, 2.9, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
            big.iter().chain(&small).map(|&v| Scalar::F32(v)).collect()
        }
        DType::I32 => [-7, -1, 1, 2, i32::MAX, i32::MIN].map(Scalar::I32).to_vec(),
        DType::U32 => [1, 2, 7, u32::MAX].map(Scalar::U32).to_vec(),
        DType::I64 => [-7, -1, 1, 2, 1 << 32, i64::MAX, i64::MIN].map(Scalar::I64).to_vec(),
        DType::Bool => [false, true].map(Scalar::Bool).to_vec(),
    }
}

pub fn number_edges(d: &impl Device) {
    use BinaryOp::*;
    for dtype in DType::ALL {
        let values = edges(dtype);
        let n = values.len();
        // Every pair of values.
        let left: Vec<Scalar> = (0..n * n).map(|i| values[i / n]).collect();
        let right: Vec<Scalar> = (0..n * n).map(|i| values[i % n]).collect();
        let mut g = Graph::new();
        let a = g.buffer(&[n * n], dtype).unwrap();
        let b = g.buffer(&[n * n], dtype).unwrap();
        let all = [Add, Mul, Max, Div, IDiv, Mod, Lt, Ne, And, Or, Xor];
        // The graph itself knows which ops suit this type.
        let ops: Vec<_> = all.into_iter().filter_map(|op| Some((op, g.binary(op, a, b).ok()?))).collect();
        let casts = DType::ALL.map(|to| (to, g.cast(a, to).unwrap()));
        let targets: Vec<NodeId> =
            ops.iter().map(|o| o.1).chain(casts.iter().filter(|c| c.0 != dtype).map(|c| c.1)).collect();
        let got = run(d, &g, &targets, &[list(left.clone()), list(right.clone())]).unwrap();
        let casts = casts.iter().filter(|c| c.0 != dtype);
        for (i, (op, _)) in ops.iter().enumerate() {
            for j in 0..n * n {
                let want = scalar_ops::binary(*op, left[j], right[j]).unwrap();
                let got = got[i].data[j];
                assert!(same(got, want), "{:?} {op:?} {:?} gave {got:?}, not {want:?}", left[j], right[j]);
            }
        }
        for (i, (to, _)) in casts.enumerate() {
            for j in 0..n * n {
                let (got, want) = (got[ops.len() + i].data[j], scalar_ops::cast(left[j], *to));
                assert!(same(got, want), "{:?} to {to:?} gave {got:?}, not {want:?}", left[j]);
            }
        }
    }
}

pub fn the_compiler_knows_integers_wrap(d: &impl Device) {
    // Plain C may assume x + 1 < x is never true, and skip the work.
    let mut g = Graph::new();
    let x = g.buffer(&[2], DType::I32).unwrap();
    let one = g.full(Scalar::I32(1), &[2]).unwrap();
    let next = g.binary(BinaryOp::Add, x, one).unwrap();
    let y = g.binary(BinaryOp::Lt, next, x).unwrap();
    let got = run(d, &g, &[y], &[list(vec![Scalar::I32(5), Scalar::I32(i32::MAX)])]).unwrap();
    assert_eq!(got[0].data, [Scalar::Bool(false), Scalar::Bool(true)]);
}

pub fn i64s(values: &[i64]) -> HostTensor {
    list(values.iter().map(|&v| Scalar::I64(v)).collect())
}

pub fn gather_out_of_range(d: &impl Device) {
    let mut g = Graph::new();
    let x = g.buffer(&[5], DType::F32).unwrap();
    let i = g.buffer(&[2], DType::I64).unwrap();
    let y = g.gather(x, 0, i).unwrap();
    let x = HostTensor::f32s(&[5], &[0., 1., 2., 3., 4.]);
    assert_eq!(run(d, &g, &[y], &[x.clone(), i64s(&[4, 0])]).unwrap(), [HostTensor::f32s(&[2], &[4., 0.])]);
    for bad in [-1, 5, i64::MAX, i64::MIN] {
        let r = run(d, &g, &[y], &[x.clone(), i64s(&[0, bad])]);
        let Err(Error::Runtime(m)) = r else { panic!("{r:?}") };
        assert!(m.contains("Gather") && m.contains("k0"), "{m}");
    }
}

pub fn division_by_zero(d: &impl Device) {
    for op in [BinaryOp::IDiv, BinaryOp::Mod] {
        let mut g = Graph::new();
        let a = g.buffer(&[2], DType::I64).unwrap();
        let b = g.buffer(&[2], DType::I64).unwrap();
        let y = g.binary(op, a, b).unwrap();
        let r = run(d, &g, &[y], &[i64s(&[1, 1]), i64s(&[1, 0])]);
        let Err(Error::Runtime(m)) = r else { panic!("{r:?}") };
        assert!(m.contains("division by zero") && m.contains("k0"), "{m}");
    }
}

pub fn gather_inside_padding_is_not_checked(d: &impl Device) {
    // The index has two entries, and padding adds two more that must not be looked up.
    let mut g = Graph::new();
    let x = g.buffer(&[3], DType::F32).unwrap();
    let i = g.buffer(&[2], DType::I64).unwrap();
    let y = g.gather(x, 0, i).unwrap();
    let y = g.pad(y, &[(1, 1)]).unwrap();
    let got = run(d, &g, &[y], &[HostTensor::f32s(&[3], &[7., 8., 9.]), i64s(&[2, 1])]);
    assert_eq!(got.unwrap(), [HostTensor::f32s(&[4], &[0., 9., 8., 0.])]);
}

/// Apple's compiler gets `4294967295u / x` wrong if x is 3.
pub fn dividing_a_large_constant(d: &impl Device) {
    for large in [u32::MAX, u32::MAX - 1, u32::MAX - 2, 1 << 31, i32::MAX as u32] {
        let mut g = Graph::new();
        let by = g.buffer(&[299], DType::U32).unwrap();
        let a = g.full(Scalar::U32(large), &[299]).unwrap();
        let targets = [BinaryOp::IDiv, BinaryOp::Mod].map(|op| g.binary(op, a, by).unwrap());
        let got = run(d, &g, &targets, &[list((1..300).map(Scalar::U32).collect())]).unwrap();
        assert_eq!(got[0].data, (1..300).map(|b| Scalar::U32(large / b)).collect::<Vec<_>>());
        assert_eq!(got[1].data, (1..300).map(|b| Scalar::U32(large % b)).collect::<Vec<_>>());
    }
}

pub fn forty_doublings(d: &impl Device) {
    let mut g = Graph::new();
    let x = g.buffer(&[1], DType::F32).unwrap();
    let y = (0..40).fold(x, |x, _| g.binary(BinaryOp::Add, x, x).unwrap());
    let got = run(d, &g, &[y], &[HostTensor::f32s(&[1], &[1.0])]).unwrap();
    assert_eq!(got, [HostTensor::f32s(&[1], &[2f32.powi(40)])]);
}

pub fn reading_or_writing_the_wrong_size(d: &impl Device) {
    let b = d.alloc(8).unwrap();
    d.write(b, &[7; 8]).unwrap();
    assert!(matches!(d.write(b, &[0; 9]), Err(Error::Invalid(_))));
    assert!(matches!(d.read(b, &mut [0; 7]), Err(Error::Invalid(_))));
    let mut back = [0; 8];
    d.read(b, &mut back).unwrap();
    assert_eq!(back, [7; 8]);
    d.free(b);
    assert!(matches!(d.read(b, &mut back), Err(Error::Invalid(_))));
}

pub fn running_with_the_wrong_buffers(d: &impl Device) {
    let (g, y, _) = small_layer();
    let s = schedule(&g, &[y], true).unwrap();
    let exe = d.compile(&[lower(&g, &s.kernels[0], "k0", 3, &|n| n.0 as usize)]).unwrap();
    assert!(matches!(d.run(&exe, &[]), Err(Error::Invalid(_))));
    assert!(matches!(d.run(&exe, &[BufferId(99); 4]), Err(Error::Invalid(_))));
}

pub fn impossible_allocation(d: &impl Device) {
    assert!(d.alloc(usize::MAX).is_err());
    let empty = d.alloc(0).unwrap();
    d.read(empty, &mut []).unwrap();
}

/// Apple's compiler got these wrong until range checks, and positions behind them, became `volatile`.
pub fn sums_over_padding(d: &impl Device) {
    for (rows, padding) in [(1, (2, 2)), (3, (1, 0)), (200, (40, 60))] {
        let mut g = Graph::new();
        let b = g.buffer(&[rows, 5], DType::F32).unwrap();
        let padded = g.pad(b, &[padding, (0, 0)]).unwrap();
        let size = (rows + padding.0 + padding.1) * 5;
        let mut power = g.reshape(padded, &[size]).unwrap();
        let mut sums = vec![];
        for _ in 0..3 {
            sums.push(g.reduce(ReduceOp::Sum, power, &[0]).unwrap());
            power = g.binary(BinaryOp::Mul, power, power).unwrap();
        }
        let data: Vec<_> = (0..rows * 5).map(|i| Scalar::F32([4.0, 6.0, 6.0, 3.0, 8.0][i % 5])).collect();
        let x = HostTensor { dtype: DType::F32, shape: vec![rows, 5], data };
        for &y in &sums {
            let want = eval(&g, &[y], &HashMap::from([(0, x.clone())])).unwrap().outputs;
            assert_eq!(
                run(d, &g, &[y], std::slice::from_ref(&x)).unwrap(),
                want,
                "{rows} rows, padded by {padding:?}"
            );
        }
    }
}

/// Apple's compiler read only zeros from row 0.
pub fn one_row_of_padding(d: &impl Device) {
    let mut g = Graph::new();
    let x = g.buffer(&[4, 5, 2], DType::F32).unwrap();
    let at = g.buffer(&[], DType::I32).unwrap();
    let rows = g.stride(x, &[3, -1, 1]).unwrap();
    let padded = g.pad(rows, &[(0, 0), (2, 2), (2, 2)]).unwrap();
    let y = g.gather(padded, 0, at).unwrap();
    let values: Vec<f32> = (1..=40).map(|i| i as f32).collect();
    for row in [0, 1] {
        let at = HostTensor { dtype: DType::I32, shape: vec![], data: vec![Scalar::I32(row)] };
        let inputs = [HostTensor::f32s(&[4, 5, 2], &values), at];
        let named = HashMap::from([(0, inputs[0].clone()), (1, inputs[1].clone())]);
        let want = eval(&g, &[y], &named).unwrap().outputs;
        assert_eq!(run(d, &g, &[y], &inputs).unwrap(), want, "row {row}");
    }
}
