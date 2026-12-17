//! What each primitive does to single values.
//!
//! The interpreter and constant folding both use these, and the generated C must agree with them.

use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::graph::{BinaryOp, ReduceOp, UnaryOp};

pub fn unary(op: UnaryOp, a: Scalar) -> Scalar {
    let Scalar::F32(x) = a else { unreachable!("the graph only builds {op:?} on f32") };
    Scalar::F32(match op {
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Trunc => x.trunc(),
    })
}

/// Integers wrap on overflow, and division truncates towards zero, as in C.
macro_rules! int_binary {
    ($op:expr, $a:expr, $b:expr, $wrap:path) => {
        match $op {
            BinaryOp::Add => $wrap($a.wrapping_add($b)),
            BinaryOp::Mul => $wrap($a.wrapping_mul($b)),
            BinaryOp::Max => $wrap($a.max($b)),
            BinaryOp::IDiv | BinaryOp::Mod if $b == 0 => {
                return Err(Error::Runtime(format!("{:?}: integer division by zero", $op)))
            }
            BinaryOp::IDiv => $wrap($a.wrapping_div($b)),
            BinaryOp::Mod => $wrap($a.wrapping_rem($b)),
            BinaryOp::Div => unreachable!("the graph only builds Div on f32"),
            BinaryOp::Lt => Scalar::Bool($a < $b),
            BinaryOp::Ne => Scalar::Bool($a != $b),
            BinaryOp::And => $wrap($a & $b),
            BinaryOp::Or => $wrap($a | $b),
            BinaryOp::Xor => $wrap($a ^ $b),
        }
    };
}

pub fn binary(op: BinaryOp, a: Scalar, b: Scalar) -> Result<Scalar> {
    Ok(match (a, b) {
        (Scalar::I32(a), Scalar::I32(b)) => int_binary!(op, a, b, Scalar::I32),
        (Scalar::U32(a), Scalar::U32(b)) => int_binary!(op, a, b, Scalar::U32),
        (Scalar::I64(a), Scalar::I64(b)) => int_binary!(op, a, b, Scalar::I64),
        (Scalar::F32(a), Scalar::F32(b)) => match op {
            BinaryOp::Add => Scalar::F32(a + b),
            BinaryOp::Mul => Scalar::F32(a * b),
            BinaryOp::Div => Scalar::F32(a / b),
            // `a != a` is only true for nan, so nan wins from either side.
            BinaryOp::Max => Scalar::F32(if a.is_nan() || a > b { a } else { b }),
            BinaryOp::Lt => Scalar::Bool(a < b),
            BinaryOp::Ne => Scalar::Bool(a != b),
            _ => unreachable!("the graph does not build {op:?} on f32"),
        },
        (Scalar::Bool(a), Scalar::Bool(b)) => Scalar::Bool(match op {
            BinaryOp::And => a & b,
            BinaryOp::Or => a | b,
            BinaryOp::Xor | BinaryOp::Ne => a ^ b,
            _ => unreachable!("the graph does not build {op:?} on bool"),
        }),
        _ => unreachable!("the graph only builds {op:?} on matching types"),
    })
}

/// Float to integer saturates and turns nan into 0. Integer to integer keeps the low bits. Anything
/// except zero is true.
pub fn cast(a: Scalar, to: DType) -> Scalar {
    macro_rules! convert {
        ($v:expr) => {
            match to {
                DType::F32 => Scalar::F32($v as f32),
                DType::I32 => Scalar::I32($v as i32),
                DType::U32 => Scalar::U32($v as u32),
                DType::I64 => Scalar::I64($v as i64),
                DType::Bool => Scalar::Bool($v as f32 != 0.0),
            }
        };
    }
    match a {
        Scalar::F32(v) => convert!(v),
        Scalar::I32(v) => convert!(v),
        Scalar::U32(v) => convert!(v),
        Scalar::I64(v) => convert!(v),
        Scalar::Bool(v) => convert!(v as u8),
    }
}

/// The value a reduce starts from. Combining it with any `x` gives exactly `x`, which is why a sum
/// starts from -0.0: 0.0 + -0.0 would lose the sign. A sum of nothing is still plain 0.0.
pub fn reduce_start(op: ReduceOp, dtype: DType, empty: bool) -> Scalar {
    match (op, dtype) {
        (ReduceOp::Sum, DType::F32) if !empty => Scalar::F32(-0.0),
        (ReduceOp::Sum, _) => Scalar::zero(dtype),
        (ReduceOp::Prod, _) => Scalar::one(dtype),
        (ReduceOp::Max, DType::F32) => Scalar::F32(f32::NEG_INFINITY),
        (ReduceOp::Max, DType::I32) => Scalar::I32(i32::MIN),
        (ReduceOp::Max, DType::I64) => Scalar::I64(i64::MIN),
        (ReduceOp::Max, _) => Scalar::zero(dtype),
    }
}

/// The elementwise op a reduce applies at each step.
pub fn step_op(op: ReduceOp) -> BinaryOp {
    match op {
        ReduceOp::Sum => BinaryOp::Add,
        ReduceOp::Max => BinaryOp::Max,
        ReduceOp::Prod => BinaryOp::Mul,
    }
}

pub fn reduce_step(op: ReduceOp, acc: Scalar, x: Scalar) -> Scalar {
    binary(step_op(op), acc, x).expect("add, max and multiply cannot fail")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use Scalar::*;

    #[test]
    fn integers_wrap_and_truncate() {
        let i = |op, a, b| binary(op, I32(a), I32(b)).unwrap();
        assert_eq!(i(BinaryOp::IDiv, -7, 2), I32(-3));
        assert_eq!(i(BinaryOp::Mod, -7, 2), I32(-1));
        assert_eq!(i(BinaryOp::Add, i32::MAX, 1), I32(i32::MIN));
        assert_eq!(i(BinaryOp::IDiv, i32::MIN, -1), I32(i32::MIN));
        assert_eq!(i(BinaryOp::Mod, i32::MIN, -1), I32(0));
    }

    #[test]
    fn integer_division_by_zero() {
        for op in [BinaryOp::IDiv, BinaryOp::Mod] {
            let Err(Error::Runtime(m)) = binary(op, I64(1), I64(0)) else { panic!("{op:?}") };
            assert!(m.contains(&format!("{op:?}")), "{m}");
        }
    }

    #[test]
    fn max_returns_nan_if_either_is_nan() {
        for (a, b) in [(f32::NAN, 1.0), (1.0, f32::NAN)] {
            let F32(v) = binary(BinaryOp::Max, F32(a), F32(b)).unwrap() else { panic!() };
            assert!(v.is_nan());
        }
    }

    #[test]
    fn casts_saturate() {
        assert_eq!(cast(F32(3e10), DType::I32), I32(i32::MAX));
        assert_eq!(cast(F32(f32::NAN), DType::I32), I32(0));
        assert_eq!(cast(F32(-1.0), DType::U32), U32(0));
        assert_eq!(cast(F32(f32::NAN), DType::Bool), Bool(true));
        assert_eq!(cast(I64(1 << 32), DType::I32), I32(0));
        assert_eq!(cast(I64(1 << 32), DType::Bool), Bool(true));
        assert_eq!(cast(Bool(true), DType::F32), F32(1.0));
    }

    #[test]
    fn reduce_start_changes_nothing() {
        for x in [-0.0, 0.0, 2.5, f32::NEG_INFINITY] {
            for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Prod] {
                let start = reduce_start(op, DType::F32, false);
                assert_eq!(reduce_step(op, start, F32(x)), F32(x), "{op:?} {x}");
            }
        }
        assert_eq!(reduce_start(ReduceOp::Sum, DType::F32, true), F32(0.0));
        assert_eq!(reduce_start(ReduceOp::Max, DType::I64, false), I64(i64::MIN));
    }
}
