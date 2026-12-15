//! Element types, and single values of those types.

use crate::error::{Error, Result};
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    I32,
    U32,
    I64,
    Bool,
}

impl DType {
    pub const ALL: [DType; 5] = [DType::F32, DType::I32, DType::U32, DType::I64, DType::Bool];

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::I64 => 8,
            DType::Bool => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::I64 => "i64",
            DType::Bool => "bool",
        }
    }

    pub fn parse(name: &str) -> Result<DType> {
        DType::ALL
            .into_iter()
            .find(|d| d.name() == name)
            .ok_or_else(|| Error::Invalid(format!("unknown type {name:?}; use f32, i32, u32, i64 or bool")))
    }

    pub fn is_int(self) -> bool {
        matches!(self, DType::I32 | DType::U32 | DType::I64)
    }
}

/// One value. Equality compares bits, so `0.0` and `-0.0` differ and `nan` equals itself. The graph
/// relies on this to store identical constants once without mixing up different ones.
#[derive(Debug, Clone, Copy)]
pub enum Scalar {
    F32(f32),
    I32(i32),
    U32(u32),
    I64(i64),
    Bool(bool),
}

impl Scalar {
    pub fn dtype(self) -> DType {
        match self {
            Scalar::F32(_) => DType::F32,
            Scalar::I32(_) => DType::I32,
            Scalar::U32(_) => DType::U32,
            Scalar::I64(_) => DType::I64,
            Scalar::Bool(_) => DType::Bool,
        }
    }

    pub fn from_f64(v: f64, dtype: DType) -> Scalar {
        match dtype {
            DType::F32 => Scalar::F32(v as f32),
            DType::I32 => Scalar::I32(v as i32),
            DType::U32 => Scalar::U32(v as u32),
            DType::I64 => Scalar::I64(v as i64),
            DType::Bool => Scalar::Bool(v != 0.0),
        }
    }

    pub fn zero(dtype: DType) -> Scalar {
        Scalar::from_f64(0.0, dtype)
    }

    pub fn one(dtype: DType) -> Scalar {
        Scalar::from_f64(1.0, dtype)
    }

    pub fn to_bytes(self) -> Vec<u8> {
        match self {
            Scalar::F32(v) => v.to_ne_bytes().to_vec(),
            Scalar::I32(v) => v.to_ne_bytes().to_vec(),
            Scalar::U32(v) => v.to_ne_bytes().to_vec(),
            Scalar::I64(v) => v.to_ne_bytes().to_vec(),
            Scalar::Bool(v) => vec![v as u8],
        }
    }

    /// `bytes` must hold exactly `dtype.size()` bytes.
    pub fn from_bytes(dtype: DType, bytes: &[u8]) -> Scalar {
        match dtype {
            DType::F32 => Scalar::F32(f32::from_ne_bytes(bytes.try_into().unwrap())),
            DType::I32 => Scalar::I32(i32::from_ne_bytes(bytes.try_into().unwrap())),
            DType::U32 => Scalar::U32(u32::from_ne_bytes(bytes.try_into().unwrap())),
            DType::I64 => Scalar::I64(i64::from_ne_bytes(bytes.try_into().unwrap())),
            DType::Bool => Scalar::Bool(bytes[0] != 0),
        }
    }

    fn bits(self) -> u64 {
        match self {
            Scalar::F32(v) => v.to_bits() as u64,
            Scalar::I32(v) => v as u32 as u64,
            Scalar::U32(v) => v as u64,
            Scalar::I64(v) => v as u64,
            Scalar::Bool(v) => v as u64,
        }
    }
}

impl PartialEq for Scalar {
    fn eq(&self, other: &Scalar) -> bool {
        self.dtype() == other.dtype() && self.bits() == other.bits()
    }
}

impl Eq for Scalar {}

impl Hash for Scalar {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dtype().hash(state);
        self.bits().hash(state);
    }
}
