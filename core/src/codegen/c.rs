//! Printing loop nests as C.
//!
//! The arithmetic must match `scalar_ops` exactly.

use super::printer::{used_helpers, Language, Printer};
use crate::dtype::{DType, Scalar};
use crate::graph::UnaryOp;
use crate::index::{flatten, Idx};
use crate::lower::{LoopNest, LoopVar, NestBuf};
use crate::scalar_ops::step_op;

/// Small functions for the places where C's own rules differ from ours. Only those a program uses
/// are printed.
const HELPERS: [(&str, &str); 11] = [
    // nan wins from either side.
    ("max_f32", "float max_f32(float a, float b) { return a != a || a > b ? a : b; }"),
    ("max_i32", "int32_t max_i32(int32_t a, int32_t b) { return a > b ? a : b; }"),
    ("max_u32", "uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }"),
    ("max_i64", "int64_t max_i64(int64_t a, int64_t b) { return a > b ? a : b; }"),
    // The smallest integer divided by -1 does not fit, and stops the program on some processors.
    ("div_i32", "int32_t div_i32(int32_t a, int32_t b) { return b == -1 ? 0 - a : a / b; }"),
    ("div_i64", "int64_t div_i64(int64_t a, int64_t b) { return b == -1 ? 0 - a : a / b; }"),
    ("mod_i32", "int32_t mod_i32(int32_t a, int32_t b) { return b == -1 ? 0 : a % b; }"),
    ("mod_i64", "int64_t mod_i64(int64_t a, int64_t b) { return b == -1 ? 0 : a % b; }"),
    // Out of range gives the nearest integer, and nan gives 0.
    (
        "f32_to_i32",
        "int32_t f32_to_i32(float x) {
    return x != x ? 0 : x >= 0x1p31f ? INT32_MAX : x <= -0x1p31f ? INT32_MIN : (int32_t)x;
}",
    ),
    (
        "f32_to_u32",
        "uint32_t f32_to_u32(float x) {
    return !(x > 0) ? 0 : x >= 0x1p32f ? UINT32_MAX : (uint32_t)x;
}",
    ),
    (
        "f32_to_i64",
        "int64_t f32_to_i64(float x) {
    return x != x ? 0 : x >= 0x1p63f ? INT64_MAX : x <= -0x1p63f ? INT64_MIN : (int64_t)x;
}",
    ),
];

/// One C file holding a function for each kernel:
/// `int32_t NAME(void *const *b, int64_t start, int64_t end)`. `b` is the program's list of buffers, and
/// the result is 0 or one of the codes above. Only turns `start..end` of the outermost loop run, so
/// that threads can share a kernel.
///
/// Unless `exact`, adding a product to a running sum is one instruction that rounds once. Nowhere else:
/// two kernels may compute the same value, and both must get the same bits. A reduce is never computed
/// twice.
pub fn c_source(nests: &[LoopNest], exact: bool) -> String {
    let kernels: Vec<String> = nests.iter().map(|nest| kernel(nest, exact)).collect();
    let mut out = String::from("#include <math.h>\n#include <stdint.h>\n");
    out += &used_helpers(&HELPERS, &kernels);
    for k in kernels {
        out += &format!("\n{k}");
    }
    out
}

struct C;

impl Language for C {
    fn type_name(&self, dtype: DType) -> &'static str {
        match dtype {
            DType::F32 => "float",
            DType::I32 => "int32_t",
            DType::U32 => "uint32_t",
            DType::I64 => "int64_t",
            DType::Bool => "uint8_t",
        }
    }

    fn literal(&self, v: Scalar) -> String {
        match v {
            Scalar::F32(v) if v.is_nan() => "NAN".into(),
            Scalar::F32(v) if v.is_infinite() => if v > 0.0 { "INFINITY" } else { "-INFINITY" }.into(),
            // Rust prints the shortest text that reads back as the same number.
            Scalar::F32(v) => format!("{v:?}f"),
            // C reads a minus sign and a number separately, and these numbers do not fit on their own.
            Scalar::I32(i32::MIN) => "INT32_MIN".into(),
            Scalar::I64(i64::MIN) => "INT64_MIN".into(),
            Scalar::I32(v) => v.to_string(),
            Scalar::I64(v) => format!("{v}ll"),
            Scalar::U32(v) => format!("{v}u"),
            Scalar::Bool(v) => (v as u8).to_string(),
        }
    }

    fn index_type(&self) -> &'static str {
        "int64_t"
    }

    fn unary(&self, op: UnaryOp, x: &str) -> String {
        match op {
            UnaryOp::Exp => format!("expf({x})"),
            UnaryOp::Log => format!("logf({x})"),
            UnaryOp::Sin => format!("sinf({x})"),
            UnaryOp::Sqrt => format!("sqrtf({x})"),
            UnaryOp::Recip => format!("1.0f / {x}"),
            UnaryOp::Trunc => format!("truncf({x})"),
        }
    }

    fn multiply_add(&self, x: &str, y: &str, total: &str) -> String {
        format!("fmaf({x}, {y}, {total})")
    }

    fn stop(&self, code: i32) -> String {
        format!("return {code};")
    }
}

fn kernel(nest: &LoopNest, exact: bool) -> String {
    assert_eq!(nest.team, 1, "teams are for the GPU");
    assert!(nest.matmul.is_none(), "matrix units are for the GPU");
    // There is a running total for each position of the block, and for each lane.
    let passes = nest.reduce.iter().flat_map(|r| &r.passes);
    let lanes = passes.filter_map(|p| p.lanes.as_ref()).map(|l| l.size).max().unwrap_or(1);
    let mut sizes: Vec<usize> = nest.block.iter().map(|l| l.size).collect();
    sizes.push(lanes);
    let totals: usize = sizes.iter().product();
    let acc = |lane: Idx| {
        let mut at: Vec<Idx> = nest.block.iter().map(|l| Idx::var(l.id, l.size)).collect();
        at.push(lane);
        if totals == 1 {
            "acc".to_string()
        } else {
            format!("acc[{}]", flatten(&sizes, &at))
        }
    };
    let first = acc(Idx::constant(0));
    let mut p = Printer::new(&C, first);
    // `restrict` promises that nothing else points at the output, so that stores cannot change inputs.
    // clang needs that to use vectors, but only believes it about arguments. Hence the two functions.
    let parameter = |(i, buf): (usize, &NestBuf)| match i {
        0 => format!("{} *restrict out", C.type_name(buf.dtype)),
        _ => format!("const {} *in{i}", C.type_name(buf.dtype)),
    };
    let parameters: Vec<String> = nest.bufs.iter().enumerate().map(parameter).collect();
    let arguments: Vec<String> = nest.bufs.iter().map(|buf| format!("b[{}]", buf.slot)).collect();
    if let Some((LoopVar { id, .. }, inner)) = nest.loops.split_first() {
        p.open_loop(*id, "start", "end");
        p.open_loops(inner);
    }
    if let Some(r) = &nest.reduce {
        let dtype = r.start.dtype();
        let (ty, start) = (C.type_name(dtype), C.literal(r.start));
        if totals == 1 {
            p.line(&format!("{ty} acc = {start};"));
        } else {
            p.line(&format!("{ty} acc[{totals}];"));
            p.line(&format!("for (int i = 0; i < {totals}; i++) acc[i] = {start};"));
        }
        for pass in &r.passes {
            p.open_loops(&pass.loops);
            p.open_loops(&nest.block);
            p.open_loops(pass.lanes.as_slice());
            p.push_scope();
            let total = acc(pass.lanes.as_ref().map_or(Idx::constant(0), |l| Idx::var(l.id, l.size)));
            let next = p.add_to_total(r.op, &total, &pass.value, exact);
            p.line(&format!("{total} = {next};"));
            p.pop_scope();
            p.close(pass.loops.len() + nest.block.len() + pass.lanes.iter().len());
        }
    }
    p.open_loops(&nest.block);
    if let Some(r) = &nest.reduce {
        for lane in 1..lanes {
            let (first, other) = (p.acc.clone(), acc(Idx::constant(lane as i64)));
            let sum = p.binary(step_op(r.op), r.start.dtype(), &first, &other);
            p.line(&format!("{first} = {sum};"));
        }
    }
    let value = p.value(&nest.value);
    p.line(&format!("out[{}] = {value};", nest.store_at));
    p.close(nest.loops.len() + nest.block.len());
    p.line("return 0;");
    let (name, body) = (&nest.name, p.text);
    let (parameters, arguments) = (parameters.join(", "), arguments.join(", "));
    format!(
        "static int32_t {name}_body({parameters}, int64_t start, int64_t end) {{\n{body}}}\n\n\
         int32_t {name}(void *const *b, int64_t start, int64_t end) {{\n    return {name}_body({arguments}, start, end);\n}}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{BinaryOp, Graph, NodeId, ReduceOp};
    use crate::lower::lower;
    use crate::schedule::schedule;
    use crate::testing::layer;

    fn source(g: &Graph, target: NodeId) -> String {
        let s = schedule(g, &[target], true).unwrap();
        let slot = |n: NodeId| n.0 as usize;
        c_source(&s.kernels.iter().map(|k| lower(g, k, "k0", slot(k.root), &slot)).collect::<Vec<_>>(), false)
    }

    #[test]
    fn a_layer_reads_like_hand_written_c() {
        let mut g = Graph::new();
        let x = g.buffer(&[8, 6], DType::F32).unwrap();
        let w = g.buffer(&[6, 5], DType::F32).unwrap();
        let b = g.buffer(&[5], DType::F32).unwrap();
        let y = layer(&mut g, x, w, b).unwrap();
        let c = source(&g, y);
        for line in [
            "int32_t k0(void *const *b, int64_t start, int64_t end) {",
            "for (int64_t v0 = start; v0 < end; v0++) {",
            "float acc = -0.0f;",
            "for (int64_t v2 = 0; v2 < 6; v2++) {",
            "out[5*v0 + v1] = ",
        ] {
            assert!(c.contains(line), "no {line:?} in:\n{c}");
        }
        // Only the helpers a kernel uses are printed, and a layer uses none.
        assert!(!c.contains("static inline"), "{c}");
    }

    #[test]
    fn the_output_is_a_restrict_argument() {
        // clang ignores `restrict` on local variables, and then cannot use vectors: 20 times slower.
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let y = g.binary(BinaryOp::Add, x, x).unwrap();
        let c = source(&g, y);
        assert!(c.contains("static int32_t k0_body(float *restrict out, const float *in1, "), "{c}");
        assert!(c.contains("return k0_body(b[1], b[0], start, end);"), "{c}");
    }

    #[test]
    fn forty_doublings_stay_small() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let y = (0..40).fold(x, |x, _| g.binary(BinaryOp::Add, x, x).unwrap());
        assert!(source(&g, y).lines().count() < 100);
    }

    #[test]
    fn values_made_inside_a_check_are_not_used_outside_it() {
        // x is read inside the padding check, and again outside at the same index.
        let mut g = Graph::new();
        let x = g.buffer(&[1], DType::F32).unwrap();
        let wide = g.expand(x, &[3]).unwrap();
        let padded = g.pad(wide, &[(1, 0)]).unwrap();
        let plain = g.expand(x, &[4]).unwrap();
        let y = g.binary(BinaryOp::Add, padded, plain).unwrap();
        let c = source(&g, y);
        assert_eq!(c.matches("= in1[0];").count(), 2, "{c}");
    }
    /// The device prints its own blocks and threads, so these nests are exactly as `lower` made them.
    fn golden() -> String {
        let mut g = Graph::new();
        let x = g.buffer(&[8, 6], DType::F32).unwrap();
        let w = g.buffer(&[6, 5], DType::F32).unwrap();
        let b = g.buffer(&[5], DType::F32).unwrap();
        let y = layer(&mut g, x, w, b).unwrap();
        let mut out = source(&g, y);

        let mut g = Graph::new();
        let x = g.buffer(&[5], DType::I64).unwrap();
        let at = g.buffer(&[3], DType::I64).unwrap();
        let by = g.buffer(&[5], DType::I64).unwrap();
        let taken = g.gather(x, 0, at).unwrap();
        let padded = g.pad(taken, &[(1, 1)]).unwrap();
        let divided = g.binary(BinaryOp::IDiv, padded, by).unwrap();
        let y = g.reduce(ReduceOp::Sum, divided, &[0]).unwrap();
        out += &source(&g, y);
        out
    }

    #[test]
    fn the_c_code_does_not_change() {
        assert_eq!(golden(), include_str!("c_golden.txt"));
    }
}
