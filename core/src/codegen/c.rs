//! Printing loop nests as C.
//!
//! Each value gets its own line and its own variable, so a value used twice is computed once and the
//! output can be read from top to bottom. The arithmetic must match `scalar_ops` exactly.

use crate::dtype::{DType, Scalar};
use crate::graph::{BinaryOp, ReduceOp, UnaryOp};
use crate::index::{flatten, Idx, InRange};
use crate::lower::{Expr, ExprRef, LoopNest, LoopVar, NestBuf};
use crate::scalar_ops::step_op;
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;

/// What a kernel returns when an index given to `Gather` is out of range.
pub const BAD_INDEX: i32 = 1;
/// What a kernel returns after an integer division by zero.
pub const DIVIDED_BY_ZERO: i32 = 2;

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
    for (name, text) in HELPERS {
        if kernels.iter().any(|k| k.contains(&format!("{name}("))) {
            write!(out, "\nstatic inline {text}\n").unwrap();
        }
    }
    for k in kernels {
        write!(out, "\n{k}").unwrap();
    }
    out
}

fn c_type(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "float",
        DType::I32 => "int32_t",
        DType::U32 => "uint32_t",
        DType::I64 => "int64_t",
        DType::Bool => "uint8_t",
    }
}

fn literal(v: Scalar) -> String {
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

fn kernel(nest: &LoopNest, exact: bool) -> String {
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
    let mut p = Printer { text: String::new(), depth: 1, next: 0, acc: first, scopes: vec![HashMap::new()] };
    // `restrict` promises that nothing else points at the output, so that stores cannot change inputs.
    // clang needs that to use vectors, but only believes it about arguments. Hence the two functions.
    let parameter = |(i, buf): (usize, &NestBuf)| match i {
        0 => format!("{} *restrict out", c_type(buf.dtype)),
        _ => format!("const {} *in{i}", c_type(buf.dtype)),
    };
    let parameters: Vec<String> = nest.bufs.iter().enumerate().map(parameter).collect();
    let arguments: Vec<String> = nest.bufs.iter().map(|buf| format!("b[{}]", buf.slot)).collect();
    if let Some((LoopVar { id, .. }, inner)) = nest.loops.split_first() {
        p.open_loop(*id, "start", "end");
        p.open_loops(inner);
    }
    if let Some(r) = &nest.reduce {
        let dtype = r.start.dtype();
        let (ty, start) = (c_type(dtype), literal(r.start));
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
            p.scopes.push(HashMap::new());
            let total = acc(pass.lanes.as_ref().map_or(Idx::constant(0), |l| Idx::var(l.id, l.size)));
            let next = p.add_to_total(r.op, &total, &pass.value, exact);
            p.line(&format!("{total} = {next};"));
            p.scopes.pop();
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

struct Printer {
    text: String,
    depth: usize,
    /// Number of the next variable.
    next: usize,
    /// The result of the kernel's reduce.
    acc: String,
    /// The variable holding each value printed so far, one map for each pair of braces that limits
    /// where its variables can be used.
    scopes: Vec<HashMap<*const Expr, String>>,
}

impl Printer {
    fn line(&mut self, s: &str) {
        writeln!(self.text, "{:indent$}{s}", "", indent = self.depth * 4).unwrap();
    }

    fn open_loops(&mut self, loops: &[LoopVar]) {
        for LoopVar { id, size } in loops {
            self.open_loop(*id, "0", &size.to_string());
        }
    }

    fn open_loop(&mut self, id: u32, start: &str, end: &str) {
        self.line(&format!("for (int64_t v{id} = {start}; v{id} < {end}; v{id}++) {{"));
        self.depth += 1;
    }

    fn close(&mut self, braces: usize) {
        for _ in 0..braces {
            self.depth -= 1;
            self.line("}");
        }
    }

    /// The running total `acc` after `value` is added to it.
    fn add_to_total(&mut self, op: ReduceOp, acc: &str, value: &ExprRef, exact: bool) -> String {
        let dtype = value.dtype();
        match (op, &**value) {
            (ReduceOp::Sum, Expr::Binary(BinaryOp::Mul, a, b)) if !exact && dtype == DType::F32 => {
                let (x, y) = (self.value(a), self.value(b));
                format!("fmaf({x}, {y}, {acc})")
            }
            _ => {
                let x = self.value(value);
                self.binary(step_op(op), dtype, acc, &x)
            }
        }
    }

    fn new_name(&mut self) -> String {
        self.next += 1;
        format!("t{}", self.next - 1)
    }

    /// Prints whatever is needed to compute `e`, and returns the variable or constant holding it.
    fn value(&mut self, e: &ExprRef) -> String {
        let key = Rc::as_ptr(e);
        if let Some(name) = self.scopes.iter().rev().find_map(|s| s.get(&key)) {
            return name.clone();
        }
        let ty = c_type(e.dtype());
        let text = match &**e {
            Expr::Const(v) => return literal(*v),
            Expr::Acc(_) => return self.acc.clone(),
            Expr::Index(at, _) => format!("({ty})({at})"),
            Expr::Load { buf, at, .. } => format!("in{buf}[{at}]"),
            Expr::Cast(to, a) => {
                let x = self.value(a);
                match (a.dtype(), to) {
                    (DType::F32, DType::I32 | DType::U32 | DType::I64) => {
                        format!("f32_to_{}({x})", to.name())
                    }
                    (_, DType::Bool) => format!("{x} != 0"),
                    _ => format!("({ty}){x}"),
                }
            }
            Expr::Unary(op, a) => {
                let x = self.value(a);
                match op {
                    UnaryOp::Exp => format!("expf({x})"),
                    UnaryOp::Log => format!("logf({x})"),
                    UnaryOp::Sin => format!("sinf({x})"),
                    UnaryOp::Sqrt => format!("sqrtf({x})"),
                    UnaryOp::Recip => format!("1.0f / {x}"),
                    UnaryOp::Trunc => format!("truncf({x})"),
                }
            }
            Expr::Binary(op, a, b) => {
                let (x, y) = (self.value(a), self.value(b));
                self.binary(*op, a.dtype(), &x, &y)
            }
            Expr::Where(c, a, b) => {
                let (c, x, y) = (self.value(c), self.value(a), self.value(b));
                format!("{c} ? {x} : {y}")
            }
            Expr::Gate { valid, value } => {
                let name = self.new_name();
                self.line(&format!("{ty} {name} = 0;"));
                let checks: Vec<String> = valid.iter().map(check).collect();
                self.line(&format!("if ({}) {{", checks.join(" && ")));
                self.depth += 1;
                self.scopes.push(HashMap::new());
                let x = self.value(value);
                self.line(&format!("{name} = {x};"));
                self.scopes.pop();
                self.close(1);
                return self.remember(key, name);
            }
            Expr::Gather { var, size, index, value } => {
                let i = self.value(index);
                self.line(&format!("const int64_t v{var} = {i};"));
                self.line(&format!("if (v{var} < 0 || v{var} >= {size}) return {BAD_INDEX};"));
                let x = self.value(value);
                return self.remember(key, x);
            }
        };
        let name = self.new_name();
        self.line(&format!("const {ty} {name} = {text};"));
        self.remember(key, name)
    }

    fn remember(&mut self, key: *const Expr, name: String) -> String {
        self.scopes.last_mut().expect("there is always one scope").insert(key, name.clone());
        name
    }

    fn binary(&mut self, op: BinaryOp, dtype: DType, x: &str, y: &str) -> String {
        match op {
            BinaryOp::Add => format!("{x} + {y}"),
            BinaryOp::Mul => format!("{x} * {y}"),
            BinaryOp::Max => format!("max_{}({x}, {y})", dtype.name()),
            BinaryOp::Lt => format!("{x} < {y}"),
            BinaryOp::Ne => format!("{x} != {y}"),
            BinaryOp::And => format!("{x} & {y}"),
            BinaryOp::Or => format!("{x} | {y}"),
            BinaryOp::Xor => format!("{x} ^ {y}"),
            BinaryOp::IDiv | BinaryOp::Mod => {
                self.line(&format!("if ({y} == 0) return {DIVIDED_BY_ZERO};"));
                let (name, sign) = if op == BinaryOp::IDiv { ("div", "/") } else { ("mod", "%") };
                match dtype {
                    DType::U32 => format!("{x} {sign} {y}"),
                    _ => format!("{name}_{}({x}, {y})", dtype.name()),
                }
            }
        }
    }
}

/// A range check, without the sides that always hold.
fn check(r: &InRange) -> String {
    let (lo, hi) = r.idx.bounds();
    let mut sides = vec![];
    if lo < r.lo {
        sides.push(format!("{} >= {}", r.idx, r.lo));
    }
    if hi >= r.hi {
        sides.push(format!("{} < {}", r.idx, r.hi));
    }
    if sides.is_empty() {
        return "1".into();
    }
    sides.join(" && ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Graph, NodeId};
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
}
