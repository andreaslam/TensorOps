//! Printing loop nests as Metal, Apple's language for the GPU.
//!
//! The outer loops of a C kernel run one after another. Here they disappear: every position of those
//! loops is a thread of its own, and the GPU says which one through `gid`. With a team, it is a group of
//! threads, and `member` says which one of the group.

use super::printer::{used_helpers, Language, Printer, BAD_INDEX};
use crate::dtype::{DType, Scalar};
use crate::graph::UnaryOp;
use crate::index::Idx;
use crate::lower::{expressions, Expr, LoopNest, LoopVar, NestBuf};
use crate::matmul::{Group, Matmul};
use crate::scalar_ops::step_op;

/// Where a kernel reports an error. The data uses the slots before this one.
pub const ERROR_SLOT: usize = 30;

/// Small functions for the places where Metal's own rules differ from ours. They match those in `c.rs`.
const HELPERS: [(&str, &str); 13] = [
    // nan wins from either side.
    ("max_f32", "float max_f32(float a, float b) { return a != a || a > b ? a : b; }"),
    ("max_i32", "int max_i32(int a, int b) { return a > b ? a : b; }"),
    ("max_u32", "uint max_u32(uint a, uint b) { return a > b ? a : b; }"),
    ("max_i64", "long max_i64(long a, long b) { return a > b ? a : b; }"),
    // The smallest integer divided by -1 does not fit.
    ("div_i32", "int div_i32(int a, int b) { return b == -1 ? int(0u - uint(a)) : a / b; }"),
    ("div_i64", "long div_i64(long a, long b) { return b == -1 ? long(0ul - ulong(a)) : a / b; }"),
    ("mod_i32", "int mod_i32(int a, int b) { return b == -1 ? 0 : a % b; }"),
    ("mod_i64", "long mod_i64(long a, long b) { return b == -1 ? 0 : a % b; }"),
    // Otherwise Apple's compiler makes 4294967295u / x wrong where x is 3. Seen on macOS 27.2 with an M5 Pro.
    ("div_u32", "uint div_u32(uint a, uint b) { volatile uint x = a; return x / b; }"),
    ("mod_u32", "uint mod_u32(uint a, uint b) { volatile uint x = a; return x % b; }"),
    // Out of range gives the nearest integer, and nan gives 0.
    (
        "f32_to_i32",
        "int f32_to_i32(float x) {
    return x != x ? 0 : x >= 0x1p31f ? INT_MAX : x <= -0x1p31f ? INT_MIN : (int)x;
}",
    ),
    (
        "f32_to_u32",
        "uint f32_to_u32(float x) {
    return !(x > 0) ? 0 : x >= 0x1p32f ? UINT_MAX : (uint)x;
}",
    ),
    (
        "f32_to_i64",
        "long f32_to_i64(float x) {
    return x != x ? 0 : x >= 0x1p63f ? LONG_MAX : x <= -0x1p63f ? LONG_MIN : (long)x;
}",
    ),
];

/// One Metal file holding a function for each kernel. Its buffers are bound in the order of
/// `LoopNest::bufs`.
///
/// Unless `exact`, adding a product to a running sum rounds once, as in `c_source`.
pub fn metal_source(nests: &[LoopNest], exact: bool) -> String {
    let kernels: Vec<String> = nests.iter().map(|nest| kernel(nest, exact)).collect();
    // Otherwise Metal may join a multiply and an add in one kernel but not in another, and a value
    // computed in both would no longer equal itself.
    let mut out = String::from("#include <metal_stdlib>\n");
    if nests.iter().any(|n| n.matmul.is_some()) {
        out += TENSOR_HEADERS;
    }
    out += "#pragma METAL fp contract(off)\nusing namespace metal;\n";
    out += &used_helpers(&HELPERS, &kernels);
    for k in kernels {
        out += &format!("\n{k}");
    }
    out
}

/// What a kernel that uses the matrix units needs. Only Metal 4 has them.
pub const TENSOR_HEADERS: &str = "#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
";

/// Each group of threads computes this many rows and columns of a matrix product with the matrix units.
pub const TILE_ROWS: usize = 64;
pub const TILE_COLUMNS: usize = 32;
/// Threads per group of a matrix product, in SIMD groups of 32.
pub const TILE_SIMDGROUPS: usize = 4;

/// Threads come in rows this wide. A narrower last loop leaves most of each row idle.
const ROW: usize = 32;

/// The loops that become threads. A loop that runs once needs none.
fn thread_loops(nest: &LoopNest) -> Vec<&LoopVar> {
    nest.loops.iter().filter(|l| l.size != 1).collect()
}

/// How many threads, or teams of them, run a nest: the last loop, the one before it, and all the others together.
///
/// For a matrix product it counts groups of threads instead: one for each tile of the result, and each
/// batch.
pub fn grid(nest: &LoopNest) -> [usize; 3] {
    if let Some(mm) = &nest.matmul {
        let batches = mm.batch.iter().map(|v| v.size).product();
        return [mm.n.size.div_ceil(TILE_COLUMNS), mm.m.size.div_ceil(TILE_ROWS), batches];
    }
    if in_one_line(nest) {
        return [thread_loops(nest).iter().map(|l| l.size).product(), 1, 1];
    }
    let mut sizes = thread_loops(nest).into_iter().rev().map(|l| l.size);
    [sizes.next().unwrap_or(1), sizes.next().unwrap_or(1), sizes.product()]
}

/// Whether the threads are numbered in one line, from which each works out all its loop variables. That is
/// for a last loop narrower than a row of threads, such as the 3 pixels of a convolution's window.
fn in_one_line(nest: &LoopNest) -> bool {
    let loops = thread_loops(nest);
    let all: usize = loops.iter().map(|l| l.size).product();
    nest.team == 1 && loops.len() > 1 && loops.last().is_some_and(|l| l.size < ROW) && all <= u32::MAX as usize
}

/// Whether every position, and every step on the way to it, fits in 32 bits. GPUs compute with those
/// much faster: it halves the time of an MNIST step. The counters of a team go up to `team` too far.
pub fn fits_i32(nest: &LoopNest) -> bool {
    let passes = nest.reduce.iter().flat_map(|r| &r.passes);
    let loops = passes.clone().flat_map(|p| &p.loops).chain(&nest.loops);
    let mut largest =
        loops.map(|l| (l.size + nest.team) as i64).max().unwrap_or(1).max(nest.store_at.magnitude());
    for e in expressions(passes.map(|p| &p.value).chain([&nest.value])) {
        largest = largest.max(match &**e {
            Expr::Index(at, _) | Expr::Load { at, .. } => at.magnitude(),
            Expr::Gate { valid, .. } => valid.iter().map(|check| check.idx.magnitude()).max().unwrap_or(0),
            Expr::Gather { size, .. } => *size as i64,
            _ => 0,
        });
    }
    largest <= i32::MAX as i64
}

struct Metal {
    index_type: &'static str,
}

impl Language for Metal {
    fn type_name(&self, dtype: DType) -> &'static str {
        match dtype {
            DType::F32 => "float",
            DType::I32 => "int",
            DType::U32 => "uint",
            DType::I64 => "long",
            DType::Bool => "uchar",
        }
    }

    fn index_type(&self) -> &'static str {
        self.index_type
    }

    fn literal(&self, v: Scalar) -> String {
        match v {
            Scalar::F32(v) if v.is_nan() => "NAN".into(),
            Scalar::F32(v) if v.is_infinite() => if v > 0.0 { "INFINITY" } else { "-INFINITY" }.into(),
            Scalar::F32(v) => format!("{v:?}f"),
            Scalar::I32(i32::MIN) => "INT_MIN".into(),
            Scalar::I64(i64::MIN) => "LONG_MIN".into(),
            Scalar::I32(v) => v.to_string(),
            Scalar::I64(v) => format!("{v}l"),
            Scalar::U32(v) => format!("{v}u"),
            Scalar::Bool(v) => (v as u8).to_string(),
        }
    }

    /// The plain versions are less accurate, and `sin(nan)` gives 0.
    fn unary(&self, op: UnaryOp, x: &str) -> String {
        match op {
            UnaryOp::Exp => format!("precise::exp({x})"),
            UnaryOp::Log => format!("precise::log({x})"),
            UnaryOp::Sin => format!("precise::sin({x})"),
            UnaryOp::Sqrt => format!("precise::sqrt({x})"),
            UnaryOp::Recip => format!("1.0f / {x}"),
            UnaryOp::Trunc => format!("trunc({x})"),
        }
    }

    fn multiply_add(&self, x: &str, y: &str, total: &str) -> String {
        format!("fma({x}, {y}, {total})")
    }

    fn stop(&self, code: i32) -> String {
        format!("{{ atomic_store_explicit(error, {code}, memory_order_relaxed); return; }}")
    }

    /// Otherwise Apple's compiler gets about one in 7,000 random programs with padding wrong: some values
    /// become 0. With only the check guarded, it is one in 200,000. Seen on macOS 27.2 with an M5 Pro.
    fn guards_checks(&self) -> bool {
        true
    }

    /// Only unsigned integers are sure to wrap.
    fn arithmetic(&self, sign: char, dtype: DType, x: &str, y: &str) -> String {
        match dtype {
            DType::I32 => format!("int(uint({x}) {sign} uint({y}))"),
            DType::I64 => format!("long(ulong({x}) {sign} ulong({y}))"),
            _ => format!("{x} {sign} {y}"),
        }
    }

    fn divide_u32(&self, sign: char, x: &str, y: &str) -> String {
        format!("{}_u32({x}, {y})", if sign == '/' { "div" } else { "mod" })
    }

    /// Checks before it converts. Otherwise a large index could turn into a small one that exists. The
    /// `volatile` is there for the same reason as in `guards_checks`: after the check, Apple's compiler
    /// sometimes reads another element.
    fn take_index(&self, var: u32, value: &str, size: usize) -> Vec<String> {
        vec![
            format!("if ({value} < 0 || {value} >= {size}) {}", self.stop(BAD_INDEX)),
            format!("volatile {} checked{var} = {value};", self.index_type),
            format!("const {} v{var} = checked{var};", self.index_type),
        ]
    }
}

fn kernel(nest: &LoopNest, exact: bool) -> String {
    assert!(nest.block.is_empty(), "blocks are for the CPU");
    if let Some(mm) = &nest.matmul {
        return matmul_kernel(nest, mm);
    }
    let metal = Metal { index_type: if fits_i32(nest) { "int" } else { "long" } };
    let mut p = Printer::new(&metal, "acc".into());
    print_position(&mut p, nest, &metal);
    let team = nest.team;
    if let Some(r) = &nest.reduce {
        let (dtype, index) = (r.start.dtype(), metal.index_type);
        let ty = metal.type_name(dtype);
        if team > 1 {
            p.line(&format!("threadgroup {ty} part[{team}];"));
        }
        p.line(&format!("{ty} acc = {};", metal.literal(r.start)));
        for pass in &r.passes {
            assert!(pass.lanes.is_none(), "lanes are for the CPU");
            match pass.loops.split_first() {
                Some((LoopVar { id, size }, rest)) if team > 1 => {
                    p.open(&format!("for ({index} v{id} = member; v{id} < {size}; v{id} += {team})"));
                    p.open_loops(rest);
                }
                _ => p.open_loops(&pass.loops),
            }
            p.push_scope();
            let next = p.add_to_total(r.op, "acc", &pass.value, exact);
            p.line(&format!("acc = {next};"));
            p.pop_scope();
            p.close(pass.loops.len());
        }
        if team > 1 {
            // Everyone hands in a part, and the first thread adds them up.
            p.line("part[member] = acc;");
            p.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
            p.line("if (member != 0) return;");
            let sum = p.binary(step_op(r.op), dtype, "acc", "part[i]");
            p.line(&format!("for (int i = 1; i < {team}; i++) acc = {sum};"));
        }
    }
    let value = p.value(&nest.value);
    p.line(&format!("out[{}] = {value};", nest.store_at));
    let parameter = |(i, buf): (usize, &NestBuf)| match i {
        0 => format!("device {} *out [[buffer(0)]]", metal.type_name(buf.dtype)),
        _ => format!("device const {} *in{i} [[buffer({i})]]", metal.type_name(buf.dtype)),
    };
    let mut parameters: Vec<String> = nest.bufs.iter().enumerate().map(parameter).collect();
    if p.text.contains("(error, ") {
        parameters.push(format!("device atomic_int *error [[buffer({ERROR_SLOT})]]"));
    }
    let mut attribute = String::new();
    if team > 1 {
        parameters.push("uint3 gid [[threadgroup_position_in_grid]]".into());
        parameters.push("uint member [[thread_index_in_threadgroup]]".into());
        attribute = format!("[[max_total_threads_per_threadgroup({team})]]\n");
    } else {
        parameters.push("uint3 gid [[thread_position_in_grid]]".into());
    }
    format!("{attribute}kernel void {}({}) {{\n{}}}\n", nest.name, parameters.join(", "), p.text)
}

/// A matrix product on the matrix units. Each group of threads multiplies one tile of rows of the left
/// operand by one tile of columns of the right one. Then every thread finishes the elements it holds with
/// the rest of the kernel, such as a bias and an activation, and stores them wherever the kernel says.
fn matmul_kernel(nest: &LoopNest, mm: &Matmul) -> String {
    assert!(fits_i32(nest), "the matrix units count with 32 bits");
    let metal = Metal { index_type: "int" };
    let mut p = Printer::new(&metal, "acc".into());
    unpack(&mut p, &mm.batch, "tgid.z", "int");
    // `in` buffers are read only, but the matrix units take plain pointers.
    let pointer = |buf: usize| format!("(device float *)in{buf}");
    let (m, n, k) = (mm.m.size, mm.n.size, mm.k.size);
    let [m_step, left_k] = mm.left.strides;
    let [right_k, n_step] = mm.right.strides;
    // The matrix units read the innermost direction of each operand from consecutive memory: a step of the
    // sum on the left, and a column on the right. Either can be read transposed instead.
    let left_turned = m_step == 1 && left_k != 1;
    let right_turned = right_k == 1 && n_step != 1;
    let row0 = format!("int(tgid.y) * {TILE_ROWS}");
    let column0 = format!("int(tgid.x) * {TILE_COLUMNS}");
    // Extents and strides list the innermost direction first.
    let left = match left_turned {
        true => ((m, k), (1, left_k), format!("{row0}, 0")),
        false => ((k, m), (1, m_step), format!("0, {row0}")),
    };
    let right = match right_turned {
        true => ((k, n), (1, n_step), format!("0, {column0}")),
        false => ((n, k), (1, right_k), format!("{column0}, 0")),
    };
    debug_assert!(left_turned || left_k == 1, "find_matmul checks the strides");
    debug_assert!(right_turned || n_step == 1, "find_matmul checks the strides");
    let tensor = |name: &str, buf: usize, base: &Idx, shape: &((usize, usize), (i64, i64), String)| {
        let ((e0, e1), (s0, s1), at) = shape;
        format!(
            "tensor<device float, dextents<int32_t, 2>, tensor_inline> {name}_all({} + ({base}), \
             dextents<int32_t, 2>({e0}, {e1}), array<int32_t, 2>{{{s0}, {s1}}});\nauto {name} = {name}_all.slice({at});",
            pointer(buf)
        )
    };
    // Each run adds to the sums, which start at 0, so a sum can be done in pieces. By default a run would
    // replace them.
    p.line(&format!(
        "constexpr auto shape = matmul2d_descriptor({TILE_ROWS}, {TILE_COLUMNS}, \
         static_cast<int>(dynamic_extent), {left_turned}, {right_turned}, false, \
         matmul2d_descriptor::mode::multiply_accumulate);"
    ));
    p.line(&format!("matmul2d<shape, execution_simdgroups<{TILE_SIMDGROUPS}>> product;"));
    // The result's type depends only on the operands' types, so operands at the first step make it.
    let first = |base: &Idx| {
        mm.outer_k.iter().fold(base.clone(), |at, v| at.substitute(v.id, &Idx::constant(0)))
    };
    for line in tensor("left0", mm.left.buf, &first(&mm.left.base), &left).lines() {
        p.line(line);
    }
    for line in tensor("right0", mm.right.buf, &first(&mm.right.base), &right).lines() {
        p.line(line);
    }
    p.line("auto sums = product.get_destination_cooperative_tensor<decltype(left0), decltype(right0), float>();");
    p.line("#pragma unroll");
    p.line("for (uint16_t i = 0; i < sums.get_capacity(); i++) if (sums.is_valid_element(i)) sums[i] = 0;");
    p.open_loops(&mm.outer_k);
    for line in tensor("left", mm.left.buf, &mm.left.base, &left).lines() {
        p.line(line);
    }
    for line in tensor("right", mm.right.buf, &mm.right.base, &right).lines() {
        p.line(line);
    }
    p.line("product.run(left, right, sums);");
    p.close(mm.outer_k.len());
    p.open("for (uint16_t i = 0; i < sums.get_capacity(); i++)");
    p.line("if (!sums.is_valid_element(i)) continue;");
    p.line("auto at = sums.get_multidimensional_index(i);");
    p.line(&format!("const int column = {column0} + at[0], row = {row0} + at[1];"));
    p.line(&format!("if (row >= {m} || column >= {n}) continue;"));
    unpack_group(&mut p, &mm.m, "row");
    unpack_group(&mut p, &mm.n, "column");
    p.line("const float acc = sums[i];");
    p.push_scope();
    let value = p.value(&nest.value);
    p.line(&format!("out[{}] = {value};", nest.store_at));
    p.pop_scope();
    p.close(1);
    let parameter = |(i, buf): (usize, &NestBuf)| match i {
        0 => format!("device {} *out [[buffer(0)]]", metal.type_name(buf.dtype)),
        _ => format!("device const {} *in{i} [[buffer({i})]]", metal.type_name(buf.dtype)),
    };
    let mut parameters: Vec<String> = nest.bufs.iter().enumerate().map(parameter).collect();
    if p.text.contains("(error, ") {
        parameters.push(format!("device atomic_int *error [[buffer({ERROR_SLOT})]]"));
    }
    parameters.push("uint3 tgid [[threadgroup_position_in_grid]]".into());
    format!("kernel void {}({}) {{\n{}}}\n", nest.name, parameters.join(", "), p.text)
}

/// Turns one number back into the variables it counts, the last one changing fastest.
fn unpack(p: &mut Printer, vars: &[LoopVar], from: &str, ty: &str) {
    let mut after = 1;
    for (i, LoopVar { id, size }) in vars.iter().enumerate().rev() {
        let at = if after == 1 { from.to_string() } else { format!("({from}) / {after}") };
        let at = if i == 0 { at } else { format!("{at} % {size}") };
        p.line(&format!("const {ty} v{id} = {at};"));
        after *= size;
    }
}

fn unpack_group(p: &mut Printer, group: &Group, from: &str) {
    unpack(p, &group.vars, from, "int");
}

/// Turns the number of a thread back into loop variables.
fn print_position(p: &mut Printer, nest: &LoopNest, metal: &Metal) {
    let loops = thread_loops(nest);
    if in_one_line(nest) {
        let vars: Vec<LoopVar> = loops.into_iter().cloned().collect();
        return unpack(p, &vars, "gid.x", metal.index_type);
    }
    let outermost = loops.first().map(|l| l.id);
    let mut before = 1;
    for (i, LoopVar { id, size }) in loops.into_iter().rev().enumerate() {
        let at = match i {
            0 => "gid.x".to_string(),
            1 => "gid.y".to_string(),
            _ => {
                let at = if before == 1 { "gid.z".to_string() } else { format!("gid.z / {before}") };
                before *= size;
                if Some(*id) == outermost {
                    at
                } else {
                    format!("{at} % {size}")
                }
            }
        };
        p.line(&format!("const {} v{id} = {at};", metal.index_type));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{BinaryOp, Graph, NodeId, ReduceOp, UnaryOp};
    use crate::lower::lower;
    use crate::schedule::schedule;
    use crate::testing::{layer, matmul};

    fn nests(g: &Graph, target: NodeId) -> Vec<LoopNest> {
        let s = schedule(g, &[target], true).unwrap();
        let slot = |n: NodeId| n.0 as usize;
        s.kernels.iter().map(|k| lower(g, k, "k0", slot(k.root), &slot)).collect()
    }

    fn source(g: &Graph, target: NodeId) -> String {
        metal_source(&nests(g, target), false)
    }

    fn assert_lines(source: &str, lines: &[&str]) {
        for line in lines {
            assert!(source.contains(line), "no {line:?} in:\n{source}");
        }
    }

    #[test]
    fn a_layer_reads_like_hand_written_metal() {
        let mut g = Graph::new();
        let x = g.buffer(&[8, 6], DType::F32).unwrap();
        let w = g.buffer(&[6, 40], DType::F32).unwrap();
        let b = g.buffer(&[40], DType::F32).unwrap();
        let y = layer(&mut g, x, w, b).unwrap();
        let s = source(&g, y);
        assert_lines(
            &s,
            &[
                "kernel void k0(device float *out [[buffer(0)]], device const float *in1 [[buffer(1)]], ",
                "const int v1 = gid.x;",
                "const int v0 = gid.y;",
                "for (int v2 = 0; v2 < 6; v2++) {",
                "acc = fma(t0, t1, acc);",
                "out[40*v0 + v1] = ",
            ],
        );
        assert_eq!(s.matches("for (").count(), 1, "{s}");
    }

    #[test]
    fn exact_sums_round_twice() {
        let mut g = Graph::new();
        let [x, w] = [(); 2].map(|_| g.buffer(&[4, 4], DType::F32).unwrap());
        let y = matmul(&mut g, x, w).unwrap();
        let s = metal_source(&nests(&g, y), true);
        assert!(s.contains("acc = acc + ") && !s.contains("fma("), "{s}");
    }

    #[test]
    fn a_narrow_last_loop_puts_the_threads_in_one_line() {
        // Otherwise a group of threads 32 wide would have only 3 of them at work in each row.
        let mut g = Graph::new();
        let x = g.buffer(&[64, 9, 3], DType::F32).unwrap();
        let y = g.unary(UnaryOp::Exp, x).unwrap();
        assert_eq!(grid(&nests(&g, y)[0]), [1728, 1, 1]);
        assert_lines(
            &source(&g, y),
            &["const int v2 = gid.x % 3;", "const int v1 = (gid.x) / 3 % 9;", "const int v0 = (gid.x) / 27;"],
        );
    }

    #[test]
    fn four_loops_unpack_the_third_coordinate() {
        let mut g = Graph::new();
        let x = g.buffer(&[2, 3, 4, 40], DType::F32).unwrap();
        let y = g.unary(UnaryOp::Exp, x).unwrap();
        assert_eq!(grid(&nests(&g, y)[0]), [40, 4, 6]);
        assert_lines(
            &source(&g, y),
            &[
                "const int v3 = gid.x;",
                "const int v2 = gid.y;",
                "const int v1 = gid.z % 3;",
                "const int v0 = gid.z / 3;",
            ],
        );
    }

    #[test]
    fn loops_that_run_once_need_no_threads() {
        let mut g = Graph::new();
        let x = g.buffer(&[7, 1, 1], DType::F32).unwrap();
        let y = g.unary(UnaryOp::Exp, x).unwrap();
        assert_eq!(grid(&nests(&g, y)[0]), [7, 1, 1]);
    }

    #[test]
    fn maths_uses_the_precise_versions() {
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::F32).unwrap();
        let ops = [UnaryOp::Exp, UnaryOp::Log, UnaryOp::Sin, UnaryOp::Sqrt];
        let y = ops.into_iter().fold(x, |x, op| g.unary(op, x).unwrap());
        assert_lines(
            &source(&g, y),
            &["precise::exp(", "precise::log(", "precise::sin(", "precise::sqrt(", "fp contract(off)"],
        );
    }

    #[test]
    fn large_arrays_use_long_indices() {
        let index_type = |shape: &[usize]| {
            let mut g = Graph::new();
            let x = g.buffer(shape, DType::F32).unwrap();
            let y = g.unary(UnaryOp::Exp, x).unwrap();
            let s = source(&g, y);
            s[..s.find(" v0 = ").unwrap()].split(' ').next_back().unwrap().to_string()
        };
        assert_eq!(index_type(&[70_000, 70_000]), "long");
        assert_eq!(index_type(&[1_000, 1_000]), "int");
    }

    /// The counter goes past the end by up to a whole team before the loop stops.
    #[test]
    fn counters_of_teams_do_not_overflow() {
        let counter = |size: usize| {
            let mut g = Graph::new();
            let x = g.buffer(&[size], DType::F32).unwrap();
            let y = g.reduce(ReduceOp::Sum, x, &[0]).unwrap();
            let mut nests = nests(&g, y);
            nests[0].team = 256;
            let s = metal_source(&nests, false);
            s.split("for (").nth(1).unwrap().split(' ').next().unwrap().to_string()
        };
        assert_eq!(counter(i32::MAX as usize), "long");
        assert_eq!(counter(i32::MAX as usize - 256), "int");
    }

    #[test]
    fn gather_checks_before_it_narrows() {
        let mut g = Graph::new();
        let x = g.buffer(&[5], DType::F32).unwrap();
        let at = g.buffer(&[3], DType::I64).unwrap();
        let y = g.gather(x, 0, at).unwrap();
        let s = source(&g, y);
        let read = s.find("const long t0 = in").unwrap();
        let check = s.find("if (t0 < 0 || t0 >= 5) {").unwrap();
        let narrow = s.find("volatile int checked1 = t0;").unwrap();
        assert!(read < check && check < narrow, "{s}");
    }

    #[test]
    fn only_kernels_that_can_fail_take_the_error_buffer() {
        let mut g = Graph::new();
        let [a, b] = [(); 2].map(|_| g.buffer(&[4], DType::I32).unwrap());
        let sum = g.binary(BinaryOp::Add, a, b).unwrap();
        let ratio = g.binary(BinaryOp::IDiv, a, b).unwrap();
        assert!(!source(&g, sum).contains("buffer(30)"));
        assert_lines(&source(&g, ratio), &["device atomic_int *error [[buffer(30)]]", "div_i32("]);
    }

    #[test]
    fn integers_wrap() {
        // Metal, like C, does not say what happens when a signed integer overflows.
        let mut g = Graph::new();
        let x = g.buffer(&[4], DType::I32).unwrap();
        let y = g.reduce(ReduceOp::Sum, x, &[0]).unwrap();
        assert_lines(&source(&g, y), &["acc = int(uint(acc) + uint(t0));"]);
    }
}
