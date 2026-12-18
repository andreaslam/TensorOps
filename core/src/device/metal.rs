//! The Metal device: writes Metal code, has macOS compile it, and runs it on the GPU.
//!
//! On Apple chips the GPU uses the same memory as the CPU, so writing and reading are plain copies.
//! macOS keeps compiled kernels on disk itself.

use crate::codegen::metal::{fits_i32, grid, metal_source, ERROR_SLOT, TENSOR_HEADERS, TILE_SIMDGROUPS};
use crate::device::{kernel_error, BufferId, Device};
use crate::error::{Error, Result};
use crate::lower::LoopNest;
use crate::matmul::{find_matmul, MatmulRules};
use crate::split::SplitRules;
use crate::team::{team_up, TeamRules};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLLanguageVersion, MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_int;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

// Without this, a program that has no windows may be told that there is no GPU.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

/// How many rows of a thread group to ask for. Taller groups are no faster, and flat ones are slower.
const GROUP_HEIGHT: usize = 8;

/// One team keeps a large part of the GPU busy, and 2,048 outputs do so without teams.
const TEAMS: TeamRules = TeamRules { size: 256, max_outputs: 2048, min_steps: 256, exact: false };
/// Only a reduce with very few outputs leaves the GPU idle. With 8,192 outputs a split already made an MNIST
/// layer 10 times slower, because the pieces are read far apart. Teams cover most short cases; splitting
/// matters most where a team cannot be used, such as a sum that reads through Gather.
/// Smaller matrices are not worth a kernel of their own on the matrix units.
const MATMULS: MatmulRules = MatmulRules { min_m: 32, min_n: 32, min_k: 32 };
/// Compiles only where Metal 4's matrix units are available. Checked once, when the device is made.
const MATRIX_CHECK: &str = "kernel void check(device float *a [[buffer(0)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    tensor<device float, dextents<int32_t, 2>, tensor_inline> t(a, dextents<int32_t, 2>(64, 64));
    constexpr auto shape = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<shape, execution_simdgroups<4>> product;
    auto left = t.slice(0, 0);
    auto right = t.slice(0, 0);
    product.run(left, right, t);
}
";
const SPLITS: SplitRules = SplitRules { max_outputs: 2048, min_steps: 4096, pieces: 32 };

struct Memory {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: usize,
}

// Safety: Metal buffers may be used from any thread. `MetalDevice` keeps them behind a lock, so nobody
// touches what is inside while a kernel runs.
unsafe impl Send for Memory {}

impl Memory {
    fn start(&self) -> *mut u8 {
        self.buffer.contents().as_ptr().cast()
    }
}

struct Kernel {
    name: String,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The slot of each buffer, in the order that the kernel takes them.
    slots: Vec<usize>,
    threads: MTLSize,
    group: MTLSize,
    /// Whether `threads` counts whole groups of threads, which work together on a sum or on a tile of a
    /// matrix product.
    groups: bool,
}

pub struct MetalProgram {
    kernels: Vec<Kernel>,
    /// How many buffers the kernels expect.
    slots: usize,
    /// One number for each kernel. Not 0 means that it failed.
    errors: Memory,
}

// Safety: compiled kernels never change, and may be used from any thread. `errors` is only touched by
// `run`, which holds the device's lock.
unsafe impl Send for MetalProgram {}

pub struct MetalDevice {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    buffers: Mutex<HashMap<u64, Memory>>,
    next_buffer: AtomicU64,
    exact: bool,
    /// Whether matrix products run on the matrix units.
    tensor_ops: bool,
}

fn message(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

impl MetalDevice {
    /// `exact` means never adding floats in another order, or rounding a product and a sum only once.
    pub fn new(exact: bool) -> Result<MetalDevice> {
        MetalDevice::check_process()?;
        autoreleasepool(|_| {
            let missing = || Error::Runtime("no GPU was found; use CPU".into());
            let device = MTLCreateSystemDefaultDevice().ok_or_else(missing)?;
            let queue = device.newCommandQueue().ok_or_else(missing)?;
            let buffers = Mutex::default();
            let mut gpu =
                MetalDevice { device, queue, buffers, next_buffer: AtomicU64::new(0), exact, tensor_ops: false };
            let wanted = std::env::var("TENSOROPS_TENSOR_OPS").ok().as_deref() != Some("0");
            // They add floats in another order, and older Macs do not have them.
            let source = format!("#include <metal_stdlib>\n{TENSOR_HEADERS}using namespace metal;\n{MATRIX_CHECK}");
            gpu.tensor_ops = wanted && !exact && gpu.build(&source).is_ok();
            Ok(gpu)
        })
    }

    /// The first process to call this is the only one that may use Metal. A forked child cannot: macOS ends
    /// it if it uses its parent's connection to the GPU, and does not let it compile Metal code either.
    pub fn check_process() -> Result<()> {
        static OWNER: OnceLock<u32> = OnceLock::new();
        let me = std::process::id();
        if *OWNER.get_or_init(|| me) == me {
            return Ok(());
        }
        Err(Error::Runtime(
            "Metal cannot be used in a forked process; start it with \"spawn\", or use the CPU".into(),
        ))
    }

    fn buffers(&self) -> MutexGuard<'_, HashMap<u64, Memory>> {
        // A panic elsewhere cannot leave the map half changed, so it is still safe to use.
        self.buffers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits until no kernel is running, and lets none start until the result is dropped.
    pub fn pause(&self) -> impl Sized + '_ {
        self.buffers()
    }

    fn memory(&self, bytes: usize) -> Result<Memory> {
        MetalDevice::check_process()?;
        let options = MTLResourceOptions::StorageModeShared;
        // Asking for no memory at all is not allowed, so an empty buffer still gets one byte.
        let buffer = autoreleasepool(|_| self.device.newBufferWithLength_options(bytes.max(1), options));
        let buffer = buffer
            .ok_or_else(|| Error::Runtime(format!("out of GPU memory: could not allocate {bytes} bytes")))?;
        let memory = Memory { buffer, bytes };
        // Metal does not promise that new memory is empty.
        // Safety: the buffer holds at least `bytes` bytes, and nobody else knows about it yet.
        unsafe { memory.start().write_bytes(0, bytes) };
        Ok(memory)
    }

    fn build(&self, source: &str) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let options = MTLCompileOptions::new();
        // Otherwise Metal assumes that nan and inf never happen. Newer versions of macOS call this
        // setting `mathMode`, but older ones only know this name.
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        if source.contains("matmul2d") {
            options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        }
        self.device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|e| Error::Compile { source: source.into(), stderr: message(&e) })
    }

    fn kernel(&self, library: &ProtocolObject<dyn MTLLibrary>, nest: &LoopNest) -> Result<Kernel> {
        let name = &nest.name;
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| Error::Runtime(format!("kernel {name} is missing from its own library")))?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::Runtime(format!("cannot prepare kernel {name}: {}", message(&e))))?;
        let [width, height, depth] = grid(nest);
        // Metal counts threads with 32 bits, and would leave out the rest without an error.
        if let Some(n) = [width, height, depth].into_iter().find(|&n| n > u32::MAX as usize) {
            return Err(Error::Runtime(format!(
                "a loop over {n} elements is too long for Metal; use the CPU"
            )));
        }
        let most = pipeline.maxTotalThreadsPerThreadgroup();
        let group = if nest.matmul.is_some() {
            MTLSize { width: TILE_SIMDGROUPS * pipeline.threadExecutionWidth(), height: 1, depth: 1 }
        } else if nest.team > 1 {
            MTLSize { width: nest.team, height: 1, depth: 1 }
        } else if height == 1 && depth == 1 {
            MTLSize { width: most, height: 1, depth: 1 }
        } else {
            let width = pipeline.threadExecutionWidth();
            MTLSize { width, height: (most / width).clamp(1, GROUP_HEIGHT), depth: 1 }
        };
        Ok(Kernel {
            name: name.clone(),
            pipeline,
            slots: nest.bufs.iter().map(|b| b.slot).collect(),
            threads: MTLSize { width, height, depth },
            group,
            groups: nest.team > 1 || nest.matmul.is_some(),
        })
    }
}

/// Looks up a buffer and, if a size is given, checks that it matches.
fn find(buffers: &HashMap<u64, Memory>, id: BufferId, bytes: Option<usize>) -> Result<&Memory> {
    let memory = buffers.get(&id.0).ok_or_else(|| Error::Invalid(format!("there is no buffer {}", id.0)))?;
    match bytes {
        Some(n) if n != memory.bytes => {
            Err(Error::Invalid(format!("the buffer holds {} bytes, not {n}", memory.bytes)))
        }
        _ => Ok(memory),
    }
}

impl Device for MetalDevice {
    type Executable = MetalProgram;

    fn alloc(&self, bytes: usize) -> Result<BufferId> {
        let memory = self.memory(bytes)?;
        let id = self.next_buffer.fetch_add(1, Ordering::Relaxed);
        self.buffers().insert(id, memory);
        Ok(BufferId(id))
    }

    fn free(&self, b: BufferId) {
        let memory = self.buffers().remove(&b.0);
        match MetalDevice::check_process() {
            Ok(()) => autoreleasepool(|_| drop(memory)),
            // It belongs to the parent.
            Err(_) => std::mem::forget(memory),
        }
    }

    fn write(&self, dst: BufferId, src: &[u8]) -> Result<()> {
        MetalDevice::check_process()?;
        let buffers = self.buffers();
        let memory = find(&buffers, dst, Some(src.len()))?;
        // Safety: the sizes are equal, no kernel runs while we hold the lock, and `src` cannot overlap
        // memory that only we own.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), memory.start(), src.len()) };
        Ok(())
    }

    fn read(&self, src: BufferId, dst: &mut [u8]) -> Result<()> {
        MetalDevice::check_process()?;
        let buffers = self.buffers();
        let memory = find(&buffers, src, Some(dst.len()))?;
        // Safety: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(memory.start(), dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }

    fn split_rules(&self) -> Option<SplitRules> {
        (!self.exact).then_some(SPLITS)
    }

    fn optimise(&self, mut nest: LoopNest) -> Vec<LoopNest> {
        if self.tensor_ops && fits_i32(&nest) {
            nest.matmul = find_matmul(&nest, &MATMULS);
            if nest.matmul.is_some() {
                return vec![nest];
            }
        }
        vec![team_up(nest, &TeamRules { exact: self.exact, ..TEAMS })]
    }

    fn describe(&self, nest: &LoopNest) -> String {
        let [width, height, depth] = grid(nest);
        if let Some(mm) = &nest.matmul {
            let (m, n, k) = (mm.m.size, mm.n.size, mm.k.size);
            return format!("matmul2d {m}x{n}x{k}, groups {width}x{height}x{depth}");
        }
        format!("threads {width}x{height}x{depth}, team {}", nest.team)
    }

    fn source(&self, nests: &[LoopNest]) -> String {
        metal_source(nests, self.exact)
    }

    fn compile(&self, nests: &[LoopNest]) -> Result<MetalProgram> {
        MetalDevice::check_process()?;
        autoreleasepool(|_| {
            let library = self.build(&self.source(nests))?;
            let kernels = nests.iter().map(|nest| self.kernel(&library, nest)).collect::<Result<_>>()?;
            let slots = nests.iter().flat_map(|n| &n.bufs).map(|b| b.slot + 1).max().unwrap_or(0);
            Ok(MetalProgram { kernels, slots, errors: self.memory(nests.len() * size_of::<c_int>())? })
        })
    }

    fn run(&self, exe: &MetalProgram, ids: &[BufferId]) -> Result<()> {
        MetalDevice::check_process()?;
        if ids.len() < exe.slots {
            return Err(Error::Invalid(format!(
                "the program needs {} buffers, got {}",
                exe.slots,
                ids.len()
            )));
        }
        // Holding the lock until the end stops another thread from freeing or changing memory in use.
        let buffers = self.buffers();
        let memory = ids.iter().map(|&b| find(&buffers, b, None)).collect::<Result<Vec<_>>>()?;
        // Safety: the buffer has this size, and only a run touches it, which needs the lock we hold.
        unsafe { exe.errors.start().write_bytes(0, exe.errors.bytes) };
        autoreleasepool(|_| {
            let stuck = || Error::Runtime("the GPU does not accept any work".into());
            let commands = self.queue.commandBuffer().ok_or_else(stuck)?;
            // Kernels in one plain encoder see everything that earlier ones wrote.
            let encoder = commands.computeCommandEncoder().ok_or_else(stuck)?;
            for (i, kernel) in exe.kernels.iter().enumerate() {
                encoder.setComputePipelineState(&kernel.pipeline);
                // Safety: every slot the kernel uses exists, and the caller promises that each buffer is
                // as large as the graph says. Every index is in range: loads from movement ops by
                // construction, and loads from `Gather` because the kernel checks them. Each thread
                // writes to its own part of the output.
                unsafe {
                    for (at, &slot) in kernel.slots.iter().enumerate() {
                        encoder.setBuffer_offset_atIndex(Some(&memory[slot].buffer), 0, at);
                    }
                    let offset = i * size_of::<c_int>();
                    encoder.setBuffer_offset_atIndex(Some(&exe.errors.buffer), offset, ERROR_SLOT);
                }
                if kernel.groups {
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(kernel.threads, kernel.group);
                } else {
                    encoder.dispatchThreads_threadsPerThreadgroup(kernel.threads, kernel.group);
                }
            }
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            if commands.status() != MTLCommandBufferStatus::Completed {
                let why = commands.error().map_or("no reason given".into(), |e| message(&e));
                return Err(Error::Runtime(format!("the GPU stopped the program: {why}")));
            }
            Ok(())
        })?;
        for (i, kernel) in exe.kernels.iter().enumerate() {
            // Safety: there is one number for each kernel, and the GPU is done with them.
            let code = unsafe { exe.errors.start().cast::<c_int>().add(i).read() };
            if code != 0 {
                return Err(kernel_error(code, &kernel.name));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::checks::{device_checks, i64s, list, run, same, small_layer};
    use crate::dtype::{DType, Scalar};
    use crate::graph::{BinaryOp, Graph, ReduceOp, UnaryOp};
    use crate::interp::{eval, HostTensor};
    use crate::program::{Options, Program};
    use crate::testing::layer;
    use std::collections::HashMap;

    fn gpu() -> MetalDevice {
        MetalDevice::new(false).expect("these tests need a Metal GPU")
    }

    device_checks!((|_| (gpu(), ())), ignore = "needs a Metal GPU");

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn memory_starts_at_zero_and_keeps_what_is_written() {
        let d = gpu();
        for bytes in [0, 1, 4096] {
            // The second time, Metal may hand out the same memory again.
            for _ in 0..2 {
                let b = d.alloc(bytes).unwrap();
                let mut back = vec![9; bytes];
                d.read(b, &mut back).unwrap();
                assert!(back.iter().all(|&x| x == 0));
                d.write(b, &vec![7; bytes]).unwrap();
                d.read(b, &mut back).unwrap();
                assert!(back.iter().all(|&x| x == 7));
                d.free(b);
            }
        }
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn matmuls_use_the_matrix_units_and_agree_with_the_interpreter() {
        let d = gpu();
        let mut g = Graph::new();
        let x = g.buffer(&[64, 96], DType::F32).unwrap();
        let w = g.buffer(&[96, 48], DType::F32).unwrap();
        let b = g.buffer(&[48], DType::F32).unwrap();
        // A bias and an activation after the sum, which must run before the store.
        let y = layer(&mut g, x, w, b).unwrap();
        let spread = |n: usize, k: f32| (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) * k).collect::<Vec<_>>();
        let inputs: HashMap<u32, HostTensor> = HashMap::from([
            (0, HostTensor::f32s(&[64, 96], &spread(64 * 96, 0.01))),
            (1, HostTensor::f32s(&[96, 48], &spread(96 * 48, 0.02))),
            (2, HostTensor::f32s(&[48], &spread(48, 0.1))),
        ]);
        let want = eval(&g, &[y], &inputs).unwrap().outputs.remove(0);
        let options = Options { fuse: true, debug: 0, split: true, reuse: true };
        let p = Program::compile(&d, &mut g, &[y], &options).unwrap();
        assert!(p.source().contains("matmul2d"), "{}", p.source());
        let got = p.run(&d, &inputs).unwrap().outputs.remove(0);
        for (a, b) in got.data.iter().zip(&want.data) {
            let (Scalar::F32(a), Scalar::F32(b)) = (a, b) else { panic!() };
            assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{a} against {b}");
        }
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn a_layer_matches_the_interpreter() {
        let d = gpu();
        let (g, y, inputs) = small_layer();
        let inputs: HashMap<u32, HostTensor> = (0..).zip(inputs).collect();
        let want = eval(&g, &[y], &inputs).unwrap().outputs.remove(0);
        for fuse in [true, false] {
            let p = Program::compile(&d, &mut g.clone(), &[y], &Options { fuse, debug: 0, split: true, reuse: true }).unwrap();
            let got = p.run(&d, &inputs).unwrap().outputs.remove(0);
            for (a, b) in got.data.iter().zip(&want.data) {
                let (Scalar::F32(a), Scalar::F32(b)) = (a, b) else { panic!() };
                assert!((a - b).abs() <= 1e-6 * b.abs(), "{got:?}\n{want:?}");
            }
        }
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn special_numbers_match_the_interpreter() {
        use UnaryOp::*;
        let x = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0, -0.0, 1e9].map(Scalar::F32);
        let mut g = Graph::new();
        let a = g.buffer(&[x.len()], DType::F32).unwrap();
        let ops = [Exp, Log, Sin, Sqrt, Recip, Trunc];
        let targets = ops.map(|op| g.unary(op, a).unwrap());
        let got = run(&gpu(), &g, &targets, &[list(x.to_vec())]).unwrap();
        for (op, got) in ops.iter().zip(got) {
            for (&x, got) in x.iter().zip(got.data) {
                let want = crate::scalar_ops::unary(*op, x);
                let (Scalar::F32(a), Scalar::F32(b)) = (got, want) else { panic!() };
                assert!(same(got, want) || (a - b).abs() <= 3e-7 * b.abs(), "{op:?} {x:?}: {a}, not {b}");
            }
        }
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn a_bad_index_names_its_kernel() {
        let d = gpu();
        let mut g = Graph::new();
        let x = g.buffer(&[5], DType::F32).unwrap();
        let at = g.buffer(&[1], DType::I64).unwrap();
        let first = g.unary(UnaryOp::Exp, x).unwrap();
        let taken = g.gather(x, 0, at).unwrap();
        let last = g.unary(UnaryOp::Sqrt, x).unwrap();
        let x = HostTensor::f32s(&[5], &[0., 1., 2., 3., 4.]);
        // The last one is 1 if it is cut to 32 bits.
        for bad in [9, -1, (1 << 32) + 1] {
            let Err(Error::Runtime(m)) = run(&d, &g, &[first, taken, last], &[x.clone(), i64s(&[bad])])
            else {
                panic!("{bad} was accepted")
            };
            assert!(m.contains("out of range") && m.contains("k1"), "{m}");
        }
        // The error does not stick.
        let got = run(&d, &g, &[first, taken, last], &[x, i64s(&[3])]).unwrap();
        assert_eq!(got[1], HostTensor::f32s(&[1], &[3.0]));
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn thirty_buffers_fit_in_one_kernel() {
        let mut g = Graph::new();
        let inputs: Vec<_> = (0..29).map(|_| g.buffer(&[3], DType::F32).unwrap()).collect();
        let sum = inputs.iter().copied().reduce(|a, b| g.binary(BinaryOp::Add, a, b).unwrap()).unwrap();
        let data: Vec<_> = (0..29).map(|i| HostTensor::f32s(&[3], &[i as f32; 3])).collect();
        assert_eq!(run(&gpu(), &g, &[sum], &data).unwrap(), [HostTensor::f32s(&[3], &[406.0; 3])]);
        let d = gpu();
        let p = Program::compile(&d, &mut g, &[sum], &Options { fuse: true, debug: 0, split: true, reuse: true }).unwrap();
        assert!(p.source().contains("buffer(29)") && p.kernel_count() == 1);
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn too_much_memory_is_an_error() {
        let Err(Error::Runtime(m)) = gpu().alloc(1 << 50) else { panic!() };
        assert!(m.contains("1125899906842624 bytes"), "{m}");
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn code_that_does_not_compile_shows_the_source_and_the_message() {
        let Err(e) = gpu().build("kernel void k0() { nonsense; }") else { panic!() };
        let m = e.to_string();
        assert!(m.contains("kernel void k0()") && m.contains("undeclared identifier"), "{m}");
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn long_reduces_match_the_interpreter() {
        use ReduceOp::*;
        const N: usize = 100_003;
        let d = gpu();
        let mut g = Graph::new();
        let x = g.buffer(&[N], DType::F32).unwrap();
        let wide = g.buffer(&[3, N / 3], DType::I32).unwrap();
        let targets = [
            g.reduce(Sum, x, &[0]).unwrap(),
            g.reduce(Max, x, &[0]).unwrap(),
            g.reduce(Prod, x, &[0]).unwrap(),
            g.reduce(Sum, wide, &[0, 1]).unwrap(),
            g.reduce(Prod, wide, &[1]).unwrap(),
        ];
        // Whole numbers, so that rounding plays no part. The product is of 1s, a few 2s and one -1.
        let mut values: Vec<f32> = (0..N).map(|i| if i % 9001 == 5 { 2.0 } else { 1.0 }).collect();
        values[77_777] = -1.0;
        let whole = (0..N / 3 * 3).map(|i| Scalar::I32((i as i32 * 7919) | 1)).collect();
        let inputs = HashMap::from([
            (0, HostTensor::f32s(&[N], &values)),
            (1, HostTensor { dtype: DType::I32, shape: vec![3, N / 3], data: whole }),
        ]);
        let want = eval(&g, &targets, &inputs).unwrap();
        let p = Program::compile(&d, &mut g, &targets, &Options { fuse: true, debug: 0, split: true, reuse: true }).unwrap();
        assert_eq!(p.source().matches("threadgroup_barrier(").count(), 5, "{}", p.source());
        assert_eq!(p.run(&d, &inputs).unwrap(), want);
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn nan_wins_a_long_maximum_from_anywhere() {
        let d = gpu();
        let mut g = Graph::new();
        let x = g.buffer(&[5000], DType::F32).unwrap();
        let y = g.reduce(ReduceOp::Max, x, &[0]).unwrap();
        for at in [0, 255, 256, 2500, 4999] {
            let mut values = vec![1.0; 5000];
            values[at] = f32::NAN;
            let got = run(&d, &g, &[y], &[HostTensor::f32s(&[5000], &values)]).unwrap();
            assert!(matches!(got[0].data[0], Scalar::F32(v) if v.is_nan()), "{at}");
        }
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn a_bad_index_inside_a_long_sum_is_an_error() {
        let mut g = Graph::new();
        let x = g.buffer(&[5], DType::F32).unwrap();
        let at = g.buffer(&[5000], DType::I64).unwrap();
        let taken = g.gather(x, 0, at).unwrap();
        let y = g.reduce(ReduceOp::Sum, taken, &[0]).unwrap();
        let mut index = vec![1; 5000];
        index[2600] = 5;
        let r = run(&gpu(), &g, &[y], &[HostTensor::f32s(&[5], &[1.0; 5]), i64s(&index)]);
        assert!(matches!(&r, Err(Error::Runtime(m)) if m.contains("out of range")), "{r:?}");
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn more_threads_than_metal_can_count_is_an_error() {
        let d = gpu();
        for (size, fits) in [(1 << 32, false), ((1 << 32) - 1, true)] {
            let mut g = Graph::new();
            let [a, b] = [(); 2].map(|_| {
                let one = g.buffer(&[1], DType::Bool).unwrap();
                g.expand(one, &[size]).unwrap()
            });
            let y = g.binary(BinaryOp::Xor, a, b).unwrap();
            let r = Program::compile(&d, &mut g, &[y], &Options { fuse: true, debug: 0, split: true, reuse: true }).map(|_| ());
            match r {
                Ok(()) => assert!(fits, "{size}"),
                Err(e) => assert!(!fits && e.to_string().contains("4294967296"), "{size}: {e}"),
            }
        }
    }
}
