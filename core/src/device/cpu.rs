//! The CPU device: writes C, compiles it with clang, loads the result and calls it.
//!
//! Compiled programs are kept on disk, so only the first run of a new program waits for clang.

use crate::codegen::c::c_source;
use crate::codegen::printer::{BAD_INDEX, DIVIDED_BY_ZERO};
use crate::device::{BufferId, Device};
use crate::error::{Error, Result};
use crate::lower::LoopNest;
use crate::threads::Pool;
use crate::tile::{share, tile, TileRules};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::{env, fs};

/// Generous for any vector instruction, and the size of a typical cache line.
const ALIGNMENT: usize = 64;

/// The fastest of several sizes tried on an M5 Pro. The 64 running totals fill half of the 32 vector
/// registers, which leaves room for the numbers being read.
const TILES: TileRules = TileRules { rows: 4, columns: 16, square: 4, lanes: 4, exact: false };

#[derive(Debug, Clone)]
pub struct CpuConfig {
    pub compiler: String,
    pub cache_dir: PathBuf,
    /// Gives bit-for-bit the interpreter's answers, for tests. Otherwise sums of floats are faster, but
    /// round differently: in another order, and once instead of twice when adding a product.
    pub exact: bool,
    pub threads: usize,
    /// Kernels with less work than this run on one thread. See `LoopNest::work`.
    pub share_above: usize,
}

/// Below this, waking the other threads takes longer than the work itself.
const SHARE_ABOVE: usize = 200_000;

impl CpuConfig {
    /// Reads `TENSOROPS_CC`, `TENSOROPS_CACHE` and `TENSOROPS_THREADS`.
    pub fn from_env() -> CpuConfig {
        let cache_dir = env::var_os("TENSOROPS_CACHE").map(PathBuf::from).unwrap_or_else(|| {
            let home = env::var_os("HOME").map(PathBuf::from).unwrap_or_else(env::temp_dir);
            let caches = if cfg!(target_os = "macos") { "Library/Caches" } else { ".cache" };
            home.join(caches).join("tensorops")
        });
        let compiler = env::var("TENSOROPS_CC").unwrap_or_else(|_| "clang".into());
        let threads = env::var("TENSOROPS_THREADS").ok().and_then(|n| n.parse().ok()).filter(|&n| n > 0);
        let threads = threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
        CpuConfig { compiler, cache_dir, exact: false, threads, share_above: SHARE_ABOVE }
    }
}

struct Memory {
    start: *mut u8,
    bytes: usize,
    layout: Layout,
}

// Safety: a `Memory` is the only owner of its allocation, like a `Box`.
unsafe impl Send for Memory {}

impl Memory {
    fn new(bytes: usize) -> Result<Memory> {
        // Asking for no memory at all is not allowed, so an empty buffer still gets one byte.
        let layout = Layout::from_size_align(bytes.max(1), ALIGNMENT)
            .map_err(|_| Error::Invalid(format!("cannot allocate {bytes} bytes")))?;
        // Safety: the size is at least 1.
        let start = unsafe { alloc_zeroed(layout) };
        if start.is_null() {
            return Err(Error::Runtime(format!("out of memory: could not allocate {bytes} bytes")));
        }
        Ok(Memory { start, bytes, layout })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // Safety: allocated in `new` with this layout, and freed only here.
        unsafe { dealloc(self.start, self.layout) }
    }
}

type Function = unsafe extern "C" fn(*const *mut c_void, i64, i64) -> i32;

struct Kernel {
    name: String,
    function: Function,
    /// Turns of the outermost loop.
    turns: usize,
    shared: bool,
}

pub struct CpuProgram {
    kernels: Vec<Kernel>,
    /// How many buffers the kernels expect.
    slots: usize,
    /// Keeps the code behind `kernels` in memory.
    _library: Library,
}

pub struct CpuDevice {
    config: CpuConfig,
    buffers: Mutex<HashMap<u64, Memory>>,
    next_buffer: AtomicU64,
    version: OnceLock<String>,
    /// Started by the first kernel that is large enough.
    pool: OnceLock<Pool>,
}

/// The program's buffers, for use by several threads.
struct Pointers(Vec<*mut c_void>);

// Safety: threads only read the list. What they do with the memory is up to the kernels, whose parts
// write to different places.
unsafe impl Sync for Pointers {}

impl CpuDevice {
    pub fn new(config: CpuConfig) -> CpuDevice {
        CpuDevice {
            config,
            buffers: Mutex::default(),
            next_buffer: AtomicU64::new(0),
            version: OnceLock::new(),
            pool: OnceLock::new(),
        }
    }

    fn buffers(&self) -> MutexGuard<'_, HashMap<u64, Memory>> {
        // A panic elsewhere cannot leave the map half changed, so it is still safe to use.
        self.buffers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits until no kernel is running, and lets none start until the result is dropped.
    pub fn pause(&self) -> impl Sized + '_ {
        self.buffers()
    }

    fn flags(&self) -> [&'static str; 6] {
        [
            "-O3",
            // Otherwise clang may join a multiply and an add in one kernel but not in another, and a
            // value computed in both would no longer equal itself.
            "-ffp-contract=off",
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                "-march=native"
            } else {
                "-mcpu=native"
            },
            // Integers wrap on overflow.
            "-fwrapv",
            // Nobody reads errno, and setting it would prevent vector square roots.
            "-fno-math-errno",
            "-shared",
        ]
    }

    /// Runs the compiler, giving it `input`. Returns whether it succeeded, its output and its errors.
    fn compiler(&self, args: &[&str], input: &str) -> Result<(bool, String, String)> {
        let cc = &self.config.compiler;
        let failed = |e: std::io::Error| {
            Error::MissingCompiler(format!(
                "could not run the C compiler {cc:?}: {e}. On macOS, install it with `xcode-select \
                 --install`, or set TENSOROPS_CC to another one."
            ))
        };
        let mut command = Command::new(cc);
        command.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().map_err(failed)?;
        // If it stops before reading everything, its own message says why.
        let _ = child.stdin.take().expect("stdin is piped").write_all(input.as_bytes());
        let done = child.wait_with_output().map_err(failed)?;
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        Ok((done.status.success(), text(&done.stdout), text(&done.stderr)))
    }

    /// What the compiler says about itself. Asking starts a process, so the answer is kept.
    fn version(&self) -> Result<&str> {
        if let Some(known) = self.version.get() {
            return Ok(known);
        }
        let (ok, version, stderr) = self.compiler(&["--version"], "")?;
        if !ok {
            return Err(Error::MissingCompiler(format!(
                "the C compiler {:?} does not work: {stderr}\nOn macOS, try `xcode-select --install`.",
                self.config.compiler
            )));
        }
        Ok(self.version.get_or_init(|| version))
    }

    /// Compiles `source` to `path`. Other processes see either no file or a whole one.
    fn build(&self, source: &str, path: &Path) -> Result<()> {
        static BUILDS: AtomicU64 = AtomicU64::new(0);
        let unique = format!("tmp-{}-{}", std::process::id(), BUILDS.fetch_add(1, Ordering::Relaxed));
        let unfinished = path.with_extension(unique);
        let out = unfinished.to_str().ok_or_else(|| {
            Error::Runtime(format!("the kernel cache path {} is not valid text", path.display()))
        })?;
        let args = [&self.flags()[..], &["-x", "c", "-", "-o", out, "-lm"]].concat();
        let (ok, _, stderr) = self.compiler(&args, source)?;
        if !ok {
            let _ = fs::remove_file(&unfinished);
            return Err(Error::Compile { source: source.into(), stderr });
        }
        fs::rename(&unfinished, path).map_err(|e| cache_error(path, e))
    }
}

fn cache_error(path: &Path, e: std::io::Error) -> Error {
    Error::Runtime(format!("cannot use the kernel cache at {}: {e}", path.display()))
}

/// Loads a compiled program, or says why it cannot be.
fn load(
    path: &Path,
    nests: &[LoopNest],
    share_above: usize,
) -> std::result::Result<CpuProgram, libloading::Error> {
    // Safety: the file was compiled from our own source, which runs nothing when it is loaded.
    let library = unsafe { Library::new(path)? };
    let mut kernels = vec![];
    for nest in nests {
        // Safety: `c_source` gives every kernel this signature. The library outlives the pointer,
        // because `CpuProgram` holds both.
        let function = unsafe { *library.get::<Function>(nest.name.as_bytes())? };
        kernels.push(Kernel {
            name: nest.name.clone(),
            function,
            turns: nest.loops.first().map_or(1, |l| l.size),
            shared: nest.work() >= share_above,
        });
    }
    let slots = nests.iter().flat_map(|n| &n.bufs).map(|b| b.slot + 1).max().unwrap_or(0);
    Ok(CpuProgram { kernels, slots, _library: library })
}

impl Device for CpuDevice {
    type Executable = CpuProgram;

    fn alloc(&self, bytes: usize) -> Result<BufferId> {
        let memory = Memory::new(bytes)?;
        let id = self.next_buffer.fetch_add(1, Ordering::Relaxed);
        self.buffers().insert(id, memory);
        Ok(BufferId(id))
    }

    fn free(&self, b: BufferId) {
        self.buffers().remove(&b.0);
    }

    fn write(&self, dst: BufferId, src: &[u8]) -> Result<()> {
        let buffers = self.buffers();
        let memory = find(&buffers, dst, Some(src.len()))?;
        // Safety: the sizes are equal, and `src` cannot overlap memory that only we own.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), memory.start, src.len()) };
        Ok(())
    }

    fn read(&self, src: BufferId, dst: &mut [u8]) -> Result<()> {
        let buffers = self.buffers();
        let memory = find(&buffers, src, Some(dst.len()))?;
        // Safety: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(memory.start, dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }

    fn optimise(&self, nest: LoopNest) -> Vec<LoopNest> {
        let parts = tile(nest, &TileRules { exact: self.config.exact, ..TILES }).into_iter();
        let CpuConfig { threads, share_above, .. } = self.config;
        parts.map(|part| if part.work() >= share_above { share(part, threads) } else { part }).collect()
    }

    fn describe(&self, nest: &LoopNest) -> String {
        let block: Vec<String> = nest.block.iter().map(|l| l.size.to_string()).collect();
        let block = if block.is_empty() { "1".into() } else { block.join("x") };
        let mut lanes = nest.reduce.iter().flat_map(|r| &r.passes).filter_map(|p| p.lanes.as_ref());
        let threads = if nest.work() >= self.config.share_above { self.config.threads } else { 1 };
        format!("block {block}, lanes {}, threads {threads}", lanes.next().map_or(1, |l| l.size))
    }

    fn source(&self, nests: &[LoopNest]) -> String {
        c_source(nests, self.config.exact)
    }

    fn compile(&self, nests: &[LoopNest]) -> Result<CpuProgram> {
        let source = self.source(nests);
        let share_above = self.config.share_above;
        let version = self.version()?;
        // Anything that could change the machine code is part of the name.
        let mut key = Sha256::new();
        for part in [source.as_str(), &self.flags().join(" "), version] {
            key.update(part.as_bytes());
            key.update([0]);
        }
        let dir = &self.config.cache_dir;
        fs::create_dir_all(dir).map_err(|e| cache_error(dir, e))?;
        let path = dir.join(format!("{:x}.{}", key.finalize(), env::consts::DLL_EXTENSION));
        if path.exists() {
            if let Ok(program) = load(&path, nests, share_above) {
                return Ok(program);
            }
            // A damaged file. Make it again.
            fs::remove_file(&path).map_err(|e| cache_error(&path, e))?;
        }
        self.build(&source, &path)?;
        load(&path, nests, share_above)
            .map_err(|e| Error::Runtime(format!("cannot load {}: {e}", path.display())))
    }

    fn run(&self, exe: &CpuProgram, ids: &[BufferId]) -> Result<()> {
        if ids.len() < exe.slots {
            return Err(Error::Invalid(format!(
                "the program needs {} buffers, got {}",
                exe.slots,
                ids.len()
            )));
        }
        // Holding the lock until the end stops another thread from freeing memory in use.
        let buffers = self.buffers();
        let pointers = ids.iter().map(|&b| Ok(find(&buffers, b, None)?.start.cast()));
        let pointers = Pointers(pointers.collect::<Result<_>>()?);
        for Kernel { name, function, turns, shared } in &exe.kernels {
            let pointers = &pointers;
            // Safety: every slot the kernel uses exists, and the caller promises that each buffer is
            // as large as the graph says. Every index is in range: loads from movement ops by
            // construction, and loads from `Gather` because the kernel checks them. Each turn of the
            // outermost loop writes to its own part of the output.
            let part = |start, end| unsafe { function(pointers.0.as_ptr(), start, end) };
            let code = if *shared {
                self.pool.get_or_init(|| Pool::new(self.config.threads)).run(*turns, &part)
            } else {
                part(0, *turns as i64)
            };
            match code {
                0 => {}
                BAD_INDEX => {
                    return Err(Error::Runtime(format!("Gather: an index is out of range, in kernel {name}")))
                }
                DIVIDED_BY_ZERO => {
                    return Err(Error::Runtime(format!("integer division by zero, in kernel {name}")))
                }
                code => return Err(Error::Runtime(format!("kernel {name} returned unknown code {code}"))),
            }
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{DType, Scalar};
    use crate::graph::{BinaryOp, Graph, NodeId, Op};
    use crate::interp::{eval, HostTensor};
    use crate::lower::lower;
    use crate::scalar_ops;
    use crate::schedule::schedule;
    use crate::testing::layer;
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt;

    /// An empty folder that is deleted at the end of the test.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> TempDir {
            let path = std::env::temp_dir().join(format!("tensorops-test-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn config(&self) -> CpuConfig {
            CpuConfig { compiler: "clang".into(), cache_dir: self.0.join("cache"), ..CpuConfig::from_env() }
        }

        fn device(&self) -> CpuDevice {
            CpuDevice::new(self.config())
        }

        /// A stand-in compiler that reports clang's real version, then runs `body` for anything else.
        fn fake_compiler(&self, body: &str) -> CpuConfig {
            let version = Command::new("clang").arg("--version").output().unwrap().stdout;
            fs::write(self.0.join("version"), version).unwrap();
            let script = self.0.join("cc");
            let text = format!(
                "#!/bin/sh\nif [ \"$1\" = --version ]; then echo >> '{}'; cat '{}'; exit 0; fi\n{body}\n",
                self.0.join("asked").display(),
                self.0.join("version").display()
            );
            fs::write(&script, text).unwrap();
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
            CpuConfig { compiler: script.to_str().unwrap().into(), ..self.config() }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Runs a graph. `inputs[i]` fills buffer slot `i`.
    fn run(d: &CpuDevice, g: &Graph, targets: &[NodeId], inputs: &[HostTensor]) -> Result<Vec<HostTensor>> {
        let s = schedule(g, targets, true)?;
        let is_buffer = |n: NodeId| matches!(g.node(n).op, Op::Buffer { .. });
        // Inputs first, then one slot per kernel.
        let slot_of = |n: NodeId| match g.node(n).op {
            Op::Buffer { slot } => slot as usize,
            _ => inputs.len() + s.kernels.iter().position(|k| k.root == n).unwrap(),
        };
        let nests: Vec<_> = (0..s.kernels.len())
            .map(|i| lower(g, &s.kernels[i], &format!("k{i}"), inputs.len() + i, &slot_of))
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

    fn list(data: Vec<Scalar>) -> HostTensor {
        HostTensor { dtype: data[0].dtype(), shape: vec![data.len()], data }
    }

    fn same(a: Scalar, b: Scalar) -> bool {
        let nan = |v| matches!(v, Scalar::F32(v) if v.is_nan());
        a == b || (nan(a) && nan(b) && a.dtype() == b.dtype())
    }

    fn small_layer() -> (Graph, NodeId, Vec<HostTensor>) {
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

    fn assert_layer_is_right(d: &CpuDevice) {
        let (g, y, inputs) = small_layer();
        let got = run(d, &g, &[y], &inputs).unwrap().remove(0);
        let by_slot: HashMap<u32, HostTensor> = (0..).zip(inputs).collect();
        let want = eval(&g, &[y], &by_slot).unwrap().outputs.remove(0);
        for (a, b) in got.data.iter().zip(&want.data) {
            let (Scalar::F32(a), Scalar::F32(b)) = (a, b) else { panic!() };
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{got:?}\n{want:?}");
        }
    }

    #[test]
    fn layer_matches_interpreter() {
        assert_layer_is_right(&TempDir::new("layer").device());
    }

    #[test]
    fn constants_survive() {
        let mut g = Graph::new();
        let floats =
            [0.1, 1e-45, f32::MAX, f32::MIN_POSITIVE, -0.0, 1.0, 1e16, f32::INFINITY, f32::NEG_INFINITY];
        let mut values: Vec<Scalar> = floats.map(Scalar::F32).to_vec();
        values.extend([
            Scalar::F32(f32::NAN),
            Scalar::Bool(true),
            Scalar::Bool(false),
            Scalar::U32(u32::MAX),
        ]);
        values.extend([i32::MIN, i32::MAX, -1].map(Scalar::I32));
        values.extend([i64::MIN, i64::MAX, -1].map(Scalar::I64));
        let targets: Vec<NodeId> = values.iter().map(|&v| g.constant(v)).collect();
        let dir = TempDir::new("constants");
        let got = run(&dir.device(), &g, &targets, &[]).unwrap();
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

    #[test]
    fn number_edges() {
        use BinaryOp::*;
        let dir = TempDir::new("edges");
        let d = dir.device();
        for dtype in DType::ALL {
            let values = edges(dtype);
            let n = values.len();
            // Every pair of values.
            let left: Vec<Scalar> = (0..n * n).map(|i| values[i / n]).collect();
            let right: Vec<Scalar> = (0..n * n).map(|i| values[i % n]).collect();
            let mut g = Graph::new();
            let a = g.buffer(&[n * n], dtype).unwrap();
            let b = g.buffer(&[n * n], dtype).unwrap();
            let all = [Add, Mul, Max, IDiv, Mod, Lt, Ne, And, Or, Xor];
            // The graph itself knows which ops suit this type.
            let ops: Vec<_> = all.into_iter().filter_map(|op| Some((op, g.binary(op, a, b).ok()?))).collect();
            let casts = DType::ALL.map(|to| (to, g.cast(a, to).unwrap()));
            let targets: Vec<NodeId> =
                ops.iter().map(|o| o.1).chain(casts.iter().filter(|c| c.0 != dtype).map(|c| c.1)).collect();
            let got = run(&d, &g, &targets, &[list(left.clone()), list(right.clone())]).unwrap();
            let casts = casts.iter().filter(|c| c.0 != dtype);
            for (i, (op, _)) in ops.iter().enumerate() {
                for j in 0..n * n {
                    let want = scalar_ops::binary(*op, left[j], right[j]).unwrap();
                    let got = got[i].data[j];
                    assert!(
                        same(got, want),
                        "{:?} {op:?} {:?} gave {got:?}, not {want:?}",
                        left[j],
                        right[j]
                    );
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

    #[test]
    fn the_compiler_knows_integers_wrap() {
        // Plain C may assume x + 1 < x is never true, and skip the work.
        let mut g = Graph::new();
        let x = g.buffer(&[2], DType::I32).unwrap();
        let one = g.full(Scalar::I32(1), &[2]).unwrap();
        let next = g.binary(BinaryOp::Add, x, one).unwrap();
        let y = g.binary(BinaryOp::Lt, next, x).unwrap();
        let dir = TempDir::new("wrap");
        let got = run(&dir.device(), &g, &[y], &[list(vec![Scalar::I32(5), Scalar::I32(i32::MAX)])]).unwrap();
        assert_eq!(got[0].data, [Scalar::Bool(false), Scalar::Bool(true)]);
    }

    fn i64s(values: &[i64]) -> HostTensor {
        list(values.iter().map(|&v| Scalar::I64(v)).collect())
    }

    #[test]
    fn gather_out_of_range() {
        let mut g = Graph::new();
        let x = g.buffer(&[5], DType::F32).unwrap();
        let i = g.buffer(&[2], DType::I64).unwrap();
        let y = g.gather(x, 0, i).unwrap();
        let dir = TempDir::new("gather");
        let x = HostTensor::f32s(&[5], &[0., 1., 2., 3., 4.]);
        let d = dir.device();
        assert_eq!(
            run(&d, &g, &[y], &[x.clone(), i64s(&[4, 0])]).unwrap(),
            [HostTensor::f32s(&[2], &[4., 0.])]
        );
        for bad in [-1, 5, i64::MAX, i64::MIN] {
            let r = run(&d, &g, &[y], &[x.clone(), i64s(&[0, bad])]);
            let Err(Error::Runtime(m)) = r else { panic!("{r:?}") };
            assert!(m.contains("Gather") && m.contains("k0"), "{m}");
        }
    }

    #[test]
    fn division_by_zero() {
        for op in [BinaryOp::IDiv, BinaryOp::Mod] {
            let mut g = Graph::new();
            let a = g.buffer(&[2], DType::I64).unwrap();
            let b = g.buffer(&[2], DType::I64).unwrap();
            let y = g.binary(op, a, b).unwrap();
            let dir = TempDir::new("division");
            let r = run(&dir.device(), &g, &[y], &[i64s(&[1, 1]), i64s(&[1, 0])]);
            let Err(Error::Runtime(m)) = r else { panic!("{r:?}") };
            assert!(m.contains("division by zero") && m.contains("k0"), "{m}");
        }
    }

    #[test]
    fn gather_inside_padding_is_not_checked() {
        // The index has two entries, and padding adds two more that must not be looked up.
        let mut g = Graph::new();
        let x = g.buffer(&[3], DType::F32).unwrap();
        let i = g.buffer(&[2], DType::I64).unwrap();
        let y = g.gather(x, 0, i).unwrap();
        let y = g.pad(y, &[(1, 1)]).unwrap();
        let dir = TempDir::new("padded-gather");
        let got = run(&dir.device(), &g, &[y], &[HostTensor::f32s(&[3], &[7., 8., 9.]), i64s(&[2, 1])]);
        assert_eq!(got.unwrap(), [HostTensor::f32s(&[4], &[0., 9., 8., 0.])]);
    }

    #[test]
    fn forty_doublings() {
        let mut g = Graph::new();
        let x = g.buffer(&[1], DType::F32).unwrap();
        let y = (0..40).fold(x, |x, _| g.binary(BinaryOp::Add, x, x).unwrap());
        let dir = TempDir::new("doublings");
        let got = run(&dir.device(), &g, &[y], &[HostTensor::f32s(&[1], &[1.0])]).unwrap();
        assert_eq!(got, [HostTensor::f32s(&[1], &[2f32.powi(40)])]);
    }

    #[test]
    fn second_compile_uses_cache() {
        let dir = TempDir::new("cache");
        assert_layer_is_right(&dir.device());
        assert_layer_is_right(&CpuDevice::new(dir.fake_compiler("exit 1")));
    }

    #[test]
    fn the_compiler_version_is_asked_for_once() {
        let dir = TempDir::new("version");
        let d = CpuDevice::new(dir.fake_compiler("exec clang \"$@\""));
        assert_layer_is_right(&d);
        assert_layer_is_right(&d);
        assert_eq!(fs::read_to_string(dir.0.join("asked")).unwrap().lines().count(), 1);
    }

    #[test]
    fn damaged_cache_file_is_rebuilt() {
        let dir = TempDir::new("damaged");
        assert_layer_is_right(&dir.device());
        let files: Vec<_> = fs::read_dir(dir.0.join("cache")).unwrap().map(|f| f.unwrap().path()).collect();
        assert_eq!(files.len(), 1, "{files:?}");
        // Replace the file rather than writing into it, in case the old library is still mapped.
        fs::remove_file(&files[0]).unwrap();
        fs::write(&files[0], "junk").unwrap();
        assert_layer_is_right(&dir.device());
        assert!(fs::metadata(&files[0]).unwrap().len() > 100);
    }

    #[test]
    fn missing_compiler() {
        let dir = TempDir::new("missing");
        let d = CpuDevice::new(CpuConfig { compiler: "no-such-cc".into(), ..dir.config() });
        let (g, y, inputs) = small_layer();
        let Err(Error::MissingCompiler(m)) = run(&d, &g, &[y], &inputs) else { panic!() };
        assert!(m.contains("no-such-cc") && m.contains("xcode-select --install"), "{m}");
    }

    #[test]
    fn compile_error_shows_source() {
        let dir = TempDir::new("error");
        let d = CpuDevice::new(dir.fake_compiler("echo 'bad thing' >&2; exit 1"));
        let (g, y, inputs) = small_layer();
        let Err(e) = run(&d, &g, &[y], &inputs) else { panic!() };
        assert!(matches!(e, Error::Compile { .. }));
        assert!(e.to_string().contains("bad thing") && e.to_string().contains("int32_t k0("), "{e}");
        assert_eq!(fs::read_dir(dir.0.join("cache")).unwrap().count(), 0, "left files behind");
    }

    #[test]
    fn reading_or_writing_the_wrong_size() {
        let dir = TempDir::new("sizes");
        let d = dir.device();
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

    #[test]
    fn running_with_the_wrong_buffers() {
        let dir = TempDir::new("buffers");
        let d = dir.device();
        let (g, y, _) = small_layer();
        let s = schedule(&g, &[y], true).unwrap();
        let exe = d.compile(&[lower(&g, &s.kernels[0], "k0", 3, &|n| n.0 as usize)]).unwrap();
        assert!(matches!(d.run(&exe, &[]), Err(Error::Invalid(_))));
        assert!(matches!(d.run(&exe, &[BufferId(99); 4]), Err(Error::Invalid(_))));
    }

    #[test]
    fn impossible_allocation() {
        let d = TempDir::new("alloc").device();
        assert!(d.alloc(usize::MAX).is_err());
        let empty = d.alloc(0).unwrap();
        d.read(empty, &mut []).unwrap();
    }
}
