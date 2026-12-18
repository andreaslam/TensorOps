//! A thin Python wrapper, used by the tests to compare against NumPy and PyTorch.
//!
//! Python refers to nodes by number. Every call into the compiler goes through `guard`.

use crate::autograd;
use crate::device::cpu::{CpuConfig, CpuDevice};
use crate::device::metal::MetalDevice;
use crate::device::Device;
use crate::dtype::{DType, Scalar};
use crate::engine::{Array, Engine};
use crate::error::{guard, Error, Result};
use crate::graph::{BinaryOp, Graph, Node, NodeId, Op, ReduceOp, UnaryOp};
use crate::interp::{self, HostTensor, RunResult};
use crate::program::{Options, Program};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes};
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::OnceLock;

impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        match e {
            Error::Invalid(_) => PyValueError::new_err(e.to_string()),
            _ => PyRuntimeError::new_err(e.to_string()),
        }
    }
}

#[pyclass(name = "Graph")]
#[derive(Default)]
struct PyGraph {
    graph: Graph,
    /// The node number of each buffer slot.
    buffers: Vec<u32>,
}

type Outputs<'py> = (Vec<Bound<'py, PyBytes>>, HashMap<u32, Bound<'py, PyBytes>>);

/// A device that Python can ask for by name. Everything that runs on it in this process goes through one
/// engine.
trait Backend: Device<Executable: Send> + Sized + Send + Sync + 'static {
    const NAME: &'static str;
    fn engine() -> Result<&'static Engine<Self>>;
    fn wrap(array: Array<Self>) -> AnyArray;
    fn unwrap(array: AnyArray) -> Option<Array<Self>>;
}

static CPU: OnceLock<Engine<CpuDevice>> = OnceLock::new();
static METAL: OnceLock<Result<Engine<MetalDevice>>> = OnceLock::new();

impl Backend for CpuDevice {
    const NAME: &'static str = "cpu";

    fn engine() -> Result<&'static Engine<CpuDevice>> {
        Ok(CPU.get_or_init(|| Engine::new(CpuDevice::new(CpuConfig::from_env()))))
    }

    fn wrap(array: Array<CpuDevice>) -> AnyArray {
        AnyArray::Cpu(array)
    }

    fn unwrap(array: AnyArray) -> Option<Array<CpuDevice>> {
        match array {
            AnyArray::Cpu(array) => Some(array),
            AnyArray::Metal(_) => None,
        }
    }
}

impl Backend for MetalDevice {
    const NAME: &'static str = "metal";

    fn engine() -> Result<&'static Engine<MetalDevice>> {
        // First, because a child could wait forever for a lock that was taken when it was forked.
        MetalDevice::check_process()?;
        METAL.get_or_init(|| MetalDevice::new(false).map(Engine::new)).as_ref().map_err(Error::clone)
    }

    fn wrap(array: Array<MetalDevice>) -> AnyArray {
        AnyArray::Metal(array)
    }

    fn unwrap(array: AnyArray) -> Option<Array<MetalDevice>> {
        match array {
            AnyArray::Metal(array) => Some(array),
            AnyArray::Cpu(_) => None,
        }
    }
}

/// Runs the code with `$D` standing for the type of the device with this name.
macro_rules! on_device {
    ($name:expr, $D:ident => $code:expr) => {
        match $name {
            "cpu" => {
                type $D = CpuDevice;
                $code
            }
            "metal" => {
                type $D = MetalDevice;
                $code
            }
            name => Err(Error::Invalid(format!("unknown device {name:?}; use cpu or metal"))),
        }
    };
}

/// Runs the code on the array, whichever device it is on.
macro_rules! with_array {
    ($array:expr, $a:ident => $code:expr) => {
        match $array {
            AnyArray::Cpu($a) => $code,
            AnyArray::Metal($a) => $code,
        }
    };
}

/// The devices that work here.
#[pyfunction]
fn devices() -> Vec<&'static str> {
    let mut names = vec![CpuDevice::NAME];
    names.extend(MetalDevice::engine().is_ok().then_some(MetalDevice::NAME));
    names
}

#[derive(Clone)]
enum AnyArray {
    Cpu(Array<CpuDevice>),
    Metal(Array<MetalDevice>),
}

impl AnyArray {
    fn new(shape: &[usize], dtype: DType, device: &str) -> Result<AnyArray> {
        on_device!(device, D => Ok(D::wrap(Array::new(D::engine()?.device(), shape, dtype)?)))
    }

    fn device(&self) -> &'static str {
        match self {
            AnyArray::Cpu(_) => CpuDevice::NAME,
            AnyArray::Metal(_) => MetalDevice::NAME,
        }
    }
}

/// A tensor that stays on its device between runs.
#[pyclass(name = "Array", frozen)]
#[derive(Clone)]
struct PyArray(AnyArray);

#[pymethods]
impl PyArray {
    /// Filled with zeros.
    #[new]
    #[pyo3(signature = (shape, dtype, device = "cpu"))]
    fn new(shape: Vec<usize>, dtype: &str, device: &str) -> PyResult<PyArray> {
        Ok(PyArray(guard(|| AnyArray::new(&shape, DType::parse(dtype)?, device))?))
    }

    /// Copies in a NumPy array of the same type and shape, or raw bytes.
    fn write(&self, data: &Bound<'_, PyAny>) -> PyResult<()> {
        with_array!(&self.0, a => {
            let view = View::new(data, &a.shape, a.dtype)?;
            Ok(guard(|| a.write(view.bytes()))?)
        })
    }

    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        with_array!(&self.0, a => PyBytes::new_with(py, a.bytes(), |out| Ok(guard(|| a.read(out))?)))
    }

    /// A copy on a device, which may be the one it is on already.
    fn to(&self, device: &str) -> PyResult<PyArray> {
        let copy = guard(|| {
            with_array!(&self.0, a => {
                let copy = AnyArray::new(&a.shape, a.dtype, device)?;
                let mut bytes = vec![0; a.bytes()];
                a.read(&mut bytes)?;
                with_array!(&copy, b => b.write(&bytes))?;
                Ok(copy)
            })
        })?;
        Ok(PyArray(copy))
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        with_array!(&self.0, a => a.shape.clone())
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        with_array!(&self.0, a => a.dtype.name())
    }

    #[getter]
    fn device(&self) -> &'static str {
        self.0.device()
    }
}

/// A look at the memory of another Python object, without copying it.
struct View<'py> {
    raw: ffi::Py_buffer,
    _py: Python<'py>,
}

impl<'py> View<'py> {
    /// `data` must hold elements of this type one after another in this shape, or be plain bytes.
    fn new(data: &Bound<'py, PyAny>, shape: &[usize], dtype: DType) -> PyResult<View<'py>> {
        let mut raw = ffi::Py_buffer::new();
        // Safety: both pointers are valid, and `drop` releases what this fills in.
        let code = unsafe {
            ffi::PyObject_GetBuffer(data.as_ptr(), &mut raw, ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT)
        };
        if code != 0 {
            let e = PyErr::fetch(data.py());
            return Err(PyValueError::new_err(format!("cannot read the data as one buffer: {e}")));
        }
        let view = View { raw, _py: data.py() };
        // Safety: the format is either missing or a C string that lives as long as the view.
        let format = match view.raw.format.is_null() {
            true => "B".into(),
            false => unsafe { CStr::from_ptr(view.raw.format) }.to_string_lossy().into_owned(),
        };
        // The same letter can mean different sizes, so check that too.
        let letters = match dtype {
            DType::F32 => "f",
            DType::I32 | DType::I64 => "ilq",
            DType::U32 => "IL",
            DType::Bool => "?",
        };
        let native = format.trim_start_matches(if cfg!(target_endian = "little") {
            ['@', '=', '<']
        } else {
            ['@', '=', '>']
        });
        let same =
            native.len() == 1 && letters.contains(native) && view.raw.itemsize as usize == dtype.size();
        if native != "B" && !same {
            return Err(PyValueError::new_err(format!(
                "the array is {}, but the data has {}-byte elements of format {format:?}",
                dtype.name(),
                view.raw.itemsize
            )));
        }
        // Safety: these flags always fill in the shape, with one number for each dimension.
        let sizes = match view.raw.ndim {
            0 => &[],
            n => unsafe { std::slice::from_raw_parts(view.raw.shape, n as usize) },
        };
        // Plain bytes say nothing about their shape.
        if same && !sizes.iter().map(|&d| d as usize).eq(shape.iter().copied()) {
            let problem = format!("the array has shape {shape:?}, but the data has shape {sizes:?}");
            return Err(PyValueError::new_err(problem));
        }
        Ok(view)
    }

    fn bytes(&self) -> &[u8] {
        if self.raw.len == 0 {
            return &[]; // The pointer may be null.
        }
        // Safety: the buffer is contiguous and stays valid until it is released.
        unsafe { std::slice::from_raw_parts(self.raw.buf.cast(), self.raw.len as usize) }
    }
}

impl Drop for View<'_> {
    fn drop(&mut self) {
        // Safety: filled in by `new`, and released only here.
        unsafe { ffi::PyBuffer_Release(&mut self.raw) }
    }
}

/// Reads the extra argument of an op, such as its axes.
fn argument<'py, T: FromPyObject<'py>>(name: &str, arg: Option<&Bound<'py, PyAny>>) -> PyResult<T> {
    let Some(arg) = arg else {
        return Err(PyValueError::new_err(format!("{name}: needs an argument")));
    };
    arg.extract().map_err(|e| PyValueError::new_err(format!("{name}: bad argument: {e}")))
}

impl PyGraph {
    fn id(&self, node: i64) -> Result<NodeId> {
        if node < 0 || node >= self.graph.len() as i64 {
            return Err(Error::Invalid(format!("{node} is not a node of this graph")));
        }
        Ok(NodeId(node as u32))
    }

    fn ids(&self, nodes: &[i64]) -> Result<Vec<NodeId>> {
        nodes.iter().map(|&n| self.id(n)).collect()
    }

    fn compile<D: Backend>(&mut self, targets: &[i64], fuse: bool) -> Result<Program<D>> {
        let targets = self.ids(targets)?;
        Program::compile(&**D::engine()?.device(), &mut self.graph, &targets, &Self::options(fuse))
    }

    fn run_on<D: Backend>(
        &mut self,
        targets: &[NodeId],
        inputs: HashMap<i64, PyArray>,
        fuse: bool,
    ) -> Result<Vec<PyArray>> {
        let bind = |(node, array): (i64, PyArray)| {
            let (slot, other) = (self.slot(node)?.0, array.0.device());
            let wrong = || {
                let here = D::NAME;
                Error::Invalid(format!("node {node} has an array on {other}, but the program runs on {here}"))
            };
            Ok((slot, D::unwrap(array.0).ok_or_else(wrong)?))
        };
        let inputs = inputs.into_iter().map(bind).collect::<Result<_>>()?;
        let results = D::engine()?.run(&mut self.graph, targets, &inputs, &Self::options(fuse))?;
        Ok(results.into_iter().map(|array| PyArray(D::wrap(array))).collect())
    }

    fn slot(&self, node: i64) -> Result<(u32, &Node)> {
        let n = self.graph.node(self.id(node)?);
        match n.op {
            Op::Buffer { slot } => Ok((slot, n)),
            _ => Err(Error::Invalid(format!("node {node} is not a buffer, so it cannot be given data"))),
        }
    }

    fn options(fuse: bool) -> Options {
        let mut options = Options::from_env();
        options.fuse &= fuse;
        options
    }

    /// Input data by buffer slot.
    fn bindings(&self, inputs: &HashMap<i64, Vec<u8>>) -> Result<HashMap<u32, HostTensor>> {
        let bind = |(&node, bytes): (&i64, &Vec<u8>)| {
            let (slot, n) = self.slot(node)?;
            Ok((slot, HostTensor::from_bytes(n.dtype, &n.shape, bytes)?))
        };
        inputs.iter().map(bind).collect()
    }
}

#[pymethods]
impl PyGraph {
    #[new]
    fn new() -> PyGraph {
        PyGraph::default()
    }

    fn buffer(&mut self, shape: Vec<usize>, dtype: &str) -> PyResult<u32> {
        let id = guard(|| self.graph.buffer(&shape, DType::parse(dtype)?))?;
        self.buffers.push(id.0);
        Ok(id.0)
    }

    #[pyo3(name = "const")]
    fn constant(&mut self, value: &Bound<'_, PyAny>, dtype: &str) -> PyResult<u32> {
        let dtype = DType::parse(dtype)?;
        let misfit =
            |e: PyErr| PyValueError::new_err(format!("{value} does not fit in {}: {e}", dtype.name()));
        let v = match dtype {
            DType::F32 => Scalar::F32(value.extract().map_err(misfit)?),
            DType::I32 => Scalar::I32(value.extract().map_err(misfit)?),
            DType::U32 => Scalar::U32(value.extract().map_err(misfit)?),
            DType::I64 => Scalar::I64(value.extract().map_err(misfit)?),
            DType::Bool => Scalar::Bool(value.extract().map_err(misfit)?),
        };
        Ok(guard(|| Ok(self.graph.constant(v)))?.0)
    }

    fn range(&mut self, n: usize, dtype: &str) -> PyResult<u32> {
        Ok(guard(|| self.graph.range(n, DType::parse(dtype)?))?.0)
    }

    /// Adds any primitive that has inputs. `arg` is its axes, shape, order, pads, ranges, steps,
    /// axis or type.
    #[pyo3(signature = (name, src, arg = None))]
    fn op(&mut self, name: &str, src: Vec<i64>, arg: Option<&Bound<'_, PyAny>>) -> PyResult<u32> {
        type Build<'a> = Box<dyn FnOnce(&mut Graph, &[NodeId]) -> Result<NodeId> + 'a>;
        let unary = |op: UnaryOp| -> (usize, Build) { (1, Box::new(move |g, s| g.unary(op, s[0]))) };
        let binary = |op: BinaryOp| -> (usize, Build) { (2, Box::new(move |g, s| g.binary(op, s[0], s[1]))) };
        let reduce = |op: ReduceOp| -> PyResult<(usize, Build)> {
            let axes: Vec<usize> = argument(name, arg)?;
            Ok((1, Box::new(move |g, s| g.reduce(op, s[0], &axes))))
        };
        let (inputs, build): (usize, Build) = match name {
            "Exp" => unary(UnaryOp::Exp),
            "Log" => unary(UnaryOp::Log),
            "Sin" => unary(UnaryOp::Sin),
            "Sqrt" => unary(UnaryOp::Sqrt),
            "Recip" => unary(UnaryOp::Recip),
            "Trunc" => unary(UnaryOp::Trunc),
            "Add" => binary(BinaryOp::Add),
            "Mul" => binary(BinaryOp::Mul),
            "Max" => binary(BinaryOp::Max),
            "Div" => binary(BinaryOp::Div),
            "IDiv" => binary(BinaryOp::IDiv),
            "Mod" => binary(BinaryOp::Mod),
            "Lt" => binary(BinaryOp::Lt),
            "Ne" => binary(BinaryOp::Ne),
            "And" => binary(BinaryOp::And),
            "Or" => binary(BinaryOp::Or),
            "Xor" => binary(BinaryOp::Xor),
            "ReduceSum" => reduce(ReduceOp::Sum)?,
            "ReduceMax" => reduce(ReduceOp::Max)?,
            "ReduceProd" => reduce(ReduceOp::Prod)?,
            "Where" => (3, Box::new(|g, s| g.where_(s[0], s[1], s[2]))),
            "Assign" => (2, Box::new(|g, s| g.assign(s[0], s[1]))),
            "Detach" => (1, Box::new(|g, s| g.detach(s[0]))),
            "Cast" => {
                let to = DType::parse(&argument::<String>(name, arg)?)?;
                (1, Box::new(move |g, s| g.cast(s[0], to)))
            }
            "Reshape" => {
                let shape: Vec<usize> = argument(name, arg)?;
                (1, Box::new(move |g, s| g.reshape(s[0], &shape)))
            }
            "Expand" => {
                let shape: Vec<usize> = argument(name, arg)?;
                (1, Box::new(move |g, s| g.expand(s[0], &shape)))
            }
            "Permute" => {
                let order: Vec<usize> = argument(name, arg)?;
                (1, Box::new(move |g, s| g.permute(s[0], &order)))
            }
            "Pad" => {
                let pads: Vec<(usize, usize)> = argument(name, arg)?;
                (1, Box::new(move |g, s| g.pad(s[0], &pads)))
            }
            "Shrink" => {
                let ranges: Vec<(usize, usize)> = argument(name, arg)?;
                (1, Box::new(move |g, s| g.shrink(s[0], &ranges)))
            }
            "Stride" => {
                let steps: Vec<i64> = argument(name, arg)?;
                (1, Box::new(move |g, s| g.stride(s[0], &steps)))
            }
            "Gather" => {
                let axis: usize = argument(name, arg)?;
                (2, Box::new(move |g, s| g.gather(s[0], axis, s[1])))
            }
            _ => return Err(PyValueError::new_err(format!("there is no primitive called {name:?}"))),
        };
        if src.len() != inputs {
            return Err(PyValueError::new_err(format!("{name}: needs {inputs} inputs, got {}", src.len())));
        }
        let src = self.ids(&src)?;
        Ok(guard(|| build(&mut self.graph, &src))?.0)
    }

    fn shape(&self, node: i64) -> PyResult<Vec<usize>> {
        Ok(guard(|| Ok(self.graph.node(self.id(node)?).shape.clone()))?)
    }

    fn dtype(&self, node: i64) -> PyResult<&'static str> {
        Ok(guard(|| Ok(self.graph.node(self.id(node)?).dtype.name()))?)
    }

    /// Adds nodes for the gradient of `loss` with respect to each node in `wrt`.
    fn grad(&mut self, loss: i64, wrt: Vec<i64>) -> PyResult<Vec<u32>> {
        let grads = guard(|| {
            let (loss, wrt) = (self.id(loss)?, self.ids(&wrt)?);
            autograd::grad(&mut self.graph, loss, &wrt)
        })?;
        Ok(grads.iter().map(|id| id.0).collect())
    }

    /// How many kernels a device needs to compute the targets.
    #[pyo3(signature = (targets, fuse = true, device = "cpu"))]
    fn kernel_count(&mut self, targets: Vec<i64>, fuse: bool, device: &str) -> PyResult<usize> {
        Ok(guard(|| on_device!(device, D => Ok(self.compile::<D>(&targets, fuse)?.kernel_count())))?)
    }

    /// How many bytes of device memory a run that computes the targets takes, inputs and results included.
    #[pyo3(signature = (targets, fuse = true, device = "cpu"))]
    fn memory_bytes(&mut self, targets: Vec<i64>, fuse: bool, device: &str) -> PyResult<usize> {
        Ok(guard(|| on_device!(device, D => Ok(self.compile::<D>(&targets, fuse)?.memory_bytes())))?)
    }

    /// The C or Metal code that computes the targets.
    #[pyo3(signature = (targets, fuse = true, device = "cpu"))]
    fn source(&mut self, targets: Vec<i64>, fuse: bool, device: &str) -> PyResult<String> {
        Ok(guard(|| on_device!(device, D => Ok(self.compile::<D>(&targets, fuse)?.source())))?)
    }

    /// Computes the targets. Returns their bytes, and the new value of every assigned buffer.
    /// `device` is "cpu" or "metal" for compiled code, or "interp" for the slow reference version, which
    /// never fuses.
    #[pyo3(signature = (targets, inputs, device = "interp", fuse = true))]
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        targets: Vec<i64>,
        inputs: HashMap<i64, Vec<u8>>,
        device: &str,
        fuse: bool,
    ) -> PyResult<Outputs<'py>> {
        let outputs = guard(|| {
            let inputs = self.bindings(&inputs)?;
            // Other Python threads can run in the meantime.
            let result: RunResult = py.allow_threads(|| match device {
                "interp" => interp::eval(&self.graph, &self.ids(&targets)?, &inputs),
                _ => on_device!(device, D => self.compile::<D>(&targets, fuse)?.run(D::engine()?.device(), &inputs)),
            })?;
            let bytes = |t: &HostTensor| PyBytes::new(py, &t.to_bytes());
            let assigns =
                result.assigns.iter().map(|(slot, t)| (self.buffers[*slot as usize], bytes(t))).collect();
            Ok((result.outputs.iter().map(bytes).collect(), assigns))
        })?;
        Ok(outputs)
    }

    /// Computes the targets from an array for each buffer, all on the device that runs the program. Assigned arrays change in place,
    /// and an assign returns the array it changed. Any other target returns a new array.
    #[pyo3(signature = (targets, inputs, fuse = true, device = "cpu"))]
    fn run_arrays(
        &mut self,
        py: Python<'_>,
        targets: Vec<i64>,
        inputs: HashMap<i64, PyArray>,
        fuse: bool,
        device: &str,
    ) -> PyResult<Vec<PyArray>> {
        let results = guard(|| {
            let targets = self.ids(&targets)?;
            // Other Python threads can run in the meantime.
            py.allow_threads(|| on_device!(device, D => self.run_on::<D>(&targets, inputs, fuse)))
        })?;
        Ok(results)
    }
}

/// How many programs `run_arrays` has compiled, rather than found again. For tests.
#[pyfunction]
fn compile_count() -> usize {
    let metal = METAL.get().and_then(|engine| engine.as_ref().ok());
    CPU.get().map_or(0, Engine::compiled) + metal.map_or(0, Engine::compiled)
}

thread_local! {
    /// Keeps the engines still while this thread forks.
    static FORKING: RefCell<Option<Box<dyn Any>>> = const { RefCell::new(None) };
}

/// A forked child gets a copy of every lock, but not of the threads that hold them, so a lock held at
/// that moment would stay locked forever. Python calls this before a fork: the thread that forks takes
/// the locks itself...
#[pyfunction]
fn before_fork() {
    // In the order that a run takes them. A run never waits for Python, and never uses both devices, so
    // this cannot deadlock.
    let cpu = CPU.get().map(|engine| (engine.pause(), engine.device().pause()));
    let metal = METAL.get().and_then(|engine| engine.as_ref().ok());
    let metal = metal.map(|engine| (engine.pause(), engine.device().pause()));
    FORKING.set(Some(Box::new((cpu, metal))));
}

/// ...and releases them afterwards, in the parent and in the child.
#[pyfunction]
fn after_fork() {
    FORKING.set(None);
}

#[pymodule]
fn tensorops_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Makes this the process that owns Metal, before anyone can fork it.
    let _ = MetalDevice::check_process();
    if cfg!(unix) {
        let (before, after) = (wrap_pyfunction!(before_fork, m)?, wrap_pyfunction!(after_fork, m)?);
        let hooks = [("before", &before), ("after_in_parent", &after), ("after_in_child", &after)];
        m.py().import("os")?.call_method("register_at_fork", (), Some(&hooks.into_py_dict(m.py())?))?;
    }
    m.add_function(wrap_pyfunction!(compile_count, m)?)?;
    m.add_function(wrap_pyfunction!(devices, m)?)?;
    m.add_class::<PyArray>()?;
    m.add_class::<PyGraph>()
}
