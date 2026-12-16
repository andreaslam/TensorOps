//! A thin Python wrapper, used by the tests to compare against NumPy and PyTorch.
//!
//! Python refers to nodes by number. Every call into the compiler goes through `guard`.

use crate::autograd;
use crate::device::cpu::{CpuConfig, CpuDevice};
use crate::dtype::{DType, Scalar};
use crate::error::{guard, Error, Result};
use crate::graph::{BinaryOp, Graph, NodeId, Op, ReduceOp, UnaryOp};
use crate::interp::{self, HostTensor, RunResult};
use crate::program::{Options, Program};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::HashMap;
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

/// The one CPU device of this process.
fn cpu() -> &'static CpuDevice {
    static CPU: OnceLock<CpuDevice> = OnceLock::new();
    CPU.get_or_init(|| CpuDevice::new(CpuConfig::from_env()))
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

    fn compile(&mut self, targets: &[i64], fuse: bool) -> Result<Program<CpuDevice>> {
        let targets = self.ids(targets)?;
        let mut options = Options::from_env();
        options.fuse &= fuse;
        Program::compile(cpu(), &mut self.graph, &targets, &options)
    }

    /// Input data by buffer slot.
    fn bindings(&self, inputs: &HashMap<i64, Vec<u8>>) -> Result<HashMap<u32, HostTensor>> {
        let bind = |(&node, bytes): (&i64, &Vec<u8>)| {
            let n = self.graph.node(self.id(node)?);
            let Op::Buffer { slot } = n.op else {
                return Err(Error::Invalid(format!(
                    "node {node} is not a buffer, so it cannot be given data"
                )));
            };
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

    /// How many kernels the CPU needs to compute the targets.
    #[pyo3(signature = (targets, fuse = true))]
    fn kernel_count(&mut self, targets: Vec<i64>, fuse: bool) -> PyResult<usize> {
        Ok(guard(|| Ok(self.compile(&targets, fuse)?.kernel_count()))?)
    }

    /// The C code that computes the targets.
    #[pyo3(signature = (targets, fuse = true))]
    fn source(&mut self, targets: Vec<i64>, fuse: bool) -> PyResult<String> {
        Ok(guard(|| Ok(self.compile(&targets, fuse)?.source()))?)
    }

    /// Computes the targets. Returns their bytes, and the new value of every assigned buffer.
    /// `device` is "cpu" for compiled code or "interp" for the slow reference version, which never
    /// fuses.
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
                "cpu" => self.compile(&targets, fuse)?.run(cpu(), &inputs),
                _ => Err(Error::Invalid(format!("unknown device {device:?}; use cpu or interp"))),
            })?;
            let bytes = |t: &HostTensor| PyBytes::new(py, &t.to_bytes());
            let assigns =
                result.assigns.iter().map(|(slot, t)| (self.buffers[*slot as usize], bytes(t))).collect();
            Ok((result.outputs.iter().map(bytes).collect(), assigns))
        })?;
        Ok(outputs)
    }
}

#[pymodule]
fn tensorops_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()
}
