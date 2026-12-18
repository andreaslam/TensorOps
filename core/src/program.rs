//! Ties the passes together: graph in, compiled program out, then run it as often as needed.
//!
//! Nothing here depends on which device is used.

use crate::device::{BufferId, Device};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::graph::{Graph, NodeId, Op};
use crate::interp::{bound, HostTensor, RunResult};
use crate::lower::{lower, LoopNest};
use crate::schedule::{schedule, Schedule};
use crate::simplify::simplify;
use crate::split::split_reduces;
use std::collections::HashMap;
use std::time::Instant;

/// Compiling follows chains of nodes by recursion. Only the part that is used takes up real memory.
const COMPILE_STACK: usize = 1 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Options {
    pub fuse: bool,
    /// 1 prints the time and speed of each kernel. 2 also prints how its loops were split, and 3 the
    /// generated source.
    pub debug: u8,
    /// Lets the device split long reductions in two, if it wants to.
    pub split: bool,
}

impl Options {
    /// Reads `TENSOROPS_FUSE` and `TENSOROPS_SPLIT` (0 switches each off) and `TENSOROPS_DEBUG`.
    pub fn from_env() -> Options {
        let number = |name| std::env::var(name).ok().and_then(|v| v.parse::<u8>().ok());
        Options {
            fuse: number("TENSOROPS_FUSE") != Some(0),
            debug: number("TENSOROPS_DEBUG").unwrap_or(0),
            split: number("TENSOROPS_SPLIT") != Some(0),
        }
    }
}

pub(crate) struct Slot {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// The caller's buffer to fill it from. Other slots are written by kernels.
    pub input: Option<u32>,
}

impl Slot {
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }
}

pub(crate) struct Target {
    /// Where its value ends up.
    pub slot: usize,
    /// The caller's buffer that it assigns to, if it is an assign.
    pub assigned: Option<u32>,
}

/// One call to the device, and what to print about it when debugging.
struct Step<E> {
    executable: E,
    about: About,
}

#[derive(Default)]
struct About {
    name: String,
    flops: usize,
    /// The size of every buffer it reads or writes.
    bytes: usize,
    /// How each of its nests runs.
    splits: Vec<String>,
}

pub struct Program<D: Device> {
    steps: Vec<Step<D::Executable>>,
    source: String,
    kernels: usize,
    /// Every buffer the kernels touch, indexed by `NestBuf::slot`.
    pub(crate) slots: Vec<Slot>,
    /// Every buffer of the caller's that the graph mentions, whether or not a kernel reads it.
    pub(crate) expected: Vec<(u32, DType, Vec<usize>)>,
    pub(crate) outputs: Vec<Target>,
    /// The caller's buffers to overwrite, and the slots holding their new values.
    pub(crate) assigns: Vec<(u32, usize)>,
    debug: u8,
}

/// Frees a run's memory however the run ends.
struct Allocated<'a, D: Device> {
    device: &'a D,
    buffers: Vec<BufferId>,
}

impl<D: Device> Drop for Allocated<'_, D> {
    fn drop(&mut self) {
        for &b in &self.buffers {
            self.device.free(b);
        }
    }
}

impl<D: Device> Program<D> {
    pub fn compile(dev: &D, g: &mut Graph, targets: &[NodeId], opts: &Options) -> Result<Self>
    where
        D: Sync,
        D::Executable: Send,
    {
        // The caller's own stack may be small, and running out would end the whole process.
        std::thread::scope(|s| {
            let work = || Self::compile_here(dev, g, targets, opts);
            let thread = std::thread::Builder::new().stack_size(COMPILE_STACK).spawn_scoped(s, work);
            let thread = thread.map_err(|e| Error::Runtime(format!("cannot start a thread: {e}")))?;
            thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    }

    fn compile_here(dev: &D, g: &mut Graph, targets: &[NodeId], opts: &Options) -> Result<Self> {
        let mut expected = vec![];
        // Every assign must run, even if simplifying shows that nothing needs its value. So they are
        // asked for by name, ahead of the targets.
        let mut wanted = vec![];
        for id in g.topo(targets) {
            let n = g.node(id);
            match n.op {
                Op::Buffer { slot } => expected.push((slot, n.dtype, n.shape.clone())),
                Op::Assign => wanted.push(id),
                _ => {}
            }
        }
        let first_target = wanted.len();
        let assigned = |&id: &NodeId| match g.node(id).op {
            Op::Assign => match g.node(g.node(id).src[0]).op {
                Op::Buffer { slot } => Some(slot),
                _ => None,
            },
            _ => None,
        };
        let assigned: Vec<Option<u32>> = targets.iter().map(assigned).collect();
        wanted.extend(targets);
        let mut wanted = simplify(g, &wanted)?;
        if let Some(rules) = dev.split_rules().filter(|_| opts.split) {
            wanted = split_reduces(g, &wanted, &rules)?;
        }
        let Schedule { kernels, outputs, assigns } = schedule(g, &wanted, opts.fuse)?;

        // One slot for each buffer that is read, then one for each kernel's output.
        let mut slots = vec![];
        let mut inputs = HashMap::new();
        for &id in kernels.iter().flat_map(|k| &k.inputs) {
            let n = g.node(id);
            if let Op::Buffer { slot } = n.op {
                inputs.entry(id).or_insert_with(|| {
                    slots.push(Slot { dtype: n.dtype, shape: n.shape.clone(), input: Some(slot) });
                    slots.len() - 1
                });
            }
        }
        let mut written = HashMap::new();
        for k in &kernels {
            let n = g.node(k.root);
            written.insert(k.root, slots.len());
            slots.push(Slot { dtype: n.dtype, shape: n.shape.clone(), input: None });
        }

        let slot_of = |id: NodeId| *inputs.get(&id).unwrap_or_else(|| &written[&id]);
        let mut nests: Vec<LoopNest> = vec![];
        // How many of the nests belong to each kernel, and what to print about it.
        let mut parts = vec![];
        for k in &kernels {
            let shape = &g.node(k.root).shape;
            if shape.contains(&0) {
                continue; // Nothing to compute.
            }
            let nest = lower(g, k, &format!("k{}", parts.len()), written[&k.root], &slot_of);
            let reduce: Vec<usize> =
                (nest.reduce.iter().flat_map(|r| &r.passes)).flat_map(|p| &p.loops).map(|l| l.size).collect();
            let description =
                format!("{}: output {shape:?}, reduce {reduce:?}, {} buffers", nest.name, nest.bufs.len());
            let bytes = nest.bufs.iter().map(|b| slots[b.slot].bytes()).sum();
            let mut about = About { name: description, flops: nest.flops(), bytes, splits: vec![] };
            let optimised = dev.optimise(nest);
            if opts.debug >= 2 {
                about.splits = optimised.iter().map(|n| format!("{}: {}", n.name, dev.describe(n))).collect();
            }
            parts.push((optimised.len(), about));
            nests.extend(optimised);
        }
        let source = dev.source(&nests);
        if opts.debug >= 3 {
            eprintln!("{source}");
        }
        let kernels = parts.len();
        if opts.debug == 0 && kernels > 0 {
            // Only timing each kernel needs a separate call for each.
            parts = vec![(nests.len(), About::default())];
        }
        let mut left = &nests[..];
        let mut steps = vec![];
        for (count, about) in parts {
            let (now, later) = left.split_at(count);
            steps.push(Step { executable: dev.compile(now)?, about });
            left = later;
        }
        Ok(Program {
            steps,
            source,
            kernels,
            slots,
            expected,
            outputs: (outputs[first_target..].iter().zip(assigned))
                .map(|(id, assigned)| Target { slot: written[id], assigned })
                .collect(),
            assigns: assigns.iter().map(|(slot, id)| (*slot, written[id])).collect(),
            debug: opts.debug,
        })
    }

    /// `inputs` holds the data of each buffer slot. If anything fails, nothing is returned, so the
    /// caller's buffers keep their old values.
    pub fn run(&self, dev: &D, inputs: &HashMap<u32, HostTensor>) -> Result<RunResult> {
        for (slot, dtype, shape) in &self.expected {
            bound(inputs, *slot, *dtype, shape)?;
        }
        let mut memory = Allocated { device: dev, buffers: vec![] };
        for slot in &self.slots {
            let buffer = dev.alloc(slot.bytes())?;
            memory.buffers.push(buffer);
            if let Some(input) = slot.input {
                dev.write(buffer, &inputs[&input].to_bytes())?;
            }
        }
        self.execute(dev, &memory.buffers)?;
        let fetch = |&i: &usize| {
            let slot = &self.slots[i];
            let mut bytes = vec![0; slot.bytes()];
            dev.read(memory.buffers[i], &mut bytes)?;
            HostTensor::from_bytes(slot.dtype, &slot.shape, &bytes)
        };
        let outputs = self.outputs.iter().map(|t| fetch(&t.slot)).collect::<Result<_>>()?;
        let assigns = self.assigns.iter().map(|(slot, i)| Ok((*slot, fetch(i)?))).collect::<Result<_>>()?;
        Ok(RunResult { outputs, assigns })
    }

    /// Runs every kernel. `buffers` is indexed by slot.
    pub(crate) fn execute(&self, dev: &D, buffers: &[BufferId]) -> Result<()> {
        for step in &self.steps {
            let start = Instant::now();
            dev.run(&step.executable, buffers)?;
            if self.debug >= 1 {
                let About { name, flops, bytes, splits } = &step.about;
                let seconds = start.elapsed().as_secs_f64();
                let speed = |n: usize| n as f64 / 1e9 / seconds;
                let (flops, bytes) = (speed(*flops), speed(*bytes));
                eprintln!("{name}, {:.3} ms, {flops:.1} GFLOP/s, {bytes:.1} GB/s", seconds * 1e3);
                for split in splits {
                    eprintln!("    {split}");
                }
            }
        }
        Ok(())
    }

    pub fn kernel_count(&self) -> usize {
        self.kernels
    }

    /// The generated code.
    pub fn source(&self) -> String {
        self.source.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::BinaryOp;
    use std::sync::atomic::{AtomicIsize, Ordering};

    /// A device that only counts its buffers, and whose kernels always fail.
    #[derive(Default)]
    struct Broken {
        live: AtomicIsize,
    }

    impl Device for Broken {
        type Executable = ();
        fn alloc(&self, _: usize) -> Result<BufferId> {
            self.live.fetch_add(1, Ordering::Relaxed);
            Ok(BufferId(0))
        }
        fn free(&self, _: BufferId) {
            self.live.fetch_sub(1, Ordering::Relaxed);
        }
        fn write(&self, _: BufferId, _: &[u8]) -> Result<()> {
            Ok(())
        }
        fn read(&self, _: BufferId, _: &mut [u8]) -> Result<()> {
            Ok(())
        }
        fn source(&self, _: &[LoopNest]) -> String {
            String::new()
        }
        fn compile(&self, _: &[LoopNest]) -> Result<()> {
            Ok(())
        }
        fn run(&self, _: &(), _: &[BufferId]) -> Result<()> {
            assert_eq!(self.live.load(Ordering::Relaxed), 2);
            Err(Error::Runtime("broken".into()))
        }
    }

    #[test]
    fn a_failed_run_frees_its_memory() {
        let mut g = Graph::new();
        let x = g.buffer(&[2], DType::F32).unwrap();
        let y = g.binary(BinaryOp::Add, x, x).unwrap();
        let dev = Broken::default();
        let p = Program::compile(&dev, &mut g, &[y], &Options { fuse: true, debug: 0, split: true }).unwrap();
        let inputs = HashMap::from([(0, HostTensor::f32s(&[2], &[1.0, 2.0]))]);
        assert_eq!(p.run(&dev, &inputs), Err(Error::Runtime("broken".into())));
        assert_eq!(dev.live.load(Ordering::Relaxed), 0);
    }
}
