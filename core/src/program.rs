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
use std::collections::{HashMap, HashSet};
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
    /// Lets temporaries that are never needed at the same time share memory.
    pub reuse: bool,
}

impl Options {
    /// Reads `TENSOROPS_FUSE`, `TENSOROPS_SPLIT` and `TENSOROPS_REUSE` (0 switches each off) and
    /// `TENSOROPS_DEBUG`.
    pub fn from_env() -> Options {
        let number = |name| std::env::var(name).ok().and_then(|v| v.parse::<u8>().ok());
        Options {
            fuse: number("TENSOROPS_FUSE") != Some(0),
            debug: number("TENSOROPS_DEBUG").unwrap_or(0),
            split: number("TENSOROPS_SPLIT") != Some(0),
            reuse: number("TENSOROPS_REUSE") != Some(0),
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

/// Which buffer each slot uses, and how many bytes each buffer has. Each step is a kernel's output slot
/// and the slots it reads, in the order they run.
///
/// A slot is in use from the first step that writes it to the last one that reads it, both included, so a
/// kernel never writes where it reads. Slots in `keep` get a buffer of their own. The others, in the order
/// they are first written, take the first buffer whose last user is done before they start, or a new one.
/// A buffer is as large as the largest slot that uses it. Kernels run one after another on every device,
/// so a write never overtakes an earlier read.
pub(crate) fn share_memory(
    steps: &[(usize, Vec<usize>)],
    slots: &[Slot],
    keep: &HashSet<usize>,
) -> (Vec<usize>, Vec<usize>) {
    let n = slots.len();
    let (mut first, mut last) = (vec![usize::MAX; n], vec![0; n]);
    for (i, (out, ins)) in steps.iter().enumerate() {
        for &s in ins.iter().chain([out]) {
            first[s] = first[s].min(i);
            last[s] = last[s].max(i);
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&s| first[s]);
    let (mut buffers, mut bytes) = (vec![0; n], vec![]);
    // The last step that uses each buffer. Kept ones are never free.
    let mut busy_until: Vec<usize> = vec![];
    for s in order {
        let shared = !keep.contains(&s) && first[s] != usize::MAX;
        let free = (0..bytes.len()).find(|&b| shared && busy_until[b] < first[s]);
        let b = free.unwrap_or_else(|| {
            bytes.push(0);
            busy_until.push(usize::MAX);
            bytes.len() - 1
        });
        buffers[s] = b;
        bytes[b] = bytes[b].max(slots[s].bytes());
        if shared {
            busy_until[b] = last[s];
        }
    }
    (buffers, bytes)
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
    /// The memory that each slot uses, an index into `buffer_bytes`. Slots that are never needed at the same
    /// time may share.
    pub(crate) buffers: Vec<usize>,
    /// The size of each piece of memory.
    pub(crate) buffer_bytes: Vec<usize>,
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
        // What each kernel writes and reads, in the order they run.
        let mut uses = vec![];
        for k in &kernels {
            let shape = &g.node(k.root).shape;
            if shape.contains(&0) {
                continue; // Nothing to compute.
            }
            uses.push((written[&k.root], k.inputs.iter().map(|&id| slot_of(id)).collect()));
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
        let outputs: Vec<Target> = (outputs[first_target..].iter().zip(assigned))
            .map(|(id, assigned)| Target { slot: written[id], assigned })
            .collect();
        let assigns: Vec<(u32, usize)> = assigns.iter().map(|(slot, id)| (*slot, written[id])).collect();
        let (buffers, buffer_bytes) = if opts.reuse {
            let inputs = (0..slots.len()).filter(|&s| slots[s].input.is_some());
            let results = outputs.iter().map(|t| t.slot).chain(assigns.iter().map(|a| a.1));
            share_memory(&uses, &slots, &inputs.chain(results).collect())
        } else {
            ((0..slots.len()).collect(), slots.iter().map(Slot::bytes).collect())
        };
        Ok(Program {
            steps,
            source,
            kernels,
            slots,
            buffers,
            buffer_bytes,
            expected,
            outputs,
            assigns,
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
        for &bytes in &self.buffer_bytes {
            memory.buffers.push(dev.alloc(bytes)?);
        }
        let ids: Vec<BufferId> = self.buffers.iter().map(|&b| memory.buffers[b]).collect();
        for (slot, &id) in self.slots.iter().zip(&ids) {
            if let Some(input) = slot.input {
                dev.write(id, &inputs[&input].to_bytes())?;
            }
        }
        self.execute(dev, &ids)?;
        let fetch = |&i: &usize| {
            let slot = &self.slots[i];
            let mut bytes = vec![0; slot.bytes()];
            dev.read(ids[i], &mut bytes)?;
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

    /// How many bytes of memory a run takes on the device.
    pub fn memory_bytes(&self) -> usize {
        self.buffer_bytes.iter().sum()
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
        let p = Program::compile(&dev, &mut g, &[y], &Options { fuse: true, debug: 0, split: true, reuse: true }).unwrap();
        let inputs = HashMap::from([(0, HostTensor::f32s(&[2], &[1.0, 2.0]))]);
        assert_eq!(p.run(&dev, &inputs), Err(Error::Runtime("broken".into())));
        assert_eq!(dev.live.load(Ordering::Relaxed), 0);
    }

    /// Slots of 100 floats.
    fn slots(n: usize) -> Vec<Slot> {
        (0..n).map(|_| Slot { dtype: DType::F32, shape: vec![100], input: None }).collect()
    }

    #[test]
    fn temporaries_take_turns() {
        // A chain s0 -> s1 -> s2 -> s3 -> s4, from an input to an output.
        let steps: Vec<(usize, Vec<usize>)> = (1..5).map(|i| (i, vec![i - 1])).collect();
        let (buffers, bytes) = share_memory(&steps, &slots(5), &HashSet::from([0, 4]));
        // s2 is written while s1 is read, and read while s3 is written, so s1 and s3 share.
        assert_eq!(buffers[1], buffers[3]);
        assert_ne!(buffers[1], buffers[2]);
        let temporary: usize = [1, 2].map(|s| bytes[buffers[s]]).iter().sum();
        assert_eq!(temporary, 800);
        assert_eq!(bytes.iter().sum::<usize>(), 1600);
    }

    #[test]
    fn a_kernel_never_writes_where_it_reads() {
        // s3 is written by the step that reads s2 last, and s2 by the one that reads s1 last.
        let steps = vec![(1, vec![0]), (2, vec![1]), (3, vec![2, 0])];
        let (buffers, _) = share_memory(&steps, &slots(4), &HashSet::from([0, 3]));
        assert_ne!(buffers[1], buffers[2]);
    }

    #[test]
    fn kept_slots_are_never_shared() {
        // s1 is done before s3 is written, but both are kept.
        let steps = vec![(1, vec![0]), (2, vec![1]), (3, vec![2]), (4, vec![3])];
        let (buffers, bytes) = share_memory(&steps, &slots(5), &HashSet::from([0, 1, 3, 4]));
        let mut all = buffers.clone();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 5);
        assert_eq!(bytes.len(), 5);
    }

    #[test]
    fn a_shared_buffer_fits_its_largest_user() {
        let mut slots = slots(5);
        slots[3].shape = vec![300];
        let steps: Vec<(usize, Vec<usize>)> = (1..5).map(|i| (i, vec![i - 1])).collect();
        let (buffers, bytes) = share_memory(&steps, &slots, &HashSet::from([0, 4]));
        assert_eq!(buffers[1], buffers[3]);
        assert_eq!(bytes[buffers[1]], 1200);
    }
}
