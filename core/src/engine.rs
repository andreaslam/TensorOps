//! Running programs on arrays that stay on the device.
//!
//! The weights of a model never need to leave the device between training steps. An assign does not
//! even copy them: the array takes the memory that holds its new value, and its old memory is used
//! for the next run.
//!
//! Programs are kept too. A training loop builds the same graph at every step, so from the second step
//! on, its program is simply found again.

use crate::device::{BufferId, Device};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::graph::{Graph, Node, NodeId, Op};
use crate::program::{Options, Program};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

/// A panic never leaves this module's data half changed, so a poisoned lock is still fine to use.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of device memory, freed when nothing uses it any more.
struct Memory<D: Device> {
    device: Arc<D>,
    id: BufferId,
    bytes: usize,
}

impl<D: Device> Memory<D> {
    fn new(device: &Arc<D>, bytes: usize) -> Result<Memory<D>> {
        Ok(Memory { device: device.clone(), id: device.alloc(bytes)?, bytes })
    }

    fn copy(&self) -> Result<Memory<D>> {
        let mut bytes = vec![0; self.bytes];
        self.device.read(self.id, &mut bytes)?;
        let copy = Memory::new(&self.device, self.bytes)?;
        self.device.write(copy.id, &bytes)?;
        Ok(copy)
    }
}

impl<D: Device> Drop for Memory<D> {
    fn drop(&mut self) {
        self.device.free(self.id);
    }
}

/// A tensor on the device. Clones are handles to the same array, not copies of it.
pub struct Array<D: Device> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// An assign replaces what is inside, and every handle sees that.
    memory: Arc<Mutex<Memory<D>>>,
}

impl<D: Device> Clone for Array<D> {
    fn clone(&self) -> Self {
        Array { dtype: self.dtype, shape: self.shape.clone(), memory: self.memory.clone() }
    }
}

impl<D: Device> Array<D> {
    fn holding(memory: Memory<D>, shape: &[usize], dtype: DType) -> Array<D> {
        Array { dtype, shape: shape.to_vec(), memory: Arc::new(Mutex::new(memory)) }
    }

    /// Filled with zeros.
    pub fn new(device: &Arc<D>, shape: &[usize], dtype: DType) -> Result<Array<D>> {
        let bytes = shape.iter().try_fold(dtype.size(), |n, &d| n.checked_mul(d));
        let bytes =
            bytes.ok_or_else(|| Error::Invalid(format!("an array of shape {shape:?} is too large")))?;
        Ok(Array::holding(Memory::new(device, bytes)?, shape, dtype))
    }

    pub fn bytes(&self) -> usize {
        lock(&self.memory).bytes
    }

    pub fn write(&self, data: &[u8]) -> Result<()> {
        let memory = lock(&self.memory);
        if data.len() != memory.bytes {
            return Err(Error::Invalid(format!(
                "a {} array of shape {:?} needs {} bytes, got {}",
                self.dtype.name(),
                self.shape,
                memory.bytes,
                data.len()
            )));
        }
        if self.dtype == DType::Bool && data.iter().any(|&b| b > 1) {
            // Kernels rely on every true being 1.
            let data: Vec<u8> = data.iter().map(|&b| (b != 0) as u8).collect();
            return memory.device.write(memory.id, &data);
        }
        memory.device.write(memory.id, data)
    }

    /// `out` must be exactly the size of the array.
    pub fn read(&self, out: &mut [u8]) -> Result<()> {
        let memory = lock(&self.memory);
        memory.device.read(memory.id, out)
    }
}

/// Memory for values inside a program, kept for the next run. Grouped by size.
type Spare<D> = HashMap<usize, Vec<Memory<D>>>;

/// Everything that decides what a program does. Nodes and buffer slots are numbered from 0 in the order
/// they were made, so that the same calculation in another graph gives the same key.
///
/// Keys are compared in full. Two programs with the same hash are still told apart.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProgramKey {
    nodes: Vec<Node>,
    targets: Vec<NodeId>,
    options: Options,
}

/// Also returns the graph's own slot for each slot in the key.
pub fn program_key(g: &Graph, targets: &[NodeId], options: &Options) -> (ProgramKey, Vec<u32>) {
    let mut number = HashMap::new();
    let (mut nodes, mut slots) = (vec![], vec![]);
    for id in g.topo(targets) {
        let mut n = g.node(id).clone();
        for s in &mut n.src {
            *s = number[s];
        }
        if let Op::Buffer { slot } = &mut n.op {
            slots.push(*slot);
            *slot = slots.len() as u32 - 1;
        }
        number.insert(id, NodeId(nodes.len() as u32));
        nodes.push(n);
    }
    let targets = targets.iter().map(|id| number[id]).collect();
    (ProgramKey { nodes, targets, options: *options }, slots)
}

/// How many programs to keep.
const CACHED_PROGRAMS: usize = 64;

struct Cached<D: Device> {
    program: Program<D>,
    /// The slots of the graph it was compiled from, in the order of the key.
    slots: Vec<u32>,
    last_used: u64,
}

struct State<D: Device> {
    spare: Spare<D>,
    programs: HashMap<ProgramKey, Cached<D>>,
    /// Counts runs, to know which program was used longest ago.
    runs: u64,
    compiled: usize,
}

pub struct Engine<D: Device> {
    device: Arc<D>,
    /// Locked during a run, so programs run one at a time and can all use the same memory.
    state: Mutex<State<D>>,
}

impl<D: Device> Engine<D> {
    pub fn new(device: D) -> Engine<D> {
        let state = State { spare: HashMap::new(), programs: HashMap::new(), runs: 0, compiled: 0 };
        Engine { device: Arc::new(device), state: Mutex::new(state) }
    }

    pub fn device(&self) -> &Arc<D> {
        &self.device
    }

    /// Waits for the current run to end, and starts no other until the result is dropped.
    pub fn pause(&self) -> impl Sized + '_ {
        lock(&self.state)
    }

    /// How many programs were compiled so far, rather than found again.
    pub fn compiled(&self) -> usize {
        lock(&self.state).compiled
    }

    /// Computes the targets. `inputs` holds an array for each buffer slot.
    ///
    /// A target that is an assign gives the array it changed. Any other gives a new array. If anything
    /// fails, every array keeps its old value.
    pub fn run(
        &self,
        g: &mut Graph,
        targets: &[NodeId],
        inputs: &HashMap<u32, Array<D>>,
        options: &Options,
    ) -> Result<Vec<Array<D>>>
    where
        D: Sync,
        D::Executable: Send,
    {
        check_inputs(g, targets, inputs)?;
        let (key, slots) = program_key(g, targets, options);
        let mut state = lock(&self.state);
        let State { spare, programs, runs, compiled } = &mut *state;
        *runs += 1;
        if !programs.contains_key(&key) {
            let program = Program::compile(&*self.device, g, targets, options)?;
            *compiled += 1;
            if programs.len() >= CACHED_PROGRAMS {
                let oldest = programs.iter().min_by_key(|(_, p)| p.last_used).map(|(key, _)| key.clone());
                programs.remove(&oldest.expect("the cache is full"));
            }
            programs.insert(key.clone(), Cached { program, slots: slots.clone(), last_used: 0 });
        }
        let cached = programs.get_mut(&key).expect("just inserted");
        cached.last_used = *runs;
        // The program knows each buffer by its slot in the graph that was compiled.
        let arrays = cached.slots.iter().zip(&slots).map(|(&old, new)| (old, inputs[new].clone())).collect();
        self.run_program(&cached.program, &arrays, spare)
    }

    fn run_program(
        &self,
        program: &Program<D>,
        inputs: &HashMap<u32, Array<D>>,
        spare: &mut Spare<D>,
    ) -> Result<Vec<Array<D>>> {
        // Until the results are in place, nobody else may read or write these arrays. Otherwise a write
        // could land in memory that an assign is about to replace, and be lost.
        let mut held = HashMap::new();
        for array in inputs.values() {
            held.entry(Arc::as_ptr(&array.memory)).or_insert_with(|| lock(&array.memory));
        }
        // Whatever this run does not need again is freed at the end, so that memory from a program that
        // never comes back is not kept forever.
        let mut old = std::mem::take(spare);
        // One memory for each buffer of the program, apart from those holding the caller's arrays. Inputs,
        // results and assigns have a buffer of their own.
        let mut scratch: Vec<Option<Memory<D>>> = (0..program.buffer_bytes.len()).map(|_| None).collect();
        let mut ids = vec![];
        for (slot, &b) in program.slots.iter().zip(&program.buffers) {
            ids.push(match slot.input {
                Some(input) => held[&Arc::as_ptr(&inputs[&input].memory)].id,
                None => {
                    if scratch[b].is_none() {
                        let bytes = program.buffer_bytes[b];
                        scratch[b] = Some(match old.get_mut(&bytes).and_then(Vec::pop) {
                            Some(memory) => memory,
                            None => Memory::new(&self.device, bytes)?,
                        });
                    }
                    scratch[b].as_ref().expect("made just now").id
                }
            });
        }
        program.execute(&self.device, &ids)?;

        // Hand out the results. If several want the same one, all but the last get a copy.
        let new_targets = program.outputs.iter().filter(|t| t.assigned.is_none()).map(|t| t.slot);
        let mut wanted = vec![0; scratch.len()];
        for slot in program.assigns.iter().map(|(_, slot)| *slot).chain(new_targets) {
            wanted[program.buffers[slot]] += 1;
        }
        let mut take = |slot: usize| {
            let slot = program.buffers[slot];
            wanted[slot] -= 1;
            let memory = &mut scratch[slot];
            if wanted[slot] > 0 {
                return memory.as_ref().expect("taken by the last one only").copy();
            }
            Ok(memory.take().expect("results are never inputs"))
        };
        let assigned = program.assigns.iter().map(|&(buffer, slot)| Ok((buffer, take(slot)?)));
        let assigned: Vec<(u32, Memory<D>)> = assigned.collect::<Result<_>>()?;
        let mut results = vec![];
        for target in &program.outputs {
            results.push(match target.assigned {
                Some(buffer) => inputs[&buffer].clone(),
                None => {
                    let slot = &program.slots[target.slot];
                    Array::holding(take(target.slot)?, &slot.shape, slot.dtype)
                }
            });
        }

        // Nothing can fail from here on.
        for (buffer, mut memory) in assigned {
            let array = held.get_mut(&Arc::as_ptr(&inputs[&buffer].memory)).expect("every input is held");
            std::mem::swap(&mut **array, &mut memory);
            scratch.push(Some(memory));
        }
        for memory in scratch.into_iter().flatten() {
            spare.entry(memory.bytes).or_default().push(memory);
        }
        Ok(results)
    }
}

/// Every buffer the targets depend on needs an array that fits.
fn check_inputs<D: Device>(g: &Graph, targets: &[NodeId], inputs: &HashMap<u32, Array<D>>) -> Result<()> {
    let mut bound = HashMap::new();
    let mut assigned = HashSet::new();
    let mut twice = vec![];
    for id in g.topo(targets) {
        let Node { op, src, dtype, shape } = g.node(id);
        let slot = match op {
            Op::Buffer { slot } => slot,
            Op::Assign => {
                assigned.insert(src[0]);
                continue;
            }
            _ => continue,
        };
        let Some(array) = inputs.get(slot) else {
            return Err(Error::Invalid(format!("buffer {slot} with shape {shape:?} was given no data")));
        };
        if array.dtype != *dtype || array.shape != *shape {
            return Err(Error::Invalid(format!(
                "buffer {slot} is {} {shape:?}, but its array is {} {:?}",
                dtype.name(),
                array.dtype.name(),
                array.shape
            )));
        }
        if let Some(other) = bound.insert(Arc::as_ptr(&array.memory), id) {
            twice.push([other, id]);
        }
    }
    match twice.iter().find(|pair| pair.iter().any(|id| assigned.contains(id))) {
        Some([a, b]) => Err(Error::Invalid(format!(
            "nodes {} and {} are given the same array, and one of them is assigned",
            a.0, b.0
        ))),
        None => Ok(()),
    }
}
