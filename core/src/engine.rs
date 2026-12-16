//! Running programs on arrays that stay on the device.
//!
//! The weights of a model never need to leave the device between training steps. An assign does not
//! even copy them: the array takes the memory that holds its new value, and its old memory is used
//! for the next run.

use crate::device::{BufferId, Device};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::graph::{Graph, NodeId};
use crate::program::{Options, Program};
use std::collections::HashMap;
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

pub struct Engine<D: Device> {
    device: Arc<D>,
    /// Locked during a run, so programs run one at a time and can all use the same memory.
    spare: Mutex<Spare<D>>,
}

impl<D: Device> Engine<D> {
    pub fn new(device: D) -> Engine<D> {
        Engine { device: Arc::new(device), spare: Mutex::default() }
    }

    pub fn device(&self) -> &Arc<D> {
        &self.device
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
        let program = Program::compile(&*self.device, g, targets, options)?;
        let mut spare = lock(&self.spare);
        self.run_program(&program, inputs, &mut spare)
    }

    fn run_program(
        &self,
        program: &Program<D>,
        inputs: &HashMap<u32, Array<D>>,
        spare: &mut Spare<D>,
    ) -> Result<Vec<Array<D>>> {
        check_inputs(program, inputs)?;
        // Whatever this run does not need again is freed at the end, so that memory from a program that
        // never comes back is not kept forever.
        let mut old = std::mem::take(spare);
        let (mut scratch, mut ids) = (vec![], vec![]);
        for slot in &program.slots {
            let memory = match slot.input {
                Some(_) => None,
                None => Some(match old.get_mut(&slot.bytes()).and_then(Vec::pop) {
                    Some(memory) => memory,
                    None => Memory::new(&self.device, slot.bytes())?,
                }),
            };
            ids.push(match (&memory, slot.input) {
                (Some(memory), _) => memory.id,
                (None, input) => lock(&inputs[&input.expect("other slots have memory")].memory).id,
            });
            scratch.push(memory);
        }
        program.execute(&self.device, &ids)?;

        // Hand out the results. If several want the same one, all but the last get a copy.
        let new_targets = program.outputs.iter().filter(|t| t.assigned.is_none()).map(|t| t.slot);
        let mut wanted = vec![0; scratch.len()];
        for slot in program.assigns.iter().map(|(_, slot)| *slot).chain(new_targets) {
            wanted[slot] += 1;
        }
        let mut take = |slot: usize| {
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
            std::mem::swap(&mut *lock(&inputs[&buffer].memory), &mut memory);
            scratch.push(Some(memory));
        }
        for memory in scratch.into_iter().flatten() {
            spare.entry(memory.bytes).or_default().push(memory);
        }
        Ok(results)
    }
}

fn check_inputs<D: Device>(program: &Program<D>, inputs: &HashMap<u32, Array<D>>) -> Result<()> {
    let mut seen = HashMap::new();
    for (slot, dtype, shape) in &program.expected {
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
        if let Some(other) = seen.insert(Arc::as_ptr(&array.memory), *slot) {
            if program.assigns.iter().any(|(assigned, _)| assigned == slot || *assigned == other) {
                return Err(Error::Invalid(format!(
                    "buffers {other} and {slot} are the same array, and one of them is assigned"
                )));
            }
        }
    }
    Ok(())
}
