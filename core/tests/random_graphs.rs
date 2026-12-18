//! Random programs must give the same answers compiled as interpreted: the same bits on the CPU, and
//! nearly the same on the GPU, whose `exp` and friends round differently.
//!
//! `TENSOROPS_FUZZ=2000 cargo test --release --test random_graphs` tries more of them. Add
//! `-- --include-ignored` for the GPU.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use tensorops_core::device::cpu::{CpuConfig, CpuDevice};
use tensorops_core::device::Device;
use tensorops_core::dtype::Scalar;
use tensorops_core::graph::{Graph, NodeId};
use tensorops_core::interp::{eval, HostTensor, RunResult};
use tensorops_core::program::{Options, Program};
use tensorops_core::testing::{random_gradient_graph, random_graph, random_whole_number_graph, Rng};

type Example = (Graph, Vec<NodeId>, HashMap<u32, HostTensor>);

fn example(seed: u64, make: fn(&mut Rng) -> Example) -> Example {
    // Spread the seeds out, because neighbouring small ones start off alike.
    make(&mut Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
}

/// How close two answers must be. Any nan always equals any other.
#[derive(Clone, Copy, PartialEq)]
enum Same {
    Bits,
    /// The largest of 0.0 and -0.0 is whichever comes last, so it depends on the order.
    ZerosEqual,
    /// Within a small fraction, or 1e-6 for small numbers: when two nearly equal numbers are subtracted,
    /// only rounding errors are left. Metal turns numbers below `f32::MIN_POSITIVE` into 0.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    Close,
}

fn same_number(a: f32, b: f32, same: Same) -> bool {
    let flush = |v: f32| if v.is_subnormal() { 0.0 } else { v };
    (a.is_nan() && b.is_nan())
        || match same {
            Same::Bits => a.to_bits() == b.to_bits(),
            Same::ZerosEqual => a == b,
            Same::Close => {
                let (a, b) = (flush(a), flush(b));
                a == b || (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(0.1)
            }
        }
}

fn same_tensor(a: &HostTensor, b: &HostTensor, same: Same) -> bool {
    let equal = |(x, y): (&Scalar, &Scalar)| match (x, y) {
        (Scalar::F32(x), Scalar::F32(y)) => same_number(*x, *y, same),
        _ => x == y,
    };
    a.dtype == b.dtype && a.shape == b.shape && a.data.iter().zip(&b.data).all(equal)
}

fn same_result(a: &RunResult, b: &RunResult, same: Same) -> bool {
    a.outputs.len() == b.outputs.len()
        && a.outputs.iter().zip(&b.outputs).all(|(a, b)| same_tensor(a, b, same))
        && a.assigns.len() == b.assigns.len()
        && a.assigns.iter().zip(&b.assigns).all(|((i, a), (j, b))| i == j && same_tensor(a, b, same))
}

fn describe(g: &Graph, targets: &[NodeId], inputs: &HashMap<u32, HostTensor>) -> String {
    let mut out = format!("targets {targets:?}\n");
    for id in g.topo(targets) {
        let n = g.node(id);
        let src: Vec<u32> = n.src.iter().map(|s| s.0).collect();
        out += &format!("{:>4} = {:?} {src:?} -> {} {:?}\n", id.0, n.op, n.dtype.name(), n.shape);
    }
    out + &format!("inputs {inputs:?}\n")
}

/// Returns a report if the compiled program is wrong.
fn check<D>(dev: &D, seed: u64, make: fn(&mut Rng) -> Example, same: Same) -> Result<(), String>
where
    D: Device + Sync,
    D::Executable: Send,
{
    let (g, targets, inputs) = example(seed, make);
    // The graph comes first, then the problems, which can be long.
    let report = |problem: String| format!("seed {seed}\n{}{problem}", describe(&g, &targets, &inputs));
    let want = eval(&g, &targets, &inputs).map_err(|e| report(format!("interpreter: {e}")))?;
    let mut problems = vec![];
    for fuse in [true, false] {
        let mut copy = g.clone();
        let program = match Program::compile(dev, &mut copy, &targets, &Options { fuse, debug: 0, split: true, reuse: true }) {
            Ok(program) => program,
            Err(e) => {
                problems.push(format!("fuse={fuse}: does not compile: {e}"));
                continue;
            }
        };
        match program.run(dev, &inputs) {
            Ok(got) if same_result(&got, &want, same) => {}
            got => problems.push(format!("fuse={fuse}: got {got:?}\nwant {want:?}\n{}", program.source())),
        }
    }
    if problems.is_empty() {
        return Ok(());
    }
    Err(report(problems.join("\n")))
}

#[test]
fn compiled_matches_interpreter() {
    on_the_cpu(random_graph, true);
}

/// The test above forbids everything that rounds differently from the interpreter. This one uses the
/// settings that people really run with, on numbers where rounding plays no part.
#[test]
fn normal_settings_match_on_whole_numbers() {
    on_the_cpu(random_whole_number_graph, false);
}

#[test]
fn gradients_match_on_whole_numbers() {
    on_the_cpu(random_gradient_graph, false);
}

fn on_the_cpu(make: fn(&mut Rng) -> Example, exact: bool) {
    let cache_dir = std::env::temp_dir().join(format!("tensorops-random-{}-{make:p}", std::process::id()));
    let config = CpuConfig {
        cache_dir: cache_dir.clone(),
        exact,
        threads: 3,
        share_above: 0,
        ..CpuConfig::from_env()
    };
    let same = if exact { Same::Bits } else { Same::ZerosEqual };
    let failures = check_many(&|| CpuDevice::new(config.clone()), make, same);
    let _ = std::fs::remove_dir_all(cache_dir);
    report(failures);
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use tensorops_core::device::metal::MetalDevice;
    use tensorops_core::testing::{
        makes_tiny_numbers, random_graph_without_div, rounding_can_jump, without_tiny_numbers,
    };

    fn on_the_gpu(make: fn(&mut Rng) -> Example, exact: bool, same: Same) {
        let gpu = || MetalDevice::new(exact).expect("these tests need a Metal GPU");
        report(check_many(&gpu, make, same));
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn metal_matches_interpreter() {
        on_the_gpu(|rng| comparable(rng, random_graph), true, Same::Close);
    }

    /// More graphs that the GPU once got wrong, from before there was a `Div`.
    #[test]
    #[ignore = "needs a Metal GPU"]
    fn metal_matches_on_old_bugs() {
        let gpu = MetalDevice::new(true).expect("these tests need a Metal GPU");
        let make = |rng: &mut Rng| comparable(rng, random_graph_without_div);
        report([7025, 8522, 9808].into_iter().filter_map(|s| check(&gpu, s, make, Same::Close).err()).collect());
    }

    /// A random graph where the GPU should give almost the same answer.
    fn comparable(rng: &mut Rng, make: fn(&mut Rng) -> Example) -> Example {
        loop {
            // Metal cannot tell those numbers from 0.
            let example = without_tiny_numbers(make(rng));
            let (g, targets, inputs) = &example;
            if !rounding_can_jump(g, targets) && !makes_tiny_numbers(g, targets, inputs) {
                return example;
            }
        }
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn metal_matches_on_whole_numbers() {
        on_the_gpu(random_whole_number_graph, false, Same::ZerosEqual);
    }

    #[test]
    #[ignore = "needs a Metal GPU"]
    fn metal_gradients_match_on_whole_numbers() {
        on_the_gpu(random_gradient_graph, false, Same::ZerosEqual);
    }
}

fn seeds() -> u64 {
    std::env::var("TENSOROPS_FUZZ").map_or(100, |n| n.parse().expect("TENSOROPS_FUZZ is a number"))
}

fn check_many<D>(
    new_device: &(dyn Fn() -> D + Sync),
    make: fn(&mut Rng) -> Example,
    same: Same,
) -> Vec<String>
where
    D: Device + Sync,
    D::Executable: Send,
{
    let seeds = seeds();
    // Graphs that the GPU once got wrong, and then the first ones.
    let old_bugs = [9325, 24343].into_iter().filter(|&seed| seed > seeds);
    let todo: Vec<u64> = old_bugs.chain(1..=seeds).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|s| {
        let work = || {
            // One device each, because a device runs one program at a time.
            let dev = new_device();
            let mut failures = vec![];
            loop {
                let Some(&seed) = todo.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    return failures;
                };
                failures.extend(check(&dev, seed, make, same).err());
            }
        };
        let threads: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        threads.into_iter().flat_map(|t| t.join().expect("no thread panics")).collect()
    })
}

fn report(failures: Vec<String>) {
    // The shortest report is the easiest to understand.
    if let Some(smallest) = failures.iter().min_by_key(|f| f.len()) {
        panic!("{} graphs are wrong. The simplest:\n{smallest}", failures.len());
    }
}

#[test]
fn random_graphs_use_every_primitive() {
    let mut seen = BTreeSet::new();
    for seed in 1..=100 {
        let (g, targets, _) = example(seed, random_graph);
        for id in g.topo(&targets) {
            let name = format!("{:?}", g.node(id).op);
            // Keep the op's name and, for arithmetic, which kind: "Binary(Add)", but just "Pad".
            let kind = name.split([' ', '[']).next().unwrap().trim_end_matches(',').trim_end_matches('(');
            seen.insert(if kind.starts_with("Const") { "Const".to_string() } else { kind.to_string() });
        }
    }
    assert_eq!(seen.len(), 34, "{seen:?}");
}
