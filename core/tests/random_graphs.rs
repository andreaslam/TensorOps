//! Random programs must give exactly the same bits compiled as interpreted.
//!
//! `TENSOROPS_FUZZ=2000 cargo test --release --test random_graphs` tries more of them.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use tensorops_core::device::cpu::{CpuConfig, CpuDevice};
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

/// Equal bits, except that any nan equals any other. Unless `exact`, the two zeros are equal too: the
/// largest of 0.0 and -0.0 is whichever comes last, so it depends on the order.
fn same_tensor(a: &HostTensor, b: &HostTensor, exact: bool) -> bool {
    let nan = |v: &Scalar| matches!(v, Scalar::F32(v) if v.is_nan());
    let zero = |v: &Scalar| !exact && matches!(v, Scalar::F32(v) if *v == 0.0);
    let same = |(x, y): (&Scalar, &Scalar)| x == y || (nan(x) && nan(y)) || (zero(x) && zero(y));
    a.dtype == b.dtype && a.shape == b.shape && a.data.iter().zip(&b.data).all(same)
}

fn same_result(a: &RunResult, b: &RunResult, exact: bool) -> bool {
    a.outputs.len() == b.outputs.len()
        && a.outputs.iter().zip(&b.outputs).all(|(a, b)| same_tensor(a, b, exact))
        && a.assigns.len() == b.assigns.len()
        && a.assigns.iter().zip(&b.assigns).all(|((i, a), (j, b))| i == j && same_tensor(a, b, exact))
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
fn check(dev: &CpuDevice, seed: u64, make: fn(&mut Rng) -> Example, exact: bool) -> Result<(), String> {
    let (g, targets, inputs) = example(seed, make);
    // The graph comes first, then the problems, which can be long.
    let report = |problem: String| format!("seed {seed}\n{}{problem}", describe(&g, &targets, &inputs));
    let want = eval(&g, &targets, &inputs).map_err(|e| report(format!("interpreter: {e}")))?;
    let mut problems = vec![];
    for fuse in [true, false] {
        let mut copy = g.clone();
        let program = match Program::compile(dev, &mut copy, &targets, &Options { fuse, debug: 0 }) {
            Ok(program) => program,
            Err(e) => {
                problems.push(format!("fuse={fuse}: does not compile: {e}"));
                continue;
            }
        };
        match program.run(dev, &inputs) {
            Ok(got) if same_result(&got, &want, exact) => {}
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
    check_many(random_graph, true);
}

/// The test above forbids everything that rounds differently from the interpreter. This one uses the
/// settings that people really run with, on numbers where rounding plays no part.
#[test]
fn normal_settings_match_on_whole_numbers() {
    check_many(random_whole_number_graph, false);
}

#[test]
fn gradients_match_on_whole_numbers() {
    check_many(random_gradient_graph, false);
}

fn check_many(make: fn(&mut Rng) -> Example, exact: bool) {
    let seeds =
        std::env::var("TENSOROPS_FUZZ").map_or(100, |n| n.parse().expect("TENSOROPS_FUZZ is a number"));
    let cache_dir = std::env::temp_dir().join(format!("tensorops-random-{}-{make:p}", std::process::id()));
    let config = CpuConfig {
        cache_dir: cache_dir.clone(),
        exact,
        threads: 3,
        share_above: 0,
        ..CpuConfig::from_env()
    };
    let next = AtomicU64::new(1);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let failures: Vec<String> = std::thread::scope(|s| {
        let work = || {
            // One device each, because a device runs one program at a time.
            let dev = CpuDevice::new(config.clone());
            let mut failures = vec![];
            loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed > seeds {
                    return failures;
                }
                failures.extend(check(&dev, seed, make, exact).err());
            }
        };
        let threads: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        threads.into_iter().flat_map(|t| t.join().expect("no thread panics")).collect()
    });
    let _ = std::fs::remove_dir_all(cache_dir);
    // The shortest report is the easiest to understand.
    if let Some(smallest) = failures.iter().min_by_key(|f| f.len()) {
        panic!("{} of {seeds} graphs are wrong. The simplest:\n{smallest}", failures.len());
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
    assert_eq!(seen.len(), 32, "{seen:?}");
}
