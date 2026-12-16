//! Fusion: deciding which nodes are computed together.
//!
//! Each kernel computes one node, its root, and writes it to one buffer. Everything else a kernel
//! needs is worked out on the fly inside its loops, so nothing in between is ever stored. The art is
//! in choosing the roots: too many means needless memory traffic, too few means repeated work.

use crate::error::{Error, Result};
use crate::graph::{BinaryOp, Graph, Node, NodeId, Op, UnaryOp};
use crate::index::{through_movement, Idx};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// The most buffers one kernel may touch, including its output. Metal allows 31.
pub const MAX_BUFFERS: usize = 30;

/// Computing a value again is cheap if it reads at most this many stored values...
const CHEAP_READS: usize = 3;

/// ...and does at most this many operations, none of them slow.
const CHEAP_OPS: usize = 8;

/// A kernel may write out the same value for at most this many different positions.
const MAX_COPIES: usize = 8;

/// The longest index a kernel may read a value at, counted in terms over all axes.
const MAX_INDEX_SIZE: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub struct KernelSpec {
    /// The node this kernel computes.
    pub root: NodeId,
    /// The one reduce inside it, if any.
    pub reduce: Option<NodeId>,
    /// What it reads: the caller's buffers, which are `Buffer` nodes, and roots of earlier kernels.
    pub inputs: Vec<NodeId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// In the order they must run.
    pub kernels: Vec<KernelSpec>,
    /// The root holding each target.
    pub outputs: Vec<NodeId>,
    /// Buffer slots to overwrite once every kernel has run, and the roots holding their new values.
    pub assigns: Vec<(u32, NodeId)>,
}

/// The node that computes this value. An `Assign` is worth whatever it assigns.
pub fn value_of(g: &Graph, mut id: NodeId) -> NodeId {
    while g.node(id).op == Op::Assign {
        id = g.node(id).src[1];
    }
    id
}

/// How a kernel reaches one of its nodes.
#[derive(Debug, Clone, PartialEq)]
enum Route {
    /// Each element is read at most once. Holds the steps from the root that change the index, with
    /// their input shapes. A reduce is an ordinary step, because it reads each element exactly once.
    Once(Vec<(Op, Vec<usize>)>),
    /// Elements may be read more than once, so computing the node there repeats work.
    Repeated,
}

impl Route {
    /// Whether every element is read exactly once. A kernel can only run its reduce this way: under a
    /// padding check, for example, the reduce would have to be skipped for some elements.
    fn is_direct(&self) -> bool {
        match self {
            Route::Once(steps) => {
                steps.iter().all(|(op, _)| !matches!(op, Op::Pad(_) | Op::Shrink(_) | Op::Stride(_)))
            }
            Route::Repeated => false,
        }
    }

    /// The route to the inputs of a node that is reached by this one.
    fn through(self, g: &Graph, n: &Node) -> Route {
        match (&n.op, self) {
            (Op::Expand | Op::Gather { .. }, _) | (_, Route::Repeated) => Route::Repeated,
            (op, Route::Once(mut steps)) => {
                if is_movement(op) || matches!(op, Op::Reduce(..)) {
                    steps.push((op.clone(), g.node(n.src[0]).shape.clone()));
                }
                Route::Once(steps)
            }
        }
    }
}

/// Every root, with the reduce in its kernel.
type Roots = BTreeMap<NodeId, Option<NodeId>>;

pub fn schedule(g: &Graph, targets: &[NodeId], fuse: bool) -> Result<Schedule> {
    let order = g.topo(targets);
    let mut assigns: Vec<(u32, NodeId)> = vec![];
    for &id in order.iter().filter(|&&id| g.node(id).op == Op::Assign) {
        let Op::Buffer { slot } = g.node(g.node(id).src[0]).op else { unreachable!("checked when built") };
        if assigns.iter().any(|(s, _)| *s == slot) {
            return Err(Error::Invalid(format!("Assign: buffer {slot} is assigned twice")));
        }
        assigns.push((slot, value_of(g, id)));
    }
    let outputs: Vec<NodeId> = targets.iter().map(|&t| value_of(g, t)).collect();

    let costs = costs(g, &order);
    let mut required: HashSet<NodeId> =
        outputs.iter().chain(assigns.iter().map(|(_, v)| v)).copied().collect();
    loop {
        let roots = choose_roots(g, &order, &required, &costs, fuse);
        let mut kernels = vec![];
        let mut to_store = vec![];
        for (&root, &reduce) in &roots {
            let (inside, inputs) = contents(g, root, &roots);
            if inputs.len() >= MAX_BUFFERS {
                to_store.push(split_point(g, &inside, &roots));
            }
            to_store.extend(overgrown(g, root, &roots));
            kernels.push(KernelSpec { root, reduce, inputs });
        }
        if to_store.is_empty() {
            // Roots are sorted by number, and a node is always numbered after its inputs.
            return Ok(Schedule { kernels, outputs, assigns });
        }
        required.extend(to_store);
    }
}

fn is_movement(op: &Op) -> bool {
    use Op::*;
    matches!(op, Reshape | Expand | Permute(_) | Pad(_) | Shrink(_) | Stride(_))
}

/// Whether the op does any arithmetic or lookup, rather than just naming or moving data.
fn is_work(op: &Op) -> bool {
    !is_movement(op) && !matches!(op, Op::Buffer { .. } | Op::Const(_) | Op::Range | Op::Assign)
}

/// What it takes to compute a node again.
#[derive(Debug, Clone, PartialEq)]
enum Cost {
    /// Worth storing whenever it would otherwise be computed twice.
    High,
    /// The stored values it reads, and the operations done on them.
    Low { reads: BTreeSet<NodeId>, ops: BTreeSet<NodeId> },
}

/// The cost of every node, counted from the nearest values that are stored anyway: buffers, reduces,
/// and whatever is worth storing before it is repeated.
fn costs(g: &Graph, order: &[NodeId]) -> HashMap<NodeId, Cost> {
    let mut costs: HashMap<NodeId, Cost> = HashMap::new();
    for &id in order {
        let n = g.node(id);
        let (mut reads, mut ops) = (BTreeSet::new(), BTreeSet::new());
        let mut high = is_slow(&n.op);
        for (i, &s) in n.src.iter().enumerate() {
            let s = value_of(g, s);
            let repeats = n.op == Op::Expand || (matches!(n.op, Op::Gather { .. }) && i == 0);
            if matches!(g.node(s).op, Op::Buffer { .. } | Op::Reduce(..))
                || (repeats && worth_storing(g, s, &costs[&s], false, true))
            {
                reads.insert(s);
                continue;
            }
            match &costs[&s] {
                Cost::High => high = true,
                Cost::Low { reads: r, ops: o } => {
                    reads.extend(r);
                    ops.extend(o);
                }
            }
        }
        if is_work(&n.op) {
            ops.insert(id);
        }
        high |= reads.len() > CHEAP_READS || ops.len() > CHEAP_OPS;
        costs.insert(id, if high { Cost::High } else { Cost::Low { reads, ops } });
    }
    costs
}

/// Operations that take many times longer than an add.
fn is_slow(op: &Op) -> bool {
    matches!(op, Op::Binary(BinaryOp::IDiv | BinaryOp::Mod))
        || matches!(op, Op::Unary(op) if *op != UnaryOp::Trunc)
}

/// Whether to store a node that is not a reduce, rather than compute it wherever it is needed.
/// `shared` means by several kernels, and `repeated` means many times inside one.
fn worth_storing(g: &Graph, id: NodeId, cost: &Cost, shared: bool, repeated: bool) -> bool {
    let elements = |id: NodeId| g.node(id).shape.iter().product::<usize>();
    match cost {
        Cost::High => shared || repeated,
        // Storing something larger than what it is made from costs more memory than it saves work.
        Cost::Low { reads, ops } => {
            repeated && !ops.is_empty() && elements(id) <= reads.iter().map(|&r| elements(r)).sum()
        }
    }
}

/// Walks from the outputs back to the inputs, deciding for each node whether it joins the kernels
/// that use it or gets a kernel of its own.
fn choose_roots(
    g: &Graph,
    order: &[NodeId],
    required: &HashSet<NodeId>,
    costs: &HashMap<NodeId, Cost>,
    fuse: bool,
) -> Roots {
    let mut roots = Roots::new();
    // For each node still to be visited: which kernels use it, and how they reach it.
    let mut uses: HashMap<NodeId, BTreeMap<NodeId, Route>> = HashMap::new();
    for &id in order.iter().rev() {
        let n = g.node(id);
        let used_by = uses.remove(&id).unwrap_or_default();
        let needs_kernel = match used_by.iter().next() {
            _ if required.contains(&id) => true,
            // Nothing needs it, such as the old value of a buffer that is only written.
            None => continue,
            Some(_) if !is_work(&n.op) => false,
            Some((user, route)) => {
                let shared = used_by.len() > 1;
                let is_reduce = matches!(n.op, Op::Reduce(..));
                let only_feeds_a_reduce = !shared && matches!(g.node(*user).op, Op::Reduce(..));
                let repeated = used_by.values().any(|route| *route == Route::Repeated);
                let store = if is_reduce {
                    shared || !route.is_direct() || roots[user].is_some()
                } else {
                    worth_storing(g, id, &costs[&id], shared, repeated)
                };
                store || (!fuse && !only_feeds_a_reduce)
            }
        };
        let kernels = if needs_kernel {
            roots.insert(id, None);
            BTreeMap::from([(id, Route::Once(vec![]))])
        } else {
            used_by
        };
        for (root, route) in kernels {
            if matches!(n.op, Op::Reduce(..)) {
                roots.insert(root, Some(id));
            }
            let below = route.through(g, n);
            for &s in &n.src {
                let routes = uses.entry(value_of(g, s)).or_default();
                let seen = routes.entry(root).or_insert_with(|| below.clone());
                if *seen != below {
                    *seen = Route::Repeated;
                }
            }
        }
    }
    roots
}

/// The nodes computed inside a kernel, and the buffers and earlier roots it reads, both in order.
fn contents(g: &Graph, root: NodeId, roots: &Roots) -> (Vec<NodeId>, Vec<NodeId>) {
    if matches!(g.node(root).op, Op::Buffer { .. }) {
        return (vec![], vec![root]);
    }
    let (mut inside, mut inputs) = (BTreeSet::new(), BTreeSet::new());
    let mut stack = g.node(root).src.clone();
    while let Some(id) = stack.pop() {
        let id = value_of(g, id);
        if matches!(g.node(id).op, Op::Buffer { .. }) || roots.contains_key(&id) {
            inputs.insert(id);
        } else if inside.insert(id) {
            stack.extend(&g.node(id).src);
        }
    }
    (inside.into_iter().collect(), inputs.into_iter().collect())
}

/// Where to cut a kernel that reads too many buffers: the node that reads the most without going
/// over the limit itself. Among equals, the one with the least to store.
fn split_point(g: &Graph, inside: &[NodeId], roots: &Roots) -> NodeId {
    let best = inside
        .iter()
        .filter(|&&id| is_work(&g.node(id).op))
        .map(|&id| (contents(g, id, roots).1.len(), id))
        .filter(|&(reads, _)| reads < MAX_BUFFERS)
        .max_by_key(|&(reads, id)| (reads, std::cmp::Reverse(g.node(id).shape.iter().product::<usize>())));
    // A node reads at most three values, so a kernel reading 30 buffers must do work further down.
    best.expect("a kernel that is too large has a smaller part").1
}

/// Nodes to store because the kernel's code would otherwise grow out of hand. Every blur reads its input
/// at two positions, so twenty blurs in a row would read the first input at a million.
fn overgrown(g: &Graph, root: NodeId, roots: &Roots) -> Vec<NodeId> {
    let mut to_store = vec![];
    if matches!(g.node(root).op, Op::Buffer { .. }) || g.node(root).shape.contains(&0) {
        return to_store;
    }
    let mut counter = 0;
    let mut count = || {
        counter += 1;
        counter
    };
    // For each node still to be visited: the positions it is read at. A value inside a padding check
    // cannot be used outside it, so each position comes with the number of the check around it.
    let mut reads: BTreeMap<NodeId, HashSet<(u32, Vec<Idx>)>> = BTreeMap::new();
    let start: Vec<Idx> = g.node(root).shape.iter().map(|&d| Idx::var(count(), d)).collect();
    reads.insert(root, HashSet::from([(0, start)]));
    // Highest number first, so a node comes after everything that uses it.
    while let Some((id, mut places)) = reads.pop_last() {
        let n = g.node(id);
        if matches!(n.op, Op::Buffer { .. }) || (id != root && roots.contains_key(&id)) {
            continue;
        }
        let too_long = |at: &[Idx]| at.iter().map(Idx::size).sum::<usize>() > MAX_INDEX_SIZE;
        let grown = places.len() > MAX_COPIES || places.iter().any(|(_, at)| too_long(at));
        // There is no point in storing constants, and the input of an `Expand` is smaller to store.
        if grown && id != root && !n.src.is_empty() && n.op != Op::Expand {
            to_store.push(id);
            places = HashSet::from([(0, n.shape.iter().map(|&d| Idx::var(count(), d)).collect())]);
        }
        for (check, at) in places {
            let mut read = |src: usize, check: u32, at: Vec<Idx>| {
                reads.entry(value_of(g, n.src[src])).or_default().insert((check, at));
            };
            match &n.op {
                Op::Reduce(_, axes) => {
                    let mut inner = at;
                    for &a in axes {
                        inner[a] = Idx::var(count(), g.node(n.src[0]).shape[a]);
                    }
                    read(0, check, inner);
                }
                Op::Gather { axis } => {
                    let end = axis + g.node(n.src[1]).shape.len();
                    let picked = Idx::var(count(), g.node(n.src[0]).shape[*axis]);
                    read(0, check, [&at[..*axis], &[picked], &at[end..]].concat());
                    read(1, check, at[*axis..end].to_vec());
                }
                op if is_movement(op) => {
                    let view = through_movement(op, &g.node(n.src[0]).shape, &n.shape, &at);
                    let check = if view.valid.is_empty() { check } else { count() };
                    read(0, check, view.idx);
                }
                _ => (0..n.src.len()).for_each(|i| read(i, check, at.clone())),
            }
        }
    }
    to_store
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad;
    use crate::dtype::{DType, Scalar};
    use crate::graph::{BinaryOp::*, ReduceOp};
    use crate::simplify::simplify;
    use crate::testing::{layer, matmul};
    use std::collections::HashSet;

    fn buffers<const N: usize>(g: &mut Graph, shape: &[usize]) -> [NodeId; N] {
        [0; N].map(|_| g.buffer(shape, DType::F32).unwrap())
    }

    fn filled_like(g: &mut Graph, v: f32, x: NodeId) -> NodeId {
        let shape = g.node(x).shape.clone();
        g.full(Scalar::F32(v), &shape).unwrap()
    }

    /// Checks what every schedule must satisfy.
    fn check(g: &Graph, s: &Schedule) {
        let mut ready = HashSet::new();
        for k in &s.kernels {
            assert!(k.inputs.len() < MAX_BUFFERS, "{} inputs", k.inputs.len());
            for input in &k.inputs {
                let is_buffer = matches!(g.node(*input).op, Op::Buffer { .. });
                assert!(is_buffer || ready.contains(input), "{input:?} is read before it is computed");
            }
            assert!(k.reduce.is_none_or(|r| matches!(g.node(r).op, Op::Reduce(..))));
            assert!(ready.insert(k.root), "{:?} is computed twice", k.root);
        }
        for node in s.outputs.iter().chain(s.assigns.iter().map(|(_, value)| value)) {
            assert!(ready.contains(node), "{node:?} is never computed");
        }
    }

    /// Kernel counts with fusion on and off.
    fn counts(build: impl Fn(&mut Graph) -> Vec<NodeId>) -> [usize; 2] {
        let mut g = Graph::new();
        let targets = build(&mut g);
        [true, false].map(|fuse| {
            let s = schedule(&g, &targets, fuse).unwrap();
            check(&g, &s);
            assert_eq!(s.outputs.len(), targets.len());
            s.kernels.len()
        })
    }

    fn two_layers(g: &mut Graph) -> NodeId {
        let x = g.buffer(&[8, 6], DType::F32).unwrap();
        let (w, v) = (g.buffer(&[6, 5], DType::F32).unwrap(), g.buffer(&[5, 4], DType::F32).unwrap());
        let (b, c) = (g.buffer(&[5], DType::F32).unwrap(), g.buffer(&[4], DType::F32).unwrap());
        let hidden = layer(g, x, w, b).unwrap();
        layer(g, hidden, v, c).unwrap()
    }

    #[test]
    fn one_layer_is_one_kernel() {
        let n = counts(|g| {
            let x = g.buffer(&[8, 6], DType::F32).unwrap();
            let w = g.buffer(&[6, 5], DType::F32).unwrap();
            let b = g.buffer(&[5], DType::F32).unwrap();
            vec![layer(g, x, w, b).unwrap()]
        });
        assert_eq!(n, [1, 5]);
    }

    #[test]
    fn a_layer_is_not_recomputed_inside_the_next() {
        assert_eq!(counts(|g| vec![two_layers(g)]), [2, 10]);
    }

    #[test]
    fn a_kernel_has_one_reduce() {
        let n = counts(|g| {
            let [x] = buffers(g, &[4, 4]);
            let sum = g.reduce(ReduceOp::Sum, x, &[0, 1]).unwrap();
            let max = g.reduce(ReduceOp::Max, x, &[0, 1]).unwrap();
            vec![g.binary(Add, sum, max).unwrap()]
        });
        assert_eq!(n, [2, 3]);
    }

    #[test]
    fn a_shared_reduce_is_computed_once() {
        let n = counts(|g| {
            let [x] = buffers(g, &[4, 4]);
            let t = g.reduce(ReduceOp::Sum, x, &[1]).unwrap();
            let (two, one) = (filled_like(g, 2.0, t), filled_like(g, 1.0, t));
            vec![g.binary(Mul, t, two).unwrap(), g.binary(Add, t, one).unwrap()]
        });
        assert_eq!(n, [3, 3]);
    }

    /// `shared * 2` and `shared * 3`.
    fn used_twice(g: &mut Graph, shared: NodeId) -> Vec<NodeId> {
        [2.0, 3.0]
            .map(|v| {
                let v = filled_like(g, v, shared);
                g.binary(Mul, shared, v).unwrap()
            })
            .to_vec()
    }

    #[test]
    fn cheap_shared_work_is_repeated() {
        let n = counts(|g| {
            let [x] = buffers(g, &[4]);
            let one = filled_like(g, 1.0, x);
            let c = g.binary(Add, x, one).unwrap();
            used_twice(g, c)
        });
        assert_eq!(n, [2, 3]);
    }

    #[test]
    fn shared_work_on_many_buffers_is_stored() {
        let n = counts(|g| {
            let parts: [NodeId; 4] = buffers(g, &[4]);
            let c = parts[1..].iter().fold(parts[0], |sum, &p| g.binary(Add, sum, p).unwrap());
            used_twice(g, c)
        });
        assert_eq!(n, [3, 5]);
    }

    #[test]
    fn a_reduce_read_in_two_orders_is_stored() {
        let n = counts(|g| {
            let [x] = buffers(g, &[3, 3, 5]);
            let r = g.reduce(ReduceOp::Sum, x, &[2]).unwrap();
            let r = g.reshape(r, &[3, 3]).unwrap();
            let turned = g.permute(r, &[1, 0]).unwrap();
            vec![g.binary(Add, r, turned).unwrap()]
        });
        assert_eq!(n, [2, 2]);
    }

    #[test]
    fn too_many_inputs_are_split() {
        let n = counts(|g| {
            let parts: [NodeId; 40] = buffers(g, &[4]);
            vec![parts[1..].iter().fold(parts[0], |sum, &p| g.binary(Add, sum, p).unwrap())]
        });
        assert_eq!(n, [2, 39]);
    }

    #[test]
    fn splitting_stores_the_reduce_not_its_input() {
        // 29 buffers multiplied then summed, plus 5 more buffers.
        let mut g = Graph::new();
        let (large, small): ([NodeId; 29], [NodeId; 5]) =
            (buffers(&mut g, &[4, 9]), buffers(&mut g, &[4, 1]));
        let product = large[1..].iter().fold(large[0], |p, &x| g.binary(Mul, p, x).unwrap());
        let sum = g.reduce(ReduceOp::Sum, product, &[1]).unwrap();
        let end = small.iter().rev().fold(sum, |s, &x| g.binary(Add, x, s).unwrap());
        let s = schedule(&g, &[end], true).unwrap();
        check(&g, &s);
        assert!(s.kernels.iter().all(|k| g.node(k.root).shape == [4, 1]), "{s:?}");
    }

    #[test]
    fn a_heavy_value_used_inside_and_outside_a_reduce_is_stored() {
        // x / sum(x), where x reads four buffers.
        let n = counts(|g| {
            let parts: [NodeId; 4] = buffers(g, &[4, 4]);
            let x = parts[1..].iter().fold(parts[0], |sum, &p| g.binary(Add, sum, p).unwrap());
            let sum = g.reduce(ReduceOp::Sum, x, &[0, 1]).unwrap();
            let inverse = g.unary(UnaryOp::Recip, sum).unwrap();
            let inverse = g.expand(inverse, &[4, 4]).unwrap();
            vec![g.binary(Mul, x, inverse).unwrap()]
        });
        assert_eq!(n, [3, 6]);
    }

    #[test]
    fn gather_joins_but_its_heavy_input_does_not() {
        let n = counts(|g| {
            let [x] = buffers(g, &[4, 4]);
            let index = g.buffer(&[2], DType::I32).unwrap();
            let r = g.reduce(ReduceOp::Sum, x, &[1]).unwrap();
            let picked = g.gather(r, 0, index).unwrap();
            vec![g.unary(UnaryOp::Exp, picked).unwrap()]
        });
        assert_eq!(n, [2, 3]);
    }

    /// Kernel counts, with fusion, for `change(x) @ w`.
    fn matmul_after(change: impl Fn(&mut Graph, NodeId) -> NodeId) -> usize {
        let n = counts(|g| {
            let (x, w) = (g.buffer(&[8, 6], DType::F32).unwrap(), g.buffer(&[6, 5], DType::F32).unwrap());
            let x = change(g, x);
            vec![matmul(g, x, w).unwrap()]
        });
        n[0]
    }

    #[test]
    fn costly_work_is_not_repeated_in_a_matmul() {
        assert_eq!(matmul_after(|g, x| g.unary(UnaryOp::Sin, x).unwrap()), 2);
    }

    #[test]
    fn cheap_work_on_a_matmul_input_is_stored() {
        let n = matmul_after(|g, x| {
            let two = filled_like(g, 2.0, x);
            g.binary(Mul, x, two).unwrap()
        });
        assert_eq!(n, 2);
    }

    #[test]
    fn a_large_cheap_value_is_not_stored() {
        // The distance between every pair from two sets of points, and its gradient.
        let mut g = Graph::new();
        let (a, b) = (g.buffer(&[24, 16], DType::F32).unwrap(), g.buffer(&[20, 16], DType::F32).unwrap());
        let (left, right) = (g.reshape(a, &[24, 1, 16]).unwrap(), g.reshape(b, &[1, 20, 16]).unwrap());
        let (left, right) = (g.expand(left, &[24, 20, 16]).unwrap(), g.expand(right, &[24, 20, 16]).unwrap());
        let minus = filled_like(&mut g, -1.0, right);
        let right = g.binary(Mul, right, minus).unwrap();
        let gap = g.binary(Add, left, right).unwrap();
        let squared = g.binary(Mul, gap, gap).unwrap();
        let distance = g.reduce(ReduceOp::Sum, squared, &[2]).unwrap();
        let distance = g.unary(UnaryOp::Sqrt, distance).unwrap();
        let loss = g.reduce(ReduceOp::Sum, distance, &[0, 1, 2]).unwrap();
        let mut targets = vec![loss];
        targets.extend(grad(&mut g, loss, &[a, b]).unwrap());
        let targets = simplify(&mut g, &targets).unwrap();
        let s = schedule(&g, &targets, true).unwrap();
        check(&g, &s);
        let sizes: Vec<usize> = s.kernels.iter().map(|k| g.node(k.root).shape.iter().product()).collect();
        assert!(sizes.iter().all(|&n| n <= 24 * 20), "{sizes:?}");
    }

    #[test]
    fn a_shrink_does_not_break_fusion() {
        let n = counts(|g| {
            let [x] = buffers(g, &[8]);
            let sin = g.unary(UnaryOp::Sin, x).unwrap();
            let part = g.shrink(sin, &[(2, 6)]).unwrap();
            vec![g.unary(UnaryOp::Exp, part).unwrap()]
        });
        assert_eq!(n, [1, 2]);
    }

    #[test]
    fn plain_targets_are_copied() {
        assert_eq!(counts(|g| buffers::<1>(g, &[4]).to_vec()), [1, 1]);
        assert_eq!(counts(|g| vec![g.full(Scalar::F32(1.0), &[2]).unwrap()]), [1, 1]);
    }

    #[test]
    fn assigns_swap_buffers() {
        let mut g = Graph::new();
        let [a, b] = buffers(&mut g, &[4]);
        let (first, second) = (g.assign(a, b).unwrap(), g.assign(b, a).unwrap());
        let s = schedule(&g, &[first, second], true).unwrap();
        check(&g, &s);
        assert_eq!((s.kernels.len(), s.outputs, s.assigns), (2, vec![b, a], vec![(0, b), (1, a)]));
    }

    #[test]
    fn using_an_assign_reads_the_new_value() {
        let mut g = Graph::new();
        let [a, x] = buffers(&mut g, &[4]);
        let new = g.binary(Add, a, x).unwrap();
        let assigned = g.assign(a, new).unwrap();
        let end = g.binary(Mul, assigned, x).unwrap();
        let s = schedule(&g, &[end], true).unwrap();
        check(&g, &s);
        assert_eq!(s.kernels.iter().map(|k| k.root).collect::<Vec<_>>(), [new, end]);
        assert_eq!(s.kernels[1].inputs, [x, new]);
        assert_eq!(s.assigns, [(0, new)]);
    }

    #[test]
    fn two_assigns_to_one_buffer_are_rejected() {
        let mut g = Graph::new();
        let [a, b, c] = buffers(&mut g, &[4]);
        let targets = [g.assign(a, b).unwrap(), g.assign(a, c).unwrap()];
        assert!(matches!(schedule(&g, &targets, true), Err(Error::Invalid(m)) if m.contains("Assign")));
    }

    #[test]
    fn a_training_step_schedules_cleanly() {
        let mut g = Graph::new();
        let y = two_layers(&mut g);
        let loss = g.reduce(ReduceOp::Sum, y, &[0, 1]).unwrap();
        let weights: Vec<NodeId> = g.topo(&[y]).into_iter().filter(|&n| g.node(n).src.is_empty()).collect();
        let weights: Vec<NodeId> =
            weights.into_iter().filter(|&n| matches!(g.node(n).op, Op::Buffer { .. })).collect();
        let mut targets = vec![loss];
        targets.extend(grad(&mut g, loss, &weights).unwrap());
        let targets = simplify(&mut g, &targets).unwrap();
        let [fused, separate] = [true, false].map(|fuse| {
            let s = schedule(&g, &targets, fuse).unwrap();
            check(&g, &s);
            s.kernels.len()
        });
        assert!(fused < separate, "{fused} fused, {separate} separate");
    }
}
