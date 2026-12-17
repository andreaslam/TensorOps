//! Whole-number expressions that say which element to read.
//!
//! Movement ops never copy data in a compiled kernel: they only change the index. Expressions are
//! simplified as they are built, so that a reshape followed by its opposite leaves nothing behind.

use crate::graph::Op;
use std::fmt;

/// `constant + sum(coefficient * atom)`. Terms are sorted and have no zero coefficients, so equal
/// expressions usually compare equal.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Idx {
    pub terms: Vec<(Atom, i64)>,
    pub constant: i64,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Atom {
    /// A loop counter in `0..size`.
    Var { id: u32, size: usize },
    /// Division rounding down. The inner value is never negative.
    Div(Box<Idx>, i64),
    /// Remainder. The inner value is never negative.
    Mod(Box<Idx>, i64),
    /// The same value as `inner`, known to lie in `lo..=hi` wherever it is used.
    Assume { inner: Box<Idx>, lo: i64, hi: i64 },
}

/// The condition `lo <= idx < hi`.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct InRange {
    pub idx: Idx,
    pub lo: i64,
    pub hi: i64,
}

/// Where to read: one index per axis, if every condition holds. Otherwise the element is padding.
/// Check the conditions in order, because later ones may rely on earlier ones.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct View {
    pub idx: Vec<Idx>,
    pub valid: Vec<InRange>,
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a.abs()
    } else {
        gcd(b, a % b)
    }
}

impl Atom {
    fn bounds(&self) -> (i64, i64) {
        match self {
            Atom::Var { size, .. } => (0, *size as i64 - 1),
            Atom::Div(inner, c) => {
                let (lo, hi) = inner.bounds();
                (lo / c, hi / c)
            }
            Atom::Mod(_, c) => (0, c - 1),
            Atom::Assume { lo, hi, .. } => (*lo, *hi),
        }
    }

    fn eval(&self, vars: &dyn Fn(u32) -> i64) -> i64 {
        match self {
            Atom::Var { id, .. } => vars(*id),
            Atom::Div(inner, c) => inner.eval(vars) / c,
            Atom::Mod(inner, c) => inner.eval(vars) % c,
            Atom::Assume { inner, .. } => inner.eval(vars),
        }
    }
}

impl Idx {
    /// A loop counter. A loop that runs at most once only ever sees 0.
    pub fn var(id: u32, size: usize) -> Idx {
        if size <= 1 {
            Idx::constant(0)
        } else {
            Idx::atom(Atom::Var { id, size })
        }
    }

    pub fn constant(c: i64) -> Idx {
        Idx { terms: vec![], constant: c }
    }

    fn atom(atom: Atom) -> Idx {
        Idx { terms: vec![(atom, 1)], constant: 0 }
    }

    pub fn add(&self, other: &Idx) -> Idx {
        let mut terms = self.terms.clone();
        for (atom, k) in &other.terms {
            match terms.binary_search_by(|(a, _)| a.cmp(atom)) {
                Ok(i) => terms[i].1 += k,
                Err(i) => terms.insert(i, (atom.clone(), *k)),
            }
        }
        terms.retain(|(_, k)| *k != 0);
        Idx { terms, constant: self.constant + other.constant }.recombine()
    }

    /// Undoes a split: `m*(x % c)` next to a matching quotient or outer remainder becomes one term.
    fn recombine(self) -> Idx {
        for (i, (atom, m)) in self.terms.iter().enumerate() {
            let Atom::Mod(x, c) = atom else { continue };
            let quotient = x.div(*c);
            for (j, (other, k)) in self.terms.iter().enumerate() {
                if m.checked_mul(*c) != Some(*k) {
                    continue;
                }
                let joined = match other {
                    // m*c*(x/c) + m*(x%c) = m*x
                    _ if quotient == Idx::atom(other.clone()) => (**x).clone(),
                    // m*c*((x/c) % b) + m*(x%c) = m*(x % (c*b))
                    Atom::Mod(y, b) if **y == quotient => x.modulo(c * b),
                    _ => continue,
                };
                let keep = |n: &usize| *n != i && *n != j;
                let terms = (0..self.terms.len()).filter(keep).map(|n| self.terms[n].clone()).collect();
                return Idx { terms, constant: self.constant }.add(&joined.scale(*m));
            }
        }
        self
    }

    pub fn scale(&self, k: i64) -> Idx {
        if k == 0 {
            return Idx::constant(0);
        }
        let terms = self.terms.iter().map(|(a, c)| (a.clone(), c * k)).collect();
        Idx { terms, constant: self.constant * k }
    }

    /// Writes this as `c*q + r`, with `r` as small as possible but never negative.
    fn split(&self, c: i64) -> (Idx, Idx) {
        let part = |f: fn(i64, i64) -> i64| {
            let terms = self.terms.iter().map(|(a, k)| (a.clone(), f(*k, c)));
            Idx { terms: terms.filter(|(_, k)| *k != 0).collect(), constant: 0 }
        };
        let (mut q, mut r) = (part(|k, c| k / c), part(|k, c| k % c));
        let lowest = r.bounds().0;
        r.constant = (self.constant + lowest).rem_euclid(c) - lowest;
        q.constant = (self.constant - r.constant) / c;
        (q, r)
    }

    /// The largest number dividing `c` and every coefficient.
    fn common_factor(&self, c: i64) -> i64 {
        self.terms.iter().fold(c, |g, (_, k)| gcd(g, *k))
    }

    /// This divided by `g`, rounding down. `g` must divide every coefficient.
    fn cancel(&self, g: i64) -> Idx {
        let terms = self.terms.iter().map(|(a, k)| (a.clone(), k / g)).collect();
        Idx { terms, constant: self.constant.div_euclid(g) }
    }

    /// Division rounding down, for a value that is never negative and `c >= 1`.
    pub fn div(&self, c: i64) -> Idx {
        debug_assert!(c >= 1 && self.bounds().0 >= 0, "({self}) / {c}");
        if c == 1 {
            return self.clone();
        }
        let (q, r) = self.split(c);
        if r.bounds().1 < c {
            return q;
        }
        let g = r.common_factor(c);
        let rest = match &r.terms[..] {
            _ if g > 1 => r.cancel(g).div(c / g),
            // (x/a + k)/c = (x + a*k)/(a*c)
            [(Atom::Div(x, a), 1)] if r.constant >= 0 => x.add(&Idx::constant(a * r.constant)).div(a * c),
            _ => Idx::atom(Atom::Div(Box::new(r), c)),
        };
        q.add(&rest)
    }

    /// Remainder, for a value that is never negative and `c >= 1`.
    pub fn modulo(&self, c: i64) -> Idx {
        debug_assert!(c >= 1 && self.bounds().0 >= 0, "({self}) % {c}");
        let (_, r) = self.split(c);
        if r.bounds().1 < c {
            return r;
        }
        let g = r.common_factor(c);
        if g > 1 {
            let left_over = Idx::constant(r.constant.rem_euclid(g));
            return r.cancel(g).modulo(c / g).scale(g).add(&left_over);
        }
        Idx::atom(Atom::Mod(Box::new(r), c))
    }

    /// The smallest and largest value this can take. The true range may be narrower.
    pub fn bounds(&self) -> (i64, i64) {
        self.terms.iter().fold((self.constant, self.constant), |(lo, hi), (atom, k)| {
            let (a, b) = atom.bounds();
            (lo + (a * k).min(b * k), hi + (a * k).max(b * k))
        })
    }

    /// No number on the way to the value is further from 0 than this.
    pub fn magnitude(&self) -> i64 {
        self.terms.iter().fold(self.constant.saturating_abs(), |sum, (atom, k)| {
            let inner = match atom {
                Atom::Var { size, .. } => *size as i64,
                Atom::Div(inner, c) | Atom::Mod(inner, c) => inner.magnitude().max(*c),
                Atom::Assume { inner, .. } => inner.magnitude(),
            };
            sum.saturating_add(inner.saturating_mul(k.saturating_abs()))
        })
    }

    /// This with variable `id` replaced by `by`, simplified again. `by` must stay in the variable's
    /// range.
    pub fn substitute(&self, id: u32, by: &Idx) -> Idx {
        self.terms.iter().fold(Idx::constant(self.constant), |sum, (atom, k)| {
            let new = match atom {
                Atom::Var { id: this, .. } if *this == id => by.clone(),
                Atom::Var { .. } => Idx::atom(atom.clone()),
                Atom::Div(inner, c) => inner.substitute(id, by).div(*c),
                Atom::Mod(inner, c) => inner.substitute(id, by).modulo(*c),
                Atom::Assume { inner, lo, hi } => {
                    let inner = Box::new(inner.substitute(id, by));
                    Idx::atom(Atom::Assume { inner, lo: *lo, hi: *hi })
                }
            };
            sum.add(&new.scale(*k))
        })
    }

    /// How far this moves when variable `id` grows by one, or `None` if that is not always the same.
    pub fn step(&self, id: u32) -> Option<i64> {
        self.terms.iter().try_fold(0, |sum, (atom, k)| {
            let step = match atom {
                Atom::Var { id: this, .. } => (*this == id) as i64,
                Atom::Assume { inner, .. } => inner.step(id)?,
                Atom::Div(inner, _) | Atom::Mod(inner, _) if inner.step(id) == Some(0) => 0,
                _ => return None,
            };
            Some(sum + k * step)
        })
    }

    /// How long this is when written out, counted in terms.
    pub fn size(&self) -> usize {
        let inside = |atom: &Atom| match atom {
            Atom::Var { .. } => 0,
            Atom::Div(inner, _) | Atom::Mod(inner, _) | Atom::Assume { inner, .. } => inner.size(),
        };
        self.terms.iter().map(|(atom, _)| 1 + inside(atom)).sum()
    }

    pub fn eval(&self, vars: &dyn Fn(u32) -> i64) -> i64 {
        self.terms.iter().map(|(atom, k)| atom.eval(vars) * k).sum::<i64>() + self.constant
    }
}

/// Also valid C, given variables called `v0`, `v1` and so on.
impl fmt::Display for Idx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "{}", self.constant);
        }
        for (i, (atom, k)) in self.terms.iter().enumerate() {
            match (i, *k < 0) {
                (0, false) => {}
                (0, true) => f.write_str("-")?,
                (_, false) => f.write_str(" + ")?,
                (_, true) => f.write_str(" - ")?,
            }
            let size = k.unsigned_abs();
            match atom {
                Atom::Var { .. } if size == 1 => write!(f, "{atom}")?,
                Atom::Var { .. } => write!(f, "{size}*{atom}")?,
                _ if *k == 1 => write!(f, "{atom}")?,
                _ if size == 1 => write!(f, "({atom})")?,
                _ => write!(f, "{size}*({atom})")?,
            }
        }
        match self.constant {
            0 => Ok(()),
            c if c < 0 => write!(f, " - {}", c.unsigned_abs()),
            c => write!(f, " + {c}"),
        }
    }
}

impl fmt::Display for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Only a plain variable can be divided without brackets.
        let bracketed = |e: &Idx| match &e.terms[..] {
            [(Atom::Var { .. }, 1)] if e.constant == 0 => e.to_string(),
            _ => format!("({e})"),
        };
        match self {
            Atom::Var { id, .. } => write!(f, "v{id}"),
            Atom::Div(inner, c) => write!(f, "{}/{c}", bracketed(inner)),
            Atom::Mod(inner, c) => write!(f, "{}%{c}", bracketed(inner)),
            Atom::Assume { inner, .. } => write!(f, "{inner}"),
        }
    }
}

/// How far apart neighbours along each axis are in memory. Axes of size 0 count as 1 here and below:
/// the loops over them never run, so any answer will do.
fn strides(shape: &[usize]) -> Vec<i64> {
    let mut out = vec![1; shape.len()];
    for axis in (1..shape.len()).rev() {
        out[axis - 1] = out[axis] * shape[axis].max(1) as i64;
    }
    out
}

/// The position in memory of an element, in row-major order.
pub fn flatten(shape: &[usize], idx: &[Idx]) -> Idx {
    let steps = strides(shape);
    idx.iter().zip(steps).fold(Idx::constant(0), |sum, (i, step)| sum.add(&i.scale(step)))
}

/// Given the index of an element in the output of a movement op, finds it in the op's input.
pub fn through_movement(op: &Op, in_shape: &[usize], out_shape: &[usize], idx: &[Idx]) -> View {
    let mut valid = vec![];
    let sizes = in_shape.iter().map(|&d| d as i64);
    let idx = match op {
        Op::Reshape => {
            let flat = flatten(out_shape, idx);
            let apart = |(step, d): (i64, i64)| flat.div(step).modulo(d.max(1));
            strides(in_shape).into_iter().zip(sizes).map(apart).collect()
        }
        Op::Expand => {
            let along = |(i, d): (&Idx, i64)| if d == 1 { Idx::constant(0) } else { i.clone() };
            idx.iter().zip(sizes).map(along).collect()
        }
        Op::Permute(order) => {
            let mut below = vec![Idx::constant(0); idx.len()];
            for (i, &axis) in idx.iter().zip(order) {
                below[axis] = i.clone();
            }
            below
        }
        Op::Pad(pads) => {
            let mut along = |((i, &(before, _)), d): ((&Idx, &(usize, usize)), i64)| {
                let i = i.add(&Idx::constant(-(before as i64)));
                let (lo, hi) = i.bounds();
                if lo >= 0 && hi < d {
                    return i;
                }
                valid.push(InRange { idx: i.clone(), lo: 0, hi: d });
                Idx::atom(Atom::Assume { inner: Box::new(i), lo: 0, hi: d.max(1) - 1 })
            };
            idx.iter().zip(pads).zip(sizes).map(&mut along).collect()
        }
        Op::Shrink(ranges) => {
            let along = |(i, &(start, _)): (&Idx, &(usize, usize))| i.add(&Idx::constant(start as i64));
            idx.iter().zip(ranges).map(along).collect()
        }
        Op::Stride(steps) => {
            let along = |((i, k), d): ((&Idx, &i64), i64)| {
                // A step past the end picks one element, exactly like a step of the axis size.
                let size = k.unsigned_abs().min(d.max(1) as u64) as i64;
                if *k > 0 {
                    i.scale(size)
                } else {
                    i.scale(-size).add(&Idx::constant(d.max(1) - 1))
                }
            };
            idx.iter().zip(steps).zip(sizes).map(along).collect()
        }
        _ => unreachable!("{op:?} is not a movement op"),
    };
    View { idx, valid }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{DType, Scalar};
    use crate::graph::{Graph, NodeId};
    use crate::interp::{eval, HostTensor};
    use crate::testing::Rng;
    use std::collections::HashMap;

    #[test]
    fn reshape_round_trip_vanishes() {
        // [4, 6] -> [24] -> [4, 6]
        let ix = [Idx::var(0, 4), Idx::var(1, 6)];
        let flat = through_movement(&Op::Reshape, &[24], &[4, 6], &ix);
        assert_eq!(through_movement(&Op::Reshape, &[4, 6], &[24], &flat.idx).idx, ix);
    }

    #[test]
    fn uneven_reshape_round_trip_vanishes() {
        // [24] -> [2, 3, 4] -> [24]
        let ix = [Idx::var(0, 24)];
        let v = through_movement(&Op::Reshape, &[2, 3, 4], &[24], &ix);
        assert_eq!(through_movement(&Op::Reshape, &[24], &[2, 3, 4], &v.idx).idx, ix);
    }

    #[test]
    fn part_of_a_split_axis_joins_back_up() {
        // [24] -> [2, 3, 4] -> [6, 4] leaves one division, not three.
        let v = Idx::var(0, 24);
        let split = through_movement(&Op::Reshape, &[2, 3, 4], &[24], std::slice::from_ref(&v));
        let joined = through_movement(&Op::Reshape, &[6, 4], &[2, 3, 4], &split.idx);
        assert_eq!(joined.idx, [v.div(4), v.modulo(4)]);
    }

    #[test]
    fn two_remainders_join_into_one() {
        // [24] -> [2, 3, 4], keeping only the last two axes and flattening them.
        let v = Idx::var(0, 24);
        let inner = v.div(4).modulo(3).scale(4).add(&v.modulo(4));
        assert_eq!(inner, v.modulo(12));
    }

    #[test]
    fn displays_readably() {
        let rows = flatten(&[1024, 784], &[Idx::var(0, 1024), Idx::var(2, 784)]);
        assert_eq!(rows.to_string(), "784*v0 + v2");
        assert_eq!(Idx::constant(0).to_string(), "0");
        let v = Idx::var(0, 24);
        assert_eq!(v.div(4).scale(3).add(&v.modulo(5)).to_string(), "3*(v0/4) + v0%5");
        assert_eq!(v.scale(-1).add(&Idx::constant(23)).to_string(), "-v0 + 23");
        assert_eq!(v.add(&Idx::constant(1)).div(5).to_string(), "(v0 + 1)/5");
    }

    #[test]
    fn substitute_changes_nothing_but_the_variable() {
        let mut rng = Rng(7);
        for _ in 0..300 {
            // v0 in 0..24 becomes 4*v1 + v2. A second variable, v9, must be left alone.
            let (v, other) = (Idx::var(0, 24), Idx::var(9, 5));
            let mut e = v.clone();
            for _ in 0..4 {
                let k = rng.next(6) as i64 + 1;
                e = match rng.next(4) {
                    0 => e.div(k),
                    1 => e.modulo(k),
                    2 => e.scale(k).add(&v),
                    _ => e.add(&other).add(&Idx::constant(k)),
                };
            }
            let by = Idx::var(1, 6).scale(4).add(&Idx::var(2, 4));
            let new = e.substitute(0, &by);
            for a in 0..6 {
                for b in 0..4 {
                    for c in 0..5 {
                        let vars = |id: u32| {
                            [4 * a + b, a, b][id.min(2) as usize] * (id != 9) as i64 + c * (id == 9) as i64
                        };
                        assert_eq!(new.eval(&vars), e.eval(&vars), "{e} became {new}");
                    }
                }
            }
        }
    }

    #[test]
    fn step_is_how_far_the_index_moves() {
        let (v, w) = (Idx::var(0, 24), Idx::var(1, 5));
        let e = v.scale(3).add(&w.modulo(3)).add(&Idx::constant(2));
        assert_eq!(e.step(0), Some(3));
        assert_eq!(e.step(1), None);
        assert_eq!(e.step(2), Some(0));
        assert_eq!(v.div(4).step(0), None);
        assert_eq!(v.modulo(3).step(0), None);
        let inner = Box::new(v.add(&Idx::constant(-2)));
        assert_eq!(Idx::atom(Atom::Assume { inner, lo: 0, hi: 9 }).scale(2).step(0), Some(2));
    }

    /// Whether any division or remainder is left.
    fn divides(e: &Idx) -> bool {
        e.terms.iter().any(|(atom, _)| match atom {
            Atom::Var { .. } => false,
            Atom::Div(..) | Atom::Mod(..) => true,
            Atom::Assume { inner, .. } => divides(inner),
        })
    }

    #[test]
    fn pad_then_reshape_has_no_modulo() {
        let flat = flatten(&[6, 6], &[Idx::var(0, 6), Idx::var(1, 6)]);
        let grid = through_movement(&Op::Reshape, &[6, 6], &[36], &[flat]);
        let v = through_movement(&Op::Pad(vec![(1, 1), (0, 0)]), &[4, 6], &[6, 6], &grid.idx);
        assert_eq!(v.valid.len(), 1);
        assert_eq!((v.valid[0].idx.to_string(), v.valid[0].lo, v.valid[0].hi), ("v0 - 1".into(), 0, 4));
        assert!(v.idx.iter().chain([&flatten(&[4, 6], &v.idx)]).all(|e| !divides(e)), "{v:?}");
        // The index is known to be in range now, so a reshape below the pad comes apart cleanly too.
        let below = through_movement(&Op::Reshape, &[24], &[4, 6], &v.idx);
        assert!(!divides(&below.idx[0]), "{below:?}");
        let back = through_movement(&Op::Reshape, &[4, 6], &[24], &below.idx);
        assert!(back.idx.iter().all(|e| !divides(e)), "{back:?}");
    }

    /// The same arithmetic with nothing simplified.
    #[derive(Debug)]
    enum Raw {
        Var(usize),
        Const(i64),
        Add(Box<Raw>, Box<Raw>),
        Scale(Box<Raw>, i64),
        Div(Box<Raw>, i64),
        Mod(Box<Raw>, i64),
    }

    impl Raw {
        fn eval(&self, vars: &[i64; 3]) -> i64 {
            match self {
                Raw::Var(i) => vars[*i],
                Raw::Const(c) => *c,
                Raw::Add(a, b) => a.eval(vars) + b.eval(vars),
                Raw::Scale(a, k) => a.eval(vars) * k,
                Raw::Div(a, c) => a.eval(vars) / c,
                Raw::Mod(a, c) => a.eval(vars) % c,
            }
        }
    }

    fn random_expression(rng: &mut Rng, sizes: &[usize; 3], depth: usize) -> (Raw, Idx) {
        match if depth == 0 { rng.next(3) } else { rng.next(10) } {
            0 | 1 => {
                let i = rng.next(3);
                (Raw::Var(i), Idx::var(i as u32, sizes[i]))
            }
            2 => {
                let c = rng.next(13) as i64 - 4;
                (Raw::Const(c), Idx::constant(c))
            }
            3..=5 => {
                let (a, ia) = random_expression(rng, sizes, depth - 1);
                let (b, ib) = random_expression(rng, sizes, depth - 1);
                (Raw::Add(Box::new(a), Box::new(b)), ia.add(&ib))
            }
            6 => {
                let (a, ia) = random_expression(rng, sizes, depth - 1);
                let k = rng.next(10) as i64 - 3;
                (Raw::Scale(Box::new(a), k), ia.scale(k))
            }
            kind => {
                let (a, ia) = random_expression(rng, sizes, depth - 1);
                let c = rng.next(8) as i64 + 1;
                match kind {
                    _ if ia.bounds().0 < 0 => (a, ia),
                    7 => (Raw::Div(Box::new(a), c), ia.div(c)),
                    8 => (Raw::Mod(Box::new(a), c), ia.modulo(c)),
                    // The two shapes that reshapes produce: c*(x/c) + x%c, and c*((x/c)%b) + x%c.
                    _ if rng.next(2) == 0 => (a, ia.div(c).scale(c).add(&ia.modulo(c))),
                    _ => {
                        let b = rng.next(4) as i64 + 1;
                        let joined = ia.div(c).modulo(b).scale(c).add(&ia.modulo(c));
                        (Raw::Mod(Box::new(a), b * c), joined)
                    }
                }
            }
        }
    }

    #[test]
    fn random_expressions_match() {
        let mut rng = Rng(7);
        for _ in 0..20_000 {
            let sizes = [0; 3].map(|_| rng.next(7) + 1);
            let (raw, idx) = random_expression(&mut rng, &sizes, 5);
            let (lo, hi) = idx.bounds();
            for n in 0..sizes.iter().product() {
                let at = [n % sizes[0], n / sizes[0] % sizes[1], n / sizes[0] / sizes[1]].map(|v| v as i64);
                let got = idx.eval(&|id| at[id as usize]);
                assert_eq!(got, raw.eval(&at), "{raw:?} became {idx} at {at:?}");
                assert!((lo..=hi).contains(&got), "{idx} = {got} at {at:?}, outside {lo}..={hi}");
            }
        }
    }

    /// Adds one random movement op that keeps the tensor small.
    fn random_movement(g: &mut Graph, rng: &mut Rng, x: NodeId) -> NodeId {
        let shape = g.node(x).shape.clone();
        match rng.next(6) {
            0 => {
                // Split the elements over three axes in a random way.
                let total: usize = shape.iter().product();
                let mut divisor = |n: usize| {
                    let all: Vec<usize> = (1..=n.max(1)).filter(|d| n.is_multiple_of(*d)).collect();
                    all[rng.next(all.len())]
                };
                let a = divisor(total);
                let b = divisor(total / a);
                g.reshape(x, &[a, b, total / a / b])
            }
            1 => {
                let mut order: Vec<usize> = (0..shape.len()).collect();
                for i in (1..order.len()).rev() {
                    order.swap(i, rng.next(i + 1));
                }
                g.permute(x, &order)
            }
            2 => {
                let wide: Vec<usize> =
                    shape.iter().map(|&d| if d == 1 { rng.next(3) + 1 } else { d }).collect();
                g.expand(x, &wide)
            }
            3 => {
                let pads: Vec<_> = shape.iter().map(|_| (rng.next(3), rng.next(2))).collect();
                g.pad(x, &pads)
            }
            4 => {
                let ranges: Vec<_> = shape
                    .iter()
                    .map(|&d| {
                        let start = rng.next(d.max(1)).min(d / 2);
                        (start, d - rng.next(d - start + 1).min(1))
                    })
                    .collect();
                g.shrink(x, &ranges)
            }
            _ => {
                let steps: Vec<i64> =
                    shape.iter().map(|_| [1, -1, 2, -2, 3, i64::MIN][rng.next(6)]).collect();
                g.stride(x, &steps)
            }
        }
        .unwrap()
    }

    #[test]
    fn movement_matches_interpreter() {
        let mut rng = Rng(11);
        for _ in 0..500 {
            let mut g = Graph::new();
            let n = [1, 6, 7, 12, 24][rng.next(5)];
            let source = g.buffer(&[n], DType::F32).unwrap();
            let mut end = source;
            for _ in 0..rng.next(4) + 1 {
                end = random_movement(&mut g, &mut rng, end);
            }
            // Counting from 1 keeps real elements apart from padding.
            let data: Vec<f32> = (1..=n).map(|v| v as f32).collect();
            let inputs = HashMap::from([(0, HostTensor::f32s(&[n], &data))]);
            let want = eval(&g, &[end], &inputs).unwrap().outputs.remove(0);

            let mut idx: Vec<Idx> =
                want.shape.iter().enumerate().map(|(axis, &d)| Idx::var(axis as u32, d)).collect();
            let mut valid = vec![];
            let mut at = end;
            while at != source {
                let node = g.node(at);
                let below = node.src[0];
                let view = through_movement(&node.op, &g.node(below).shape, &node.shape, &idx);
                valid.extend(view.valid);
                (idx, at) = (view.idx, below);
            }
            for (i, want_value) in want.data.iter().enumerate() {
                let mut rest = i;
                let mut position = vec![0; want.shape.len()];
                for axis in (0..want.shape.len()).rev() {
                    position[axis] = (rest % want.shape[axis]) as i64;
                    rest /= want.shape[axis];
                }
                let vars = |id: u32| position[id as usize];
                let inside = valid.iter().all(|r| (r.lo..r.hi).contains(&r.idx.eval(&vars)));
                let got = if inside { data[idx[0].eval(&vars) as usize] } else { 0.0 };
                assert_eq!(Scalar::F32(got), *want_value, "element {position:?} of {g:?}");
            }
        }
    }
}
