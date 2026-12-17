//! The part of printing that C and Metal share: turning expressions into lines of code.
//!
//! Each value gets its own line and its own variable, so a value used twice is computed once and the
//! output can be read from top to bottom. The arithmetic must match `scalar_ops`.

use crate::dtype::{DType, Scalar};
use crate::graph::{BinaryOp, ReduceOp, UnaryOp};
use crate::index::InRange;
use crate::lower::{Expr, ExprRef, LoopVar};
use crate::scalar_ops::step_op;
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;

/// What a kernel reports when an index given to `Gather` is out of range.
pub const BAD_INDEX: i32 = 1;
/// What a kernel reports after an integer division by zero.
pub const DIVIDED_BY_ZERO: i32 = 2;

/// What differs between the languages.
pub trait Language {
    fn type_name(&self, dtype: DType) -> &'static str;
    /// The type of loop counters and positions.
    fn index_type(&self) -> &'static str;
    fn literal(&self, v: Scalar) -> String;
    fn unary(&self, op: UnaryOp, x: &str) -> String;
    /// `x * y + total`, rounded once.
    fn multiply_add(&self, x: &str, y: &str, total: &str) -> String;
    /// Ends the kernel and reports `code`.
    fn stop(&self, code: i32) -> String;

    /// Whether a range check, and every position read behind it, goes through a `volatile` variable.
    fn guards_checks(&self) -> bool {
        false
    }

    /// `+`, `*`, or `/` for f32. Integers wrap on overflow.
    fn arithmetic(&self, sign: char, _dtype: DType, x: &str, y: &str) -> String {
        format!("{x} {sign} {y}")
    }

    /// `/` or `%`.
    fn divide_u32(&self, sign: char, x: &str, y: &str) -> String {
        format!("{x} {sign} {y}")
    }

    /// Lines that make `value` the index `v{var}`, if it is in `0..size`.
    fn take_index(&self, var: u32, value: &str, size: usize) -> Vec<String> {
        let (ty, stop) = (self.index_type(), self.stop(BAD_INDEX));
        vec![format!("const {ty} v{var} = {value};"), format!("if (v{var} < 0 || v{var} >= {size}) {stop}")]
    }
}

/// `helpers` are small functions, by name, for the places where a language's own rules differ from
/// ours. Returns the text of those that the kernels use.
pub fn used_helpers(helpers: &[(&str, &str)], kernels: &[String]) -> String {
    let mut out = String::new();
    for (name, text) in helpers {
        if kernels.iter().any(|k| k.contains(&format!("{name}("))) {
            write!(out, "\nstatic inline {text}\n").unwrap();
        }
    }
    out
}

pub struct Printer<'a> {
    language: &'a dyn Language,
    pub text: String,
    depth: usize,
    /// How many range checks we are behind.
    checks: usize,
    /// Number of the next variable.
    next: usize,
    /// The result of the kernel's reduce.
    pub acc: String,
    /// The variable holding each value printed so far, one map for each pair of braces that limits
    /// where its variables can be used.
    scopes: Vec<HashMap<*const Expr, String>>,
}

impl<'a> Printer<'a> {
    /// `acc` is the name of the reduce's result.
    pub fn new(language: &'a dyn Language, acc: String) -> Printer<'a> {
        Printer {
            language,
            text: String::new(),
            depth: 1,
            checks: 0,
            next: 0,
            acc,
            scopes: vec![HashMap::new()],
        }
    }

    /// Opens the braces that the variables of `value` live in, until `pop_scope`.
    pub fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    pub fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    pub fn line(&mut self, s: &str) {
        writeln!(self.text, "{:indent$}{s}", "", indent = self.depth * 4).unwrap();
    }

    pub fn open_loops(&mut self, loops: &[LoopVar]) {
        for LoopVar { id, size } in loops {
            self.open_loop(*id, "0", &size.to_string());
        }
    }

    pub fn open_loop(&mut self, id: u32, start: &str, end: &str) {
        let ty = self.language.index_type();
        self.open(&format!("for ({ty} v{id} = {start}; v{id} < {end}; v{id}++)"));
    }

    /// Opens a brace after `start`, such as a loop.
    pub fn open(&mut self, start: &str) {
        self.line(&format!("{start} {{"));
        self.depth += 1;
    }

    pub fn close(&mut self, braces: usize) {
        for _ in 0..braces {
            self.depth -= 1;
            self.line("}");
        }
    }

    /// The running total `acc` after `value` is added to it.
    pub fn add_to_total(&mut self, op: ReduceOp, acc: &str, value: &ExprRef, exact: bool) -> String {
        let dtype = value.dtype();
        match (op, &**value) {
            (ReduceOp::Sum, Expr::Binary(BinaryOp::Mul, a, b)) if !exact && dtype == DType::F32 => {
                let (x, y) = (self.value(a), self.value(b));
                self.language.multiply_add(&x, &y, acc)
            }
            _ => {
                let x = self.value(value);
                self.binary(step_op(op), dtype, acc, &x)
            }
        }
    }

    fn new_name(&mut self) -> String {
        self.next += 1;
        format!("t{}", self.next - 1)
    }

    /// Puts a value in a variable that the compiler must not reason about. Returns its name.
    fn guarded(&mut self, ty: &str, value: &str) -> String {
        let name = self.new_name();
        self.line(&format!("volatile {ty} {name} = {value};"));
        name
    }

    /// Prints whatever is needed to compute `e`, and returns the variable or constant holding it.
    pub fn value(&mut self, e: &ExprRef) -> String {
        let key = Rc::as_ptr(e);
        if let Some(name) = self.scopes.iter().rev().find_map(|s| s.get(&key)) {
            return name.clone();
        }
        let ty = self.language.type_name(e.dtype());
        let text = match &**e {
            Expr::Const(v) => return self.language.literal(*v),
            Expr::Acc(_) => return self.acc.clone(),
            Expr::Index(at, _) => format!("({ty})({at})"),
            Expr::Load { buf, at, .. } if self.checks > 0 && self.language.guards_checks() => {
                let at = self.guarded(self.language.index_type(), &at.to_string());
                format!("in{buf}[{at}]")
            }
            Expr::Load { buf, at, .. } => format!("in{buf}[{at}]"),
            Expr::Cast(to, a) => {
                let x = self.value(a);
                match (a.dtype(), to) {
                    (DType::F32, DType::I32 | DType::U32 | DType::I64) => {
                        format!("f32_to_{}({x})", to.name())
                    }
                    (_, DType::Bool) => format!("{x} != 0"),
                    _ => format!("({ty}){x}"),
                }
            }
            Expr::Unary(op, a) => {
                let x = self.value(a);
                self.language.unary(*op, &x)
            }
            Expr::Binary(op, a, b) => {
                let (x, y) = (self.value(a), self.value(b));
                self.binary(*op, a.dtype(), &x, &y)
            }
            Expr::Where(c, a, b) => {
                let (c, x, y) = (self.value(c), self.value(a), self.value(b));
                format!("{c} ? {x} : {y}")
            }
            Expr::Gate { valid, value } => {
                let name = self.new_name();
                self.line(&format!("{ty} {name} = 0;"));
                let mut checks = valid.iter().map(check).collect::<Vec<_>>().join(" && ");
                if self.language.guards_checks() {
                    checks = self.guarded("bool", &checks);
                }
                self.line(&format!("if ({checks}) {{"));
                self.depth += 1;
                self.checks += 1;
                self.scopes.push(HashMap::new());
                let x = self.value(value);
                self.line(&format!("{name} = {x};"));
                self.scopes.pop();
                self.checks -= 1;
                self.close(1);
                return self.remember(key, name);
            }
            Expr::Gather { var, size, index, value } => {
                let i = self.value(index);
                for line in self.language.take_index(*var, &i, *size) {
                    self.line(&line);
                }
                let x = self.value(value);
                return self.remember(key, x);
            }
        };
        let name = self.new_name();
        self.line(&format!("const {ty} {name} = {text};"));
        self.remember(key, name)
    }

    fn remember(&mut self, key: *const Expr, name: String) -> String {
        self.scopes.last_mut().expect("there is always one scope").insert(key, name.clone());
        name
    }

    pub fn binary(&mut self, op: BinaryOp, dtype: DType, x: &str, y: &str) -> String {
        match op {
            BinaryOp::Add => self.language.arithmetic('+', dtype, x, y),
            BinaryOp::Mul => self.language.arithmetic('*', dtype, x, y),
            BinaryOp::Div => self.language.arithmetic('/', dtype, x, y),
            BinaryOp::Max => format!("max_{}({x}, {y})", dtype.name()),
            BinaryOp::Lt => format!("{x} < {y}"),
            BinaryOp::Ne => format!("{x} != {y}"),
            BinaryOp::And => format!("{x} & {y}"),
            BinaryOp::Or => format!("{x} | {y}"),
            BinaryOp::Xor => format!("{x} ^ {y}"),
            BinaryOp::IDiv | BinaryOp::Mod => {
                let stop = self.language.stop(DIVIDED_BY_ZERO);
                self.line(&format!("if ({y} == 0) {stop}"));
                let (name, sign) = if op == BinaryOp::IDiv { ("div", '/') } else { ("mod", '%') };
                match dtype {
                    DType::U32 => self.language.divide_u32(sign, x, y),
                    _ => format!("{name}_{}({x}, {y})", dtype.name()),
                }
            }
        }
    }
}

/// A range check, without the sides that always hold.
fn check(r: &InRange) -> String {
    let (lo, hi) = r.idx.bounds();
    let mut sides = vec![];
    if lo < r.lo {
        sides.push(format!("{} >= {}", r.idx, r.lo));
    }
    if hi >= r.hi {
        sides.push(format!("{} < {}", r.idx, r.hi));
    }
    if sides.is_empty() {
        return "1".into();
    }
    sides.join(" && ")
}
