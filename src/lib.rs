use std::{collections::HashMap, fmt};

#[derive(Clone, Copy, Debug)]
pub struct Q { pub re: f64, pub i: f64, pub j: f64, pub k: f64 }

impl Q {
    pub fn r(re: f64) -> Self { Q { re, i: 0.0, j: 0.0, k: 0.0 } }
    pub fn qi(i: f64) -> Self { Q { re: 0.0, i, j: 0.0, k: 0.0 } }
    pub fn qj(j: f64) -> Self { Q { re: 0.0, i: 0.0, j, k: 0.0 } }
    pub fn qk(k: f64) -> Self { Q { re: 0.0, i: 0.0, j: 0.0, k } }

    pub fn add(self, o: Self) -> Self {
        Q { re: self.re+o.re, i: self.i+o.i, j: self.j+o.j, k: self.k+o.k }
    }
    pub fn sub(self, o: Self) -> Self {
        Q { re: self.re-o.re, i: self.i-o.i, j: self.j-o.j, k: self.k-o.k }
    }
    pub fn neg(self) -> Self { Q { re: -self.re, i: -self.i, j: -self.j, k: -self.k } }
    pub fn scale(self, s: f64) -> Self {
        Q { re: self.re*s, i: self.i*s, j: self.j*s, k: self.k*s }
    }

    // Hamilton product (non-commutative: ij=k, jk=i, ki=j, ji=-k, …)
    pub fn mul(self, o: Self) -> Self {
        let (a, b, c, d) = (self.re, self.i, self.j, self.k);
        let (e, f, g, h) = (o.re,   o.i,   o.j,   o.k);
        Q {
            re: a*e - b*f - c*g - d*h,
            i:  a*f + b*e + c*h - d*g,
            j:  a*g - b*h + c*e + d*f,
            k:  a*h + b*g - c*f + d*e,
        }
    }

    pub fn norm_sq(self) -> f64 { self.re*self.re + self.i*self.i + self.j*self.j + self.k*self.k }
    pub fn abs(self)    -> f64  { self.norm_sq().sqrt() }
    pub fn conj(self)   -> Self { Q { re: self.re, i: -self.i, j: -self.j, k: -self.k } }

    pub fn inv(self) -> Result<Self, String> {
        let n = self.norm_sq();
        if n == 0.0 { return Err("division by zero".into()); }
        Ok(self.conj().scale(1.0 / n))
    }

    pub fn div(self, o: Self) -> Result<Self, String> { Ok(self.mul(o.inv()?)) }

    pub fn vec(self) -> Self { Q { re: 0.0, ..self } }
    pub fn vec_norm(self) -> f64 { self.vec().abs() }

    pub fn exp(self) -> Self {
        let r  = self.re.exp();
        let vn = self.vec_norm();
        if vn < 1e-15 { return Q::r(r); }
        let uv = self.vec().scale(1.0 / vn);
        Q::r(r * vn.cos()).add(uv.scale(r * vn.sin()))
    }

    pub fn ln(self) -> Result<Self, String> {
        let n = self.abs();
        if n == 0.0 { return Err("ln(0) is undefined".into()); }
        let vn = self.vec_norm();
        if vn < 1e-15 {
            return if self.re > 0.0 {
                Ok(Q::r(n.ln()))
            } else {
                // ln(-r) = ln(r) + πi  (principal value along i-axis)
                Ok(Q { re: n.ln(), i: std::f64::consts::PI, j: 0.0, k: 0.0 })
            };
        }
        let uv = self.vec().scale(1.0 / vn);
        Ok(Q::r(n.ln()).add(uv.scale((self.re / n).acos())))
    }

    pub fn pow(self, e: Self) -> Result<Self, String> {
        if self.norm_sq() == 0.0 {
            return if e.re > 0.0 { Ok(Q::r(0.0)) } else { Err("0^x undefined for x≤0".into()) };
        }
        Ok(self.ln()?.mul(e).exp())
    }

    pub fn sqrt(self) -> Result<Self, String> { self.pow(Q::r(0.5)) }
}

impl fmt::Display for Q {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let components = [
            (round(self.re), ""),
            (round(self.i),  "i"),
            (round(self.j),  "j"),
            (round(self.k),  "k"),
        ];

        let mut out = String::new();
        for (val, unit) in &components {
            if val.abs() < 1e-9 { continue; }
            let abs_val = val.abs();
            let mag = if unit.is_empty() {
                fmt_n(abs_val)
            } else if abs_val == 1.0 {
                unit.to_string()
            } else {
                format!("{}{}", fmt_n(abs_val), unit)
            };
            if out.is_empty() {
                if *val < 0.0 { out.push('-'); }
                out.push_str(&mag);
            } else {
                out.push_str(if *val < 0.0 { " - " } else { " + " });
                out.push_str(&mag);
            }
        }

        write!(f, "{}", if out.is_empty() { "0".to_string() } else { out })
    }
}

fn fmt_n(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e15 { return format!("{}", x as i64); }
    let s = format!("{:.9}", x);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn round(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() { return x; }
    let m = x.abs().log10().floor() as i32;
    let f = 10f64.powi((9 - m).max(0));
    (x * f).round() / f
}

// ── Tokeniser ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64), I, J, K,
    Plus, Minus, Star, Slash, Caret,
    LP, RP,
    Id(String),
    // Comparison / assignment operators (used at statement level only)
    Eq, Gt, Lt, Gte, Lte,
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let ch: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < ch.len() {
        match ch[i] {
            ' ' | '\t' => { i += 1; }
            '+' => { out.push(Tok::Plus);  i += 1; }
            '-' => { out.push(Tok::Minus); i += 1; }
            '*' => { out.push(Tok::Star);  i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            '^' => { out.push(Tok::Caret); i += 1; }
            '(' => { out.push(Tok::LP);    i += 1; }
            ')' => { out.push(Tok::RP);    i += 1; }
            '=' => { out.push(Tok::Eq);    i += 1; }
            '>' => {
                if i + 1 < ch.len() && ch[i+1] == '=' {
                    out.push(Tok::Gte); i += 2;
                } else {
                    out.push(Tok::Gt); i += 1;
                }
            }
            '<' => {
                if i + 1 < ch.len() && ch[i+1] == '=' {
                    out.push(Tok::Lte); i += 2;
                } else {
                    out.push(Tok::Lt); i += 1;
                }
            }
            '0'..='9' | '.' => {
                let start = i;
                while i < ch.len() && (ch[i].is_ascii_digit() || ch[i] == '.') { i += 1; }
                let n: f64 = ch[start..i].iter().collect::<String>()
                    .parse().map_err(|_| "invalid number".to_string())?;
                out.push(Tok::Num(n));
            }
            'a'..='z' | 'A'..='Z' | '_' => {
                let start = i;
                while i < ch.len() && (ch[i].is_alphabetic() || ch[i] == '_') { i += 1; }
                let id: String = ch[start..i].iter().collect();
                out.push(match id.as_str() {
                    "i" => Tok::I,
                    "j" => Tok::J,
                    "k" => Tok::K,
                    _   => Tok::Id(id),
                });
            }
            c => return Err(format!("unexpected character: '{}'", c)),
        }
    }
    Ok(out)
}

// Prepend `(` for every unmatched `)`.
fn balance(s: &str) -> String {
    let mut depth = 0i32;
    let mut extra = 0i32;
    for c in s.chars() {
        match c {
            '(' => depth += 1,
            ')' if depth > 0 => depth -= 1,
            ')' => extra += 1,
            _ => {}
        }
    }
    let pre: String = std::iter::repeat('(').take(extra as usize).collect();
    let suf: String = std::iter::repeat(')').take(depth as usize).collect();
    format!("{}{}{}", pre, s, suf)
}

// ── Statement classification ──────────────────────────────────────────────────

enum Stmt {
    /// `x = expr`  — LHS is a single bare identifier
    Assign(String, Vec<Tok>),
    /// `lhs op rhs`  — op is Eq/Gt/Lt/Gte/Lte, LHS is not a bare identifier
    Assert(Vec<Tok>, Tok, Vec<Tok>),
    /// A bare expression (no top-level comparison)
    BareExpr(Vec<Tok>),
}

fn classify_line(line: &str) -> Result<Stmt, String> {
    let balanced = balance(line);
    let toks = tokenize(&balanced)?;
    if toks.is_empty() { return Ok(Stmt::BareExpr(vec![])); }

    // Find first top-level comparison / assignment operator.
    let mut depth = 0i32;
    let mut op_idx: Option<usize> = None;
    for (idx, tok) in toks.iter().enumerate() {
        match tok {
            Tok::LP => depth += 1,
            Tok::RP => depth -= 1,
            Tok::Eq | Tok::Gt | Tok::Lt | Tok::Gte | Tok::Lte if depth == 0 => {
                op_idx = Some(idx);
                break;
            }
            _ => {}
        }
    }

    if let Some(idx) = op_idx {
        let lhs = toks[..idx].to_vec();
        let op  = toks[idx].clone();
        let rhs = toks[idx+1..].to_vec();

        // Assignment: `x = expr` where LHS is exactly one bare identifier.
        if op == Tok::Eq && lhs.len() == 1 {
            if let Tok::Id(name) = &lhs[0] {
                return Ok(Stmt::Assign(name.clone(), rhs));
            }
        }

        return Ok(Stmt::Assert(lhs, op, rhs));
    }

    Ok(Stmt::BareExpr(toks))
}

// ── Recursive-descent parser ──────────────────────────────────────────────────

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    vars: HashMap<String, Q>,
}

impl Parser {
    fn new(toks: Vec<Tok>, vars: HashMap<String, Q>) -> Self {
        Parser { toks, pos: 0, vars }
    }
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn take(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() { self.pos += 1; }
        t
    }

    fn expr(&mut self) -> Result<Q, String> {
        let mut v = self.term()?;
        loop {
            match self.peek() {
                Some(Tok::Plus)  => { self.take(); v = v.add(self.term()?); }
                Some(Tok::Minus) => { self.take(); v = v.sub(self.term()?); }
                _ => break,
            }
        }
        Ok(v)
    }

    fn term(&mut self) -> Result<Q, String> {
        let mut v = self.power()?;
        loop {
            match self.peek() {
                Some(Tok::Star)  => { self.take(); v = v.mul(self.power()?); }
                Some(Tok::Slash) => { self.take(); v = v.div(self.power()?)?; }
                // implicit multiplication
                Some(Tok::LP) | Some(Tok::Id(_))
                | Some(Tok::I) | Some(Tok::J) | Some(Tok::K)
                | Some(Tok::Num(_)) => { v = v.mul(self.power()?); }
                _ => break,
            }
        }
        Ok(v)
    }

    fn power(&mut self) -> Result<Q, String> {
        let base = self.unary()?;
        if let Some(Tok::Caret) = self.peek() {
            self.take();
            Ok(base.pow(self.power()?)?)
        } else {
            Ok(base)
        }
    }

    fn unary(&mut self) -> Result<Q, String> {
        match self.peek() {
            Some(Tok::Minus) => { self.take(); Ok(self.unary()?.neg()) }
            Some(Tok::Plus)  => { self.take(); self.unary() }
            _                => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<Q, String> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.take();
                match self.peek() {
                    Some(Tok::I) => { self.take(); Ok(Q::qi(n)) }
                    Some(Tok::J) => { self.take(); Ok(Q::qj(n)) }
                    Some(Tok::K) => { self.take(); Ok(Q::qk(n)) }
                    _            => Ok(Q::r(n)),
                }
            }
            Some(Tok::I) => { self.take(); Ok(Q::qi(1.0)) }
            Some(Tok::J) => { self.take(); Ok(Q::qj(1.0)) }
            Some(Tok::K) => { self.take(); Ok(Q::qk(1.0)) }
            Some(Tok::LP) => {
                self.take();
                let v = self.expr()?;
                if let Some(Tok::RP) = self.peek() { self.take(); }
                Ok(v)
            }
            Some(Tok::Id(name)) => {
                self.take();
                // Variable lookup takes priority over function application.
                if let Some(&val) = self.vars.get(&name) {
                    return Ok(val);
                }
                // Function call: `f(x)` or `f x`
                let arg = if let Some(Tok::LP) = self.peek() {
                    self.take();
                    let v = self.expr()?;
                    if let Some(Tok::RP) = self.peek() { self.take(); }
                    v
                } else {
                    self.unary()?
                };
                apply(&name, arg)
            }
            Some(Tok::RP) => Err("unexpected ')'".into()),
            None          => Err("unexpected end of expression".into()),
            Some(other)   => Err(format!("unexpected token: {:?}", other)),
        }
    }
}

fn apply(name: &str, a: Q) -> Result<Q, String> {
    match name {
        "sqrt" => a.sqrt(),
        "abs"  => Ok(Q::r(a.abs())),
        "ln"   => a.ln(),
        "exp"  => Ok(a.exp()),
        "sin"  => {
            let vn = a.vec_norm();
            if vn < 1e-15 { return Ok(Q::r(a.re.sin())); }
            let uv = a.vec().scale(1.0 / vn);
            Ok(Q::r(a.re.sin() * vn.cosh()).add(uv.scale(a.re.cos() * vn.sinh())))
        }
        "cos"  => {
            let vn = a.vec_norm();
            if vn < 1e-15 { return Ok(Q::r(a.re.cos())); }
            let uv = a.vec().scale(1.0 / vn);
            Ok(Q::r(a.re.cos() * vn.cosh()).add(uv.scale(-a.re.sin() * vn.sinh())))
        }
        "tan"  => apply("sin", a)?.div(apply("cos", a)?),
        "log"  => a.ln().and_then(|v| v.div(Q::r(10f64.ln()))),
        other  => Err(format!("unknown function: {}", other)),
    }
}

// ── Expression evaluator ──────────────────────────────────────────────────────

fn evaluate_expr_toks(toks: Vec<Tok>, vars: &HashMap<String, Q>) -> Result<Q, String> {
    if toks.is_empty() { return Err("empty expression".into()); }
    Parser::new(toks, vars.clone()).expr()
}

// ── Comparison ────────────────────────────────────────────────────────────────

fn eval_cmp(lhs: Q, op: &Tok, rhs: Q) -> Result<bool, String> {
    match op {
        Tok::Eq => Ok(
            (lhs.re - rhs.re).abs() < 1e-9 &&
            (lhs.i  - rhs.i ).abs() < 1e-9 &&
            (lhs.j  - rhs.j ).abs() < 1e-9 &&
            (lhs.k  - rhs.k ).abs() < 1e-9
        ),
        _ => {
            let to_real = |q: Q| -> Result<f64, String> {
                if q.i.abs() > 1e-9 || q.j.abs() > 1e-9 || q.k.abs() > 1e-9 {
                    Err("comparison requires real values".into())
                } else {
                    Ok(q.re)
                }
            };
            let l = to_real(lhs)?;
            let r = to_real(rhs)?;
            Ok(match op {
                Tok::Gt  => l > r,
                Tok::Lt  => l < r,
                Tok::Gte => l >= r,
                Tok::Lte => l <= r,
                _        => unreachable!(),
            })
        }
    }
}

// ── Equation solving ─────────────────────────────────────────────────────────

/// Return identifiers in `toks` that are not bound in `vars` and not built-in functions.
fn find_free_vars(toks: &[Tok], vars: &HashMap<String, Q>) -> Vec<String> {
    const BUILTINS: &[&str] = &["sqrt", "abs", "ln", "exp", "sin", "cos", "tan", "log"];
    let mut free: Vec<String> = vec![];
    for tok in toks {
        if let Tok::Id(name) = tok {
            if !vars.contains_key(name.as_str())
                && !BUILTINS.contains(&name.as_str())
                && !free.contains(name)
            {
                free.push(name.clone());
            }
        }
    }
    free
}

/// Returns true when `toks` reference at least one non-builtin identifier,
/// meaning the expression's value couldn't be known without evaluating it.
fn has_variable_ref(toks: &[Tok]) -> bool {
    const BUILTINS: &[&str] = &["sqrt", "abs", "ln", "exp", "sin", "cos", "tan", "log"];
    toks.iter().any(|t| {
        if let Tok::Id(name) = t { !BUILTINS.contains(&name.as_str()) } else { false }
    })
}

/// Core Newton iteration over multiple starting points.  Returns the solution
/// value, or an error if none of the starting points converge.
fn newton_iterations<F: Fn(f64) -> f64>(f: F, var_name: &str) -> Result<f64, String> {
    for &x0 in &[1.0_f64, 0.0, -1.0, 2.0, 0.5, -0.5, 10.0, -10.0, 0.01] {
        let mut x = x0;
        for _ in 0..200 {
            let fx = f(x);
            if !fx.is_finite() { break; }
            if fx.abs() < 1e-10 { return Ok(round(x)); }
            let h = x.abs().max(1.0) * 1e-7;
            let dfx = (f(x + h) - f(x - h)) / (2.0 * h);
            if !dfx.is_finite() || dfx.abs() < 1e-15 { break; }
            x -= fx / dfx;
            if !x.is_finite() { break; }
        }
        if f(x).abs() < 1e-8 { return Ok(round(x)); }
    }
    Err(format!("could not find a solution for {}", var_name))
}

/// Solve `eval(toks) = target` for `var_name` (phase-2 assignment conflict).
fn newton_solve(toks: &[Tok], target: Q, var_name: &str, vars: &HashMap<String, Q>) -> Result<Q, String> {
    if target.i.abs() > 1e-9 || target.j.abs() > 1e-9 || target.k.abs() > 1e-9 {
        return Err(format!("cannot solve for {}: complex target not supported", var_name));
    }
    let target_re = target.re;
    let t = toks.to_vec();
    let v = vars.clone();
    let vn = var_name.to_string();
    let f = move |x: f64| -> f64 {
        let mut vars2 = v.clone();
        vars2.insert(vn.clone(), Q::r(x));
        match evaluate_expr_toks(t.clone(), &vars2) {
            Ok(q) if q.i.abs() < 1e-9 && q.j.abs() < 1e-9 && q.k.abs() < 1e-9 => q.re - target_re,
            _ => f64::NAN,
        }
    };
    Ok(Q::r(newton_iterations(f, var_name)?))
}

/// Solve `eval(lhs) = eval(rhs)` for `var_name` (phase-3 assertion equation).
fn newton_solve_eq(lhs: &[Tok], rhs: &[Tok], var_name: &str, vars: &HashMap<String, Q>) -> Result<Q, String> {
    let lt = lhs.to_vec();
    let rt = rhs.to_vec();
    let v  = vars.clone();
    let vn = var_name.to_string();
    let f = move |x: f64| -> f64 {
        let mut vars2 = v.clone();
        vars2.insert(vn.clone(), Q::r(x));
        let l = evaluate_expr_toks(lt.clone(), &vars2).map(|q| q.re).unwrap_or(f64::NAN);
        let r = evaluate_expr_toks(rt.clone(), &vars2).map(|q| q.re).unwrap_or(f64::NAN);
        l - r
    };
    Ok(Q::r(newton_iterations(f, var_name)?))
}

// ── Multi-line evaluator ──────────────────────────────────────────────────────

pub enum MathOutput {
    /// Single bare expression — use the existing `expr\n## result` format.
    PureExpr(String, Q),
    /// Result of the last bare expression in a multi-statement block.
    Value(Q),
    /// All statements resolved and all assertions passed.
    Ok,
    /// An assertion failed.
    Fail(String),
}

pub fn evaluate_multiline(input: &str) -> Result<(MathOutput, Vec<(String, Q)>), String> {
    let non_empty: Vec<&str> = input.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();

    if non_empty.is_empty() { return Err("empty expression".into()); }

    let mut assigns: Vec<(String, Vec<Tok>)>               = vec![];
    let mut asserts: Vec<(Vec<Tok>, Tok, Vec<Tok>, String)> = vec![];
    let mut last_bare: Option<(Vec<Tok>, String)>           = None;

    for &line in &non_empty {
        match classify_line(line)? {
            Stmt::BareExpr(t) if t.is_empty() => {}
            Stmt::Assign(name, toks)           => assigns.push((name, toks)),
            Stmt::Assert(lhs, op, rhs)         => asserts.push((lhs, op, rhs, line.to_string())),
            Stmt::BareExpr(toks)               => last_bare = Some((toks, line.to_string())),
        }
    }

    // Single bare expression with no surrounding statements → original display format.
    let is_pure_expr =
        assigns.is_empty() && asserts.is_empty() && last_bare.is_some() && non_empty.len() == 1;

    // `computed` accumulates variables whose values were non-trivially resolved
    // (either from an expression referencing other variables, or via Newton's
    // method).  These are shown to the user as `-# var = val` lines so they can
    // see intermediate results without having to ask for each one explicitly.
    let mut computed: Vec<(String, Q)> = vec![];

    // Phase 1 — fixed-point iteration.
    //
    // When a variable is assigned more than once (e.g. `x = 6^y` and `x = 8`),
    // the second assignment that resolves binds x.  The first — which couldn't
    // resolve on its own — becomes a constraint saved for phase 2.
    let mut vars: HashMap<String, Q> = HashMap::new();
    let mut pending = assigns;
    let mut equations: Vec<(Vec<Tok>, String)> = vec![];
    loop {
        let prev_len = pending.len();
        let mut still: Vec<(String, Vec<Tok>)> = vec![];
        for (name, toks) in pending {
            if vars.contains_key(&name) {
                equations.push((toks, name));
            } else {
                match evaluate_expr_toks(toks.clone(), &vars) {
                    Ok(v) => {
                        // Only surface the value when it wasn't given directly
                        // (e.g. `x = 2y` is surfaced, `x = 5` is not).
                        if has_variable_ref(&toks) {
                            computed.push((name.clone(), v));
                        }
                        vars.insert(name, v);
                    }
                    Err(_) => still.push((name, toks)),
                }
            }
        }
        pending = still;
        if pending.len() == prev_len { break; }
    }
    // Remaining pending: if the var is now bound treat as constraint; else error.
    let mut unresolvable: Vec<String> = vec![];
    for (name, toks) in pending {
        if vars.contains_key(&name) {
            equations.push((toks, name));
        } else {
            unresolvable.push(name);
        }
    }
    if !unresolvable.is_empty() {
        return Err(format!("cannot resolve: {}", unresolvable.join(", ")));
    }

    // Phase 2 — equation solving from assignment conflicts.
    //
    //   x = 6^y   (constraint: 6^y must equal vars["x"])
    //   x = 8     (binds x = 8 in phase 1)
    //   → Newton solves 6^y = 8 → y = ln(8)/ln(6)
    for (toks, var_name) in &equations {
        let Some(&target) = vars.get(var_name.as_str()) else { continue; };
        let free = find_free_vars(toks, &vars);
        match free.len() {
            0 => {}
            1 => {
                let solution = newton_solve(toks, target, &free[0], &vars)?;
                vars.insert(free[0].clone(), solution);
                computed.push((free[0].clone(), solution));
            }
            _ => return Err(format!(
                "cannot solve: too many unknowns ({})", free.join(", ")
            )),
        }
    }

    // Phase 3 — assertions.  Equality assertions with one free variable are
    // solved numerically (e.g. `x^2 = 4` → x = 2) rather than just checked.
    for (lhs_toks, op, rhs_toks, orig) in &asserts {
        let lhs_res = evaluate_expr_toks(lhs_toks.clone(), &vars);
        let rhs_res = evaluate_expr_toks(rhs_toks.clone(), &vars);
        match (lhs_res, rhs_res) {
            (Ok(lhs), Ok(rhs)) => {
                if !eval_cmp(lhs, op, rhs)? {
                    return Ok((MathOutput::Fail(orig.clone()), computed));
                }
            }
            _ if *op == Tok::Eq => {
                let mut free = find_free_vars(lhs_toks, &vars);
                for v in find_free_vars(rhs_toks, &vars) {
                    if !free.contains(&v) { free.push(v); }
                }
                if free.len() == 1 {
                    let solution = newton_solve_eq(lhs_toks, rhs_toks, &free[0], &vars)?;
                    vars.insert(free[0].clone(), solution);
                    computed.push((free[0].clone(), solution));
                } else {
                    return Err(format!("cannot evaluate: {}", orig));
                }
            }
            _ => return Err(format!("cannot evaluate: {}", orig)),
        }
    }

    // Evaluate final expression.
    if let Some((toks, orig)) = last_bare {
        let val = evaluate_expr_toks(toks, &vars)?;
        return Ok((if is_pure_expr {
            MathOutput::PureExpr(orig, val)
        } else {
            MathOutput::Value(val)
        }, computed));
    }

    Ok((MathOutput::Ok, computed))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn run(s: &str) -> String {
        match evaluate_multiline(s) {
            Ok((MathOutput::PureExpr(_, v), _)) => format!("{}", v),
            Ok((MathOutput::Value(v), _))        => format!("{}", v),
            Ok((MathOutput::Ok, _))              => "ok".to_string(),
            Ok((MathOutput::Fail(orig), _))      => format!("no: `{}` does not hold", orig),
            Err(e)                               => format!("err: {}", e),
        }
    }

    // ── Existing expression behaviour ────────────────────────────────────────

    #[test] fn arith_add()        { assert_eq!(run("414 + 31"), "445"); }
    #[test] fn arith_mul()        { assert_eq!(run("6 * 7"), "42"); }
    #[test] fn arith_power()      { assert_eq!(run("2^10"), "1024"); }
    #[test] fn arith_unbalanced() { assert_eq!(run("414 + 31) * 2)"), "890"); }
    #[test] fn fn_sqrt4()         { assert_eq!(run("sqrt4"), "2"); }
    #[test] fn fn_sqrt_paren()    { assert_eq!(run("sqrt(9)"), "3"); }
    #[test] fn fn_sqrt_neg()      { assert_eq!(run("sqrt-4"), "2i"); }
    #[test] fn fn_sqrt5_approx()  {
        let r = run("sqrt5");
        assert!(r.starts_with("2.236"), "got: {}", r);
    }
    #[test] fn complex_add()      { assert_eq!(run("2 + 2i - 1i"), "2 + i"); }
    #[test] fn complex_sqrt_neg1(){ assert_eq!(run("sqrt-1"), "i"); }
    #[test] fn quat_ij_eq_k()     { assert_eq!(run("i * j"), "k"); }
    #[test] fn quat_ji_eq_neg_k() { assert_eq!(run("j * i"), "-k"); }
    #[test] fn quat_display()     { assert_eq!(run("1 + 2i + 3j + 4k"), "1 + 2i + 3j + 4k"); }
    #[test] fn fn_sqrt_unary()    { assert_eq!(run("sqrt-2.2"), run("sqrt(-2.2)")); }

    // ── Assignment only → "ok" ───────────────────────────────────────────────

    #[test] fn assign_single()  { assert_eq!(run("x = 5"), "ok"); }
    #[test] fn assign_multi()   { assert_eq!(run("x = 2y\ny = 5"), "ok"); }

    // ── Equality assertions ──────────────────────────────────────────────────

    #[test] fn assert_eq_ok()   { assert_eq!(run("1 = 1"), "ok"); }
    #[test] fn assert_eq_fail() { assert_eq!(run("1 = 2"), "no: `1 = 2` does not hold"); }
    #[test] fn assert_eq_expr() { assert_eq!(run("2 + 2 = 4"), "ok"); }
    #[test] fn assert_eq_quat() { assert_eq!(run("i * j = k"), "ok"); }

    // ── Inequality assertions ────────────────────────────────────────────────

    #[test] fn assert_gt_ok()   { assert_eq!(run("x = 0\nx > -1"), "ok"); }
    #[test] fn assert_gt_fail() { assert_eq!(run("x = 0\nx > 0"),  "no: `x > 0` does not hold"); }
    #[test] fn assert_lt_ok()   { assert_eq!(run("3 < 5"), "ok"); }
    #[test] fn assert_gte_ok()  { assert_eq!(run("5 >= 5"), "ok"); }
    #[test] fn assert_lte_fail(){ assert_eq!(run("6 <= 5"), "no: `6 <= 5` does not hold"); }

    // ── Algebra / deferred resolution ────────────────────────────────────────

    #[test] fn algebra_forward_ref() {
        // x defined before y, but y is resolved first via fixed-point iteration
        assert_eq!(run("x = 2y\ny = 5\nx"), "10");
    }
    #[test] fn algebra_in_order()   { assert_eq!(run("y = 5\nx = 2y\nx"), "10"); }
    #[test] fn algebra_no_expr()    { assert_eq!(run("x = 2y\ny = 5"), "ok"); }
    #[test] fn algebra_assert() {
        // Pythagorean triple
        assert_eq!(run("x = 3\ny = 4\nx^2 + y^2 = 25"), "ok");
    }
    #[test] fn assign_override_concrete() {
        // x=5 binds x; x=6^y becomes a constraint solved for y, but bare expr is 8/x
        assert_eq!(run("x = 6^y\nx = 5\n8"), "8");
        assert_eq!(run("x = 6^y\nx = 5\nx"), "5");
    }
    #[test] fn equation_solve_basic() {
        // x = 6^y and x = 8 → Newton solves 6^y = 8 → y = ln(8)/ln(6)
        let result = run("x = 6^y\nx = 8\ny");
        let y: f64 = result.parse().unwrap_or_else(|_| panic!("not a number: {}", result));
        let expected = 8f64.ln() / 6f64.ln();
        assert!((y - expected).abs() < 1e-6, "got {}, expected {}", y, expected);
    }
    #[test] fn equation_solve_quadratic() {
        // x^2 = 4 → x = 2 (positive root from Newton starting at 1)
        assert_eq!(run("x^2 = 4\nx"), "2");
    }
}