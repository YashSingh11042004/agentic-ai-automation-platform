//! Safe arithmetic expression evaluator — no `eval()` / no exec.
//!
//! Supports: +, -, *, /, %, ^, unary minus, parentheses, functions
//! (sqrt, abs, ceil, floor, round, ln, log10, log2, sin, cos, tan),
//! and constants (pi, e, tau).
//!
//! Grammar (recursive-descent):
//!   expr   := term (('+' | '-') term)*
//!   term   := power (('*' | '/' | '%') power)*
//!   power  := unary ('^' unary)*
//!   unary  := '-' unary | call
//!   call   := IDENT '(' expr ')' | primary
//!   primary := NUMBER | IDENT | '(' expr ')'

use std::fmt;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprError {
    UnexpectedChar(char),
    UnexpectedEnd,
    UnknownFunction(String),
    UnknownConstant(String),
    DivisionByZero,
    DomainError(String),
    SyntaxError(String),
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedChar(c) => write!(f, "unexpected character '{c}'"),
            Self::UnexpectedEnd => write!(f, "unexpected end of expression"),
            Self::UnknownFunction(n) => write!(f, "unknown function '{n}'"),
            Self::UnknownConstant(n) => write!(f, "unknown constant '{n}'"),
            Self::DivisionByZero => write!(f, "division by zero"),
            Self::DomainError(msg) => write!(f, "domain error: {msg}"),
            Self::SyntaxError(msg) => write!(f, "syntax error: {msg}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CalcExpr {
    Number(f64),
    BinOp { op: char, left: Box<CalcExpr>, right: Box<CalcExpr> },
    UnaryMinus(Box<CalcExpr>),
    FuncCall { name: String, arg: Box<CalcExpr> },
    Constant(String),
}

impl CalcExpr {
    pub fn eval(&self) -> Result<f64, ExprError> {
        match self {
            Self::Number(n) => Ok(*n),
            Self::Constant(name) => match name.as_str() {
                "pi" => Ok(std::f64::consts::PI),
                "e"  => Ok(std::f64::consts::E),
                "tau" => Ok(std::f64::consts::TAU),
                _ => Err(ExprError::UnknownConstant(name.clone())),
            },
            Self::UnaryMinus(inner) => Ok(-inner.eval()?),
            Self::BinOp { op, left, right } => {
                let l = left.eval()?;
                let r = right.eval()?;
                match op {
                    '+' => Ok(l + r),
                    '-' => Ok(l - r),
                    '*' => Ok(l * r),
                    '/' => if r == 0.0 { Err(ExprError::DivisionByZero) } else { Ok(l / r) },
                    '%' => if r == 0.0 { Err(ExprError::DivisionByZero) } else { Ok(l % r) },
                    '^' => Ok(l.powf(r)),
                    op => Err(ExprError::SyntaxError(format!("unknown operator '{op}'"))),
                }
            }
            Self::FuncCall { name, arg } => {
                let v = arg.eval()?;
                match name.as_str() {
                    "sqrt"  => if v < 0.0 { Err(ExprError::DomainError("sqrt of negative".into())) } else { Ok(v.sqrt()) },
                    "abs"   => Ok(v.abs()),
                    "ceil"  => Ok(v.ceil()),
                    "floor" => Ok(v.floor()),
                    "round" => Ok(v.round()),
                    "ln"    => if v <= 0.0 { Err(ExprError::DomainError("ln of non-positive".into())) } else { Ok(v.ln()) },
                    "log10" => if v <= 0.0 { Err(ExprError::DomainError("log10 of non-positive".into())) } else { Ok(v.log10()) },
                    "log2"  => if v <= 0.0 { Err(ExprError::DomainError("log2 of non-positive".into())) } else { Ok(v.log2()) },
                    "sin"   => Ok(v.sin()),
                    "cos"   => Ok(v.cos()),
                    "tan"   => Ok(v.tan()),
                    "asin"  => if v.abs() > 1.0 { Err(ExprError::DomainError("asin domain".into())) } else { Ok(v.asin()) },
                    "acos"  => if v.abs() > 1.0 { Err(ExprError::DomainError("acos domain".into())) } else { Ok(v.acos()) },
                    "atan"  => Ok(v.atan()),
                    "exp"   => Ok(v.exp()),
                    n => Err(ExprError::UnknownFunction(n.to_string())),
                }
            }
        }
    }
}

// ─────────────────── parser ─────────────────────

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn new(input: &str) -> Self {
        Self { chars: input.chars().collect(), pos: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn consume(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied();
        if c.is_some() { self.pos += 1; }
        c
    }

    fn skip_whitespace(&mut self) {
        while self.peek().map_or(false, |c| c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: char) -> Result<(), ExprError> {
        self.skip_whitespace();
        match self.consume() {
            Some(c) if c == expected => Ok(()),
            Some(c) => Err(ExprError::SyntaxError(format!("expected '{expected}', got '{c}'"))),
            None => Err(ExprError::UnexpectedEnd),
        }
    }

    fn parse_number(&mut self) -> Result<CalcExpr, ExprError> {
        let start = self.pos;
        while self.peek().map_or(false, |c| c.is_ascii_digit() || c == '.') {
            self.pos += 1;
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        s.parse::<f64>().map(CalcExpr::Number).map_err(|_| ExprError::SyntaxError(format!("invalid number '{s}'")))
    }

    fn parse_ident(&mut self) -> String {
        let start = self.pos;
        while self.peek().map_or(false, |c| c.is_alphanumeric() || c == '_') {
            self.pos += 1;
        }
        self.chars[start..self.pos].iter().collect()
    }

    fn parse_primary(&mut self) -> Result<CalcExpr, ExprError> {
        self.skip_whitespace();
        match self.peek() {
            Some('(') => {
                self.consume();
                let e = self.parse_expr()?;
                self.expect(')')?;
                Ok(e)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.parse_number(),
            Some(c) if c.is_alphabetic() => {
                let name = self.parse_ident();
                self.skip_whitespace();
                if self.peek() == Some('(') {
                    self.consume();
                    let arg = self.parse_expr()?;
                    self.expect(')')?;
                    Ok(CalcExpr::FuncCall { name, arg: Box::new(arg) })
                } else {
                    Ok(CalcExpr::Constant(name))
                }
            }
            Some(c) => Err(ExprError::UnexpectedChar(c)),
            None => Err(ExprError::UnexpectedEnd),
        }
    }

    fn parse_unary(&mut self) -> Result<CalcExpr, ExprError> {
        self.skip_whitespace();
        if self.peek() == Some('-') {
            self.consume();
            let inner = self.parse_unary()?;
            return Ok(CalcExpr::UnaryMinus(Box::new(inner)));
        }
        if self.peek() == Some('+') { self.consume(); }
        self.parse_primary()
    }

    fn parse_power(&mut self) -> Result<CalcExpr, ExprError> {
        let base = self.parse_unary()?;
        self.skip_whitespace();
        if self.peek() == Some('^') {
            self.consume();
            let exp = self.parse_unary()?;
            return Ok(CalcExpr::BinOp { op: '^', left: Box::new(base), right: Box::new(exp) });
        }
        Ok(base)
    }

    fn parse_term(&mut self) -> Result<CalcExpr, ExprError> {
        let mut left = self.parse_power()?;
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some(op @ ('*' | '/' | '%')) => {
                    self.consume();
                    let right = self.parse_power()?;
                    left = CalcExpr::BinOp { op, left: Box::new(left), right: Box::new(right) };
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_expr(&mut self) -> Result<CalcExpr, ExprError> {
        let mut left = self.parse_term()?;
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some(op @ ('+' | '-')) => {
                    self.consume();
                    let right = self.parse_term()?;
                    left = CalcExpr::BinOp { op, left: Box::new(left), right: Box::new(right) };
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn finish(mut self) -> Result<CalcExpr, ExprError> {
        let e = self.parse_expr()?;
        self.skip_whitespace();
        if self.pos < self.chars.len() {
            return Err(ExprError::UnexpectedChar(self.chars[self.pos]));
        }
        Ok(e)
    }
}

/// Parse and evaluate an arithmetic expression string.
pub fn evaluate_expression(input: &str) -> Result<f64, ExprError> {
    let expr = Parser::new(input.trim()).finish()?;
    expr.eval()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_arithmetic() {
        assert_eq!(evaluate_expression("2 + 3").unwrap(), 5.0);
        assert_eq!(evaluate_expression("10 / 4").unwrap(), 2.5);
        assert_eq!(evaluate_expression("2 ^ 10").unwrap(), 1024.0);
    }

    #[test]
    fn functions() {
        assert!((evaluate_expression("sqrt(16)").unwrap() - 4.0).abs() < 1e-10);
        assert!((evaluate_expression("sin(pi)").unwrap()).abs() < 1e-10);
    }

    #[test]
    fn div_by_zero() {
        assert!(matches!(evaluate_expression("1/0"), Err(ExprError::DivisionByZero)));
    }

    #[test]
    fn unary_minus() {
        assert_eq!(evaluate_expression("-5 + 3").unwrap(), -2.0);
        assert_eq!(evaluate_expression("-(2+3)").unwrap(), -5.0);
    }
}
