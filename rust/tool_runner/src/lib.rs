//! Enterprise Agentic Platform — Rust Tool Runner Library
//!
//! Provides a high-performance sandboxed execution layer for agent tools.
//! Each tool runs through a validation → execution → result chain with
//! configurable timeouts and resource tracking.

pub mod calculator;
pub mod executor;
pub mod validator;

pub use executor::{ExecutionContext, ExecutionResult, ToolRunner};
pub use calculator::{CalcExpr, evaluate_expression, ExprError};
pub use validator::{ValidationError, validate_tool_input};
