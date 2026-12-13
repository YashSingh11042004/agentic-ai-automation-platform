//! Tool execution context and result types.
//! The actual heavy logic (web search, LLM calls) lives in Python;
//! this module handles sandboxed local tools (calculator, keyword extraction)
//! and provides the type contract for all tools.

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use crate::calculator::evaluate_expression;
use crate::validator::validate_tool_input;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionContext {
    pub run_id: String,
    pub step_number: usize,
    pub tool_name: String,
    pub tool_input: serde_json::Value,
    pub timeout_ms: u64,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ExecutionStatus {
    Success,
    ValidationError,
    TimeoutError,
    ExecutionError,
    DryRun,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionResult {
    pub status: ExecutionStatus,
    pub output: serde_json::Value,
    pub error: Option<String>,
    pub execution_time_ms: u64,
    pub tool_name: String,
}

impl ExecutionResult {
    fn success(tool_name: &str, output: serde_json::Value, elapsed: Duration) -> Self {
        Self {
            status: ExecutionStatus::Success,
            output,
            error: None,
            execution_time_ms: elapsed.as_millis() as u64,
            tool_name: tool_name.to_string(),
        }
    }

    fn error(tool_name: &str, msg: String, elapsed: Duration) -> Self {
        Self {
            status: ExecutionStatus::ExecutionError,
            output: serde_json::Value::Null,
            error: Some(msg),
            execution_time_ms: elapsed.as_millis() as u64,
            tool_name: tool_name.to_string(),
        }
    }

    fn validation_error(tool_name: &str, msg: String) -> Self {
        Self {
            status: ExecutionStatus::ValidationError,
            output: serde_json::Value::Null,
            error: Some(msg),
            execution_time_ms: 0,
            tool_name: tool_name.to_string(),
        }
    }

    fn dry_run(tool_name: &str, input: &serde_json::Value) -> Self {
        Self {
            status: ExecutionStatus::DryRun,
            output: serde_json::json!({ "dry_run": true, "would_execute": tool_name, "with_input": input }),
            error: None,
            execution_time_ms: 0,
            tool_name: tool_name.to_string(),
        }
    }
}

pub struct ToolRunner;

impl ToolRunner {
    pub fn execute(ctx: &ExecutionContext) -> ExecutionResult {
        // Validate first
        if let Err(e) = validate_tool_input(&ctx.tool_name, &ctx.tool_input) {
            return ExecutionResult::validation_error(&ctx.tool_name, e.to_string());
        }

        if ctx.dry_run {
            return ExecutionResult::dry_run(&ctx.tool_name, &ctx.tool_input);
        }

        let start = Instant::now();
        match ctx.tool_name.as_str() {
            "calculator" => Self::run_calculator(ctx, start),
            "extract_keywords" => Self::run_keyword_extractor(ctx, start),
            _ => ExecutionResult::error(
                &ctx.tool_name,
                format!("tool '{}' must be executed by the Python layer", ctx.tool_name),
                start.elapsed(),
            ),
        }
    }

    fn run_calculator(ctx: &ExecutionContext, start: Instant) -> ExecutionResult {
        let expr = ctx.tool_input["expression"].as_str().unwrap_or("");
        match evaluate_expression(expr) {
            Ok(result) => ExecutionResult::success(
                &ctx.tool_name,
                serde_json::json!({
                    "expression": expr,
                    "result": result,
                    "result_str": format_result(result),
                }),
                start.elapsed(),
            ),
            Err(e) => ExecutionResult::error(&ctx.tool_name, e.to_string(), start.elapsed()),
        }
    }

    fn run_keyword_extractor(ctx: &ExecutionContext, start: Instant) -> ExecutionResult {
        let text = ctx.tool_input["text"].as_str().unwrap_or("");
        let top_n = ctx.tool_input["top_n"].as_u64().unwrap_or(10) as usize;

        // Simple TF-based extraction (full TF-IDF is in analyzer.rs; this is a fast in-process version)
        let keywords = fast_keywords(text, top_n);
        ExecutionResult::success(
            &ctx.tool_name,
            serde_json::json!({
                "keywords": keywords,
                "word_count": text.split_whitespace().count(),
            }),
            start.elapsed(),
        )
    }
}

fn format_result(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{:.6}", v).trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn fast_keywords(text: &str, top_n: usize) -> Vec<serde_json::Value> {
    const STOPWORDS: &[&str] = &[
        "the","a","an","is","are","was","were","in","on","at","to","for","of","with","by",
        "and","or","but","not","this","that","it","as","be","been","have","has","had",
        "do","does","did","will","would","could","should","from","into","about","than",
        "then","when","which","who","what","where","how","if","so","we","our","they",
    ];

    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let total_words = text.split_whitespace().count().max(1);

    for word in text.split_whitespace() {
        let clean: String = word.chars()
            .filter(|c| c.is_alphabetic())
            .collect::<String>()
            .to_lowercase();
        if clean.len() >= 4 && !STOPWORDS.contains(&clean.as_str()) {
            *counts.entry(clean).or_insert(0) += 1;
        }
    }

    let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    pairs.truncate(top_n);

    pairs.into_iter().map(|(word, count)| {
        let tf = count as f64 / total_words as f64;
        serde_json::json!({ "word": word, "count": count, "tf": (tf * 10000.0).round() / 10000.0 })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ctx(tool: &str, input: serde_json::Value) -> ExecutionContext {
        ExecutionContext {
            run_id: "test-run".to_string(),
            step_number: 1,
            tool_name: tool.to_string(),
            tool_input: input,
            timeout_ms: 5000,
            dry_run: false,
        }
    }

    #[test]
    fn calculator_addition() {
        let r = ToolRunner::execute(&ctx("calculator", json!({"expression": "10 + 32"})));
        assert_eq!(r.status, ExecutionStatus::Success);
        assert_eq!(r.output["result"], 42.0);
    }

    #[test]
    fn calculator_complex() {
        let r = ToolRunner::execute(&ctx("calculator", json!({"expression": "sqrt(144) * 2"})));
        assert_eq!(r.status, ExecutionStatus::Success);
        assert_eq!(r.output["result"], 24.0);
    }

    #[test]
    fn dry_run_skips_execution() {
        let mut c = ctx("calculator", json!({"expression": "2+2"}));
        c.dry_run = true;
        let r = ToolRunner::execute(&c);
        assert_eq!(r.status, ExecutionStatus::DryRun);
    }

    #[test]
    fn keyword_extraction() {
        let r = ToolRunner::execute(&ctx("extract_keywords", json!({"text": "machine learning artificial intelligence neural networks machine", "top_n": 3})));
        assert_eq!(r.status, ExecutionStatus::Success);
        let kws = r.output["keywords"].as_array().unwrap();
        assert!(!kws.is_empty());
    }
}
