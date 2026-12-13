//! Tool input validation — schema-based checks before execution.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ValidationError {
    MissingField(String),
    WrongType { field: String, expected: String },
    ValueTooLong { field: String, max_len: usize, actual_len: usize },
    InvalidValue { field: String, reason: String },
    UnknownTool(String),
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(n) => write!(f, "missing required field '{n}'"),
            Self::WrongType { field, expected } => write!(f, "field '{field}' expected type {expected}"),
            Self::ValueTooLong { field, max_len, actual_len } =>
                write!(f, "field '{field}' too long ({actual_len} > max {max_len})"),
            Self::InvalidValue { field, reason } => write!(f, "field '{field}' invalid: {reason}"),
            Self::UnknownTool(name) => write!(f, "unknown tool '{name}'"),
        }
    }
}

#[derive(Debug, Clone)]
struct FieldSpec {
    required: bool,
    field_type: &'static str, // "string" | "number" | "boolean"
    max_len: Option<usize>,
}

fn tool_schema(tool_name: &str) -> Option<HashMap<&'static str, FieldSpec>> {
    let mut s: HashMap<&'static str, FieldSpec> = HashMap::new();
    match tool_name {
        "calculator" => {
            s.insert("expression", FieldSpec { required: true, field_type: "string", max_len: Some(1000) });
        }
        "web_search" => {
            s.insert("query", FieldSpec { required: true, field_type: "string", max_len: Some(500) });
            s.insert("max_results", FieldSpec { required: false, field_type: "number", max_len: None });
        }
        "summarize_text" => {
            s.insert("text", FieldSpec { required: true, field_type: "string", max_len: Some(50_000) });
            s.insert("style", FieldSpec { required: false, field_type: "string", max_len: Some(50) });
        }
        "extract_keywords" => {
            s.insert("text", FieldSpec { required: true, field_type: "string", max_len: Some(50_000) });
            s.insert("top_n", FieldSpec { required: false, field_type: "number", max_len: None });
        }
        "translate_text" => {
            s.insert("text", FieldSpec { required: true, field_type: "string", max_len: Some(10_000) });
            s.insert("target_language", FieldSpec { required: true, field_type: "string", max_len: Some(50) });
        }
        "read_data" => {
            s.insert("data_source", FieldSpec { required: true, field_type: "string", max_len: Some(500) });
            s.insert("format", FieldSpec { required: false, field_type: "string", max_len: Some(20) });
        }
        "analyze_data" => {
            s.insert("data", FieldSpec { required: true, field_type: "string", max_len: Some(100_000) });
            s.insert("analysis_type", FieldSpec { required: false, field_type: "string", max_len: Some(100) });
        }
        "send_email" => {
            s.insert("to", FieldSpec { required: true, field_type: "string", max_len: Some(200) });
            s.insert("subject", FieldSpec { required: true, field_type: "string", max_len: Some(300) });
            s.insert("body", FieldSpec { required: true, field_type: "string", max_len: Some(10_000) });
        }
        "write_file" => {
            s.insert("path", FieldSpec { required: true, field_type: "string", max_len: Some(500) });
            s.insert("content", FieldSpec { required: true, field_type: "string", max_len: Some(1_000_000) });
        }
        "schedule_task" => {
            s.insert("task", FieldSpec { required: true, field_type: "string", max_len: Some(500) });
            s.insert("schedule_time", FieldSpec { required: true, field_type: "string", max_len: Some(50) });
        }
        _ => return None,
    }
    Some(s)
}

/// Validate a JSON tool input against the tool's field schema.
pub fn validate_tool_input(tool_name: &str, input: &serde_json::Value) -> Result<(), ValidationError> {
    let schema = tool_schema(tool_name).ok_or_else(|| ValidationError::UnknownTool(tool_name.to_string()))?;

    for (field, spec) in &schema {
        match input.get(*field) {
            None if spec.required => {
                return Err(ValidationError::MissingField(field.to_string()));
            }
            None => continue,
            Some(val) => {
                match spec.field_type {
                    "string" => {
                        let s = val.as_str().ok_or_else(|| ValidationError::WrongType {
                            field: field.to_string(),
                            expected: "string".to_string(),
                        })?;
                        if let Some(max) = spec.max_len {
                            if s.len() > max {
                                return Err(ValidationError::ValueTooLong {
                                    field: field.to_string(),
                                    max_len: max,
                                    actual_len: s.len(),
                                });
                            }
                        }
                    }
                    "number" => {
                        if !val.is_number() {
                            return Err(ValidationError::WrongType {
                                field: field.to_string(),
                                expected: "number".to_string(),
                            });
                        }
                    }
                    "boolean" => {
                        if !val.is_boolean() {
                            return Err(ValidationError::WrongType {
                                field: field.to_string(),
                                expected: "boolean".to_string(),
                            });
                        }
                    }
                    _ => {}
                }

                // Extra semantic checks
                if *field == "to" {
                    let s = val.as_str().unwrap_or("");
                    if !s.contains('@') {
                        return Err(ValidationError::InvalidValue {
                            field: field.to_string(),
                            reason: "must be a valid email address".to_string(),
                        });
                    }
                }
                if *field == "path" {
                    let s = val.as_str().unwrap_or("");
                    if s.contains("..") {
                        return Err(ValidationError::InvalidValue {
                            field: field.to_string(),
                            reason: "path traversal not allowed".to_string(),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn valid_calculator() {
        assert!(validate_tool_input("calculator", &json!({"expression": "2+2"})).is_ok());
    }

    #[test]
    fn missing_required() {
        let r = validate_tool_input("calculator", &json!({}));
        assert!(matches!(r, Err(ValidationError::MissingField(_))));
    }

    #[test]
    fn path_traversal_blocked() {
        let r = validate_tool_input("write_file", &json!({"path": "../../etc/passwd", "content": "x"}));
        assert!(matches!(r, Err(ValidationError::InvalidValue { .. })));
    }

    #[test]
    fn unknown_tool() {
        let r = validate_tool_input("magic_tool", &json!({}));
        assert!(matches!(r, Err(ValidationError::UnknownTool(_))));
    }
}
