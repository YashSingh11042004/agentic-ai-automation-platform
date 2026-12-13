//! Enterprise Agentic Platform — Tool Runner CLI
//!
//! Executes agent tools in a sandboxed Rust process, providing
//! safe arithmetic evaluation and keyword extraction without any
//! external dependencies or API calls.
//!
//! Usage:
//!   echo '{"expression":"2^10"}' | tool_runner calc
//!   echo '{"text":"...","top_n":10}' | tool_runner keywords
//!   tool_runner validate --tool calculator '{"expression":"2+2"}'
//!   tool_runner run --tool calculator --input '{"expression":"sqrt(256)"}'

use std::io::{self, Read};
use tool_runner_lib::{ToolRunner, ExecutionContext, validate_tool_input};

fn read_stdin() -> String {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap_or_default();
    buf.trim().to_string()
}

fn get_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn print_json(v: &serde_json::Value, pretty: bool) {
    let out = if pretty {
        serde_json::to_string_pretty(v)
    } else {
        serde_json::to_string(v)
    };
    println!("{}", out.unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "tool_runner — Rust tool execution engine\n\
             \n\
             COMMANDS:\n\
             \  calc      Evaluate arithmetic expression from stdin JSON\n\
             \  keywords  Extract keywords from text (stdin JSON)\n\
             \  validate  Validate tool input JSON schema\n\
             \  run       Execute any locally-runnable tool\n\
             \  help      Show this message\n\
             \n\
             FLAGS:\n\
             \  --pretty  Pretty-print JSON output\n\
             \  --tool    Tool name (for validate/run)\n\
             \  --input   JSON input string (for run)"
        );
        std::process::exit(1);
    }

    let pretty = args.iter().any(|a| a == "--pretty");

    match args[1].as_str() {
        "calc" => {
            let raw = read_stdin();
            let input: serde_json::Value = serde_json::from_str(&raw)
                .unwrap_or_else(|_| serde_json::json!({"expression": raw}));
            let ctx = ExecutionContext {
                run_id: "cli".to_string(),
                step_number: 0,
                tool_name: "calculator".to_string(),
                tool_input: input,
                timeout_ms: 5000,
                dry_run: false,
            };
            let result = ToolRunner::execute(&ctx);
            print_json(&serde_json::to_value(result).unwrap(), pretty);
        }
        "keywords" => {
            let raw = read_stdin();
            let input: serde_json::Value = serde_json::from_str(&raw)
                .unwrap_or_else(|_| serde_json::json!({"text": raw, "top_n": 10}));
            let ctx = ExecutionContext {
                run_id: "cli".to_string(),
                step_number: 0,
                tool_name: "extract_keywords".to_string(),
                tool_input: input,
                timeout_ms: 5000,
                dry_run: false,
            };
            let result = ToolRunner::execute(&ctx);
            print_json(&serde_json::to_value(result).unwrap(), pretty);
        }
        "validate" => {
            let tool_name = get_flag(&args, "--tool").unwrap_or_else(|| {
                eprintln!("--tool required"); std::process::exit(1);
            });
            let raw = get_flag(&args, "--input").unwrap_or_else(read_stdin);
            let input: serde_json::Value = serde_json::from_str(&raw).unwrap_or(serde_json::Value::Null);
            match validate_tool_input(&tool_name, &input) {
                Ok(()) => {
                    print_json(&serde_json::json!({"valid": true, "tool": tool_name}), pretty);
                }
                Err(e) => {
                    print_json(&serde_json::json!({"valid": false, "error": e.to_string(), "tool": tool_name}), pretty);
                    std::process::exit(1);
                }
            }
        }
        "run" => {
            let tool_name = get_flag(&args, "--tool").unwrap_or_else(|| {
                eprintln!("--tool required"); std::process::exit(1);
            });
            let raw = get_flag(&args, "--input").unwrap_or_else(read_stdin);
            let input: serde_json::Value = serde_json::from_str(&raw).unwrap_or(serde_json::Value::Null);
            let dry_run = args.iter().any(|a| a == "--dry-run");
            let ctx = ExecutionContext {
                run_id: "cli".to_string(),
                step_number: 0,
                tool_name,
                tool_input: input,
                timeout_ms: 30_000,
                dry_run,
            };
            let result = ToolRunner::execute(&ctx);
            let exit_code = if result.error.is_some() { 1 } else { 0 };
            print_json(&serde_json::to_value(result).unwrap(), pretty);
            std::process::exit(exit_code);
        }
        "help" | "--help" | "-h" => {}
        cmd => {
            eprintln!("Unknown command: {cmd}");
            std::process::exit(1);
        }
    }
}
