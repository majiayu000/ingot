//! Exercise the installed binary's entry points without weights or a GPU.
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(args: &[&str], input: &str) -> Output {
    run_with_root(args, input, "/dev/null/models")
}

fn run_with_root(args: &[&str], input: &str, root: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(args)
        // Help must not try to read this deliberately invalid model directory.
        .env("INGOT_MODELS", root)
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn command_help_and_version_do_not_touch_models_or_gpu() {
    for command in [
        "run", "chat", "serve", "generate", "models", "pull", "dev", "service",
    ] {
        for flag in ["--help", "-h"] {
            let out = run(&[command, flag], "");
            assert!(
                out.status.success(),
                "{command}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(String::from_utf8_lossy(&out.stdout).contains(command));
        }
    }
    let out = run(&["--version"], "");
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        concat!("ingot ", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn no_arguments_in_a_pipe_print_help_instead_of_waiting_for_a_menu() {
    let out = run(&[], "");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("ingot run"));
}

#[test]
fn run_requires_model_in_noninteractive_mode_and_rejects_unknown_flags() {
    let out = run(&["run", "--yes"], "");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("specify"));
    let out = run(&["run", "--invalid"], "");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage:"));
}

#[test]
fn piped_yes_is_not_download_permission() {
    let root = std::env::temp_dir().join(format!("ingot-cli-no-download-{}", std::process::id()));
    assert!(!root.exists());
    let out = run_with_root(&["run", "qwen3.8-iq2_xs"], "yes\n", root.to_str().unwrap());
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--yes"));
    assert!(!String::from_utf8_lossy(&out.stderr).contains("Download and start"));
    assert!(!root.exists());
}

#[test]
fn service_dry_run_rejects_zero_context_before_previewing() {
    let out = run(&["service", "install", "--dry-run", "--context", "0"], "");
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--context must be greater than zero"));
}

#[test]
fn service_install_dry_run_prints_the_agent_without_writing_it() {
    let home = std::env::temp_dir().join(format!("ingot-service-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["service", "install", "--dry-run", "--keep-alive", "10m"])
        .env("HOME", &home)
        .env("INGOT_MODELS", "/Volumes/models")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let plist = home.join("Library/LaunchAgents/com.ingot.serve.plist");
    assert!(
        stdout.contains(&format!("would write {}", plist.display())),
        "{stdout}"
    );
    assert!(stdout.contains(
        "<string>serve</string>\n    <string>--keep-alive</string>\n    <string>10m</string>"
    ));
    assert!(stdout.contains("<string>/Volumes/models</string>"));
    assert!(stdout.contains("launchctl bootstrap gui/"));
    assert!(!home.join("Library").exists());
    let out = run(&["service", "install", "--host", "0.0.0.0"], "");
    assert!(!out.status.success());
    std::fs::remove_dir_all(&home).unwrap();
}

#[test]
fn serve_refuses_a_network_host_without_an_api_key() {
    let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["serve", "--host", "0.0.0.0", "--port", "1"])
        .env("INGOT_MODELS", "/dev/null/models")
        .env_remove("INGOT_API_KEY")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--api-key") && stderr.contains("--insecure"),
        "{stderr}"
    );
    let out = run(&["serve", "--thinking", "max"], "");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("thinking level"));
}
#[test]
fn service_dry_run_resolves_relative_model_dir_from_caller_directory() {
    let home = std::env::temp_dir().join(format!("ingot-service-models-{}", std::process::id()));
    std::fs::create_dir(&home).unwrap();
    let cwd = home.join("workspace");
    std::fs::create_dir(&cwd).unwrap();
    let cwd = cwd.canonicalize().unwrap();
    let relative = "本地 Models & Notes";
    let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["service", "install", "--dry-run"])
        .current_dir(&cwd)
        .env("HOME", &home)
        .env("INGOT_MODELS", relative)
        .output()
        .unwrap();
    let created_library = home.join("Library").exists();
    let created_models = cwd.join(relative).exists();
    std::fs::remove_dir_all(&home).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let dir = cwd.join(relative);
    let xml = dir.display().to_string().replace('&', "&amp;");
    assert!(
        stdout.contains(&format!(
            "<key>INGOT_MODELS</key>\n    <string>{xml}</string>"
        )),
        "{stdout}"
    );
    assert!(!created_library && !created_models);
}

#[test]
fn service_dry_run_keeps_empty_model_dir_distinct_from_unset() {
    let home =
        std::env::temp_dir().join(format!("ingot-service-empty-models-{}", std::process::id()));
    std::fs::create_dir(&home).unwrap();
    let outputs = [Some(""), None].map(|models| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ingot"));
        command
            .args(["service", "install", "--dry-run"])
            .current_dir(&home)
            .env("HOME", &home);
        if let Some(path) = models {
            command.env("INGOT_MODELS", path);
        } else {
            command.env_remove("INGOT_MODELS");
        }
        command.output().unwrap()
    });
    let created_library = home.join("Library").exists();
    std::fs::remove_dir_all(&home).unwrap();
    for out in &outputs {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let empty = String::from_utf8_lossy(&outputs[0].stdout);
    assert!(
        empty.contains("<key>INGOT_MODELS</key>\n    <string></string>"),
        "{empty}"
    );
    assert!(!String::from_utf8_lossy(&outputs[1].stdout).contains("<key>INGOT_MODELS</key>"));
    assert!(!created_library);
}

#[cfg(unix)]
fn run_non_utf8_command(prefix: &[&str]) -> Output {
    use std::os::unix::ffi::OsStrExt;

    Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(prefix)
        .arg(std::ffi::OsStr::from_bytes(b"\xff"))
        .env("INGOT_MODELS", "/dev/null/models")
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

#[cfg(unix)]
#[test]
fn dev_tokenize_validates_text_before_opening_model() {
    let out = run_non_utf8_command(&["dev", "tokenize", ""]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("text is not UTF-8"), "{stderr}");

    let control = run(&["dev", "tokenize", "", "hello"], "");
    assert!(!control.status.success());
    assert!(!String::from_utf8_lossy(&control.stderr).contains("text is not UTF-8"));
}

#[cfg(unix)]
#[test]
fn non_utf8_service_command_is_not_empty_invocation() {
    let help = run(&["service"], "");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("usage: ingot service"));

    let out = run_non_utf8_command(&["service"]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert_eq!(out.stderr, b"ingot: service command must be UTF-8\n");
}

#[cfg(unix)]
#[test]
fn non_utf8_top_level_command_is_not_empty_invocation() {
    let out = run_non_utf8_command(&[]);
    assert!(!out.status.success(), "unexpected help: {:?}", out.stdout);
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("command must be UTF-8"));
}

#[cfg(unix)]
#[test]
fn non_utf8_dev_command_is_not_empty_invocation() {
    let help = run(&["dev"], "");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("ingot dev tokenize"));

    let out = run_non_utf8_command(&["dev"]);
    assert!(!out.status.success(), "unexpected help: {:?}", out.stdout);
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("dev command must be UTF-8"));
}

#[test]
fn generate_accepts_option_like_prompts_after_separator() {
    for prompt in ["--unknown", "--no-draft", "--"] {
        let out = run(
            &[
                "generate",
                "synthetic-inexistent.gguf",
                "--",
                prompt,
                "1",
                "not-a-context",
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(
            stderr.contains("CONTEXT must be an integer"),
            "{prompt}: {stderr}"
        );
    }
    let out = run(
        &[
            "generate",
            "synthetic-inexistent.gguf",
            "--unknown",
            "1",
            "not-a-context",
        ],
        "",
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown option --unknown"));
}

#[test]
fn generate_validates_explicit_memory_before_model_resolution() {
    let max = usize::MAX.to_string();
    for (memory, expected) in [
        ("not-memory", "MEMORY_GIB must be an integer"),
        (max.as_str(), "memory budget overflow"),
    ] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-model-xyz",
                "hello",
                "1",
                "128",
                memory,
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(stderr.contains(expected), "{memory}: {stderr}");
    }

    let out = run(
        &[
            "generate",
            "synthetic-missing-model-xyz",
            "hello",
            "1",
            "128",
            "2",
        ],
        "",
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("/dev/null/models"), "{stderr}");
    assert!(!stderr.contains("MEMORY_GIB"), "{stderr}");
}

#[test]
fn generate_reports_missing_option_values_before_consuming_flags() {
    let mut mismatches = Vec::new();
    for (option, next) in [
        ("--draft-model", "--no-draft"),
        ("--draft-vocab", "--mmproj"),
        ("--mmproj", "--"),
        ("--draft-tokens", "--draft-model"),
        ("--mmproj", "--prefix-cache"),
    ] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-model-xyz",
                "hello",
                "1",
                "not-a-context",
                option,
                next,
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success() || !stderr.contains(&format!("{option} requires a value")) {
            mismatches.push(format!("{option} {next}: {stderr}"));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn generate_keeps_literal_option_values() {
    for value in ["./--no-draft", "--literal-draft-file"] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-model-xyz",
                "hello",
                "1",
                "--draft-model",
                value,
                "--draft-tokens",
                "-1",
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(
            stderr.contains("invalid value for --draft-tokens: -1"),
            "{value}: {stderr}"
        );
    }
}

#[test]
fn generate_accepts_ordinary_draft_option_values() {
    let out = run(
        &[
            "generate",
            "synthetic-missing-model-xyz",
            "hello",
            "1",
            "--draft-model",
            "./--no-draft",
            "--draft-tokens",
            "3",
        ],
        "",
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("/dev/null/models"), "{stderr}");
    assert!(!stderr.contains("requires a value"), "{stderr}");
}

#[test]
fn chat_keeps_option_like_system_text() {
    let out = run(
        &[
            "chat",
            "synthetic-missing-model-xyz",
            "--system",
            "--no-draft",
        ],
        "",
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("/dev/null/models"), "{stderr}");
    assert!(!stderr.contains("requires a value"), "{stderr}");
}

#[test]
fn generate_distinguishes_non_utf8_values_from_missing_values() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    for flag in ["--draft-model", "--mmproj"] {
        let output = Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["generate", "synthetic-model", "hello", "1", flag])
            .arg(OsStr::from_bytes(b"broken-\xff"))
            .env("INGOT_MODELS", "/dev/null/models")
            .output()
            .unwrap();
        assert!(!output.status.success(), "{flag}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("arguments must be UTF-8"),
            "{flag}: {stderr}"
        );
        let missing = run(&["generate", "synthetic-model", "hello", "1", flag], "");
        assert!(!missing.status.success(), "{flag}");
        let stderr = String::from_utf8_lossy(&missing.stderr);
        assert!(
            stderr.contains(&format!("{flag} requires a value")),
            "{flag}: {stderr}"
        );
    }
}

#[path = "cli/draft_options.rs"]
mod draft_options;

#[test]
fn launch_rejects_unsupported_tools_before_server_lookup() {
    for tool in ["claud", "cursor"] {
        let out = run(&["launch", tool, "--dry-run"], "");
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(&format!(
                "unknown tool {tool}; use claude, codex or opencode"
            )),
            "{stderr}"
        );
    }
}

#[test]
fn launch_requires_an_explicit_name_after_model() {
    for tail in [
        vec![],
        vec![""],
        vec!["--dry-run"],
        vec!["--context", "4096"],
    ] {
        let mut args = vec!["launch", "claude", "--model"];
        args.extend(tail);
        let out = run(&args, "");
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("--model requires a model name"), "{stderr}");
    }
}

#[test]
fn service_subcommands_accept_standalone_help() {
    let help = run(&["service", "--help"], "");
    assert!(help.status.success());
    assert!(!help.stdout.is_empty());
    for command in ["install", "uninstall", "status", "logs"] {
        for flag in ["--help", "-h"] {
            let result = run(&["service", command, flag], "");
            assert!(result.status.success(), "{command} {flag}: {result:?}");
            assert_eq!(result.stdout, help.stdout);
            assert!(result.stderr.is_empty());
        }
    }
    for args in [
        &["service", "bogus", "--help"][..],
        &["service", "status", "--help", "extra"][..],
    ] {
        let result = run(args, "");
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
}

#[test]
fn model_directory_option_reports_missing_path() {
    for args in [
        &["models", "--dir"][..],
        &["pull", "--dir", "--dir"][..],
        &["models", "--dir", ""][..],
        &["pull", "synthetic-unknown-model", "--dir", ""][..],
    ] {
        let result = run(args, "");
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("--dir requires a path"), "{stderr}");
    }
    let help = run(&["models", "--help"], "");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("[--dir PATH]"));
}

#[test]
fn model_directory_option_preserves_qualified_literal_path() {
    let result = run(&["pull", "synthetic-unknown-model", "--dir", "./--dir"], "");
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("unknown model synthetic-unknown-model"),
        "{stderr}"
    );
}

#[test]
fn generate_rejects_zero_context_before_model_resolution() {
    for (context, expected) in [
        ("0", "CONTEXT must be greater than zero"),
        ("invalid", "CONTEXT must be an integer"),
        ("1", "/dev/null/models"),
    ] {
        let out = run(
            &[
                "generate",
                "synthetic-missing-context-model",
                "hello",
                "1",
                context,
            ],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(stderr.contains(expected), "{context}: {stderr}");
        if context == "1" {
            assert!(!stderr.contains("CONTEXT must"), "{stderr}");
        }
    }
}

#[test]
fn dev_subcommands_support_standalone_help() {
    for command in ["tokenize", "dequant", "logits", "trace", "moe-layer"] {
        for flag in ["--help", "-h"] {
            let output = run(&["dev", command, flag], "");
            assert!(
                output.status.success(),
                "{command} {flag}: {:?}",
                output.stderr
            );
            assert!(output.stderr.is_empty(), "{command} {flag}");
            assert!(
                String::from_utf8_lossy(&output.stdout)
                    .contains(&format!("usage: ingot dev {command} ")),
                "{command} {flag}"
            );
        }
        let output = run(&["dev", command], "");
        assert!(!output.status.success(), "{command}");
        assert!(output.stdout.is_empty(), "{command}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("usage:"));
    }
}

#[test]
fn dev_trace_validates_position_before_opening_model() {
    let run = |position: &str| {
        Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["dev", "trace", "", "", "", "8", position, ""])
            .output()
            .unwrap()
    };
    let malformed = run("not-a-position");
    let control = run("0");
    assert!(!malformed.status.success());
    assert!(!control.status.success());
    assert!(
        String::from_utf8_lossy(&malformed.stderr).contains("trace position must be an integer"),
        "{:?}",
        malformed.stderr
    );
    assert!(!String::from_utf8_lossy(&control.stderr).contains("trace position"));
}

#[test]
fn dev_dequant_validates_row_before_opening_model() {
    let run = |row: &str| {
        Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["dev", "dequant", "", "tensor", row, ""])
            .output()
            .unwrap()
    };
    let malformed = run("not-a-row");
    let control = run("0");
    assert!(!malformed.status.success());
    assert!(!control.status.success());
    let stderr = String::from_utf8_lossy(&malformed.stderr);
    assert!(
        stderr.contains("dequant row must be an integer"),
        "{stderr}"
    );
    assert!(!String::from_utf8_lossy(&control.stderr).contains("dequant row"));
}

#[test]
fn dev_logits_and_trace_validate_token_encoding_before_opening_model() {
    let tokens = tempfile_for_dev_tokens();
    for subcommand in ["logits", "trace"] {
        let run = || {
            let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_ingot"));
            command
                .args(["dev", subcommand, ""])
                .arg(&tokens)
                .args(["", "8"]);
            if subcommand == "trace" {
                command.args(["0", ""]);
            }
            command.output().unwrap()
        };
        std::fs::write(&tokens, [1, 2, 3]).unwrap();
        let malformed = run();
        std::fs::write(&tokens, 1u32.to_le_bytes()).unwrap();
        let control = run();
        std::fs::remove_file(&tokens).unwrap();
        assert!(!malformed.status.success());
        let stderr = String::from_utf8_lossy(&malformed.stderr);
        assert!(
            stderr.contains("token file must contain little-endian u32 values"),
            "{stderr}"
        );
        assert!(!control.status.success());
        assert!(!String::from_utf8_lossy(&control.stderr).contains("token file must contain"));
    }
}

fn tempfile_for_dev_tokens() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("ingot-dev-token-format-{}", std::process::id()))
}

#[cfg(unix)]
#[test]
fn dev_dequant_reports_non_utf8_tensor_before_opening_model() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let run = |tensor: OsString| {
        std::process::Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["dev", "dequant", ""])
            .arg(tensor)
            .args(["0", ""])
            .output()
            .unwrap()
    };
    let invalid = run(OsString::from_vec(vec![0xff]));
    assert!(!invalid.status.success());
    let stderr = String::from_utf8_lossy(&invalid.stderr);
    assert!(stderr.contains("tensor name must be UTF-8"), "{stderr}");
    let valid = run("tensor".into());
    assert!(!valid.status.success());
    assert!(!String::from_utf8_lossy(&valid.stderr).contains("tensor name must be UTF-8"));
}

#[test]
fn dev_moe_layer_reports_the_invalid_argument_by_name() {
    let run = |layer| {
        std::process::Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["dev", "moe-layer", "", layer, "", ""])
            .output()
            .unwrap()
    };
    for value in ["-1", "one"] {
        let result = run(value);
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("layer index must be a non-negative integer"),
            "{stderr}"
        );
    }
    let result = run("0");
    assert!(!result.status.success());
    assert!(!String::from_utf8_lossy(&result.stderr).contains("layer index"));
}

#[test]
fn launch_reports_zero_context_before_server_discovery() {
    let out = run(&["launch", "not-a-tool", "--context", "0", "--dry-run"], "");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        stderr.contains("--context must be greater than zero"),
        "{stderr}"
    );
    let control = run(&["launch", "not-a-tool", "--context", "1", "--dry-run"], "");
    assert!(!control.status.success());
    assert!(String::from_utf8_lossy(&control.stderr).contains("unknown tool not-a-tool"));
}

#[test]
fn launch_rejects_duplicate_value_options_before_tool_discovery() {
    for (flag, value, second) in [
        ("--model", "first", "second"),
        ("--context", "1024", "2048"),
    ] {
        let out = run(&["launch", "not-a-tool", flag, value, flag, second], "");
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(&format!("{flag} given more than once")),
            "{stderr}"
        );
        let control = run(&["launch", "not-a-tool", flag, value], "");
        assert!(!control.status.success());
        assert!(String::from_utf8_lossy(&control.stderr).contains("unknown tool not-a-tool"));
    }
}

#[test]
fn launch_rejects_whitespace_model_before_tool_discovery() {
    let out = run(
        &["launch", "not-a-tool", "--model", " \t ", "--dry-run"],
        "",
    );
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--model requires a model name"), "{stderr}");
    let out = run(
        &["launch", "not-a-tool", "--model", "model name", "--dry-run"],
        "",
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown tool not-a-tool"));
}
