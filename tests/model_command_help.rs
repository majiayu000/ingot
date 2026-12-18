use std::process::{Command, Output};

fn ingot(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(args)
        .env("INGOT_MODELS", "/dev/null/models")
        .output()
        .unwrap()
}

#[test]
fn model_management_help_is_successful_without_running_the_command() {
    let commands = ["list", "ps", "show", "rm", "cp", "create"];
    let mut regressions = Vec::new();
    for command in commands {
        for flag in ["--help", "-h"] {
            let result = ingot(&[command, flag]);
            let stdout = String::from_utf8_lossy(&result.stdout);
            if !result.status.success()
                || !stdout.contains(&format!("ingot {command}"))
                || !result.stderr.is_empty()
            {
                regressions.push(format!(
                    "{command} {flag}: status={}, stdout={stdout:?}, stderr={:?}",
                    result.status,
                    String::from_utf8_lossy(&result.stderr),
                ));
            }
        }
    }
    assert!(regressions.is_empty(), "{}", regressions.join("\n"));
}

#[test]
fn model_commands_still_reject_missing_required_operands() {
    for command in ["show", "stop", "rm", "cp", "create", "launch"] {
        let result = ingot(&[command]);
        assert!(!result.status.success(), "{command}");
        assert!(result.stdout.is_empty(), "{command}");
        assert!(String::from_utf8_lossy(&result.stderr).contains("usage:"));
    }
}
