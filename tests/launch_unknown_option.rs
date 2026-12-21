use std::process::Command;

#[test]
fn launch_names_an_unknown_option() {
    let result = Command::new(env!("CARGO_BIN_EXE_ingot"))
        .args(["launch", "codex", "--dry-run", "--contex", "4096"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("unknown launch option --contex"),
        "{stderr}"
    );
}
