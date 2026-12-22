use std::process::Command;

#[test]
fn service_rejects_blank_default_before_accessing_home() {
    for value in ["", " \t"] {
        let out = Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["service", "install", "--dry-run", "--default", value])
            .env_remove("HOME")
            .env_remove("INGOT_MODELS")
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--default must not be blank"),
            "blank service default was not diagnosed: {stderr}"
        );
    }
}
