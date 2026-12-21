use std::{fs, process::Command};

#[test]
fn create_identifies_unsupported_directives_before_parsing_their_values() {
    let home = std::env::temp_dir().join(format!("ingot-unsupported-{}", std::process::id()));
    fs::create_dir(&home).unwrap();
    let file = home.join("Modelfile");
    for (directive, expected) in [
        ("template", "Modelfile TEMPLATE is not supported"),
        ("SYSTEM", "unterminated"),
    ] {
        fs::write(&file, format!("FROM model\n{directive} \"\"\"text\n")).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["create", "synthetic", "-f"])
            .arg(&file)
            .env("HOME", &home)
            .output()
            .unwrap();
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected), "{stderr}");
    }
    fs::remove_dir_all(&home).unwrap();
}
