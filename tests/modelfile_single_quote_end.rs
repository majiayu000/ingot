use std::{fs, process::Command};

#[test]
fn create_rejects_an_unclosed_double_quoted_system_value() {
    let home = std::env::temp_dir().join(format!("ingot-single-quote-{}", std::process::id()));
    fs::create_dir(&home).unwrap();
    let file = home.join("Modelfile");
    let commands = [
        (
            "SYSTEM \"unfinished",
            Some("unterminated quoted value in Modelfile"),
        ),
        ("SYSTEM \"finished\"", None),
        ("SYSTEM unquoted \"literal", None),
    ];
    for (line, error) in commands {
        fs::write(&file, format!("FROM llama\n{line}\n")).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["create", ".invalid", "-f"])
            .arg(&file)
            .env("HOME", &home)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        if let Some(error) = error {
            assert!(
                !result.status.success() && stderr.contains(error),
                "{stderr}"
            );
        } else {
            assert!(
                !result.status.success() && stderr.contains("invalid model name"),
                "{stderr}"
            );
        }
    }
    fs::remove_dir_all(&home).unwrap();
}
