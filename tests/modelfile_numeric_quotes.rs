use ingot::models::custom::parse_modelfile;
use serde_json::json;

#[test]
fn numeric_parameters_allow_one_balanced_pair_only() {
    for raw in ["0.3\"", "\"0.3", "\"\"0.3\"\""] {
        let text = format!("FROM model\nPARAMETER temperature {raw}\n");
        let error = parse_modelfile(&text)
            .err()
            .expect("malformed numeric quoting");
        assert!(error.to_string().contains("temperature"));
    }
    for raw in ["0.3", "\"0.3\""] {
        let text = format!("FROM model\nPARAMETER temperature {raw}\n");
        assert_eq!(
            parse_modelfile(&text).unwrap().parameters["temperature"],
            json!(0.3)
        );
    }
}

#[test]
fn create_reports_malformed_numeric_values_before_model_name_validation() {
    let fixture = std::env::temp_dir().join(format!(
        "ingot-modelfile-numeric-quotes-{}",
        std::process::id()
    ));
    for (raw, expected) in [
        ("0.3\"", "temperature must be a number"),
        ("\"0.3\"", "invalid model name"),
    ] {
        std::fs::write(
            &fixture,
            format!("FROM model\nPARAMETER temperature {raw}\n"),
        )
        .unwrap();
        // The invalid name ensures neither case can reach a server.
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_ingot"))
            .args(["create", ".invalid", "-f"])
            .arg(&fixture)
            .output()
            .unwrap();
        std::fs::remove_file(&fixture).unwrap();
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected), "{stderr}");
    }
}
