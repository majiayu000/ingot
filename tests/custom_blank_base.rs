use ingot::models::custom::{Custom, parse_modelfile};
use serde_json::json;

#[test]
fn blank_base_is_rejected_during_import_and_metadata_read() {
    for model in ["FROM \" \t\"\n", "FROM \"   :latest\"\n"] {
        let error = parse_modelfile(model).unwrap_err().to_string();
        assert!(error.contains("Modelfile needs a FROM line"), "{error}");
    }
    let error = Custom::from_json(&json!({"name":"fixture", "base":"  \u{2003}\t"}))
        .unwrap_err()
        .to_string();
    assert!(error.contains("needs a base model"), "{error}");
}

#[test]
fn base_with_internal_spaces_is_preserved() {
    let name = "local model";
    let model = format!("FROM \"{name}:latest\"\n");
    assert_eq!(parse_modelfile(&model).unwrap().base, name);
    assert_eq!(
        Custom::from_json(&json!({"name":"fixture", "base":name}))
            .unwrap()
            .base,
        name
    );
}
