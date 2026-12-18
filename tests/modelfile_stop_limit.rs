use ingot::models::custom::parse_modelfile;
use serde_json::json;

#[test]
fn modelfile_rejects_more_stops_than_a_custom_model_accepts() {
    let text =
        "FROM example\nPARAMETER stop A\nPARAMETER stop B\nPARAMETER stop C\nPARAMETER stop D\n";
    let four = parse_modelfile(text).unwrap();
    assert_eq!(four.parameters["stop"], json!(["A", "B", "C", "D"]));

    let error = parse_modelfile(&format!("{text}PARAMETER stop E\n")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Ingot supports at most 4 stop sequences")
    );
}

#[test]
fn modelfile_without_stops_leaves_the_option_unset() {
    let parsed = parse_modelfile("FROM example\nPARAMETER temperature 0.5\n").unwrap();
    assert!(!parsed.parameters.contains_key("stop"));
}
