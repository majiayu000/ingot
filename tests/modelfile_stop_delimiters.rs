use ingot::models::custom::parse_modelfile;
use serde_json::json;

#[test]
fn stop_removes_only_its_outer_delimiter_pair() {
    let c = parse_modelfile(concat!(
        "FROM model\n",
        "PARAMETER stop \"\"quoted\"\"\n",
        "PARAMETER stop \"  spaced  \"\n",
        "PARAMETER stop END\n",
        "PARAMETER temperature \"0.3\"\n",
    ))
    .unwrap();
    assert_eq!(
        c.parameters["stop"],
        json!(["\"quoted\"", "  spaced  ", "END"])
    );
    assert_eq!(c.parameters["temperature"], json!(0.3));
}
