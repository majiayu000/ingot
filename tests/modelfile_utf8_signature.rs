use ingot::models::custom::parse_modelfile;

#[test]
fn optional_file_signature_is_not_a_directive_or_prompt_content() {
    let plain = "FROM model\r\nSYSTEM \"\"\"preserve \u{feff} inside the prompt\"\"\"\r\n";
    let expected = parse_modelfile(plain).unwrap();
    let signed = parse_modelfile(&format!("\u{feff}{plain}")).unwrap();
    assert_eq!(signed, expected);
    assert!(signed.system.contains('\u{feff}'));
    assert!(parse_modelfile(&format!("\u{feff}\u{feff}{plain}")).is_err());
    assert!(parse_modelfile("FROM model\n\u{feff}SYSTEM x").is_err());
}
