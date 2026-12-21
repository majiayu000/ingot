use ingot::models::custom::parse_modelfile;

#[test]
fn modelfile_accepts_cr_only_without_doubling_crlf() {
    let canonical =
        "FROM demo\nSYSTEM \"\"\"first\nsecond\"\"\"\n# comment\nPARAMETER temperature 0.5\n";
    let expected = parse_modelfile(canonical).unwrap();
    assert_eq!(expected.system, "first\nsecond");
    let crlf = canonical.replace('\n', "\r\n");
    assert_eq!(parse_modelfile(&crlf).unwrap(), expected);
    let legacy = canonical.replace('\n', "\r");
    assert_eq!(parse_modelfile(&legacy).unwrap(), expected);
    assert_eq!(
        parse_modelfile(
            "FROM demo\r\nSYSTEM \"\"\"first\rsecond\"\"\"\n# comment\rPARAMETER temperature 0.5"
        )
        .unwrap(),
        expected
    );
}
