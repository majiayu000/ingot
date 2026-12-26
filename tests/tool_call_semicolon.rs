use ingot::tools::parse_calls;
use serde_json::json;

#[test]
fn semicolons_inside_json_calls_are_data_not_separators() {
    let first =
        r#"{"name":"look;up","arguments":{"key;one":"a;b","nested":[";","a\\;b","a\";b"]}}"#;
    let second = r#"{"name":"again","parameters":"{\"query\":\"x;y\"}"}"#;
    let expected = json!({"key;one":"a;b","nested":[";","a\\;b","a\";b"]});
    for prefix in ["", "<|python_tag|>"] {
        for separator in ["", " ", ";", " ;;;\r\n", "\t"] {
            let calls = parse_calls(&format!("{prefix}{first}{separator}{second}"), &[]).unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].name, "look;up");
            assert_eq!(json!(calls[0].arguments), expected);
            assert_eq!(calls[1].arguments["query"], "x;y");
        }
    }
    let calls = parse_calls(&format!("<|python_tag|> ;{first}; "), &[]).unwrap();
    assert_eq!(json!(calls[0].arguments), expected);
    assert!(parse_calls(&format!("{first};broken"), &[]).is_none());
    assert!(parse_calls(r#"{"name":"x";,"arguments":{}}"#, &[]).is_none());
    assert!(parse_calls("<|python_tag|> ; ; ", &[]).is_none());
}

#[test]
fn unchanged_json_controls_keep_order_and_argument_types() {
    let calls = parse_calls(r#"{"name":"one","arguments":{"a":1,"b":null}};{"name":"two","parameters":{"items":[true,false]}}"#, &[]).unwrap();
    assert_eq!(calls[0].name, "one");
    assert_eq!(
        calls[0]
            .arguments
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(calls[1].arguments["items"], json!([true, false]));
    assert_eq!(
        parse_calls(
            r#"<tool_call>{"name":"one","arguments":{"x":";"}}</tool_call>"#,
            &[]
        )
        .unwrap()[0]
            .arguments["x"],
        ";"
    );
    assert!(parse_calls(r#"{"name":"one","arguments":[]}"#, &[]).is_none());
}
