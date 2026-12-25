use ingot::tools::parse_calls;
use serde_json::json;

#[test]
fn literal_parameter_names_select_their_declared_schema_types() {
    for wrapped in [false, true] {
        let function = json!({
            "name":"inspect",
            "parameters": {"type":"object","properties":{
                "a/b":{"type":"integer"}, "a~b":{"type":"boolean"},
                "a~1b":{"type":"array"}, "a~0b":{"type":"object"},
                "/":{"type":"number"}, "~":{"type":"boolean"},
                "unicode/界":{"type":"object"},
                "a":{"b":{"type":"string"}},
                "empty":{"type":"string"}, "plain":{"type":"integer"},
                "string/value":{"type":"string"}
            }}
        });
        let tools = [if wrapped {
            json!({"type":"function","function":function})
        } else {
            function
        }];
        let call = "<tool_call><function=inspect>\n\
            <parameter=a/b>42</parameter>\n\
            <parameter=a~b>true</parameter>\n\
            <parameter=a~1b>[1,2]</parameter>\n\
            <parameter=a~0b>{\"x\":1}</parameter>\n\
            <parameter=/>1.25</parameter>\n\
            <parameter=~>false</parameter>\n\
            <parameter=unicode/界>{\"a\":null}</parameter>\n\
            <parameter=empty></parameter>\n\
            <parameter=plain>7</parameter>\n\
            <parameter=string/value>42</parameter>\n\
            <parameter=undeclared/key>42</parameter>\n\
            </function></tool_call>";
        let result = &parse_calls(call, &tools).unwrap()[0].arguments;
        assert_eq!(result["a/b"], 42);
        assert_eq!(result["a~b"], true);
        assert_eq!(result["a~1b"], json!([1, 2]));
        assert_eq!(result["a~0b"], json!({"x":1}));
        assert_eq!(result["/"], 1.25);
        assert_eq!(result["~"], false);
        assert_eq!(result["unicode/界"], json!({"a":null}));
        assert_eq!(result["empty"], "");
        assert_eq!(result["plain"], 7);
        assert_eq!(result["string/value"], "42");
        assert_eq!(result["undeclared/key"], "42");
    }
}

#[test]
fn normal_and_invalid_json_parameters_keep_existing_behavior() {
    let tools = [json!({"name":"f","parameters":{"properties":{
        "plain":{"type":"integer"}, "raw":{"type":"string"}, "bad":{"type":"object"}
    }}})];
    let calls = parse_calls("<tool_call><function=f><parameter=plain>1</parameter><parameter=raw>true</parameter><parameter=bad>not-json</parameter></function></tool_call>", &tools).unwrap();
    assert_eq!(
        json!(calls[0].arguments),
        json!({"plain":1,"raw":"true","bad":"not-json"})
    );
    let absent = parse_calls(
        "<tool_call><function=unknown><parameter=plain>1</parameter></function></tool_call>",
        &tools,
    )
    .unwrap();
    assert_eq!(absent[0].arguments["plain"], "1");
}
