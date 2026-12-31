use ingot::tools::tojson;
use serde_json::{Value, json};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
fn record() {
    let _ = COUNT.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record();
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;

fn reference(v: &Value) -> String {
    match v {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(reference).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), reference(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

#[test]
fn nested_tool_json_uses_one_growing_buffer() {
    let v = Value::Array(
        (0..512)
            .map(|n| json!({"z":[n, null, true, "中文\n🦀"], "a\t\"":[{}, [], -0.0, 2.5e-35]}))
            .collect(),
    );
    let expected = reference(&v);
    COUNT.with(|c| c.set(Some(0)));
    let output = tojson(&v);
    let measured = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(output, expected);
    eprintln!("allocation and reallocation requests={measured}");
    assert!(measured < 64, "per-element temporary JSON buffers");
}

#[test]
fn exact_json_spelling_and_order() {
    for text in [
        r#"{"z": [true, null, "é", "a\tb\nc"], "a": {"\u0000": "\u001f", "😀": "\\"}}"#,
        r#"[0, -1, 18446744073709551615, -9223372036854775808, -0.0, 0.00001, 1e+80, 3e-90]"#,
        r#"{"brackets": "[,]", "colon": ": ", "quote": "\""}"#,
        "{}",
        "[]",
        "null",
        "true",
        "false",
    ] {
        let value: Value = serde_json::from_str(text).unwrap();
        assert_eq!(tojson(&value), reference(&value), "{text}");
    }
}

#[test]
fn history_renders_raw_text_and_structured_arguments_into_one_buffer() {
    use ingot::tools::{ToolCall, render_calls};

    let mut calls = Vec::new();
    let mut expected = String::from("\n");
    for i in 0..128 {
        let text = format!("line {i}\n中文 🦀 \"quoted\"");
        let options = json!({"z": [i, true, null], "a": "escaped\nline"});
        expected += &format!(
            "\n<tool_call>\n<function=lookup>\n<parameter=text>\n{text}\n</parameter>\n\
             <parameter=options>\n{}\n</parameter>\n</function>\n</tool_call>",
            reference(&options)
        );
        calls.push(ToolCall {
            name: "lookup".into(),
            arguments: [
                ("text".into(), Value::String(text)),
                ("options".into(), options),
            ]
            .into_iter()
            .collect(),
        });
    }

    COUNT.with(|c| c.set(Some(0)));
    let output = render_calls("intro", &calls);
    let measured = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(output, expected);
    eprintln!("history allocation and reallocation requests={measured}");
    assert!(measured < 64, "per-argument temporary buffers");
}
