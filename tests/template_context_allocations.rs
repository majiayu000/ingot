use ingot::template::ChatTemplate;
use ingot::tokenizer::{Message, Role};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
const PAYLOAD: usize = 131_071;
struct Counting;
thread_local! { static COUNT: Cell<Option<usize>> = const { Cell::new(None) }; }
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == PAYLOAD {
            let _ = COUNT.try_with(|count| {
                if let Some(value) = count.get() {
                    count.set(Some(value + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;

#[test]
fn rendering_reuses_owned_message_values() {
    let template = ChatTemplate::new(
        "{{ messages[0].content | length }}".into(),
        "".into(),
        "".into(),
    );
    let messages = [Message::new(Role::User, "x".repeat(PAYLOAD))];
    COUNT.with(|c| c.set(Some(0)));
    let output = template.render(&messages, &[], None).unwrap();
    let measured = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(output, PAYLOAD.to_string());
    eprintln!("message-sized allocations={measured}");
    assert_eq!(measured, 1, "context assembly copied message text");
}

#[test]
fn moved_context_preserves_mixed_role_and_tool_values() {
    use ingot::thinking::Thinking;
    use ingot::tools::ToolCall;
    use serde_json::json;
    let source = "{{ messages | tojson }}|{{ tools | tojson }}|{{ enable_thinking }}|{{ reasoning_effort }}|{{ bos_token }}|{{ eos_token }}";
    let template = ChatTemplate::new(source.into(), "START".into(), "STOP".into());
    let mut assistant = Message::new(Role::Assistant, "hello 🦀");
    assistant.reasoning = Some("reason".into());
    assistant.tool_calls.push(ToolCall {
        name: "lookup".into(),
        arguments: json!({"z": [1, "α"], "a": false})
            .as_object()
            .unwrap()
            .clone(),
    });
    let inputs = [
        Message::new(Role::System, "rules"),
        Message::user("query"),
        assistant,
        Message::new(Role::Tool, "result"),
    ];
    let tools = [json!({"type":"function", "function":{"name":"lookup"}})];
    let before = inputs.clone();
    let text = template
        .render(&inputs, &tools, Some(Thinking::Low))
        .unwrap();
    let pieces: Vec<_> = text.split('|').collect();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(pieces[0]).unwrap(),
        json!([
            {"role":"user","content":"rules\n\nquery"},
            {"role":"assistant","content":"hello 🦀","reasoning_content":"reason","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":{"z":[1,"α"],"a":false}}}]},
            {"role":"tool","content":"result"}
        ])
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(pieces[1]).unwrap(),
        json!(tools)
    );
    assert_eq!(&pieces[2..], ["True", "low", "START", "STOP"]);
    assert_eq!(inputs, before);
}

#[test]
fn rendering_avoids_cloning_tool_argument_objects() {
    use ingot::tools::ToolCall;
    use serde_json::json;
    let template = ChatTemplate::new(
        "{{ messages[0].tool_calls[0].function.arguments.payload | length }}".into(),
        "".into(),
        "".into(),
    );
    let mut assistant = Message::new(Role::Assistant, "");
    assistant.tool_calls.push(ToolCall {
        name: "lookup".into(),
        arguments: json!({"payload": "x".repeat(PAYLOAD), "nested": [null, {"ok": true}]})
            .as_object()
            .unwrap()
            .clone(),
    });
    let messages = [assistant];
    let before = messages.clone();
    COUNT.with(|c| c.set(Some(0)));
    let output = template.render(&messages, &[], None).unwrap();
    let measured = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(output, PAYLOAD.to_string());
    assert_eq!(messages, before);
    eprintln!("argument-sized allocations={measured}");
    assert_eq!(measured, 1, "context assembly copied tool arguments twice");
}

#[test]
fn merging_system_reuses_owned_message_text() {
    let template = ChatTemplate::new(
        "{{ messages[0].content | length }}".into(),
        "".into(),
        "".into(),
    );
    let messages = [
        Message::new(Role::System, "x".repeat(PAYLOAD)),
        Message::user("Hi"),
    ];
    let before = messages.clone();
    COUNT.with(|c| c.set(Some(0)));
    let output = template.render(&messages, &[], None).unwrap();
    let measured = COUNT.with(|c| c.replace(None).unwrap());
    assert_eq!(output, (PAYLOAD + 4).to_string());
    assert_eq!(messages, before);
    eprintln!("system-sized allocations={measured}");
    assert_eq!(measured, 1);
}

#[test]
fn merged_system_keeps_empty_messages_and_order() {
    let template = ChatTemplate::new(
        "{% for m in messages %}[{{ m.role }}={{ m.content }}]{% endfor %}".into(),
        "".into(),
        "".into(),
    );
    let messages = [
        Message::new(Role::System, ""),
        Message::user("Hi"),
        Message::new(Role::System, "Rules"),
        Message::user("Later"),
    ];
    assert_eq!(
        template.render(&messages, &[], None).unwrap(),
        "[user=\n\nRules\n\nHi][user=Later]"
    );
    let messages = [
        Message::new(Role::System, ""),
        Message::new(Role::Assistant, "OK"),
    ];
    assert_eq!(
        template.render(&messages, &[], None).unwrap(),
        "[user=][assistant=OK]"
    );
}
