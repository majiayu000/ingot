use ingot::models::{Kind, Manifest};
use std::fmt::Write;

fn make(count: usize) -> String {
    let mut text = String::new();
    for i in 0..count {
        let kind = if i % 2 == 0 { "main" } else { "draft" };
        writeln!(
            text,
            "[model-{i}]\nkind = {kind}\nsummary = sample {i}\nresident_bytes = 1"
        )
        .unwrap();
        if i % 2 == 0 {
            writeln!(text, "draft = model-{}", i + 1).unwrap();
        }
        writeln!(
            text,
            "file = test/model {} sample.gguf 1 {}",
            "a".repeat(40),
            "b".repeat(64)
        )
        .unwrap();
    }
    text
}

#[test]
fn manifest_order_forward_drafts_and_diagnostics() {
    let text = make(64);
    let m = Manifest::parse(&text).unwrap();
    assert_eq!(m.models.len(), 64);
    for (i, model) in m.models.iter().enumerate() {
        assert_eq!(model.name, format!("model-{i}"));
        assert_eq!(model.summary, format!("sample {i}"));
        assert_eq!(
            model.kind,
            if i % 2 == 0 { Kind::Main } else { Kind::Draft }
        );
        assert_eq!(
            model.draft,
            (i % 2 == 0).then(|| format!("model-{}", i + 1))
        );
        assert_eq!(model.files[0].name(), "sample.gguf");
    }
    let e = Manifest::parse(&(text.clone() + "\n[model-0]\n")).unwrap_err();
    assert!(e.to_string().ends_with("empty or duplicate model name"));
    let e = Manifest::parse(&text.replacen("draft = model-1", "draft = model-2", 1)).unwrap_err();
    assert!(
        e.to_string()
            .ends_with("model model-0: draft model-2 is not a draft model")
    );
    let e = Manifest::parse(&text.replacen("draft = model-1", "draft = absent", 1)).unwrap_err();
    assert!(
        e.to_string()
            .ends_with("model model-0: draft absent is not a draft model")
    );
}

#[test]
fn manifest_index_workload() {
    let text = make(4096);
    let start = std::time::Instant::now();
    for _ in 0..5 {
        let m = std::hint::black_box(Manifest::parse(std::hint::black_box(&text)).unwrap());
        assert_eq!(m.models.len(), 4096);
        assert_eq!(m.models[4094].draft.as_deref(), Some("model-4095"));
    }
    println!(
        "manifest elapsed per 5 parses: {} us",
        start.elapsed().as_micros()
    );
}
