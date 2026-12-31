use ingot::models::custom::{list, load};
use std::fs;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn directories_with_json_suffix_do_not_hide_saved_models() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "ingot-custom-list-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    let custom = root.0.join("custom");
    fs::create_dir_all(custom.join("backup.json")).unwrap();
    fs::write(custom.join("b.json"), r#"{"name":"b","base":"local"}"#).unwrap();
    fs::write(custom.join("a.json"), r#"{"name":"a","base":"local"}"#).unwrap();

    let models = list(&root.0).unwrap();
    assert_eq!(
        models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(load(&root.0, "b").unwrap().unwrap(), models[1]);

    fs::write(custom.join("broken.json"), "not JSON").unwrap();
    assert!(
        list(&root.0)
            .unwrap_err()
            .to_string()
            .contains("broken.json")
    );
    fs::write(
        custom.join("broken.json"),
        r#"{"name":"broken","base":"local","system":42}"#,
    )
    .unwrap();
    for error in [
        list(&root.0).unwrap_err(),
        load(&root.0, "broken").unwrap_err(),
    ] {
        let detail = error.to_string();
        assert!(detail.contains("broken.json"), "{detail}");
        assert!(detail.contains("system must be a string"), "{detail}");
    }
    fs::write(
        custom.join("broken.json"),
        r#"{"name":"wrong-name","base":"local"}"#,
    )
    .unwrap();
    for error in [
        list(&root.0).unwrap_err(),
        load(&root.0, "broken").unwrap_err(),
    ] {
        let detail = error.to_string();
        assert!(detail.contains("broken.json"), "{detail}");
        assert!(detail.contains("wrong-name"), "{detail}");
    }
}

#[test]
fn listing_reuses_storage_without_retaining_previous_file_bytes() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "ingot-custom-reuse-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    let dir = root.0.join("custom");
    fs::create_dir_all(&dir).unwrap();
    let mut expected = Vec::new();
    for (name, size) in [("z", 32768), ("b", 0), ("a", 511), ("c", 65536)] {
        let value = serde_json::json!({
            "name": name,
            "base": "local",
            "system": "x".repeat(size),
            "parameters": {"temperature": 0.5}
        });
        fs::write(
            dir.join(format!("{name}.json")),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        expected.push(load(&root.0, name).unwrap().unwrap());
    }
    expected.sort_by(|a, b| a.name.cmp(&b.name));
    assert_eq!(list(&root.0).unwrap(), expected);

    fs::write(dir.join("empty.json"), "").unwrap();
    assert!(
        list(&root.0)
            .unwrap_err()
            .to_string()
            .contains("empty.json")
    );
}

#[test]
fn loading_matches_borrowed_metadata_decoder() {
    use ingot::models::custom::Custom;
    use serde_json::{Value, json};
    let root = Scratch(std::env::temp_dir().join(format!(
        "ingot-custom-decoder-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    let dir = root.0.join("custom");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sample.json");
    for value in [
        json!({"name": "sample", "base": "local"}),
        json!({"name": "sample", "base": "local", "system": null, "parameters": null}),
        json!({"name": "sample", "base": "local", "system": "line\nΩ",
            "parameters": {"stop": ["\n", "END"], "temperature": 0.3},
            "unused": [1,2]}),
        json!({"name": "sample", "base": "local", "system": false}),
        json!({"name": "sample", "base": "local", "parameters": []}),
        json!({"name": "sample", "base": "local", "parameters": {"unsupported": 1}}),
        json!({"name": "sample", "base": []}),
        json!({"name": 9, "base": "local"}),
        Value::Null,
        json!([]),
    ] {
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        match Custom::from_json(&value) {
            Ok(expected) => {
                let model = load(&root.0, "sample").unwrap().unwrap();
                assert_eq!(model, expected);
                assert_eq!(model.to_json().to_string(), expected.to_json().to_string());
            }
            Err(expected) => {
                let error = load(&root.0, "sample").unwrap_err().to_string();
                assert_eq!(error, format!("{}: {expected}", path.display()));
            }
        }
    }
}

// The metadata CI integration target also covers GGUF metadata reads.
#[path = "metadata/gguf_scalar_allocations.rs"]
mod gguf_scalar_allocations;
