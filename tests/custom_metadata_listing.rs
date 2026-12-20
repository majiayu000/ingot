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
