//! App settings and chat history under `~/Library/Application Support/Ingot`
//! (`INGOT_SUPPORT` overrides it). The Mac app reads the settings when it
//! starts the engine; the file holds an API key, so only its owner can read it.
use crate::{Result, invalid};
use serde_json::{Map, Value, json};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

const SETTINGS: &str = "settings.json";
const CHATS: &str = "chats.json";
/// Port the Mac app tries first.
pub const APP_PORT: u16 = 11435;

pub fn support_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("INGOT_SUPPORT") {
        return Ok(dir.into());
    }
    let home = std::env::var_os("HOME").ok_or_else(|| invalid("HOME is not set"))?;
    Ok(Path::new(&home).join("Library/Application Support/Ingot"))
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    // Each writer owns its temporary inode. Sharing one *.tmp path lets
    // overlapping writes truncate one another or rename a still-open file.
    static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let (temporary, mut file) = loop {
        let number = NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let temporary = path.with_extension(format!("tmp-{}-{number}", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temporary)
        {
            Ok(file) => break (temporary, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&temporary, path));
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn defaults() -> Value {
    json!({
        "default_model": "",
        "context": 0,
        "keep_alive": "10m",
        "models_dir": "",
        "port": APP_PORT,
        "allow_network": false,
        "api_key": "",
        "check_updates": true,
        "menu_bar": true,
        "prompts": [],
    })
}

fn check(key: &str, value: &Value) -> Result<()> {
    let valid = match key {
        "default_model" | "models_dir" | "api_key" => value.is_string(),
        "context" => value.as_u64().is_some_and(|n| n <= 1 << 20),
        "port" => value.as_u64().is_some_and(|n| (1024..=65535).contains(&n)),
        "allow_network" | "check_updates" | "menu_bar" => value.is_boolean(),
        // Saved prompts the composer offers: at most 100 texts of 20,000 characters.
        "prompts" => value.as_array().is_some_and(|list| {
            list.len() <= 100
                && list
                    .iter()
                    .all(|p| p.as_str().is_some_and(|t| t.chars().count() <= 20_000))
        }),
        "keep_alive" => value
            .as_str()
            .is_some_and(|text| text == "-1" || crate::server::worker::duration(text).is_ok()),
        _ => return Err(invalid(format!("unknown setting {key}"))),
    };
    if valid {
        Ok(())
    } else {
        Err(invalid(format!("invalid value for {key}")))
    }
}

/// Stored settings over the defaults.
pub fn load() -> Result<Value> {
    let mut settings = defaults();
    let path = support_dir()?.join(SETTINGS);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(settings),
        Err(e) => return Err(e),
    };
    let stored: Map<String, Value> =
        serde_json::from_str(&text).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    for (key, value) in stored {
        check(&key, &value).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        settings[key] = value;
    }
    Ok(settings)
}

/// Merges `changes` into the stored settings and returns the result.
pub fn update(changes: &Value) -> Result<Value> {
    let changes = changes
        .as_object()
        .ok_or_else(|| invalid("settings must be a JSON object"))?;
    let mut settings = load()?;
    for (key, value) in changes {
        check(key, value)?;
        settings[key] = value.clone();
    }
    if settings["allow_network"] == true && settings["api_key"] == "" {
        return Err(invalid("allowing other devices needs an API key"));
    }
    let bytes = serde_json::to_vec_pretty(&settings).map_err(io::Error::other)?;
    write_private(&support_dir()?.join(SETTINGS), &bytes)?;
    Ok(settings)
}

/// The model folder setting, when one is stored.
pub fn models_dir() -> Option<PathBuf> {
    let settings = load().ok()?;
    let dir = settings["models_dir"].as_str()?;
    (!dir.is_empty()).then(|| dir.into())
}

/// Stored chat history as JSON text; an empty list when there is none.
pub fn load_chats() -> Result<String> {
    match fs::read_to_string(support_dir()?.join(CHATS)) {
        Ok(text) => Ok(text),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok("[]".into()),
        Err(e) => Err(e),
    }
}

pub fn save_chats(bytes: &[u8]) -> Result<()> {
    // Validate one top-level item at a time. History is saved as the original
    // bytes, so retaining every decoded item would unnecessarily duplicate a
    // large history. Use Value for each item to retain its normal JSON rules.
    struct History;
    impl<'de> serde::de::Visitor<'de> for History {
        type Value = ();

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON array")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<(), A::Error> {
            while seq.next_element::<Value>()?.is_some() {}
            Ok(())
        }
    }
    let mut de = serde_json::Deserializer::from_slice(bytes);
    if serde::de::Deserializer::deserialize_seq(&mut de, History)
        .and_then(|()| de.end())
        .is_err()
    {
        // Preserve the original diagnostics for malformed JSON and valid
        // non-arrays. Only the uncommon failing path needs a full Value.
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|e| invalid(format!("chats must be JSON: {e}")))?;
        if !value.is_array() {
            return Err(invalid("chats must be a JSON array"));
        }
    }
    write_private(&support_dir()?.join(CHATS), bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scratch(name: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ingot-{name}-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn concurrent_private_replacements_are_complete() {
        let dir = scratch("private-concurrent");
        let path = dir.join("chats.json");
        let payloads: Vec<_> = (0..12)
            .map(|i| vec![b'A' + i; 1024 * 1024 + i as usize])
            .collect();
        let barrier = std::sync::Barrier::new(payloads.len());
        let results = std::thread::scope(|scope| {
            let workers: Vec<_> = payloads
                .iter()
                .map(|payload| {
                    let (path, barrier) = (&path, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        write_private(path, payload)
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        let final_bytes = fs::read(&path).unwrap();
        let files = fs::read_dir(&dir).unwrap().count();
        fs::remove_dir_all(&dir).unwrap();
        assert!(results.iter().all(Result::is_ok), "{results:?}");
        assert!(payloads.contains(&final_bytes));
        assert_eq!(files, 1);
    }

    #[test]
    fn replacing_private_file_does_not_reuse_a_stale_temp() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("private-stale");
        let path = dir.join("settings.json");
        let stale = path.with_extension("tmp");
        fs::write(&path, b"old synthetic settings").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&stale, b"previous temporary data").unwrap();
        fs::set_permissions(&stale, fs::Permissions::from_mode(0o644)).unwrap();
        write_private(&path, b"new synthetic settings").unwrap();
        let current = fs::read(&path).unwrap();
        let stale_contents = fs::read(&stale);
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o077;
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(current, b"new synthetic settings");
        assert_eq!(mode, 0, "owner-only private file");
        assert_eq!(stale_contents.unwrap(), b"previous temporary data");
    }

    #[test]
    fn failed_private_replace_cleans_up_its_temporary_file() {
        let dir = scratch("private-cleanup");
        let path = dir.join("settings.json");
        fs::create_dir(&path).unwrap();
        let result = write_private(&path, b"new synthetic settings");
        let unchanged = path.is_dir();
        let files = fs::read_dir(&dir).unwrap().count();
        fs::remove_dir_all(&dir).unwrap();
        assert!(result.is_err());
        assert!(unchanged);
        assert_eq!(files, 1);
    }

    #[test]
    fn replacing_private_file_does_not_touch_a_stale_symlink() {
        use std::os::unix::fs::symlink;
        let dir = scratch("private-link");
        let path = dir.join("settings.json");
        let stale = path.with_extension("tmp");
        let unrelated = dir.join("unrelated");
        fs::write(&unrelated, b"unrelated synthetic data").unwrap();
        symlink(&unrelated, &stale).unwrap();
        write_private(&path, b"new synthetic settings").unwrap();
        let actual = fs::read(&path).unwrap();
        let unchanged = fs::read(&unrelated).unwrap();
        let still_link = stale.is_symlink();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(actual, b"new synthetic settings");
        assert_eq!(unchanged, b"unrelated synthetic data");
        assert!(still_link);
    }

    #[test]
    fn values_are_checked() {
        assert!(check("port", &json!(11435)).is_ok());
        assert!(check("port", &json!(80)).is_err());
        assert!(check("keep_alive", &json!("10m")).is_ok());
        assert!(check("keep_alive", &json!("-1")).is_ok());
        assert!(check("keep_alive", &json!("soon")).is_err());
        assert!(check("context", &json!(8192)).is_ok());
        assert!(check("unknown", &json!(1)).is_err());
        assert!(check("prompts", &json!(["Summarize this:"])).is_ok());
        assert!(check("prompts", &json!([1])).is_err());
        assert!(check("prompts", &json!(vec!["x"; 101])).is_err());
    }
}
