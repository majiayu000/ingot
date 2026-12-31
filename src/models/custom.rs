//! Custom models: a saved system prompt and parameters on top of a local model.
//! Each is `ROOT/custom/NAME.json`; no weights are copied.
use crate::{Result, invalid};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct Custom {
    pub name: String,
    pub base: String,
    pub system: String,
    pub parameters: Map<String, Value>,
}

const MAX_STOP_SEQUENCES: usize = 4;

const NUMBERS: [&str; 4] = ["temperature", "top_p", "min_p", "repeat_penalty"];

fn path(root: &Path, name: &str) -> PathBuf {
    root.join("custom").join(format!("{name}.json"))
}

pub fn check_name(name: &str) -> Result<()> {
    let valid = !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'));
    if valid {
        Ok(())
    } else {
        Err(invalid(format!(
            "invalid model name {name:?}; use letters, digits, dots, dashes and underscores"
        )))
    }
}

fn check_parameter(key: &str, value: &Value) -> Result<()> {
    let valid = match key {
        "stop" => {
            if let Some(list) = value.as_array() {
                if list.len() > MAX_STOP_SEQUENCES {
                    return Err(invalid(format!(
                        "invalid value for stop: Ingot supports at most {MAX_STOP_SEQUENCES} stop sequences"
                    )));
                }
                list.iter()
                    .all(|item| item.as_str().is_some_and(|s| !s.is_empty()))
            } else {
                false
            }
        }
        "seed" => value.is_i64() || value.is_u64(),
        "top_k" | "num_ctx" => {
            if value.as_u64().is_none() {
                return Err(invalid(format!("{key} must be a non-negative integer")));
            }
            true
        }
        "num_predict" => {
            if !value.as_u64().is_some_and(|n| n > 0) {
                return Err(invalid("num_predict must be a positive integer"));
            }
            true
        }
        key if NUMBERS.contains(&key) => value.is_number(),
        _ => return Err(invalid(format!("unsupported parameter {key}"))),
    };
    if valid {
        Ok(())
    } else {
        Err(invalid(format!("invalid value for {key}")))
    }
}

impl Custom {
    pub fn from_json(value: &Value) -> Result<Self> {
        Self::from_fields(|key| Cow::Borrowed(&value[key]))
    }

    fn from_fields<'a>(mut field: impl FnMut(&str) -> Cow<'a, Value>) -> Result<Self> {
        let system = match field("system") {
            Cow::Borrowed(Value::Null) | Cow::Owned(Value::Null) => String::new(),
            Cow::Borrowed(Value::String(system)) => system.clone(),
            Cow::Owned(Value::String(system)) => system,
            _ => return Err(invalid("custom model system must be a string")),
        };
        let parameters = match field("parameters") {
            Cow::Borrowed(Value::Null) | Cow::Owned(Value::Null) => Map::new(),
            Cow::Borrowed(Value::Object(parameters)) => parameters.clone(),
            Cow::Owned(Value::Object(parameters)) => parameters,
            _ => return Err(invalid("custom model parameters must be an object")),
        };
        let mut text = |key: &str| match field(key) {
            Cow::Borrowed(Value::String(text)) => text.clone(),
            Cow::Owned(Value::String(text)) => text,
            _ => String::new(),
        };
        let custom = Self {
            name: text("name"),
            base: text("base"),
            system,
            parameters,
        };
        custom.check()?;
        Ok(custom)
    }
    pub fn check(&self) -> Result<()> {
        check_name(&self.name)?;
        if self.base.trim().is_empty() {
            return Err(invalid("a custom model needs a base model"));
        }
        self.parameters
            .iter()
            .try_for_each(|(key, value)| check_parameter(key, value))
    }
    pub fn to_json(&self) -> Value {
        json!({"name": self.name, "base": self.base, "system": self.system,
            "parameters": self.parameters})
    }
}

fn decode_saved_model(bytes: &[u8], source: &Path) -> Result<Custom> {
    let with_path =
        |error: &dyn std::fmt::Display| invalid(format!("{}: {error}", source.display()));
    let mut value: Value = serde_json::from_slice(bytes).map_err(|e| with_path(&e))?;
    // Move fields out of the decoded tree instead of copying saved strings and parameters.
    let model = Custom::from_fields(|key| {
        Cow::Owned(value.get_mut(key).map(Value::take).unwrap_or(Value::Null))
    })
    .map_err(|e| with_path(&e))?;
    if source.file_stem().and_then(|name| name.to_str()) != Some(model.name.as_str()) {
        return Err(invalid(format!(
            "{}: saved model name {:?} does not match its filename",
            source.display(),
            model.name
        )));
    }
    Ok(model)
}

pub fn list(root: &Path) -> Result<Vec<Custom>> {
    let entries = match fs::read_dir(root.join("custom")) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut models = Vec::new();
    let mut bytes = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "json") && !entry.file_type()?.is_dir() {
            bytes.clear();
            fs::File::open(&path)?.read_to_end(&mut bytes)?;
            models.push(decode_saved_model(&bytes, &path)?);
            // Keep ordinary metadata storage for the next file without retaining
            // an unusually large prompt buffer for the rest of the listing.
            if bytes.capacity() > 64 * 1024 {
                bytes = Vec::new();
            }
        }
    }
    models.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(models)
}

pub fn load(root: &Path, name: &str) -> Result<Option<Custom>> {
    if check_name(name).is_err() {
        return Ok(None);
    }
    let source = path(root, name);
    match fs::read(&source) {
        Ok(bytes) => decode_saved_model(&bytes, &source).map(Some),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

pub fn save(root: &Path, custom: &Custom) -> Result<()> {
    custom.check()?;
    let target = path(root, &custom.name);
    if let Some(dir) = target.parent() {
        fs::create_dir_all(dir)?;
    }
    // Preserve the saved field order without building a second owned JSON tree.
    #[derive(serde::Serialize)]
    struct Saved<'a> {
        name: &'a str,
        base: &'a str,
        system: &'a str,
        parameters: &'a Map<String, Value>,
    }
    let bytes = serde_json::to_vec_pretty(&Saved {
        name: &custom.name,
        base: &custom.base,
        system: &custom.system,
        parameters: &custom.parameters,
    })
    .map_err(io::Error::other)?;
    fs::write(target, bytes)
}

/// True when a custom model of that name existed.
pub fn remove(root: &Path, name: &str) -> Result<bool> {
    if matches!(super::hf::Spec::parse(name), Some(Ok(_))) {
        return Ok(false);
    }
    check_name(name)?;
    match fs::remove_file(path(root, name)) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

// Triple-quoted values may span physical lines.
fn parse_directive_value<'a>(
    rest: &str,
    quoted: Option<&'a str>,
    lines: &mut impl Iterator<Item = &'a str>,
    retain: bool,
) -> Result<String> {
    let Some(mut part) = quoted else {
        let value = match rest.strip_prefix('"') {
            Some(value) => value
                .strip_suffix('"')
                .ok_or_else(|| invalid("unterminated quoted value in Modelfile"))?,
            None => rest,
        };
        return Ok(if retain {
            value.to_owned()
        } else {
            String::new()
        });
    };
    let mut value = String::new();
    loop {
        // Ignore whitespace after the closing delimiter, not inside the value.
        if let Some(last) = part.trim_end().strip_suffix("\"\"\"") {
            if retain {
                value.push_str(last);
            }
            return Ok(value);
        }
        if retain {
            value.push_str(part);
            value.push('\n');
        }
        part = lines
            .next()
            .ok_or_else(|| invalid("unterminated \"\"\" in Modelfile"))?;
    }
}

/// A Modelfile as a custom model without a name. `FROM`, `SYSTEM` and
/// `PARAMETER` take effect and `LICENSE` is ignored; anything else is an error
/// rather than being dropped.
pub fn parse_modelfile(text: &str) -> Result<Custom> {
    let mut custom = Custom {
        name: String::new(),
        base: String::new(),
        system: String::new(),
        parameters: Map::new(),
    };
    let mut remaining = text.strip_prefix('\u{feff}').unwrap_or(text);
    // Modelfiles can use LF, CRLF, or CR. Preserve the borrowed line bodies.
    let mut lines = std::iter::from_fn(|| {
        if remaining.is_empty() {
            return None;
        }
        let end = remaining.find(['\r', '\n']).unwrap_or(remaining.len());
        let (line, tail) = remaining.split_at(end);
        remaining = tail
            .strip_prefix("\r\n")
            .or_else(|| tail.strip_prefix(['\r', '\n']))
            .unwrap_or(tail);
        Some(line)
    });
    while let Some(line) = lines.next() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let directive = rest.trim_start();
        let quoted = directive.strip_prefix("\"\"\"");
        let is_from = word.eq_ignore_ascii_case("FROM");
        let is_system = word.eq_ignore_ascii_case("SYSTEM");
        match word {
            _ if is_from || is_system || word.eq_ignore_ascii_case("LICENSE") => {
                // LICENSE is ignored, but its quoting and line consumption still matter.
                let mut value =
                    parse_directive_value(rest.trim(), quoted, &mut lines, is_from || is_system)?;
                if is_from {
                    if let Some(base) = value.strip_suffix(":latest") {
                        value.truncate(base.len());
                    }
                    custom.base = value;
                } else if is_system {
                    custom.system = value;
                }
            }
            _ if word.eq_ignore_ascii_case("PARAMETER") => {
                let (key, raw) = directive
                    .split_once(char::is_whitespace)
                    .ok_or_else(|| invalid(format!("PARAMETER needs a value: {line}")))?;
                let raw = raw.trim_start();
                if key == "stop" {
                    let raw = parse_directive_value(
                        raw.trim_end(),
                        raw.strip_prefix("\"\"\""),
                        &mut lines,
                        true,
                    )?;
                    let list = custom.parameters.entry("stop").or_insert_with(|| json!([]));
                    if let Value::Array(list) = list {
                        list.push(Value::String(raw));
                    }
                } else {
                    let raw = raw.trim_end();
                    let raw = raw
                        .strip_prefix('"')
                        .and_then(|value| value.strip_suffix('"'))
                        .unwrap_or(raw);
                    let number: Value = serde_json::from_str(raw)
                        .map_err(|_| invalid(format!("{key} must be a number")))?;
                    check_parameter(key, &number)?;
                    custom.parameters.insert(key.into(), number);
                }
            }
            other => {
                return Err(invalid(format!(
                    "Modelfile {} is not supported",
                    other.to_ascii_uppercase()
                )));
            }
        }
    }
    if custom.base.trim().is_empty() {
        return Err(invalid("Modelfile needs a FROM line"));
    }
    if let Some(stop) = custom.parameters.get("stop") {
        check_parameter("stop", stop)?;
    }
    Ok(custom)
}

/// Applies a custom model to an OpenAI request: its system prompt unless the
/// request has one, and its parameters where the request sets none.
pub fn apply(custom: &Custom, request: &mut Value) {
    request["model"] = json!(custom.base);
    let has_system = request["messages"]
        .as_array()
        .is_some_and(|m| m.iter().any(|m| m["role"] == "system"));
    if !custom.system.is_empty()
        && !has_system
        && let Some(messages) = request["messages"].as_array_mut()
    {
        messages.insert(0, json!({"role": "system", "content": custom.system}));
    }
    for (key, value) in &custom.parameters {
        let key = if key == "num_predict" {
            // OpenAI's two token-limit fields are aliases. A non-null
            // completion limit is an explicit override of the saved default.
            if request
                .get("max_completion_tokens")
                .is_some_and(|v| !v.is_null())
            {
                continue;
            }
            "max_tokens"
        } else {
            key
        };
        // Sampling with temperature 0 is greedy, so an explicit value wins.
        if request.get(key).is_none_or(Value::is_null) {
            request[key] = value.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_model_ids_fall_through_custom_removal() {
        let root = Path::new("/dev/null/models");
        assert!(!remove(root, "hf:fixture/repo/demo.gguf").unwrap());
        assert!(remove(root, "hf:fixture/repo").is_err());
    }

    #[test]
    fn custom_stop_sequences_must_not_be_empty() {
        let error = parse_modelfile("FROM model\nPARAMETER stop \"\"\n").unwrap_err();
        assert!(
            error.to_string().contains("invalid value for stop"),
            "{error}"
        );

        let saved = |stop| {
            Custom::from_json(&json!({"name": "fixture", "base": "model",
                "parameters": {"stop": stop}}))
        };
        let error = saved(json!(["END", ""])).unwrap_err();
        assert!(
            error.to_string().contains("invalid value for stop"),
            "{error}"
        );
        assert!(saved(json!([])).is_ok());
        assert_eq!(
            saved(json!([" ", "END"])).unwrap().parameters["stop"],
            json!([" ", "END"])
        );
        assert_eq!(
            parse_modelfile("FROM model\nPARAMETER stop \" \"\n")
                .unwrap()
                .parameters["stop"],
            json!([" "])
        );
    }

    #[test]
    fn modelfiles_are_parsed() {
        let c = parse_modelfile(
            "# review\nFROM qwen3-8b-q4_k_m:latest\nSYSTEM \"\"\"Be brief.\nReview Rust.\"\"\"\n\
             PARAMETER temperature 0.3\nparameter stop \"END\"\nPARAMETER stop STOP\nLICENSE x\n",
        )
        .unwrap();
        assert_eq!(c.base, "qwen3-8b-q4_k_m");
        assert_eq!(c.system, "Be brief.\nReview Rust.");
        assert_eq!(c.parameters["temperature"], 0.3);
        assert_eq!(c.parameters["stop"], json!(["END", "STOP"]));
        assert!(parse_modelfile("SYSTEM x").is_err());
        assert!(parse_modelfile("FROM m\nTEMPLATE x").is_err());
        assert!(parse_modelfile("FROM m\nPARAMETER nope 1").is_err());
    }
    #[test]
    fn multiline_modelfile_closing_quotes_allow_trailing_whitespace() {
        let parsed = parse_modelfile(
            "FROM sample\r\nSYSTEM \"\"\"First  \r\n  second  \r\nlast  \"\"\"  \t\r\n\
             PARAMETER temperature 0.25\r\n",
        )
        .unwrap();
        assert_eq!(parsed.system, "First  \n  second  \nlast  ");
        assert_eq!(parsed.parameters["temperature"], 0.25);
    }

    #[test]
    fn multiline_license_must_not_consume_the_following_system_prompt() {
        let parsed = parse_modelfile(
            "FROM sample\nLICENSE \"\"\"terms\napply\"\"\" \t\nSYSTEM \"\"\"Keep this\"\"\"",
        )
        .unwrap();
        assert_eq!(parsed.system, "Keep this");
        assert!(parse_modelfile("FROM sample\nSYSTEM \"\"\"one\n  two  ").is_err());
    }

    #[test]
    fn requests_take_defaults_only_where_unset() {
        let custom = Custom {
            name: "c".into(),
            base: "m".into(),
            system: "S".into(),
            parameters: json!({"temperature": 0.3, "num_predict": 5, "num_ctx": 4096})
                .as_object()
                .unwrap()
                .clone(),
        };
        let mut request = json!({"model": "c", "temperature": 0.9,
            "messages": [{"role": "user", "content": "hi"}]});
        apply(&custom, &mut request);
        assert_eq!(request["model"], "m");
        assert_eq!(request["temperature"], 0.9);
        assert_eq!(request["max_tokens"], 5);
        assert_eq!(request["num_ctx"], 4096);
        assert_eq!(request["messages"][0]["content"], "S");
        let mut request = json!({"messages": [{"role": "system", "content": "mine"}]});
        apply(&custom, &mut request);
        assert_eq!(request["messages"].as_array().unwrap().len(), 1);
    }
    #[test]
    fn names_cannot_leave_the_folder() {
        assert!(check_name("rust-reviewer.v2").is_ok());
        for bad in ["", "../x", "a/b", ".hidden", "a b"] {
            assert!(check_name(bad).is_err(), "{bad}");
        }
    }
}

#[cfg(test)]
mod saved_metadata_tests {
    use super::*;

    #[test]
    fn saved_metadata_rejects_present_mistyped_optional_fields() {
        for (field, bad) in [
            ("system", json!(7)),
            ("system", json!(["Be brief."])),
            ("parameters", json!(false)),
            ("parameters", json!([{"temperature": 0.2}])),
        ] {
            let mut value = json!({"name": "sample", "base": "local"});
            value[field] = bad;
            let error = Custom::from_json(&value).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
    }

    #[test]
    fn saved_metadata_retains_null_defaults_and_valid_round_trips() {
        let minimal = json!({"name": "sample", "base": "local"});
        let mut nullable = minimal.clone();
        nullable["system"] = Value::Null;
        nullable["parameters"] = Value::Null;
        assert_eq!(
            Custom::from_json(&minimal).unwrap(),
            Custom::from_json(&nullable).unwrap()
        );

        let populated = json!({"name": "sample", "base": "local", "system": " Keep this\n ",
            "parameters": {"temperature": 0.25, "stop": ["END"]}});
        assert_eq!(Custom::from_json(&populated).unwrap().to_json(), populated);
        let unknown = json!({"name": "sample", "base": "local", "parameters": {"nope": 1}});
        assert!(
            Custom::from_json(&unknown)
                .unwrap_err()
                .to_string()
                .contains("nope")
        );
    }
}
