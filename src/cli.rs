//! Argument parsing shared by the `generate`, `serve` and `chat` subcommands.
use crate::engine::{DraftConfig, Engine};
use crate::sampling::Sampling;
use crate::{Result, invalid, models};
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::str::FromStr;

const DRAFT_FLAGS: [&str; 3] = ["--draft-model", "--draft-tokens", "--draft-vocab"];
/// Session capacity in tokens when CONTEXT is omitted.
pub const DEFAULT_CONTEXT: usize = 8192;

pub struct Options {
    pub model: PathBuf,
    /// Required positionals between MODEL and CONTEXT, such as generate's PROMPT.
    pub extra: Vec<String>,
    pub context: usize,
    pub budget: usize,
    pub draft: Option<DraftConfig>,
    pub prefix_cache: bool,
    /// Vision projector: `--mmproj PATH`, else one `mmproj*.gguf` beside MODEL.
    pub mmproj: Option<PathBuf>,
    values: HashMap<String, String>,
}
impl Options {
    /// Parse `MODEL EXTRA... [CONTEXT [MEMORY_GIB]]` plus `--flag value` options.
    /// Only the draft flags, `--no-draft`, `--prefix-cache` and the caller's
    /// `flags` are accepted. MODEL may be a manifest name; its MTP draft is used
    /// when present unless `--no-draft` or `--draft-model` is given. Everything
    /// after a standalone `--` is positional. Qualify a draft or projector
    /// path that equals a recognized flag (for example, `./--no-draft`).
    pub fn parse(args: &[OsString], flags: &[&str], extra: usize, usage: &str) -> Result<Self> {
        let shared_value_option = |arg: &str| DRAFT_FLAGS.contains(&arg) || arg == "--mmproj";
        let takes_value = |arg: &str| flags.contains(&arg) || shared_value_option(arg);
        let mut positional = vec![];
        let mut values = HashMap::new();
        let mut prefix_cache = false;
        let mut no_draft = false;
        let mut positional_only = false;
        let mut i = 0;
        while i < args.len() {
            let arg = args[i]
                .to_str()
                .ok_or_else(|| invalid("arguments must be UTF-8"))?;
            i += 1;
            if positional_only {
                positional.push(arg.to_owned());
            } else if arg == "--" {
                positional_only = true;
            } else if arg == "--prefix-cache" {
                prefix_cache = true;
            } else if arg == "--no-draft" {
                no_draft = true;
            } else if arg.starts_with("--") {
                if !takes_value(arg) {
                    return Err(invalid(format!("unknown option {arg}\n{usage}")));
                }
                let value = args
                    .get(i)
                    .ok_or_else(|| invalid(format!("{arg} requires a value")))?
                    .to_str()
                    .ok_or_else(|| invalid("arguments must be UTF-8"))?;
                if shared_value_option(arg)
                    && (matches!(value, "--" | "--prefix-cache" | "--no-draft")
                        || takes_value(value))
                {
                    return Err(invalid(format!("{arg} requires a value")));
                }
                if value.is_empty() && matches!(arg, "--draft-model" | "--draft-vocab" | "--mmproj")
                {
                    return Err(invalid(format!("{arg} requires a non-empty path")));
                }
                i += 1;
                if values.insert(arg.to_owned(), value.to_owned()).is_some() {
                    return Err(invalid(format!("{arg} given more than once")));
                }
            } else {
                positional.push(arg.to_owned());
            }
        }
        if !(1 + extra..=3 + extra).contains(&positional.len()) {
            return Err(invalid(usage));
        }
        let mut options = Self {
            model: PathBuf::new(),
            extra: positional[1..=extra].to_vec(),
            context: match positional.get(1 + extra) {
                Some(v) => v
                    .parse()
                    .map_err(|_| invalid("CONTEXT must be an integer"))?,
                None => DEFAULT_CONTEXT,
            },
            budget: 0,
            draft: None,
            prefix_cache,
            mmproj: None,
            values,
        };
        if options.context == 0 {
            return Err(invalid("CONTEXT must be greater than zero"));
        }
        let draft_model = options.values.remove("--draft-model");
        let draft_tokens = options.get::<usize>("--draft-tokens")?;
        if draft_tokens.is_some_and(|n| !(1..=3).contains(&n)) {
            return Err(invalid("--draft-tokens must be 1, 2 or 3"));
        }
        let draft_vocab = options.values.remove("--draft-vocab");
        if no_draft {
            for (present, flag) in [
                (draft_model.is_some(), "--draft-model"),
                (draft_tokens.is_some(), "--draft-tokens"),
                (draft_vocab.is_some(), "--draft-vocab"),
            ] {
                if present {
                    return Err(invalid(format!("--no-draft conflicts with {flag}")));
                }
            }
        }
        let to_budget = |gib: usize| {
            gib.checked_mul(1024 * 1024 * 1024)
                .ok_or_else(|| invalid("memory budget overflow"))
        };
        let explicit_budget = positional
            .get(2 + extra)
            .map(|value| {
                let gib = value
                    .parse()
                    .map_err(|_| invalid("MEMORY_GIB must be an integer"))?;
                to_budget(gib)
            })
            .transpose()?;
        let manifest = models::Manifest::builtin()?;
        let resolved = models::resolve(&manifest, &positional[0], &models::default_dir()?)?;
        options.model = resolved.model;
        if positional.len() == 1 + extra
            && options.model.is_file()
            && let Some(limit) = models::context_limit(&options.model)?
        {
            options.context = options.context.min(limit);
        }
        let mmproj = options.values.remove("--mmproj").map(PathBuf::from);
        options.mmproj = crate::engine::projector_for(&options.model, mmproj.as_deref())?;
        let draft_model = match draft_model {
            Some(model) => Some(model.into()),
            None if no_draft => None,
            None => resolved.draft.inspect(|d| {
                eprintln!("MTP draft: {} (--no-draft disables it)", d.display());
            }),
        };
        if draft_model.is_none() && (draft_tokens.is_some() || draft_vocab.is_some()) {
            return Err(invalid(
                "--draft-tokens/--draft-vocab require an MTP draft model",
            ));
        }
        options.draft = draft_model.map(|model| DraftConfig {
            model,
            max_tokens: draft_tokens.unwrap_or(3),
            vocabulary: draft_vocab.map(Into::into),
        });
        options.budget = match explicit_budget {
            Some(budget) => budget,
            None => to_budget(models::auto_budget_gib(
                &options.model,
                options.draft.as_ref().map(|d| d.model.as_path()),
            )?)?,
        };
        Ok(options)
    }
    pub fn get<T: FromStr>(&self, flag: &str) -> Result<Option<T>> {
        self.values
            .get(flag)
            .map(|v| {
                v.parse()
                    .map_err(|_| invalid(format!("invalid value for {flag}: {v}")))
            })
            .transpose()
    }
    pub fn string(&self, flag: &str) -> Option<&str> {
        self.values.get(flag).map(String::as_str)
    }
    /// `--temperature/--top-p/--top-k/--seed`; defaults to greedy decoding.
    pub fn sampling(&self) -> Result<(Sampling, Option<u64>)> {
        let d = Sampling::default();
        let sampling = Sampling {
            temperature: self.get("--temperature")?.unwrap_or(d.temperature),
            top_p: self.get("--top-p")?.unwrap_or(d.top_p),
            top_k: self.get("--top-k")?.unwrap_or(d.top_k),
            seed: 0,
            ..d
        };
        sampling.validate()?;
        Ok((sampling, self.get("--seed")?))
    }
    pub fn load(&self) -> Result<Engine> {
        // The projector's weights and activations come out of the same budget.
        let vision = match &self.mmproj {
            Some(path) => {
                std::fs::metadata(path)
                    .map_err(|e| invalid(format!("vision projector {}: {e}", path.display())))?
                    .len() as usize
                    + crate::engine::ACTIVATION_RESERVE
            }
            None => 0,
        };
        let mut engine = Engine::load(
            &self.model,
            self.budget.saturating_sub(vision),
            self.context,
            self.draft.clone(),
            self.prefix_cache,
        )?;
        if let Some(path) = &self.mmproj {
            engine.attach_vision(path)?;
            eprintln!("vision projector: {}", path.display());
        }
        Ok(engine)
    }
}
