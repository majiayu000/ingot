# Setting up Ingot with an AI coding agent

Give this file to an AI coding agent (Claude Code, Codex, Cursor and the like)
and ask it to "install Ingot for me following docs/AI_SETUP.md". The steps
below are written for the agent. A person can follow them too; the plain guide
is [QUICKSTART.md](QUICKSTART.md).

## Instructions for the agent

You are installing Ingot, a local LLM inference engine for Apple Silicon
Macs, for the user on their own Mac. Work in a terminal on that Mac.

### Ground rules

- **Never use `sudo`** and never change system settings. Everything installs
  into the user's home folder.
- **Ask before every large download.** Model files are 4.7 GiB to 102.5 GiB.
  Tell the user the model name, the download size and the destination folder,
  and wait for a clear yes. Do not pass `--yes` to `ingot run` unless the
  user approved that exact download.
- Ask before changing shell startup files (`~/.zshrc`); `scripts/install.sh`
  only does this with `--yes`.
- Ask before installing the background service (`ingot service install`),
  before binding the server to anything other than `127.0.0.1`, and before
  installing Xcode Command Line Tools or Rust.
- Do not invent flags. Check `ingot --help` and `ingot COMMAND --help`
  (`run`, `chat`, `serve`, `service`, `models`) on the installed version before
  using an option. Use only commands shown there or in this file.
- Commands that load a model use the GPU and a lot of memory, and can take
  minutes to start. Run them in the foreground only when the user wants to
  chat; run `ingot serve` as a long-running background process.
- If a step fails, look up the exact message in
  [TROUBLESHOOTING.md](TROUBLESHOOTING.md) and tell the user what it means
  before trying a fix.

### Step 1: check the machine

```sh
uname -m                     # must print arm64
sw_vers -productVersion      # must be 15 or later
sysctl -n hw.memsize         # RAM in bytes, used to choose a model
xcode-select -p              # must print a path; otherwise CLT are missing
cargo --version              # must be 1.88 or later
df -h ~                      # free disk space
```

- `uname -m` is not `arm64`: stop. Ingot needs Apple Silicon (or the
  terminal runs under Rosetta; tell the user).
- Xcode Command Line Tools missing: ask the user to run
  `xcode-select --install` and finish the installer window (it needs a click).
- Rust missing or too old: ask the user, then install it from
  <https://rustup.rs> (user-level, no sudo) or run `rustup update`.

### Step 2: get the source and install

```sh
git clone https://github.com/majiayu000/ingot.git
cd ingot
scripts/install.sh --dry-run    # checks prerequisites, changes nothing
scripts/install.sh              # builds and copies ingot to ~/.local/bin
```

If the script reports that `~/.local/bin` is not on PATH, ask the user whether
to add it, then run `scripts/install.sh --yes --no-build` (it appends one
`export PATH=...` line to `~/.zshrc`). In the current shell, use
`~/.local/bin/ingot` or `export PATH="$HOME/.local/bin:$PATH"`.

Verify:

```sh
ingot --version
ingot models
```

### Step 3: choose a model with the user

Read `ingot models`. It prints the "Metal working set" (GPU memory available
on this Mac) and, per model, the download size and what it needs here. Main
models are listed best first. Recommend the first one that does not say "too
large for this Mac" or "SSD expert streaming" and whose download fits on disk.
The `ingot` menu makes the same choice, so a user at a terminal can just press
Enter.

Confirm the choice and the download size with the user, then download:

```sh
ingot pull MODEL
```

`pull` resumes if interrupted and verifies SHA-256. Check the `Model directory:`
line in `ingot models` before downloading. `INGOT_MODELS` overrides the Mac
app’s model-folder setting; the fallback is `~/.cache/ingot/models`. If you
set `INGOT_MODELS` for another disk, use it on later runs too (`ingot service
install` records it). An existing model in that folder may be reused.

### Step 4: configure what the user wants

Chat in the terminal (interactive; let the user drive it):

```sh
ingot run MODEL
```

Local server with web chat at `http://127.0.0.1:8080/`:

```sh
ingot serve                       # every downloaded model, loaded on demand
```

Background service (ask first; starts at login):

```sh
ingot service install --dry-run   # show what it would do
ingot service install
ingot service status
```

Check the server answers (no model load needed):

```sh
curl -s http://127.0.0.1:8080/v1/models
```

Client settings to give the user:

- Open WebUI, Cursor, Continue and other OpenAI-compatible clients: base URL
  `http://127.0.0.1:8080/v1`, any API key, model name from `/v1/models`. Open
  WebUI in Docker: `http://host.docker.internal:8080/v1`.
- Claude Code: the server needs a long context (`ingot serve --context 65536`
  or `ingot service install --context 65536`), then:

  ```sh
  ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local \
    ANTHROPIC_MODEL=MODEL CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
  ```

  Do not write these variables into the user's shell startup files unless they
  ask; otherwise their normal Claude Code would stop using the real API.

Other devices on the local network: `ingot serve --host 0.0.0.0 --api-key KEY`
(or `INGOT_API_KEY=KEY`); without a key the server refuses a non-loopback
host unless `--insecure` is given. Get the user's consent first and tell them
the key. Never expose it to the internet.

### Step 5: report back

Tell the user what was installed and where (`~/.local/bin/ingot`), which
model was downloaded and its size, whether the service is installed, which
URLs to use, and any change made to `~/.zshrc`. When asked to uninstall, undo
only changes made by this setup (service, CLI and shell startup line). Leave
models in place by default. The model folder may also hold pre-existing weights
and unrelated files. Never delete the whole folder. If the user wants to free
space, identify the exact files this setup added, show their paths and ask
which to remove. Leave reused files and files of uncertain origin alone.
