"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/web/settings.js"), "utf8");

function element(tag, className = "", textContent = "") {
  return {
    tag, className, textContent, children: [], attrs: {}, disabled: false, value: "",
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    setAttribute(name, value) { this.attrs[name] = value; },
    matches(selector) {
      assert.equal(selector, "select, input, .switch");
      return ["select", "input"].includes(tag) || className === "switch";
    },
  };
}
const button = (label, onclick, kind = "") => Object.assign(element("button", kind, label), { onclick });
const settle = () => new Promise(setImmediate);

function page(overrides = {}) {
  const preferences = element("div");
  const settings = { default_model: "saved-model", models_dir: "/fixture/models", context: 4096,
    keep_alive: "10m", port: 11435, check_updates: false, ...overrides };
  const calls = [], writes = [];
  let listener, denySettings = false, failModels = false, failCatalog = false, finishUpdate;
  const context = {
    window: { addEventListener(name, cb) { assert.equal(name, "ingot-view"); listener = cb; } },
    document: { body: { classList: { contains() { return false; } } } },
    location: { origin: "http://127.0.0.1:8080" },
    $(id) { assert.equal(id, "preferences"); return preferences; },
    element, button, Option: function(textContent, value) { Object.assign(this, { textContent, value, children: [] }); },
    load: (key, fallback) => fallback, titles: {}, chats: [],
    catalog: settings.models_dir ? { directory: settings.models_dir } : null,
    async catalogReady() {
      calls.push("/api/catalog");
      if (failCatalog) throw new Error("fixture catalog unavailable");
      context.catalog = { directory: "/fixture/default" };
    },
    native() { return false; },
    async json(url, options) {
      calls.push(url);
      if (url === "/api/settings") {
        if (denySettings) throw new Error("available only on this Mac");
        if (options?.method === "PUT") {
          const values = JSON.parse(options.body);
          writes.push(values);
          Object.assign(settings, values);
        }
        return { ...settings };
      }
      if (url === "/v1/models") {
        if (failModels) throw new Error("fixture model list unavailable");
        return { data: [{ id: "saved-model" }, { id: "other-model" }] };
      }
      if (url === "/api/update") return new Promise(resolve => { finishUpdate = resolve; });
      throw new Error("unexpected request: " + url);
    },
  };
  vm.runInNewContext(source, context);
  function nodes(node = preferences) {
    return [node, ...node.children.flatMap(child => nodes(child))];
  }
  return {
    calls, writes, settings, context,
    async show(view = "settings") { listener({ detail: view }); await settle(); },
    deny() { denySettings = true; },
    setModelError(on) { failModels = on; },
    setCatalogError(on) { failCatalog = on; },
    finishUpdate() { finishUpdate({ available: false, current: "1.0.0" }); },
    control(label) { return nodes().find(n => n.attrs?.["aria-label"] === label); },
    text() { return nodes().map(n => n.textContent).join("\n"); },
  };
}

test("model list failure leaves settings editable, retains the saved model, and recovers", async () => {
  const p = page();
  p.setModelError(true);
  await p.show();
  assert.deepEqual(p.calls, ["/api/settings", "/v1/models"]);
  assert.match(p.text(), /Could not list models: fixture model list unavailable/);
  assert.doesNotMatch(p.text(), /Settings are available only on this Mac/);
  assert.match(p.text(), /Model folder/);
  const model = p.control("Default model");
  assert.ok(model.disabled);
  assert.equal(model.value, "saved-model");
  assert.deepEqual(model.children.map(n => n.value), ["", "saved-model"]);
  const context = p.control("Context length");
  assert.equal(context.disabled, false);
  context.value = "8192";
  await context.onchange();
  assert.deepEqual(p.writes, [{ context: 8192 }]);
  assert.equal(p.settings.default_model, "saved-model");
  assert.ok(p.control("Default model").disabled);
  assert.match(p.text(), /Could not list models/);
  p.setModelError(false);
  await p.show();
  const recovered = p.control("Default model");
  assert.equal(recovered.disabled, false);
  assert.equal(recovered.value, "saved-model");
  assert.deepEqual(recovered.children.map(n => n.value), ["", "saved-model", "other-model"]);
  assert.doesNotMatch(p.text(), /Could not list models/);
  assert.deepEqual(p.calls, ["/api/settings", "/v1/models", "/api/settings", "/api/settings", "/v1/models"]);
});

test("a missing catalog and model list still allow choosing a model folder", async () => {
  const p = page({ default_model: "", models_dir: "" });
  p.setCatalogError(true);
  p.setModelError(true);
  await p.show();
  assert.deepEqual(p.calls, ["/api/settings", "/api/catalog", "/v1/models"]);
  assert.match(p.text(), /Model folder/);
  const model = p.control("Default model");
  assert.equal(model.disabled, true);
  assert.equal(model.value, "");
  assert.deepEqual(model.children.map(n => n.value), [""]);
  assert.deepEqual(p.writes, []);
});

test("a failed model list does not start an update check", async () => {
  const p = page({ check_updates: true });
  p.setModelError(true);
  await p.show();
  assert.deepEqual(p.calls, ["/api/settings", "/v1/models"]);
  assert.ok(p.control("Context length"));
  assert.match(p.text(), /Could not list models/);
});

test("settings permission denial remains a barrier to controls and later requests", async () => {
  const p = page();
  p.deny();
  await p.show();
  assert.deepEqual(p.calls, ["/api/settings"]);
  assert.match(p.text(), /Settings are available only on this Mac/);
  assert.equal(p.control("Context length"), undefined);
  assert.equal(p.control("Default model"), undefined);
});

test("a pending update check cannot restore settings after settings access is denied", async () => {
  const p = page({ check_updates: true });
  await p.show();
  assert.ok(p.control("Context length"));
  assert.deepEqual(p.calls, ["/api/settings", "/v1/models", "/api/update"]);
  p.deny();
  await p.show();
  assert.match(p.text(), /Settings are available only on this Mac/);
  p.finishUpdate();
  await settle();
  assert.equal(p.control("Context length"), undefined);
  assert.match(p.text(), /Settings are available only on this Mac/);
  assert.deepEqual(p.calls, ["/api/settings", "/v1/models", "/api/update", "/api/settings"]);
});

async function connect(current, ids, nativeApp = false) {
  const p = page(), root = element("div"), commands = [];
  Object.assign(p.context, {
    $(id) {
      if (id === "model") return { value: current };
      assert.equal(id, "connect");
      return root;
    },
    field(_label, control) { return control; },
    native(message) { if (nativeApp) commands.push({ ...message }); return nativeApp; },
    copy(command) { commands.push(command); },
    async json(url) {
      if (url === "/v1/models") return { data: ids.map(id => ({ id })) };
      assert.equal(url, "/api/apps");
      return { apps: [{ name: "Fixture", id: "fixture", installed: true, launch: true },
        { name: "Manual", launch: false, steps: "fixture directions" }] };
    },
  });
  await p.show("connect");
  function nodes(node) { return [node, ...node.children.flatMap(nodes)]; }
  const all = nodes(root);
  return { picker: all.find(n => n.tag === "select"), commands,
    launch: all.find(n => n.textContent === "Launch"), steps: all.find(n => n.textContent === "Show steps"),
    text: all.map(n => n.textContent).join("\n") };
}

test("Connect falls back to a listed model when the chat picker is empty or stale", async () => {
  for (const current of ["", "removed", "second"]) {
    const p = await connect(current, ["first", "second"], current === "removed");
    const expected = current === "second" ? "second" : "first";
    assert.equal(p.picker.value, expected);
    assert.equal(p.launch.disabled, false);
    p.launch.onclick({ target: p.launch });
    assert.deepEqual(p.commands, current === "removed"
      ? [{ action: "terminal", tool: "fixture", model: expected }]
      : ["ingot launch fixture --model " + expected]);
  }
});

test("Connect with no models leaves manual setup available without offering an empty launch", async () => {
  const p = await connect("removed", []);
  assert.equal(p.picker.disabled, true);
  assert.equal(p.launch.disabled, true);
  assert.equal(p.steps.disabled, false);
  assert.match(p.text, /Download a model/);
  assert.doesNotMatch(p.text, /\bReady\b/);
});
