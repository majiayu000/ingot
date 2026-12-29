"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const source = fs.readFileSync(path.join(__dirname, "../src/web/shell.js"), "utf8");
const settle = () => new Promise(setImmediate);
const pending = () => new Promise(() => {});

function page() {
  const elements = new Map(), listeners = new Map(), timers = new Map(), polls = [], catalogs = [];
  const node = () => ({ dataset: {}, focus() {}, classList: { toggle() {} } });
  const $ = (id) => {
    if (!elements.has(id)) elements.set(id, node());
    return elements.get(id);
  };
  const document = {
    body: node(), documentElement: node(), hidden: false, querySelectorAll: () => [],
    addEventListener: (name, cb) => listeners.set(name, cb),
  };
  let timer = 0;
  vm.runInNewContext(source, {
    document, $, titles: { current: "Current" }, catalog: null,
    load: (_, d) => d, save() {}, readChats: pending, loadModels: pending, go() {}, native: () => false,
    api: () => new Promise((resolve, reject) => polls.push({ resolve, reject })),
    catalogReady: () => new Promise(resolve => catalogs.push(resolve)),
    setTimeout(cb) { timers.set(++timer, cb); return timer; }, clearTimeout(id) { timers.delete(id); },
  });
  const visible = (on) => { document.hidden = !on; listeners.get("visibilitychange")(); };
  const status = (model) => ({ model, active: true, memory: {} });
  const ok = (model) => ({ ok: true, json: async () => status(model) });
  return { $, polls, catalogs, timers, visible, status, ok };
}

for (const stale of ["401", "error", "body", "catalog"]) {
  test("an older sidebar poll cannot overwrite the current status after " + stale, async () => {
    const p = page();
    let body;
    if (stale === "body") {
      p.polls[0].resolve({ ok: true, json: () => new Promise(resolve => { body = resolve; }) });
      await settle();
    } else if (stale === "catalog") {
      p.polls[0].resolve(p.ok("old-model"));
      await settle();
    }
    p.visible(false);
    p.visible(true);
    assert.equal(p.polls.length, 2);
    p.polls[1].resolve(p.ok("current"));
    await settle();
    if (stale === "401") p.polls[0].resolve({ status: 401 });
    else if (stale === "error") p.polls[0].reject(new Error("older failure"));
    else if (stale === "body") body(p.status(null));
    else p.catalogs[0]();
    await settle();
    assert.equal(p.$("engine-model").textContent, "Current");
    assert.equal(p.$("engine-state").textContent, "Generating");
    assert.equal(p.$("offline").hidden, true);
    assert.equal(p.timers.size, 1);
    p.visible(false);
    assert.equal(p.timers.size, 0);
  });
}
