"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

function page() {
  const pending = new Map();
  const { byId, run } = chatPage({ globals: {
    fetch(path) {
      return new Promise(resolve => { pending.set(path, resolve); });
    },
  } });
  run('catalog = { models: [] }; tab = "discover"; document.body.dataset.view = "models"; renderLibrary();');
  function labels(node, out = []) {
    if (node.textContent) out.push(node.textContent);
    for (const child of node.children) labels(child, out);
    return out;
  }
  function respond(path, body, ok = true) {
    pending.get(path)({ ok, status: ok ? 200 : 500, json: async () => body });
  }
  return {
    search: term => run(`search(${JSON.stringify(term)})`),
    files: id => run(`openRepository(${JSON.stringify(id)})`),
    result: (term, id) => respond("/api/search?q=" + term, { results: [{ id, supported: true }] }),
    error: path => respond(path, { error: "fixture error" }, false),
    labels: () => labels(byId("library")),
  };
}

for (const ok of [true, false]) {
  test("an older Discover " + (ok ? "response" : "error") + " cannot replace a newer search", async () => {
    const p = page();
    const first = p.search("a"), second = p.search("b");
    p.result("b", "fixture/new");
    await second;
    if (ok) p.result("a", "fixture/old");
    else p.error("/api/search?q=a");
    await first;
    assert.ok(p.labels().includes("fixture/new"));
    assert.ok(!p.labels().includes("fixture/old"));
    assert.ok(!p.labels().includes("Search failed: fixture error"));
  });
}

test("search keeps only the newest pending state and reports its own error", async () => {
  const p = page();
  const previous = p.search("c");
  p.result("c", "fixture/previous");
  await previous;
  const first = p.search("a"), second = p.search("b");
  assert.ok(!p.labels().includes("fixture/previous"));
  p.result("a", "fixture/old");
  await first;
  assert.ok(p.labels().includes("Searching…"));
  assert.ok(!p.labels().includes("fixture/old"));
  p.error("/api/search?q=b");
  await second;
  assert.ok(p.labels().includes("Search failed: fixture error"));
  assert.ok(!p.labels().includes("Searching…"));
});

test("a previous search's file-list error does not appear on new results", async () => {
  const p = page();
  const first = p.search("a");
  p.result("a", "fixture/old");
  await first;
  const files = p.files("fixture/old");
  const second = p.search("b");
  p.result("b", "fixture/new");
  await second;
  p.error("/api/search/files?repo=fixture%2Fold");
  await files;
  assert.ok(!p.labels().includes("fixture/old: fixture error"));
  assert.ok(p.labels().includes("fixture/new"));
});
