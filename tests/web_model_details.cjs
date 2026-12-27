"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

function find(root, label) {
  if (root.textContent === label) return root;
  for (const child of root.children) {
    const match = find(child, label);
    if (match) return match;
  }
}

function page() {
  const pending = new Map();
  const { byId, run } = chatPage({ globals: {
    Node: class {},
    Event,
    fetch(path) {
      return new Promise((resolve) => { pending.set(path, resolve); });
    },
  } });
  run(`
    catalog = { mac: { device: "Fixture", memory_gib: 16, free_bytes: 0 },
      models: ["Alpha", "Beta"].map(title => ({
        name: title.toLowerCase(), title, present: true, fit: "unknown",
      })) };
    renderLibrary();
  `);
  byId("model").dispatchEvent = () => {};
  const library = byId("library"), detail = byId("detail");
  const first = find(library, "Alpha").onclick();
  find(detail, "‹ Models").onclick();
  const last = find(library, "Beta").onclick();
  function respond(name, ok) {
    const path = "/api/model?name=" + name.toLowerCase();
    pending.get(path)({ ok, json: async () => ok
      ? { name: name.toLowerCase(), title: name, present: true, files: [] }
      : { error: name + " failed" } });
  }
  return { first, last, respond, detail, byId };
}

for (const ok of [true, false]) {
  test("an older model detail " + (ok ? "response" : "error") + " cannot replace the latest selection", async () => {
    const { first, last, respond, detail, byId } = page();
    respond("Beta", true);
    await last;
    respond("Alpha", ok);
    await first;
    assert.ok(find(detail, "Beta"), "keep the selected model's details");
    assert.ok(!find(detail, "Alpha failed"), "do not append errors from older selections");
    find(detail, "Chat").onclick();
    assert.equal(byId("model").value, "beta");
  });
}

test("the selected model's own error still appears", async () => {
  const { first, last, respond, detail } = page();
  respond("Beta", false);
  await last;
  respond("Alpha", true);
  await first;
  assert.ok(find(detail, "Beta failed"));
  assert.ok(!find(detail, "Chat"));
});
