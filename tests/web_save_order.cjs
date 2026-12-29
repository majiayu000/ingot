"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

const settled = () => new Promise(setImmediate);

// Fire the page's debounced save without a wall-clock delay. Hold each PUT
// until the test lets it finish, like a slow disk or connection.
function page() {
  const { byId, run } = chatPage();
  const writes = [];
  let timer, disk;
  const globals = run("globalThis");
  globals.setTimeout = (callback) => { timer = callback; };
  globals.fetch = (path, { method, body }) => {
    assert.equal(path, "/api/chats");
    assert.equal(method, "PUT");
    const chats = JSON.parse(body);
    return new Promise((resolve, reject) => writes.push({
      chats, fail: reject, finish() { disk = chats; resolve({ ok: true }); },
    }));
  };
  run('current = newChat(); current.title = "Test"; current.messages = [{ role: "user", content: "Example" }]; chats = [current]; show();');
  return { byId, writes, disk: () => disk, flush() { timer(); } };
}

test("a slow save cannot restore a chat deleted by a later save in the same page", async () => {
  const p = page();
  p.byId("star").onclick();
  p.flush();
  await settled();
  const first = p.writes[0];
  const del = p.byId("chats").children[0].lastElementChild;
  del.onclick({ stopPropagation() {} });
  p.flush();
  await settled();
  // Accept any overlapping PUT before the stalled one. On an unordered
  // client this leaves the old, starred conversation on disk.
  const started = p.writes.length;
  for (const write of p.writes.slice(1)) write.finish();
  first.finish();
  await settled();
  // A serialized client starts the queued deletion only after the first PUT.
  for (const write of p.writes.slice(started)) write.finish();
  await settled();
  assert.deepEqual(p.disk(), []);
});

test("new saves wait, coalesce, and still run after a rejected PUT", async () => {
  const p = page();
  const select = p.byId("chats").children[0];
  for (const control of [select, p.byId("star"), p.byId("star")]) {
    control.onclick();
    p.flush();
    await settled();
  }
  assert.equal(p.writes.length, 1);
  p.writes[0].fail(new Error("offline"));
  await settled();
  assert.equal(p.writes.length, 2);
  assert.equal(p.writes[1].chats[0].starred, false);
  p.writes[1].finish();
  await settled();
  p.byId("star").onclick();
  p.flush();
  await settled();
  assert.equal(p.writes.length, 3);
  assert.equal(p.writes[2].chats[0].starred, true);
  p.writes[2].finish();
  await settled();
});

test("a confirmed legacy import is not repeated after deleting the last chat", async () => {
  const key = "ingot.chat.v1.chats";
  const old = [{ id: "old", title: "Imported", system: "", messages: [], updated: 1 }];
  const values = new Map([[key, JSON.stringify(old)]]);
  let disk = [], allowWrite = false;
  async function open() {
    const p = chatPage();
    const globals = p.run("globalThis");
    globals.localStorage = {
      getItem: (key) => values.get(key) ?? null,
      setItem: (key, value) => values.set(key, value),
    };
    globals.fetch = async (path, options) => {
      assert.equal(path, "/api/chats");
      if (options.method !== "PUT") return { ok: true, json: async () => structuredClone(disk) };
      if (!allowWrite) return { ok: false, status: 503 };
      disk = JSON.parse(options.body);
      return { ok: true };
    };
    await p.run("readChats()");
    return p;
  }
  let p = await open();
  assert.equal(p.run("chats[0].id"), "old");
  await p.run("writeChats()"); // The first import fails; allow a retry on reload.
  allowWrite = true;
  p = await open();
  assert.equal(p.run("chats[0].id"), "old");
  await p.run("writeChats()");
  assert.deepEqual(disk, old);
  p.run("renderChats()");
  p.byId("chats").children[0].lastElementChild.onclick({ stopPropagation() {} });
  await p.run("writeChats()");
  assert.deepEqual(disk, []);
  p = await open();
  assert.equal(p.run("chats.length"), 0);
});
