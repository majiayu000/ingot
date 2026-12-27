"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");
const settle = () => new Promise(setImmediate);

function page(initial = ["First", "Second"]) {
  let disk = [...initial];
  const gets = [], writes = [];
  const { byId } = chatPage({ globals: {
    fetch(path, options = {}) {
      // Every other API route is an inert stub, no live server exists.
      if (path !== "/api/settings") return new Promise(() => {});
      const reply = (list) => ({ ok: true, json: async () => ({ prompts: [...list] }) });
      if (options.method === "PUT") {
        const list = JSON.parse(options.body).prompts;
        return new Promise((resolve, reject) => writes.push({
          list, finish() { disk = [...list]; resolve(reply(disk)); },
          fail() { reject(new Error("fixture write failed")); },
          loseResponse() { disk = [...list]; reject(new Error("fixture response lost")); },
        }));
      }
      return new Promise((resolve, reject) => gets.push({
        finish() { resolve(reply(disk)); },
        fail() { reject(new Error("fixture read failed")); },
      }));
    },
  } });
  byId("prompts").hidden = true;
  byId("input").value = "New";
  function items() { return byId("prompts").children; }
  function deletes() { return items().filter((i) => i.className === "prompt").map((row) => row.lastElementChild); }
  function add() { return items().find((i) => i.textContent === "Save current text as a prompt"); }
  function reload() { return items().find((i) => i.textContent === "Reload prompts"); }
  function toggle() { return byId("prompts-toggle").onclick({ stopPropagation() {} }); }
  function click(node) {
    let stopped = false;
    if (!node.disabled) node.onclick({ stopPropagation() { stopped = true; } });
    return stopped;
  }
  async function open() { const pending = toggle(); gets.at(-1).finish(); await pending; }
  return { byId, gets, writes, disk: () => disk, items, deletes, add, reload, toggle, click, open };
}

test("only one whole-list edit may be in flight; the next edit uses the confirmed list", async () => {
  const p = page();
  await p.open();
  const stopped = p.click(p.deletes()[0]);
  await settle();
  assert.deepEqual(p.writes[0].list, ["Second"]);
  const addDisabled = p.add().disabled;
  const removesDisabled = p.deletes().every(b => b.disabled);
  p.click(p.deletes()[1]);
  p.click(p.add());
  await settle();
  // Deliver all writes in order: buggy overlapping requests resurrect
  // First and Second when the stale add finally replaces the array.
  for (const w of p.writes) w.finish();
  await settle();
  assert.deepEqual(p.disk(), ["Second"], JSON.stringify(p.writes.map(w => w.list)));
  assert.equal(p.writes.length, 1);
  assert.ok(addDisabled, "cannot add against unconfirmed old list");
  assert.ok(removesDisabled, "cannot remove against unconfirmed old list");
  assert.ok(stopped, "rendered replacement must not close the popup via the outside click handler");
  assert.equal(p.deletes().length, 1);
  p.click(p.add());
  await settle();
  assert.deepEqual(p.writes[1].list, ["Second", "New"]);
  p.writes[1].finish();
  await settle();
  assert.deepEqual(p.disk(), ["Second", "New"]);
});

test("a failed initial load is not an empty prompt library", async () => {
  const p = page();
  const opening = p.toggle();
  p.gets[0].fail();
  await opening;
  const disabled = p.add().disabled;
  p.click(p.add());
  await settle();
  for (const w of p.writes) w.finish();
  await settle();
  assert.deepEqual(p.disk(), ["First", "Second"], "an unreadable library must never be replaced by a new preset");
  assert.ok(disabled);
  assert.equal(p.deletes().length, 0);
  assert.ok(p.items().some(i => /Could not load prompts/.test(i.textContent)));
  assert.ok(p.click(p.reload()), "reloading must not close the popup");
  p.gets[1].finish();
  await settle();
  assert.equal(p.deletes().length, 2);
  p.click(p.add());
  await settle();
  assert.deepEqual(p.writes[0].list, ["First", "Second", "New"]);
  p.writes[0].finish();
  await settle();
  assert.deepEqual(p.disk(), ["First", "Second", "New"]);
});

for (const failure of ["fail", "loseResponse"]) {
  test("a " + failure + " write needs readback before another edit", async () => {
    const p = page();
    await p.open();
    p.click(p.deletes()[0]);
    await settle();
    p.writes[0][failure]();
    await settle();
    assert.ok(p.add().disabled, "do not replace an uncertain list");
    assert.equal(p.deletes().length, 0);
    assert.ok(p.items().some(i => /Reload before editing again/.test(i.textContent)));
    p.click(p.reload());
    p.gets[1].finish();
    await settle();
    p.click(p.add());
    await settle();
    const expected = failure === "fail" ? ["First", "Second", "New"] : ["Second", "New"];
    assert.deepEqual(p.writes[1].list, expected);
    p.writes[1].finish();
    await settle();
    assert.deepEqual(p.disk(), expected);
  });
}

test("closing and reopening while loading shares one read", async () => {
  const p = page();
  const first = p.toggle();
  p.toggle(); // close immediately
  const second = p.toggle();
  assert.equal(p.gets.length, 1);
  p.gets[0].finish();
  await first;
  await second;
  assert.equal(p.byId("prompts").hidden, false);
  assert.equal(p.deletes().length, 2);
});
