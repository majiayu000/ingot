"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/web/monitor.js"), "utf8");

function node() {
  return {
    children: [], style: {}, textContent: "",
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    insertRow() { const row = node(); this.append(row); return row; },
    insertCell() { return this.insertRow(); },
  };
}

function page(allowPrompt = false) {
  const byId = { cards: node(), recent: node() };
  const listeners = new Map(), timers = new Map(), requests = [];
  let nextTimer = 0;
  const document = {
    body: { dataset: { view: "chat" } }, hidden: false, createElement: node,
    addEventListener(name, cb) { listeners.set(name, cb); },
  };
  vm.runInNewContext(source, {
    document,
    window: { addEventListener(name, cb) { listeners.set(name, cb); } },
    $: (id) => byId[id], titles: {},
    setTimeout(cb) { const id = ++nextTimer; timers.set(id, cb); return id; },
    clearTimeout(id) { timers.delete(id); },
    api(url, options, ask = true) {
      assert.equal(url, "/v1/status");
      if (!allowPrompt) assert.equal(ask, false);
      return new Promise((resolve, reject) => requests.push({ resolve, reject, ask }));
    },
  });
  function show(view) {
    document.body.dataset.view = view;
    listeners.get("ingot-view")({ detail: view });
  }
  function visible(on) {
    document.hidden = !on;
    listeners.get("visibilitychange")();
  }
  function status(model) {
    return {
      model, active: null, queued: 0, context: 1024, uptime_seconds: 1,
      memory: { metal_allocated_bytes: 0, metal_peak_bytes: 0, recommended_working_set_bytes: 0 },
      totals: { requests: 0, prompt_tokens: 0, reused_tokens: 0, completion_tokens: 0 },
      sessions: { kept: 0, capacity: 1 }, recent: [],
    };
  }
  function respond(index, model) {
    requests[index].resolve({ ok: true, json: async () => status(model) });
  }
  function model() { return byId.cards.children[0]?.children[1]?.textContent; }
  function tick() {
    assert.equal(timers.size, 1);
    const [id, cb] = timers.entries().next().value;
    timers.delete(id);
    cb();
  }
  return { byId, show, visible, respond, status, model, requests, timers, tick };
}

const settle = () => new Promise(setImmediate);

for (const older of ["success", "error", "late body"]) {
  test("an obsolete monitor " + older + " cannot replace new status or start another timer", async () => {
    const p = page();
    p.show("monitor");
    let releaseBody;
    if (older === "late body") {
      p.requests[0].resolve({ ok: true, json: () => new Promise(resolve => { releaseBody = resolve; }) });
      await settle();
      assert.equal(typeof releaseBody, "function");
    }
    p.show("chat");
    p.show("monitor");
    assert.equal(p.requests.length, 2);
    p.respond(1, "newly loaded");
    await settle();
    assert.equal(p.model(), "newly loaded");
    assert.equal(p.timers.size, 1);
    if (older === "success") p.respond(0, "previously loaded");
    else if (older === "error") p.requests[0].reject(new Error("old request failed"));
    else releaseBody(p.status("previously loaded"));
    await settle();
    assert.equal(p.model(), "newly loaded");
    assert.equal(p.timers.size, 1);
    p.tick();
    assert.equal(p.requests.length, 3);
  });
}

test("hiding Monitor cancels pending rendering and refresh scheduling until visible again", async () => {
  const p = page();
  p.show("monitor");
  p.respond(0, "last observed");
  await settle();
  p.tick();
  assert.equal(p.requests.length, 2);
  p.visible(false);
  p.respond(1, "obsolete hidden update");
  await settle();
  assert.equal(p.model(), "last observed");
  assert.equal(p.timers.size, 0);
  p.visible(true);
  assert.equal(p.requests.length, 3);
  p.respond(2, "current");
  await settle();
  assert.equal(p.model(), "current");
  assert.equal(p.timers.size, 1);
  p.visible(false);
  assert.equal(p.timers.size, 0, "a scheduled refresh must not run while hidden");
});

test("the current poll's error is visible and can recover on the next refresh", async () => {
  const p = page();
  p.show("monitor");
  p.requests[0].reject(new Error("fixture unavailable"));
  await settle();
  assert.equal(p.model(), "Server unreachable");
  assert.equal(p.timers.size, 1);
  p.tick();
  p.respond(1, "recovered");
  await settle();
  assert.equal(p.model(), "recovered");
  assert.equal(p.timers.size, 1);
});

test("a Monitor key retry renders its own response without another status fetch", async () => {
  const p = page(true);
  p.show("monitor");
  assert.equal(p.requests[0].ask, false);
  p.requests[0].resolve({ status: 401 });
  await settle();
  const clicked = p.byId.recent.children[0].onclick();
  assert.equal(p.requests[1].ask, true);
  p.respond(1, "available");
  await clicked;
  assert.equal(p.model(), "available");
  assert.equal(p.requests.length, 2);
  assert.equal(p.timers.size, 1);
});

test("a failed Monitor key retry clears the obsolete prompt and resumes polling", async () => {
  const p = page(true);
  p.show("monitor");
  p.requests[0].resolve({ status: 401 });
  await settle();
  const clicked = p.byId.recent.children[0].onclick();
  p.requests[1].reject(new Error("fixture disconnected"));
  await clicked;
  assert.equal(p.model(), "Server unreachable");
  assert.equal(p.byId.recent.children.length, 0);
  p.tick();
  assert.equal(p.requests[2].ask, false);
  p.respond(2, "back online");
  await settle();
  assert.equal(p.model(), "back online");
});

test("an error and cancellation show their totals without claiming no requests", async () => {
  const p = page(), status = p.status("fixture");
  Object.assign(status.totals, { requests: 2, outcomes: { error: 1, cancelled: 1 } });
  p.show("monitor");
  p.requests[0].resolve({ ok: true, json: async () => status });
  await settle();
  const [last, , totals] = p.byId.cards.children.slice(3);
  assert.equal(last.children[2].textContent, "no speeds recorded");
  assert.equal(totals.children[1].textContent, "2 requests");
  assert.match(totals.children[2].textContent, /1 failed, 1 cancelled/);
  assert.match(p.byId.recent.children[0].textContent, /^No request speeds recorded/);
});

test("the latest measured speed is not labeled as the last request after a failure", async () => {
  const p = page(), status = p.status("fixture");
  Object.assign(status.totals, { requests: 2, outcomes: { stop: 1, error: 1 } });
  status.recent.push({ model: "fixture", finished: 1, prompt_tokens: 5, reused_tokens: 0,
    completion_tokens: 2, prefill_tokens_per_second: 10, decode_tokens_per_second: 4,
    finish: "stop", mtp: false });
  p.show("monitor");
  p.requests[0].resolve({ ok: true, json: async () => status });
  await settle();
  const [last, , totals] = p.byId.cards.children.slice(3);
  assert.equal(last.children[0].textContent, "Last measured request");
  assert.equal(last.children[1].textContent, "4.0 tok/s");
  assert.match(totals.children[2].textContent, /1 failed/);
  assert.equal(p.byId.recent.children[1].children.length, 2);
});

test("a fresh server still has no requests or failure summary", async () => {
  const p = page();
  p.show("monitor");
  p.respond(0, "fixture");
  await settle();
  assert.equal(p.byId.cards.children[3].children[2].textContent, "no requests yet");
  assert.match(p.byId.recent.children[0].textContent, /^No requests yet/);
  assert.doesNotMatch(p.byId.cards.children[5].children[2].textContent, /failed|cancelled/);
});
