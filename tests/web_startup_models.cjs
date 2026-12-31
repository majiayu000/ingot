"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

async function boot(catalog, models) {
  const calls = [];
  const page = chatPage({ globals: {
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch(path, options) {
      calls.push([path, options]);
      if (path === "/api/chats") return Promise.resolve(Response.json([]));
      if (path === "/api/catalog") return Promise.resolve(catalog);
      if (path === "/v1/models") return Promise.resolve(models);
      return new Promise(() => {});
    },
  } });
  const select = page.byId("model");
  select.value = "";
  select.replaceChildren = function (...options) {
    this.children = options;
    this.value = options.length ? options[0].value : "";
  };
  await new Promise(setImmediate);
  return { ...page, select, calls };
}

const unavailable = () => Response.json({ error: "managing models needs ingot serve without a MODEL argument" }, { status: 400 });
const listed = () => Response.json({ data: [{ id: "fixture-model" }] });

test("fixed-model chat starts and sends even when its management catalog is unavailable", async () => {
  const { byId, select, calls } = await boot(unavailable(), listed());
  assert.equal(select.value, "fixture-model");
  assert.equal(select.children[0].text, "fixture-model");
  assert.equal(byId("status").textContent || "", "");
  byId("input").value = "hello";
  byId("send").onclick();
  const request = calls.find(([path]) => path === "/v1/chat/completions");
  assert.equal(JSON.parse(request[1].body).model, "fixture-model");
});

test("startup keeps catalog titles when available", async () => {
  const catalog = Response.json({ models: [{ name: "fixture-model", title: "Friendly title" }] });
  const { select } = await boot(catalog, listed());
  assert.equal(select.children[0].text, "Friendly title");
});

test("a real model-list failure still reports its own status", async () => {
  const { select, byId } = await boot(unavailable(), Response.json({}, { status: 503 }));
  assert.equal(select.value, "");
  assert.match(byId("status").textContent, /Cannot list models \(HTTP 503\)/);
});

test("a successful empty model list still opens the models view", async () => {
  const { select, run } = await boot(unavailable(), Response.json({ data: [] }));
  assert.equal(select.value, "");
  assert.equal(run("document.body.dataset.view"), "models");
});
