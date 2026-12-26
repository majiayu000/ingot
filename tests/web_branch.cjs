"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const { createContext, runInContext } = require("node:vm");

function node() {
  return {
    children: [], style: {}, dataset: {}, value: "",
    addEventListener() {}, focus() {}, setAttribute() {}, querySelectorAll: () => [],
    classList: { add() {}, remove() {}, toggle() {} },
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
    get lastElementChild() { return this.children.at(-1); },
  };
}

// Run the web chat scripts with an in-memory page and capture the request made
// by Send. No model, server, browser storage or network connection is needed.
function page(question) {
  const ids = new Map(), requests = [];
  const byId = (id) => {
    if (!ids.has(id)) ids.set(id, node());
    return ids.get(id);
  };
  const context = createContext({
    document: {
      body: node(), documentElement: node(), getElementById: byId, createElement: node,
      addEventListener() {}, querySelector: node, querySelectorAll: () => [],
    },
    window: { dispatchEvent() {} }, CustomEvent: class {}, Option: class {},
    localStorage: { getItem: () => null, setItem() {} },
    setTimeout() {}, clearTimeout() {}, performance, structuredClone, AbortController,
    fetch(path, options) {
      if (path === "/v1/chat/completions") requests.push(JSON.parse(options.body));
      return new Promise(() => {});
    },
    question,
  });
  for (const file of ["markdown.js", "chat.js", "shell.js"]) {
    runInContext(readFileSync(join(__dirname, "../src/web", file), "utf8"), context, { filename: file });
  }
  byId("model").value = "fixture";
  runInContext(`
    current = newChat(); current.messages = [question]; chats = [current];
    attachments = ["data:image/png;base64,unrelated"]; documents = [{name: "draft.txt", text: "unrelated"}];
    renderAttachments();
    render();
  `, context);
  const actions = byId("log").lastElementChild.lastElementChild;
  actions.children.find((button) => button.textContent === "Branch").onclick();
  return { byId, requests };
}

test("branching a question restores its attachments and sends only those left in the branch", () => {
  const images = ["data:image/png;base64,AA==", "data:image/png;base64,AQ=="];
  const files = [{ name: "note.txt", text: "synthetic note" }];
  const question = { role: "user", content: "Use these inputs", images, files };
  const { byId, requests } = page(question);
  assert.equal(byId("input").value, question.content);
  const chips = byId("attachments");
  assert.equal(chips.children.length, 3);
  chips.children[0].lastElementChild.onclick(); // Remove one image from the new draft.
  byId("send").onclick();
  assert.deepEqual(requests[0].messages, [{ role: "user", content: [
    { type: "image_url", image_url: { url: "data:image/png;base64,AQ==" } },
    { type: "text", text: '<file name="note.txt">\nsynthetic note\n</file>\n\nUse these inputs' },
  ] }]);
  assert.equal(question.images.length, 2); // The original chat is unchanged.
});

test("a text-only question replaces unrelated attachments already in the composer", () => {
  const question = { role: "user", content: "Just this text" };
  const { byId, requests } = page(question);
  byId("send").onclick();
  assert.deepEqual(requests[0].messages, [question]);
});
