"use strict";

const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { createContext, runInContext } = require("node:vm");

function node() {
  return {
    children: [], style: {}, dataset: {}, value: "",
    addEventListener() {}, focus() {}, setAttribute() {}, querySelectorAll: () => [],
    classList: { add() {}, remove() {}, toggle() {} },
    append(...items) { this.children.push(...items); },
    prepend(...items) { this.children.unshift(...items); },
    replaceChildren(...items) { this.children = items; },
    replaceWith() {},
    get lastElementChild() { return this.children.at(-1); },
  };
}

// Execute the web chat's classic scripts with an in-memory page and transport.
function chatPage({ globals = {}, onCompletion } = {}) {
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
    window: { dispatchEvent() {}, addEventListener() {} }, CustomEvent: class {}, Option: class {},
    localStorage: { getItem: () => null, setItem() {} },
    setTimeout() {}, clearTimeout() {}, performance, structuredClone, AbortController, TextDecoder,
    fetch(path, options) {
      if (path === "/v1/chat/completions") {
        requests.push(JSON.parse(options.body));
        if (onCompletion) return onCompletion(options);
      }
      return new Promise(() => {});
    },
    ...globals,
  });
  for (const file of ["markdown.js", "chat.js", "models.js", "shell.js"]) {
    runInContext(readFileSync(join(__dirname, "../../src/web", file), "utf8"), context, { filename: file });
  }
  byId("model").value = "fixture";
  return { byId, requests, run: (code) => runInContext(code, context) };
}

module.exports = { chatPage };
