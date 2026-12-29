"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

function find(root, label) {
  if (root.textContent === label) return root;
  for (const child of root.children || []) {
    const match = find(child, label);
    if (match) return match;
  }
}

function edit(stops) {
  let sent;
  const { byId, run } = chatPage({ globals: {
    fetch(path, options) {
      if (path === "/api/create") sent = JSON.parse(options.body);
      return new Promise(() => {});
    },
  } });
  run('catalog = {models: [{name: "base", title: "Base", present: true}]};');
  run(`openCustom(${JSON.stringify({name: "sample", base: "base", parameters: {stop: stops}})})`);
  const page = byId("custom");
  return {
    input: (label) => find(page, label).children[0],
    save() { find(page, "Save model").onclick(); return sent; },
  };
}

test("saving a different field preserves every literal stop sequence", () => {
  const stops = ["END, NEXT", "  done  ", "\r\nSTOP", " "];
  const editor = edit(stops);
  editor.input("System prompt").value = "Revised";
  const sent = editor.save();
  assert.equal(sent.system, "Revised");
  assert.deepEqual(sent.parameters.stop, stops);
});

test("editing one stop accepts commas and newlines; clearing one leaves the others intact", () => {
  const editor = edit(["END", "OLD", " "]);
  const first = editor.input("Stop sequence 1");
  first.value = "line, one\n  two";
  first.oninput();
  const second = editor.input("Stop sequence 2");
  second.value = "";
  second.oninput();
  assert.deepEqual(editor.save().parameters.stop, ["line, one\n  two", " "]);
});
