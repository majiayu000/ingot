"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

function sidebar(groups) {
  const { byId, run } = chatPage({ globals: { groups } });
  run(`
    chats = groups.map((project, i) => ({ ...newChat(), project, title: "Chat " + i, updated: i }));
    renderChats();
  `);
  byId("projects").children[0].onclick();
  return {
    byId, run,
    removeFirst() { byId("chats").children[0].lastElementChild.onclick({ stopPropagation() {} }); },
    titles() { return byId("chats").children.map((row) => row.children[0].textContent); },
  };
}

test("deleting the last chat in the filtered project reveals other chats", () => {
  const page = sidebar(["A", ""]);
  assert.deepEqual(page.titles(), ["Chat 0"]);
  page.removeFirst();
  assert.equal(page.byId("chats-title").textContent, "Recents");
  assert.deepEqual(page.titles(), ["Chat 1"]);
  assert.equal(page.run("newChat().project"), "");
});

test("deleting one of two chats preserves its live project filter", () => {
  const page = sidebar(["A", "", "A"]);
  page.removeFirst();
  assert.equal(page.byId("chats-title").textContent, "A");
  assert.deepEqual(page.titles(), ["Chat 0"]);
  assert.equal(page.run("newChat().project"), "A");
});
