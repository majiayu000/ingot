"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

function page(question) {
  const { byId, requests, run } = chatPage({ globals: { question } });
  run(`
    current = newChat(); current.messages = [question]; chats = [current];
    attachments = ["data:image/png;base64,unrelated"]; documents = [{name: "draft.txt", text: "unrelated"}];
    renderAttachments();
    render();
  `);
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
