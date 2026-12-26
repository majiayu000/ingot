"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

const question = { role: "user", content: "Test question" };
const previous = {
  role: "assistant", content: "Selected answer", reasoning: "Selected reasoning", meta: "Selected metadata",
  at: 1, versions: [{ content: "First answer" }, { content: "Third answer" }],
};

function page(onCompletion) {
  const { byId, requests, run } = chatPage({ globals: { question, previous }, onCompletion });
  run("current = newChat(); current.messages = structuredClone([question, previous]); chats = [current]; render();");
  return {
    requests,
    byId,
    run,
    retry() {
      const actions = byId("log").children[1].lastElementChild;
      actions.children.find((button) => button.textContent === "Retry").onclick();
    },
    stop() { byId("stop").onclick(); },
    messages() { return JSON.parse(run("JSON.stringify(current.messages)")); },
  };
}

function stream(...events) {
  return new Response(events.map((event) => "data: " + JSON.stringify(event) + "\n\n").join("") + "data: [DONE]\n\n");
}
// In-memory fetch and body reads settle before the next event-loop turn.
const settled = () => new Promise(setImmediate);

test("a failed Retry keeps the selected answer and its versions for the next Retry", async () => {
  let attempts = 0;
  const chat = page(() => ++attempts === 1
    ? new Response(JSON.stringify({ error: { message: "unavailable" } }), { status: 503 })
    : stream({ choices: [{ delta: { content: "New answer" }, finish_reason: "stop" }] }));
  chat.retry();
  await settled();
  assert.deepEqual(chat.messages(), [question, previous, { role: "error", content: "HTTP 503: unavailable" }]);

  chat.retry();
  await settled();
  const [, answer] = chat.messages();
  assert.equal(answer.content, "New answer");
  assert.equal(answer.at, 3);
  assert.deepEqual(answer.versions.map((v) => v.content), ["First answer", "Selected answer", "Third answer"]);
  assert.deepEqual(chat.requests.map((r) => r.messages), [[question], [question]]);
});

test("stopping a Retry before the first token restores the original answer without an error", async () => {
  const chat = page(({ signal }) => new Promise((_, reject) => {
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  }));
  chat.retry();
  chat.stop();
  await settled();
  assert.deepEqual(chat.messages(), [question, previous]);
});

test("starring during Retry keeps the live bubble and saves the selected answer until the first reasoning token", async () => {
  let respond;
  const chat = page(() => new Promise((resolve) => { respond = resolve; }));
  chat.retry();
  const pending = chat.byId("log").lastElementChild;
  chat.byId("star").onclick();
  assert.equal(chat.byId("log").lastElementChild, pending);
  await chat.run(`
    chatsOnDisk = false;
    let saved;
    localStorage.setItem = (key, value) => { if (key === STORE + ".chats") saved = value; };
    writeChats();
  `);
  const [saved] = JSON.parse(chat.run("saved"));
  assert.equal(saved.starred, true);
  assert.deepEqual(saved.messages, [question, previous]);

  respond(stream({ choices: [{ delta: { reasoning_content: "New reasoning" } }] }));
  await settled();
  const [, answer] = chat.messages();
  assert.equal(answer.reasoning, "New reasoning");
  assert.deepEqual(answer.versions.map((v) => v.content), ["First answer", "Selected answer", "Third answer"]);
});

test("a Retry with partial output keeps both the partial answer and previous versions", async () => {
  const chat = page(() => stream({ choices: [{ delta: { content: "Partial text" } }] }, { error: { message: "interrupted" } }));
  chat.retry();
  await settled();
  const [, answer, error] = chat.messages();
  assert.equal(answer.content, "Partial text");
  assert.deepEqual(answer.versions.map((v) => v.content), ["First answer", "Selected answer", "Third answer"]);
  assert.deepEqual(error, { role: "error", content: "interrupted" });
});
