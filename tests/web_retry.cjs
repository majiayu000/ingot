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

test("saving a partial Retry leaves the stream live only in the current page", async () => {
  let body;
  const chat = page(() => new Response(new ReadableStream({ start(controller) { body = controller; } })));
  const emit = (content) => body.enqueue(new TextEncoder().encode(
    "data: " + JSON.stringify({ choices: [{ delta: { content } }] }) + "\n\n"));
  chat.retry();
  emit("First");
  await settled();
  await chat.run(`
    let saved;
    fetch = async (_, options) => { saved = options.body; return { ok: true }; };
    writeChats();
  `);
  const { streaming, ...answer } = chat.messages()[1];
  assert.equal(streaming, true);
  assert.equal(answer.content, "First");
  assert.deepEqual(JSON.parse(chat.run("saved"))[0].messages[1], answer);

  emit(" and second");
  body.close();
  await settled();
  assert.equal(chat.messages()[1].content, "First and second");
});

// A failed or stopped Send can leave a question with no assistant message.
// Test the action on the rendered bubble and the payload it actually sends.
function retryButtons(log) {
  return log.children.flatMap((bubble, index) =>
    (bubble.lastElementChild?.children || [])
      .filter((button) => button.textContent === "Retry")
      .map((button) => ({ index, button })));
}

test("an unanswered follow-up owns Retry, and the earlier answer stays intact", async () => {
  let attempts = 0;
  const chat = page(() => ++attempts === 1
    ? new Response(JSON.stringify({ error: { message: "unavailable" } }), { status: 503 })
    : stream({ choices: [{ delta: { content: "Follow-up answer" }, finish_reason: "stop" }] }));
  chat.byId("input").value = "Follow-up";
  chat.byId("send").onclick();
  await settled();

  const followUp = { role: "user", content: "Follow-up" };
  const log = chat.byId("log");
  const buttons = retryButtons(log);
  assert.deepEqual(buttons.map((b) => b.index), [2]);
  buttons[0].button.onclick();
  await settled();

  assert.deepEqual(chat.requests[1].messages, chat.requests[0].messages);
  assert.deepEqual(chat.requests[1].messages.at(-1), followUp);
  assert.deepEqual(chat.messages().slice(0, 3), [question, previous, followUp]);
  assert.equal(chat.messages()[3].content, "Follow-up answer");
  assert.deepEqual(retryButtons(log).map((b) => b.index), [3]);
});

test("a first question stopped before any output can be retried from its own bubble", async () => {
  const { byId } = chatPage({ onCompletion: ({ signal }) => new Promise((_, reject) => {
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  }) });
  byId("input").value = "First question";
  byId("send").onclick();
  assert.deepEqual(retryButtons(byId("log")), []);
  byId("stop").onclick();
  await settled();
  assert.deepEqual(retryButtons(byId("log")).map((b) => b.index), [0]);
});
