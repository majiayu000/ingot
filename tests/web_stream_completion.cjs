"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

const delta = { choices: [{ delta: { content: "Partial answer" } }] };
const interrupted = { role: "error", content: "The response ended before the model finished." };

// Click Send and deliver a finite HTTP body. Its end need not be the end of
// the model's response: a server can close the connection between SSE frames.
async function send(...events) {
  const text = events.map((event) => "data: " + (event === "[DONE]" ? event : JSON.stringify(event)) + "\n\n").join("");
  const { byId, run } = chatPage({ onCompletion: () => new Response(text) });
  byId("input").value = "Example";
  byId("send").onclick();
  await new Promise(setImmediate);
  return JSON.parse(run("JSON.stringify(current.messages)")).slice(1);
}

test("EOF after a delta keeps the partial answer and shows an interruption", async () => {
  const [answer, error] = await send(delta);
  assert.equal(answer.content, "Partial answer");
  assert.deepEqual(error, interrupted);
});

test("EOF before the first token displays an error without an empty assistant answer", async () => {
  assert.deepEqual(await send(), [interrupted]);
});

test("a finish reason or the done marker confirms completion", async () => {
  for (const terminal of [{ choices: [{ delta: {}, finish_reason: "stop" }] }, "[DONE]"]) {
    const messages = await send(delta, terminal);
    assert.equal(messages.length, 1);
    assert.equal(messages[0].content, "Partial answer");
  }
});

test("an explicit stream error survives EOF without a done marker", async () => {
  const [answer, error] = await send(delta, { error: { message: "Model unavailable" } });
  assert.equal(answer.content, "Partial answer");
  assert.deepEqual(error, { role: "error", content: "Model unavailable" });
});
