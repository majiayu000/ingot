"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { chatPage } = require("./fixtures/web_chat.cjs");

function button(root, label) {
  if (root.textContent === label) return root;
  for (const child of root.children) {
    const found = button(child, label);
    if (found) return found;
  }
}

async function download(chunks) {
  const { byId, run } = chatPage(), globals = run("globalThis");
  const notices = [];
  globals.document.hasFocus = () => false;
  globals.Notification = globals.window.Notification = class {
    static permission = "granted";
    constructor(title) { notices.push(title); }
  };
  // The fixture has no layout or CSS selector engine.
  globals.CSS = { escape: String };
  globals.document.querySelector = () => null;
  globals.fixtureCatalog = {
    mac: { device: "Fixture", memory_gib: 16, free_bytes: 2 ** 30 },
    models: [{ name: "example", title: "Example", fit: "unknown", download_bytes: 2 ** 30 }],
  };
  let pulls = 0;
  globals.fetch = async (path, options) => {
    if (path === "/api/pull") {
      pulls++;
      assert.equal(options.method, "POST");
      assert.deepEqual(JSON.parse(options.body), { model: "example" });
      return new Response(new ReadableStream({ start(stream) {
        for (const chunk of chunks) stream.enqueue(new TextEncoder().encode(chunk));
        stream.close();
      } }));
    }
    if (path === "/api/catalog") return Response.json(globals.fixtureCatalog);
    if (path === "/v1/models") return Response.json({ data: [] });
    throw new Error("Unexpected request: " + path);
  };
  run("catalog = fixtureCatalog; renderLibrary()");
  const library = byId("library");
  await button(library, "Download 1.0 GiB").onclick();
  assert.equal(pulls, 1);
  assert.ok(button(library, "Download 1.0 GiB"), "release the download control");
  return { notices, error: library.children.find((item) => item.className === "error-line")?.textContent || "" };
}

const progress = '{"status":"pulling example.gguf","digest":"example.gguf","completed":8,"total":8}\n';

// Even 100% for one file says nothing about the remaining files or draft.
for (const [name, chunks] of [
  ["an empty stream", []],
  ["a finished file", [progress]],
  ["a truncated success record", [progress, '{"status":"succ']],
]) {
  test(name + " cannot confirm a model download at EOF", async () => {
    const { notices, error } = await download(chunks);
    assert.deepEqual(notices, ["example: download not confirmed"]);
    assert.match(error, /before.*confirm/i);
  });
}

test("a success record split across transport reads confirms the download", async () => {
  const { notices, error } = await download([progress + '{"status":"succ', 'ess"}\n']);
  assert.deepEqual(notices, ["example is ready"]);
  assert.equal(error, "");
});

test("a terminal server error keeps the server's explanation", async () => {
  const { notices, error } = await download([progress, '{"error":"draft file unavailable"}\n']);
  assert.deepEqual(notices, ["example did not download"]);
  assert.equal(error, "example: draft file unavailable");
});
