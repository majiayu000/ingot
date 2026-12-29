"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const { runInNewContext } = require("node:vm");

// Use the same classic script and rendering entry point as the web chat.
const source = readFileSync(join(__dirname, "../src/web/markdown.js"), "utf8");
const markdown = runInNewContext(source + "\nmarkdown");

function blocks(html) {
  return Array.from(html.matchAll(/<pre><code>([\s\S]*?)<\/code><\/pre>/g), (m) => m[1]);
}

test("a README example with inner triple fences stays in one copyable block", () => {
  const example = ["```js", "const x = 1;", "```", "After the example."].join("\n");
  const html = markdown(["````text", example, "````", "# Next"].join("\n"));
  assert.deepEqual(blocks(html), [example]);
  assert.match(html, /<span>text<\/span>/);
  assert.ok(html.endsWith("<h1>Next</h1>"));
});

test("a longer fence closes a shorter block", () => {
  const html = markdown("```text\nexample\n  `````  \n# Next");
  assert.deepEqual(blocks(html), ["example"]);
  assert.ok(html.endsWith("<h1>Next</h1>"));
});

test("short fences and fences followed by text remain literal during streaming", () => {
  const example = ["first", "````", "````` still code", "last"].join("\n");
  assert.deepEqual(blocks(markdown("`````text\n" + example)), [example]);
});

test("ordinary triple fences retain highlighting and escaped code", () => {
  const html = markdown("```js\nconst x = 2 < 3;\n```\nDone.");
  assert.deepEqual(blocks(html), ['<span class="tok-k">const</span> x = <span class="tok-n">2</span> &lt; <span class="tok-n">3</span>;']);
  assert.ok(html.endsWith("<p>Done.</p>"));
});

test("a numbered procedure resumes at the source step after a code example", () => {
  const html = markdown(["2. Prepare", "", "```text", "example", "```", "", "3. Verify", "4. Finish"].join("\n"));
  assert.ok(html.startsWith('<ol start="2"><li>Prepare</li></ol>'));
  assert.deepEqual(blocks(html), ["example"]);
  assert.ok(html.endsWith('<ol start="3"><li>Verify</li><li>Finish</li></ol>'));
});

test("parenthesized and zero-based lists keep the first marker's value", () => {
  assert.equal(markdown("007) Seven\n1) Next"), '<ol start="7"><li>Seven</li><li>Next</li></ol>');
  assert.equal(markdown("0. Zero"), '<ol start="0"><li>Zero</li></ol>');
});

test("default lists keep their markup and overlong numbers stay text", () => {
  assert.equal(markdown("1. One\n- Bullet"), "<ol><li>One</li></ol><ul><li>Bullet</li></ul>");
  assert.equal(markdown("1234567890. Version"), "<p>1234567890. Version</p>");
});

test("escaped table pipes stay in their headers and body cells", () => {
  const html = markdown(["| Status \\| flag | Result |", "| --- | --- |", "| `red\\|blue` | done |"].join("\n"));
  assert.equal(html, "<table><tr><th>Status | flag</th><th>Result</th></tr><tr><td><code>red|blue</code></td><td>done</td></tr></table>");
});

test("table framing keeps empty cells and even backslashes before a delimiter", () => {
  const html = markdown(["| A | B |", "| --- | --- |", "| path\\\\| |", "| | tail\\|"].join("\n"));
  assert.equal(html, "<table><tr><th>A</th><th>B</th></tr><tr><td>path\\\\</td><td></td></tr><tr><td></td><td>tail|</td></tr></table>");
});

function link(label, href) {
  return '<a href="' + href + '" target="_blank" rel="noopener noreferrer">' + label + "</a>";
}

test("a parenthesized page name is part of the clickable destination", () => {
  const url = "https://example.test/wiki/Rust_(programming_language)";
  assert.equal(markdown("[Rust](" + url + ")."), "<p>" + link("Rust", url) + ".</p>");
});

test("nested parentheses end before a neighboring link or trailing punctuation", () => {
  const a = "https://example.test/Foo_(Bar_(Baz))/index?q=(abc)";
  const b = "http://example.test/next";
  assert.equal(markdown("([A](" + a + "))[B](" + b + ")"),
    "<p>(" + link("A", a) + ")" + link("B", b) + "</p>");
});

test("unfinished URLs stay text and do not consume a later complete link", () => {
  const a = "[broken](https://example.test/a_(b)";
  const b = "https://example.test/ok";
  assert.equal(markdown(a + " then [ok](" + b + ")"),
    "<p>" + a + " then " + link("ok", b) + "</p>");
});
