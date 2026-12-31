"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("the mobile sidebar toggle belongs to the shared frame, outside all conditional views", () => {
  const html = fs.readFileSync(path.join(__dirname, "../src/web/index.html"), "utf8");
  const column = html.indexOf('<div class="column">');
  const firstView = html.indexOf('<section class="view', column);
  const matches = [...html.matchAll(/<button\b[^>]*\bid="menu"[^>]*>/g)];
  assert.equal(matches.length, 1, "the existing click handler needs one menu button");
  const toggle = matches[0];
  assert.ok(column >= 0 && firstView > column && toggle.index > column && toggle.index < firstView,
    "restoring a non-chat view or hiding an empty chat header must not hide the toggle");
  const controlled = toggle[0].match(/\baria-controls="([^"]+)"/)?.[1];
  assert.ok(controlled && html.includes('<aside class="rail" id="' + controlled + '">'));
});
