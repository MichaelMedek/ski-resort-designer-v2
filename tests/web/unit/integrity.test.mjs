// The integrity of the vendored runtime: the deck.gl script tag pins the digest of the vendored file, and VERSIONS.json pins the digest of every vendored file the planner worker checks on load.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const docs = new URL("../../../docs/", import.meta.url);

/**
 * The bytes of a file of the static app.
 * @param {string} path - its path inside docs/
 * @returns {Buffer} the bytes
 */
const docsFile = (path) => readFileSync(new URL(path, docs));

await test("the deck.gl script tag carries the integrity of the vendored file", () => {
  const html = docsFile("index.html").toString("utf8");
  const digest = createHash("sha256").update(docsFile("vendor/deck.gl/dist.min.js")).digest("base64");
  assert.ok(
    html.includes(`<script src="vendor/deck.gl/dist.min.js" integrity="sha256-${digest}"></script>`),
    "index.html pins another deck.gl than the vendored one",
  );
});

/**
 * The vendored files VERSIONS.json lists, with their digests.
 * @returns {Record<string, {sha256: string}>} path and digest of every vendored file
 */
const manifestFiles = () => {
  /** @type {unknown} */
  const parsed = JSON.parse(docsFile("vendor/VERSIONS.json").toString("utf8"));
  return /** @type {{files: Record<string, {sha256: string}>}} */ (parsed).files;
};

await test("VERSIONS.json pins the SHA-256 of every vendored file as it is on disk", () => {
  const files = manifestFiles();
  for (const [path, { sha256 }] of Object.entries(files)) {
    assert.equal(
      createHash("sha256")
        .update(docsFile(`vendor/${path}`))
        .digest("hex"),
      sha256,
      path,
    );
  }
});
