/*
Static server of docs/ for the end-to-end tests and the local preview: exactly what GitHub Pages serves, with no extra headers.
Usage: node server.mjs <port>
*/
import { createReadStream, statSync } from "node:fs";
import { createServer } from "node:http";
import { fileURLToPath } from "node:url";
import path from "node:path";
import process from "node:process";

const ROOT = fileURLToPath(new URL("../../docs/", import.meta.url));
const PORT = Number(process.argv[2]);
const HTTP_OK = 200;
const HTTP_FORBIDDEN = 403;
const HTTP_NOT_FOUND = 404;
const FALLBACK_TYPE = "application/octet-stream";
const TYPES = new Map([
  [".html", "text/html; charset=utf-8"],
  [".css", "text/css; charset=utf-8"],
  [".js", "text/javascript; charset=utf-8"],
  [".mjs", "text/javascript; charset=utf-8"],
  [".json", "application/json; charset=utf-8"],
  [".wasm", "application/wasm"],
  [".zip", "application/zip"],
  [".whl", "application/zip"],
]);

/**
 * The file a path names: the path itself, or the index.html of a directory.
 * @param {string} file - absolute path below ROOT
 * @returns {string} the file to send
 */
const resolveFile = (file) => (statSync(file).isDirectory() ? path.join(file, "index.html") : file);

/**
 * Send one file with its content type and length.
 * @param {import("node:http").ServerResponse} response - the response to write
 * @param {string} file - the file to send; a missing file throws before anything is written
 */
const sendFile = (response, file) => {
  const { size } = statSync(file);
  const type = TYPES.get(path.extname(file));
  response.writeHead(HTTP_OK, {
    "content-type": type === undefined ? FALLBACK_TYPE : type,
    "content-length": size,
  });
  createReadStream(file).pipe(response);
};

createServer((request, response) => {
  if (request.url === undefined) {
    throw new Error("a request without a URL");
  }
  const url = new URL(request.url, "http://localhost");
  const file = path.normalize(path.join(ROOT, decodeURIComponent(url.pathname)));
  if (!file.startsWith(ROOT)) {
    response.writeHead(HTTP_FORBIDDEN).end();
    return;
  }
  try {
    sendFile(response, resolveFile(file));
  } catch {
    response.writeHead(HTTP_NOT_FOUND).end();
  }
}).listen(PORT, () => {
  process.stdout.write(`serving docs/ on http://localhost:${String(PORT)}\n`);
});
