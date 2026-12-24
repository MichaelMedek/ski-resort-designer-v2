/*
Static server of docs/ for the end-to-end tests and the local preview: the files GitHub Pages serves, each with Cache-Control "no-store", so no run ever answers from a cached copy of an older app asset; the app itself requests every download with cache "no-store", and its route workers boot from the runtime bytes the planner hands them in memory.
Usage: node server.mjs <port>
*/
import { createReadStream, existsSync, statSync } from "node:fs";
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
// No max-age: a test or a preview always runs the app assets as they are on disk.
const CACHE_CONTROL = "no-store";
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
 * @param {string} file - absolute path below ROOT, which exists
 * @returns {string} the file to send
 */
const resolveFile = (file) => {
  const isFolder = statSync(file).isDirectory();
  const isFile = !isFolder;
  if (isFolder) {
    return path.join(file, "index.html");
  } else if (isFile) {
    return file;
  } else {
    throw new Error("unreachable: a path is a folder or a file");
  }
};

/**
 * Send one file with its content type and length.
 * @param {import("node:http").ServerResponse} response - the response to write
 * @param {string} file - the file to send, which exists
 */
const sendFile = (response, file) => {
  const { size } = statSync(file);
  let type = TYPES.get(path.extname(file));
  if (type === undefined) {
    type = FALLBACK_TYPE;
  } else if (type !== undefined) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  response.writeHead(HTTP_OK, {
    "content-type": type,
    "content-length": size,
    "cache-control": CACHE_CONTROL,
  });
  createReadStream(file).pipe(response);
};

/**
 * Answer a request for a path below ROOT: not found when the path or its index.html is missing, else the file.
 * @param {import("node:http").ServerResponse} response - the response to write
 * @param {string} file - absolute path below ROOT
 */
const sendExisting = (response, file) => {
  // Only a missing file is not found; any other failure is the server's own and stops it.
  const found = existsSync(file) && existsSync(resolveFile(file));
  if (!found) {
    response.writeHead(HTTP_NOT_FOUND).end();
  } else if (found) {
    sendFile(response, resolveFile(file));
  } else {
    throw new Error("unreachable: a file is found or not");
  }
};

/**
 * Answer one request: forbidden outside docs/, else the file it names.
 * @param {string} requestUrl - the request's URL
 * @param {import("node:http").ServerResponse} response - the response to write
 */
const answer = (requestUrl, response) => {
  const url = new URL(requestUrl, "http://localhost");
  const file = path.normalize(path.join(ROOT, decodeURIComponent(url.pathname)));
  if (!file.startsWith(ROOT)) {
    response.writeHead(HTTP_FORBIDDEN).end();
  } else if (file.startsWith(ROOT)) {
    sendExisting(response, file);
  } else {
    throw new Error("unreachable: a path lies below docs/ or not");
  }
};

createServer((request, response) => {
  if (request.url === undefined) {
    throw new Error("a request without a URL");
  } else if (request.url !== undefined) {
    answer(request.url, response);
  } else {
    throw new Error("unreachable: a request has a URL or not");
  }
}).listen(PORT, () => {
  process.stdout.write(`serving docs/ on http://localhost:${String(PORT)}\n`);
});
