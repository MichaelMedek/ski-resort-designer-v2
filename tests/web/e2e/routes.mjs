/*
Network fixtures of the browser tests ("test only what you control"): Hugging Face revisions, dataset files from a local folder, DEM ranges from the locally cached alps_dem.tif, and a flat OpenTopoMap tile.
Each revision request names a new commit, as if the datasets were published again after every request, so a session that resolved its revision twice would mix commits; every Hugging Face request is logged.
*/
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { homedir } from "node:os";
import path from "node:path";
import process from "node:process";

/**
 * @typedef {import("@playwright/test").BrowserContext} BrowserContext
 * @typedef {import("@playwright/test").Route} Route
 */

export const FIXTURE_HF = fileURLToPath(new URL("../fixtures/hf/", import.meta.url));
// The local data build is gitignored and may be absent, so its path is joined rather than resolved as a module resource.
export const LOCAL_HF = path.join(fileURLToPath(new URL("../../../", import.meta.url)), "data", "hf");
const DATA_ROOT = process.env["SKIRESORT_DATA_ROOT"];
/**
 * The cached DEM file: below SKIRESORT_DATA_ROOT when it is set, else in the user data folder.
 * @returns {string} its path
 */
const demFile = () => {
  const isDefault = DATA_ROOT === undefined || DATA_ROOT === "";
  if (isDefault) {
    return path.join(homedir(), "Library", "Application Support", "AlpinArchitect", "data", "alps_dem.tif");
  } else if (typeof DATA_ROOT === "string") {
    return path.join(DATA_ROOT, "data", "alps_dem.tif");
  } else {
    throw new Error("unreachable: the data root is set or not");
  }
};
export const DEM_FILE = demFile();
export const HAS_DEM = existsSync(DEM_FILE);

const REVISION_PATTERN =
  /^https:\/\/huggingface\.co\/api\/datasets\/MichaelMedek\/(?<repo>alpinfans_ski_areas|alps_eurodem)\/revision\/main\?/u;
const AREAS_PATTERN =
  /^https:\/\/huggingface\.co\/datasets\/MichaelMedek\/alpinfans_ski_areas\/resolve\/(?<sha>[\da-f]{40})\/(?<path>.+)$/u;
const DEM_PATTERN =
  /^https:\/\/huggingface\.co\/datasets\/MichaelMedek\/alps_eurodem\/resolve\/(?<sha>[\da-f]{40})\/alps_dem\.tif$/u;
const HF_PATTERN = /^https:\/\/huggingface\.co\//u;
// A commit sha has 40 hex digits.
const SHA_DIGITS = 40;
const HEX = 16;
// A 1 x 1 light-grey PNG: the base map is not under test.
const TILE = Buffer.from(
  Uint8Array.fromBase64("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGN48eYFAAV8Ar0k83bXAAAAAElFTkSuQmCC"),
);
export const TILE_PATTERN = /^https:\/\/[abc]\.tile\.opentopomap\.org\//u;
const RANGE_PATTERN = /^bytes=(?<first>\d+)-(?<last>\d+)$/u;
// The largest DEM range one route.fulfill carries: the whole body crosses the browser protocol in one message, and a range of about 130 MB kills the browser, so a larger one stops the test with a clear error instead (MEAS).
const MAX_FULFILL_BYTES = 100 * 2 ** 20;
const CORS = { "access-control-allow-origin": "*", "access-control-expose-headers": "*" };
const HTTP_OK = 200;
const HTTP_PARTIAL = 206;
const HTTP_NOT_FOUND = 404;

/**
 * Read the requested byte range of the cached DEM file.
 * @param {string | undefined} range - the request's Range header, `bytes=<first>-<last>`
 * @returns {{ start: number, end: number, buf: Buffer, size: number }} the half-open range, its bytes and the file size
 * @throws {Error} when the header is not one closed byte range
 */
function demRange(range) {
  const match = RANGE_PATTERN.exec(String(range));
  if (match === null || match.groups === undefined) {
    throw new Error(`unexpected DEM range ${String(range)}`);
  } else if (match !== null && match.groups !== undefined) {
    const start = Number(match.groups["first"]);
    const end = Number(match.groups["last"]) + 1;
    if (end - start > MAX_FULFILL_BYTES) {
      throw new Error(
        `the DEM range ${String(range)} holds ${String(end - start)} bytes, more than a routed fixture can serve; far-apart resorts belong to the perf tools`,
      );
    } else if (end - start <= MAX_FULFILL_BYTES) {
      const buf = Buffer.alloc(end - start);
      const fd = openSync(DEM_FILE, "r");
      try {
        readSync(fd, buf, 0, buf.length, start);
      } finally {
        closeSync(fd);
      }
      return { start, end, buf, size: statSync(DEM_FILE).size };
    } else {
      throw new Error("unreachable: a routed fixture serves the range or not");
    }
  } else {
    throw new Error("unreachable: the header is one closed byte range or not");
  }
}

/**
 * A named group of a pattern's match on a URL the route was registered for.
 * @param {RegExp} pattern - the pattern
 * @param {string} url - the URL
 * @param {string} name - the group
 * @returns {string} the group's text
 * @throws {Error} when the URL does not match the pattern
 */
function group(pattern, url, name) {
  const match = pattern.exec(url);
  if (match === null || match.groups === undefined) {
    throw new Error(`${url} does not match ${String(pattern)}`);
  } else if (match !== null && match.groups !== undefined) {
    const value = match.groups[name];
    if (value === undefined) {
      throw new Error(`${url} does not match ${String(pattern)}`);
    } else if (value !== undefined) {
      return value;
    } else {
      throw new Error("unreachable: the URL holds the group or not");
    }
  } else {
    throw new Error("unreachable: the URL matches the pattern or not");
  }
}

/**
 * Answer one dataset request from the local folder, or from an override.
 * @param {Route} route - the intercepted request
 * @param {string} hfRoot - the local folder laid out like the dataset
 * @param {Readonly<Record<string, string>>} overrides - replacement bodies by dataset path
 */
async function fulfilDataset(route, hfRoot, overrides) {
  const datasetPath = group(AREAS_PATTERN, route.request().url(), "path");
  const override = new Map(Object.entries(overrides)).get(datasetPath);
  if (override !== undefined) {
    await route.fulfill({ status: HTTP_OK, headers: CORS, body: override });
  } else if (override === undefined) {
    const file = path.join(hfRoot, datasetPath);
    const found = existsSync(file);
    if (found) {
      await route.fulfill({ status: HTTP_OK, headers: CORS, body: readFileSync(file) });
    } else if (!found) {
      await route.fulfill({ status: HTTP_NOT_FOUND, headers: CORS, body: "not found" });
    } else {
      throw new Error("unreachable: a dataset file exists or not");
    }
  } else {
    throw new Error("unreachable: a dataset path is overridden or not");
  }
}

/**
 * Every Hugging Face request of a browser context, in order.
 * @typedef {{ urls: string[], ranges: string[] }} HfLog
 */

/**
 * Route the revisions, the dataset, the DEM and the map tiles of a browser context to local fixtures.
 * `overrides` maps a dataset path (for example "index.json") to replacement bytes, for the contract-violation tests.
 * @param {BrowserContext} context - the browser context
 * @param {{ hfRoot: string, overrides: Readonly<Record<string, string>> }} sources - the local dataset folder and the overrides
 * @returns {Promise<HfLog>} the log of every Hugging Face request's URL and every DEM request's range
 */
export async function installRoutes(context, { hfRoot, overrides }) {
  /** @type {HfLog} */
  const log = { urls: [], ranges: [] };
  const revisions = { count: 0 };
  // The last registered route that matches answers, so any other Hugging Face URL, such as a file at no pinned commit, is not found.
  await context.route(HF_PATTERN, async (route) => {
    log.urls.push(route.request().url());
    await route.fulfill({ status: HTTP_NOT_FOUND, headers: CORS, body: "not found" });
  });
  await context.route(REVISION_PATTERN, async (route) => {
    log.urls.push(route.request().url());
    revisions.count += 1;
    const sha = revisions.count.toString(HEX).padStart(SHA_DIGITS, "0");
    const repo = group(REVISION_PATTERN, route.request().url(), "repo");
    await route.fulfill({
      status: HTTP_OK,
      headers: { ...CORS, "content-type": "application/json" },
      body: JSON.stringify({ id: `MichaelMedek/${repo}`, sha }),
    });
  });
  await context.route(AREAS_PATTERN, async (route) => {
    log.urls.push(route.request().url());
    await fulfilDataset(route, hfRoot, overrides);
  });
  await context.route(DEM_PATTERN, async (route) => {
    log.urls.push(route.request().url());
    log.ranges.push(String(route.request().headers()["range"]));
    const { start, end, buf, size } = demRange(route.request().headers()["range"]);
    await route.fulfill({
      status: HTTP_PARTIAL,
      headers: { ...CORS, "content-range": `bytes ${start}-${end - 1}/${size}`, "content-type": "image/tiff" },
      body: buf,
    });
  });
  await context.route(TILE_PATTERN, async (route) =>
    route.fulfill({ status: HTTP_OK, headers: { ...CORS, "content-type": "image/png" }, body: TILE }),
  );
  return log;
}
