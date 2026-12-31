// A route worker answers every route job exactly as the planner answers it in-process, on the same terrain window: the jobs of Connect and Extend give the same result however they are spread over the workers.
import { DEM_FILE, FIXTURE_HF, HAS_DEM } from "./routes.mjs";
import { COLOURS } from "../../../docs/js/planner.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";
import {
  cellRange,
  decodeWindow,
  HEADER_BYTES,
  readHeader,
  rectOfRange,
  RESORT_MARGIN_DEG,
  stripSpan,
} from "../../../docs/js/eurodem.mjs";
import { expect, test } from "@playwright/test";
import { open } from "node:fs/promises";
import { readFileSync } from "node:fs";

// The terrain around the Zugspitze's mapped runs, and route jobs along the longest of them, sketched by three points, in every extension class.
const AREA = `${FIXTURE_HF}areas/9e/9e8a091097aeb5af7c87b5f53922e3db043a9849.geojson`;
const CLASSES = COLOURS;
// The local frame of a job: metres per degree of latitude, and of longitude by the cosine of the frame's latitude.
const METRES_PER_DEG = 111_320;
const DEG = Math.PI / 180;

/**
 * The mapped runs of the Zugspitze, as lines of [lon, lat].
 * @returns {[number, number][][]} the runs
 */
const zugspitzeRuns = () => {
  /** @type {unknown} */
  const area = JSON.parse(readFileSync(AREA, "utf8"));
  const typed = /** @type {{features: {properties: {kind: string}, geometry: {coordinates: [number, number][]}}[]}} */ (
    area
  );
  return typed.features
    .filter((feature) => feature.properties.kind === "run")
    .map((feature) => feature.geometry.coordinates);
};

/**
 * The box of the runs plus the margin the app loads around a resort.
 * @param {[number, number][][]} runs - the runs
 * @returns {{west: number, south: number, east: number, north: number}} the box
 */
const boxOf = (runs) => {
  const points = runs.flat();
  return {
    west: Math.min(...points.map(([lon]) => lon)) - RESORT_MARGIN_DEG,
    south: Math.min(...points.map(([, lat]) => lat)) - RESORT_MARGIN_DEG,
    east: Math.max(...points.map(([lon]) => lon)) + RESORT_MARGIN_DEG,
    north: Math.max(...points.map(([, lat]) => lat)) + RESORT_MARGIN_DEG,
  };
};

/**
 * Bytes of the cached DEM file.
 * @param {number} start - the first byte
 * @param {number} end - the byte after the last
 * @returns {Promise<Uint8Array>} the bytes
 */
const demBytes = async (start, end) => {
  // The file closes when the function returns or throws.
  await using handle = await open(DEM_FILE, "r");
  const { buffer } = await handle.read({ buffer: new Uint8Array(end - start), position: start });
  return buffer;
};

/**
 * The terrain of a box as a mosaic of one rectangle, decoded from the cached DEM exactly as the terrain worker decodes it.
 * @param {{west: number, south: number, east: number, north: number}} box - the box
 * @returns {Promise<{meta: {rects: {row0: number, col0: number, rows: number, cols: number}[]}, values: number[]}>} the mosaic
 */
const zugspitzeWindow = async (box) => {
  const header = await readHeader({ head: await demBytes(0, HEADER_BYTES), fetchRange: demBytes });
  const range = cellRange(box);
  const span = stripSpan(header, range);
  const values = decodeWindow({ header, range, blob: await demBytes(span[0], span[1]), blobStart: span[0] });
  return {
    meta: { rects: [rectOfRange(range)] },
    values: [...values],
  };
};

/**
 * A run's points in the local frame, in metres east and north of [lon0, lat0].
 * @param {[number, number][]} run - the run
 * @param {[number, number]} origin - [lon0, lat0]
 * @returns {[number, number][]} the points
 */
const localOf = (run, [lon0, lat0]) =>
  run.map(([lon, lat]) => [(lon - lon0) * METRES_PER_DEG * Math.cos(lat0 * DEG), (lat - lat0) * METRES_PER_DEG]);

/**
 * A run's length in metres in plan.
 * @param {[number, number][]} run - the run
 * @returns {number} the length
 */
const lengthOf = (run) => {
  const points = localOf(run, itemAt(run, 0));
  return points.slice(1).reduce((sum, [x, y], k) => {
    const [px, py] = itemAt(points, k);
    return sum + Math.hypot(x - px, y - py);
  }, 0);
};

/**
 * The route jobs: the longest run sketched by its first, middle and last point in the local frame of its first point, in every extension class.
 * @param {[number, number][][]} runs - the runs
 * @returns {{frame: [number, number], sketch: [number, number][], run_class: string}[]} the jobs
 */
const routeJobs = (runs) => {
  const run = itemAt(
    runs.toSorted((a, b) => lengthOf(b) - lengthOf(a)),
    0,
  );
  const frame = itemAt(run, 0);
  const points = localOf(run, frame);
  /** @type {[number, number][]} */
  const sketch = [0, 0.5, 1].map((share) => itemAt(points, Math.round(share * (points.length - 1))));
  return CLASSES.map((runClass) => ({ frame, sketch, run_class: runClass }));
};

/**
 * One runtime file as the planner hands it to a route worker.
 * @typedef {{url: string, bytes: Uint8Array<ArrayBuffer>, contentType: string}} RuntimeFile
 */
/**
 * The page globals: the app's protocol client, and the maker of worker clients on it, which hands a route worker the runtime files first as the planner does.
 * @typedef {{createRpc: typeof import("../../../docs/js/rpc.mjs").createRpc, workerClient: (url: string, runtime: RuntimeFile[] | null) => (method: string, args: unknown, buf: Float32Array | null) => Promise<unknown>}} ClientGlobals
 */

/**
 * Give the page a maker of worker clients on the app's own strict protocol client: a message that is no progress and no reply to an open request, such as a reply without an id, to an unknown or answered request, or a duplicate, throws in the page; an error reply rejects its request, and a fatal progress message rejects every request.
 */
function installClients() {
  const harness = /** @type {typeof globalThis & ClientGlobals} */ (globalThis);
  const { createRpc } = harness;
  harness.workerClient = (url, runtime) => {
    /** @type {{reject: (error: Error) => void}} */
    const failure = {
      reject: () => {
        throw new Error("the fatal path was read before it was set");
      },
    };
    /** @type {Promise<never>} */
    const fatal = new Promise((_resolve, reject) => {
      failure.reject = reject;
    });
    // Every request races the fatal path, which is never left without a handler: the first request races it before any message of the new worker can arrive.
    const worker = new Worker(url, { type: "module" });
    if (runtime !== null) {
      worker.postMessage({ runtime });
    } else if (runtime === null) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    const rpc = createRpc({
      worker,
      onProgress: () => {
        // Progress moves no bar here.
      },
      onSlow: () => {
        // The watchdog notice moves no bar here.
      },
      onFatal: (message) => {
        failure.reject(new Error(`${url} stopped: ${message}`));
      },
    });
    return async (method, args, buf) =>
      Promise.race([
        rpc.call(
          /** @type {import("../../../docs/js/protocol.mjs").Method} */ (method),
          /** @type {import("../../../docs/js/rpc.mjs").Arguments} */ (args),
          buf,
        ),
        fatal,
      ]);
  };
}

test("a route worker answers every route job as the planner answers it in-process", async ({ page }) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  test.setTimeout(600_000);
  const runs = zugspitzeRuns();
  const win = await zugspitzeWindow(boxOf(runs));
  const jobs = routeJobs(runs);
  // A bare page of the app's origin, so nothing but the two workers runs.
  await page.goto("./rules.json");
  /** @type {Error[]} */
  const pageErrors = [];
  page.on("pageerror", (error) => {
    pageErrors.push(error);
  });
  // The page imports the app's own protocol client, the one the app uses.
  await page.addScriptTag({
    type: "module",
    content: 'import { createRpc } from "/js/rpc.mjs"; globalThis.createRpc = createRpc;',
  });
  await page.waitForFunction(() => "createRpc" in globalThis);
  await page.evaluate(installClients);
  const answers = await page.evaluate(
    async ({ index, meta, values, routes }) => {
      const harness = /** @type {typeof globalThis & ClientGlobals} */ (globalThis);
      const demMeta = { ...meta, alpinfans_version: "test" };
      /** @type {unknown[][]} */
      const out = [];
      // A route worker boots from the runtime files the planner downloaded, which this page downloads for it here.
      /** @type {unknown} */
      const parsed = await (await fetch("/vendor/VERSIONS.json", { cache: "no-store" })).json();
      const listing = /** @type {{files: Record<string, unknown>}} */ (parsed);
      const urls = [
        "/vendor/VERSIONS.json",
        "/rules.json",
        ...Object.keys(listing.files)
          .filter((path) => path.startsWith("pyodide/") || path.startsWith("skicore/"))
          .map((path) => `/vendor/${path}`),
      ];
      /** @type {RuntimeFile[]} */
      const runtime = [];
      for (const path of urls) {
        const response = await fetch(path, { cache: "no-store" });
        runtime.push({
          url: new URL(path, location.href).href,
          bytes: new Uint8Array(await response.arrayBuffer()),
          contentType: String(response.headers.get("content-type")),
        });
      }
      for (const call of [
        harness.workerClient("/js/worker.mjs", null),
        harness.workerClient("/js/worker.mjs?route", runtime),
      ]) {
        await call("boot", { index }, null);
        await call("set_dem", { dem_meta: demMeta }, Float32Array.from(values));
        /** @type {unknown[]} */
        const replies = [];
        for (const job of routes) {
          replies.push(await call("route_path", job, null));
        }
        out.push(replies);
      }
      return out;
    },
    {
      index: /** @type {unknown} */ (JSON.parse(readFileSync(`${FIXTURE_HF}index.json`, "utf8"))),
      meta: win.meta,
      values: win.values,
      routes: jobs,
    },
  );
  const [planner = [], route = []] = answers;
  expect(planner).toHaveLength(jobs.length);
  // Every answer is a result, and some jobs find a path, so the comparison is not of nothing.
  expect(planner.every((reply) => typeof reply === "object" && reply !== null && "path" in reply)).toBe(true);
  expect(JSON.stringify(planner)).toContain('"path":[[');
  expect(route).toEqual(planner);
  // Every message of both workers kept the protocol.
  expect(pageErrors).toEqual([]);
});
