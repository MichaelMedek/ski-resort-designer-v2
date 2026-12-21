// The Hugging Face client: bounded retry with linear backoff, the no-progress watchdog, and the versioned cache.
import { mock, test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { setImmediate } from "node:timers/promises";

/**
 * The fake network: each test installs the answer of the next requests.
 * @type {{ impl: typeof fetch }}
 */
const network = {
  impl: async () => {
    await roundTrip();
    throw new Error("no fake network answer installed");
  },
};
mock.method(globalThis, "fetch", async (/** @type {Parameters<typeof fetch>} */ ...args) => network.impl(...args));
const hf = await import("../../../docs/js/hf.mjs");

/**
 * One turn of the event loop, as a real network answer takes.
 * @returns {Promise<void>} resolves on the next microtask
 */
async function roundTrip() {
  await Promise.resolve();
}

/**
 * A complete response carrying the bytes with their length and a content type.
 * @param {Uint8Array<ArrayBuffer>} bytes - the body
 * @param {number} status - the HTTP status
 * @returns {Response} the response
 */
const ok = (bytes, status) =>
  new Response(bytes, {
    status,
    headers: { "content-length": String(bytes.length), "content-type": "application/wasm" },
  });

/**
 * The request options a fake network answer reads; hf.mjs always passes them.
 * @param {RequestInit | undefined} init - the options of the request
 * @returns {RequestInit} the options
 * @throws {Error} when the request carries no options
 */
const requestInit = (init) => {
  if (init === undefined) {
    throw new Error("the request carries no options");
  }
  return init;
};

/**
 * Advance the mocked clock one tick at a time until the download has settled.
 * @param {{ isSettled: boolean }} watch - flips to settled when the download ends
 * @param {number} elapsed - mocked milliseconds so far
 * @returns {Promise<number>} the mocked milliseconds until the download settled
 */
const tickUntilSettled = async (watch, elapsed) => {
  if (watch.isSettled) {
    return elapsed;
  }
  await setImmediate();
  mock.timers.tick(250);
  return tickUntilSettled(watch, elapsed + 250);
};

/**
 * Advance mocked timers until the promise settles; real I/O never happens, so a tick loop is deterministic.
 * @template T
 * @param {Promise<T>} promise - the download
 * @returns {Promise<{ result: Promise<T>, elapsed: number }>} the download and the mocked milliseconds it took
 */
const drive = async (promise) => {
  const watch = { isSettled: false };
  const settle = async () => {
    await Promise.allSettled([promise]);
    watch.isSettled = true;
  };
  const watching = settle();
  const elapsed = await tickUntilSettled(watch, 0);
  await watching;
  return { result: promise, elapsed };
};

/**
 * Ignore a progress or slowness report.
 * @returns {void}
 */
const ignore = () => {
  // The test reads neither the progress nor the slowness reports.
};

/**
 * The URL a fetch call names.
 * @param {Parameters<typeof fetch>[0]} input - the fetch input
 * @returns {string} its URL
 */
const urlOf = (input) => {
  if (typeof input === "string") {
    return input;
  }
  if (input instanceof URL) {
    return input.href;
  }
  return input.url;
};

// Two commits and the session's revisions pinned to them.
const AREAS_SHA = "a".repeat(40);
const DEM_SHA = "d".repeat(40);
const PINNED = {
  areas: `https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas/resolve/${AREAS_SHA}/`,
  dem: `https://huggingface.co/datasets/MichaelMedek/alps_eurodem/resolve/${DEM_SHA}/alps_dem.tif`,
};

/**
 * Order strings by their UTF-16 code units, as the default sort does.
 * @param {string} left - one string
 * @param {string} right - the other
 * @returns {number} negative, zero or positive
 */
const byCodeUnits = (left, right) => (left < right ? -1 : Number(left > right));

await test("the retry policy is three retries with 1.5 s linear backoff and a 25 s watchdog", () => {
  assert.equal(hf.RETRIES, 3);
  assert.equal(hf.BACKOFF_S, 1.5);
  assert.equal(hf.WATCHDOG_S, 25);
});

await test("a transient failure is retried with linear backoff and the bytes and content type come through", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    if (counter.calls < 3) {
      throw new TypeError("network down");
    }
    return ok(new Uint8Array([1, 2, 3]), 200);
  };
  /** @type {[number, number][]} */
  const seen = [];
  /**
   * Record one progress report.
   * @param {number} received - bytes received so far
   * @param {number} total - bytes expected
   * @returns {void}
   */
  const onBytes = (received, total) => {
    seen.push([received, total]);
  };
  const { result, elapsed } = await drive(
    hf.fetchWithRetry({ url: "https://huggingface.co/x/a", range: null, onBytes, onSlow: ignore }),
  );
  const { bytes, contentType } = await result;
  mock.timers.reset();
  assert.deepEqual([...bytes], [1, 2, 3]);
  assert.equal(contentType, "application/wasm");
  assert.equal(counter.calls, 3);
  assert.ok(elapsed >= 1000 * (1.5 + 3), `waited ${String(elapsed)} ms`);
  assert.deepEqual(seen.at(-1), [3, 3]);
});

await test("a compressed body reports its size as unknown, since its Content-Length counts other bytes than the reader", async () => {
  const decoded = new Uint8Array(40).fill(9);
  network.impl = async () => {
    await roundTrip();
    return new Response(decoded, {
      status: 200,
      headers: { "content-length": "12", "content-encoding": "gzip", "content-type": "application/json" },
    });
  };
  /** @type {[number, number][]} */
  const seen = [];
  const { bytes } = await hf.fetchWithRetry({
    url: "https://huggingface.co/x/compressed",
    range: null,
    onBytes: (received, total) => {
      seen.push([received, total]);
    },
    onSlow: ignore,
  });
  assert.equal(bytes.length, 40);
  assert.ok(seen.length > 0);
  assert.ok(
    seen.every(([, total]) => total === 0),
    JSON.stringify(seen),
  );
});

await test("after the last retry the download fails for good", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    return new Response("busy", { status: 503 });
  };
  const { result } = await drive(
    hf.fetchWithRetry({ url: "https://huggingface.co/x/b", range: null, onBytes: ignore, onSlow: ignore }),
  );
  await assert.rejects(result, /failed after 3 retries.*HTTP 503/u);
  mock.timers.reset();
  assert.equal(counter.calls, 4);
});

await test("a stalled download reports slowness, is aborted and retried", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0, slow: 0 };
  network.impl = async (_input, init) => {
    await roundTrip();
    counter.calls += 1;
    if (counter.calls > 1) {
      return ok(new Uint8Array([7]), 200);
    }
    const { signal } = requestInit(init);
    if (signal === undefined || signal === null) {
      throw new Error("the download carries no abort signal");
    }
    const body = new ReadableStream({
      start(controller) {
        signal.addEventListener("abort", () => {
          controller.error(new DOMException("aborted", "AbortError"));
        });
      },
    });
    return new Response(body, { status: 200 });
  };
  const { result, elapsed } = await drive(
    hf.fetchWithRetry({
      url: "https://huggingface.co/x/c",
      range: null,
      onBytes: ignore,
      onSlow: () => {
        counter.slow += 1;
      },
    }),
  );
  const { bytes } = await result;
  assert.deepEqual([...bytes], [7]);
  mock.timers.reset();
  assert.equal(counter.slow, 1);
  assert.ok(elapsed >= 25_000);
});

/**
 * A partial response carrying the bytes under the given Content-Range header.
 * @param {Uint8Array<ArrayBuffer>} bytes - the body
 * @param {string} contentRange - the Content-Range header
 * @returns {Response} the response
 */
const partial = (bytes, contentRange) =>
  new Response(bytes, {
    status: 206,
    headers: { "content-length": String(bytes.length), "content-range": contentRange },
  });

await test("a range must come back as exactly that partial content", async () => {
  network.impl = async (_input, init) => {
    await roundTrip();
    const { headers } = requestInit(init);
    if (headers === undefined || headers instanceof Headers || Array.isArray(headers)) {
      throw new TypeError("the range request carries no plain header object");
    }
    assert.equal(headers["Range"], "bytes=10-13");
    return partial(new Uint8Array([1, 2, 3, 4]), "bytes 10-13/100");
  };
  const { bytes } = await hf.fetchWithRetry({
    url: "https://huggingface.co/x/d",
    range: [10, 14],
    onBytes: ignore,
    onSlow: ignore,
  });
  assert.equal(bytes.length, 4);
});

await test("a partial answer that names other bytes is a broken contract: no retry, nothing cached", async () => {
  // Regression: the bytes of a range were cached and decoded without checking which bytes the server sent.
  for (const contentRange of [null, "bytes 0-3/100", "bytes 10-12/100", "bytes 10-13/12", "items 10-13/100"]) {
    const counter = { calls: 0 };
    network.impl = async () => {
      await roundTrip();
      counter.calls += 1;
      const bytes = new Uint8Array([1, 2, 3, 4]);
      return contentRange === null
        ? new Response(bytes, { status: 206, headers: { "content-length": "4" } })
        : partial(bytes, contentRange);
    };
    await assert.rejects(
      hf.fetchWithRetry({ url: "https://huggingface.co/x/e", range: [10, 14], onBytes: ignore, onSlow: ignore }),
      /answered the range 10-13 with Content-Range/u,
    );
    assert.equal(counter.calls, 1);
  }
  network.impl = async () => {
    await roundTrip();
    return partial(new Uint8Array([1, 2, 3, 4]), "bytes 10-13/*");
  };
  const { bytes } = await hf.fetchWithRetry({
    url: "https://huggingface.co/x/f",
    range: [10, 14],
    onBytes: ignore,
    onSlow: ignore,
  });
  assert.equal(bytes.length, 4);
});

await test("a range answered as the whole file is a broken contract", async () => {
  network.impl = async () => {
    await roundTrip();
    return ok(new Uint8Array([1, 2, 3, 4]), 200);
  };
  await assert.rejects(
    hf.fetchWithRetry({ url: "https://huggingface.co/x/g", range: [0, 4], onBytes: ignore, onSlow: ignore }),
    /HTTP 200/u,
  );
});

/**
 * A Cache Storage method the client never calls.
 * @returns {Promise<never>} never resolves
 * @throws {Error} always
 */
const unused = async () => {
  await roundTrip();
  throw new Error("the client called a Cache method it never uses");
};

/**
 * An in-memory Cache Storage, since Node has none.
 * @returns {{ stores: Map<string, Map<string, Response>>, storage: CacheStorage }} the buckets and the storage
 */
const fakeCaches = () => {
  /** @type {Map<string, Map<string, Response>>} */
  const stores = new Map();
  /**
   * One bucket, created on first use.
   * @param {string} name - the bucket name
   * @returns {Map<string, Response>} the bucket
   * @throws {Error} never; the bucket exists once created
   */
  const bucket = (name) => {
    const existing = stores.get(name);
    if (existing !== undefined) {
      return existing;
    }
    /** @type {Map<string, Response>} */
    const created = new Map();
    stores.set(name, created);
    return created;
  };
  const storage = {
    keys: async () => {
      await roundTrip();
      return Array.from(stores, ([name]) => name);
    },
    delete: async (/** @type {string} */ name) => {
      await roundTrip();
      return stores.delete(name);
    },
    open: async (/** @type {string} */ name) => {
      await roundTrip();
      const store = bucket(name);
      const cache = {
        match: async (/** @type {string} */ key) => {
          await roundTrip();
          const response = store.get(key);
          return response === undefined ? undefined : response.clone();
        },
        put: async (/** @type {string} */ key, /** @type {Response} */ response) => {
          await roundTrip();
          assert.equal(response.status, 200, "Cache Storage only takes complete responses");
          store.set(key, response);
        },
        keys: async () => {
          await roundTrip();
          return Array.from(store, ([key]) => new Request(key));
        },
        delete: async (/** @type {Request} */ request) => {
          await roundTrip();
          return store.delete(request.url);
        },
        add: unused,
        addAll: unused,
        matchAll: unused,
      };
      return /** @type {Cache} */ (cache);
    },
  };
  return { stores, storage: /** @type {CacheStorage} */ (storage) };
};

await test("the cache is versioned by the data version, drops older versions and stores ranges as complete responses", async () => {
  const fake = fakeCaches();
  // Node has no Cache Storage; the fake stands in for the browser's global.
  Object.defineProperty(globalThis, "caches", { value: fake.storage, configurable: true, writable: true });
  await fake.storage.open("hf-old");
  await fake.storage.open("unrelated");
  const cache = await hf.openCache("202612170004");
  assert.deepEqual(Array.from(fake.stores, ([name]) => name).toSorted(byCodeUnits), ["hf-202612170004", "unrelated"]);
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    return partial(new Uint8Array([5, 6]), "bytes 100-101/1000");
  };
  /** @type {Parameters<typeof hf.cachedBytes>[0]} */
  const args = {
    cache,
    url: PINNED.dem,
    range: [100, 102],
    onBytes: ignore,
    onSlow: ignore,
  };
  assert.deepEqual([...(await hf.cachedBytes(args))], [5, 6]);
  assert.deepEqual([...(await hf.cachedBytes(args))], [5, 6]);
  assert.equal(counter.calls, 1);
  const bucket = fake.stores.get("hf-202612170004");
  assert.ok(bucket !== undefined && bucket.has(`${PINNED.dem}?range=100-102`));
});

await test("the files of other commits leave the cache, those of the session's pinned commits stay", async () => {
  // Regression: a dataset published again under the same alpinfans version kept its old commits' files for good.
  const fake = fakeCaches();
  Object.defineProperty(globalThis, "caches", { value: fake.storage, configurable: true, writable: true });
  const cache = await hf.openCache("202612170004");
  const old = {
    areas: PINNED.areas.replace(AREAS_SHA, "b".repeat(40)),
    dem: PINNED.dem.replace(DEM_SHA, "e".repeat(40)),
  };
  const keys = [
    `${PINNED.areas}index.json`,
    `${PINNED.dem}?range=0-16384`,
    `${old.areas}index.json`,
    `${old.dem}?range=0-16384`,
  ];
  for (const key of keys) {
    await cache.put(key, new Response(new Uint8Array([1]), { status: 200 }));
  }
  await hf.evictStale(cache, PINNED);
  const bucket = fake.stores.get("hf-202612170004");
  if (bucket === undefined) {
    throw new Error("the bucket is gone");
  }
  assert.deepEqual(
    Array.from(bucket, ([key]) => key),
    keys.slice(0, 2),
  );
});

/**
 * A run feature in the data build's schema.
 * @param {string} id - its id
 * @returns {{type: string, properties: Record<string, unknown>, geometry: Record<string, unknown>}} the feature
 */
const run = (id) => ({
  type: "Feature",
  properties: {
    kind: "run",
    id,
    name: "A",
    ref: "",
    diff: "easy",
    use: "downhill",
    groom: "",
    status: "operating",
    conv: "",
    area: "x",
    lit: 0,
    oneway: 0,
  },
  geometry: {
    type: "LineString",
    coordinates: [
      [10, 47],
      [10.01, 47.01],
    ],
  },
});

/**
 * An area file in the data build's schema.
 * @param {unknown[]} features - its features
 * @returns {Record<string, unknown>} the file
 */
const areaFile = (features) => ({
  type: "FeatureCollection",
  id: "x",
  name: "X",
  bbox: [10, 47, 10.1, 47.1],
  features,
});

await test("an area file is checked whole before anything filters it: any broken feature crashes", () => {
  // Regression: a malformed feature far from the resort was clipped away in the browser before the planner saw it.
  assert.equal(hf.parseArea(areaFile([run("a")])).id, "x");
  const broken = [
    { ...run("a"), properties: { ...run("a").properties, lit: "no" } },
    { ...run("a"), properties: { ...run("a").properties, extra: 1 } },
    { ...run("a"), geometry: { type: "LineString", coordinates: [[10, 47]] } },
    { ...run("a"), geometry: { type: "MultiLineString", coordinates: [] } },
    { ...run("a"), properties: { ...run("a").properties, kind: "building" } },
    { ...run("a"), type: "Point" },
  ];
  for (const feature of broken) {
    assert.throws(() => hf.parseArea(areaFile([feature])));
  }
  assert.throws(() => hf.parseArea(areaFile([run("a"), run("a")])), /duplicate/u);
  assert.throws(() => hf.parseArea({ ...areaFile([]), bbox: [10, 47, 9, 47.1] }), /west <= east/u);
  assert.throws(() => hf.parseArea({ ...areaFile([]), extra: true }), /holds the keys/u);
});

await test("the search index and the cell list are checked whole, the index in its order by downhill km", () => {
  const row = ["a", "A", "AT", 10, 47, [10, 47, 10.1, 47.1], 3, 12.5];
  assert.equal(hf.parseIndex([row, [...row.slice(0, 7), 2]]).length, 2);
  assert.throws(() => hf.parseIndex([[...row.slice(0, 7), 2], row]), /order by downhill_km/u);
  assert.throws(() => hf.parseIndex([row.slice(0, 7)]), /fields/u);
  assert.throws(() => hf.parseIndex([[...row.slice(0, 6), "3", 12.5]]), /finite number/u);
  assert.equal(hf.parseCells([["40_190", [10, 47, 10.25, 47.25]]]).length, 1);
  assert.throws(() => hf.parseCells([["40_190", [10, 47, 10.25]]]), /finite numbers/u);
  assert.throws(() => hf.parseCells({}), /no array/u);
});

await test("the area schema the browser checks is the planner's, key for key", () => {
  const source = readFileSync(new URL("../../../src/skicore/areas.py", import.meta.url), "utf8");
  /**
   * The quoted names of one one-line tuple of areas.py, in order.
   * @param {string} name - the constant
   * @returns {string[]} its names
   */
  const names = (name) => {
    const line = source.split("\n").find((text) => text.startsWith(`${name} = (`));
    if (line === undefined) {
      throw new Error(`areas.py defines no tuple ${name}`);
    }
    return Array.from(line.matchAll(/"(?<key>[a-z_]+)"/gu), (match) => String(match[1]));
  };
  for (const [kind, prefix] of /** @type {const} */ ([
    ["lift", "LIFT"],
    ["run", "RUN"],
  ])) {
    assert.deepEqual(hf.FEATURE_SCHEMA[kind].texts, names(`${prefix}_TEXTS`));
    assert.deepEqual(hf.FEATURE_SCHEMA[kind].numbers, names(`${prefix}_NUMBERS`));
  }
});

await test("version.json without its required keys is a broken contract", async () => {
  network.impl = async () => {
    await roundTrip();
    return ok(new TextEncoder().encode(JSON.stringify({ alpinfans_version: "1" })), 200);
  };
  await assert.rejects(hf.fetchVersion({ pinned: PINNED, onBytes: ignore, onSlow: ignore }), /lacks built_utc/u);
});

await test("a session pins each dataset to the commit its main branch names once, and reads every file there", async () => {
  /** @type {string[]} */
  const asked = [];
  network.impl = async (input) => {
    await roundTrip();
    const url = urlOf(input);
    asked.push(url);
    const sha = url.includes("alps_eurodem") ? DEM_SHA : AREAS_SHA;
    return ok(new TextEncoder().encode(JSON.stringify({ id: "x", sha })), 200);
  };
  const pinned = await hf.pinRevisions({ onBytes: ignore, onSlow: ignore });
  assert.deepEqual(asked.toSorted(byCodeUnits), [hf.revisionUrl(hf.AREAS_REPO), hf.revisionUrl(hf.DEM_REPO)]);
  assert.deepEqual(pinned, PINNED);
  assert.equal(
    hf.areaUrl(pinned, "7b2a59ce"),
    `https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas/resolve/${AREAS_SHA}/areas/7b/7b2a59ce.geojson`,
  );
  assert.equal(
    hf.cellUrl(pinned, "40_190"),
    `https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas/resolve/${AREAS_SHA}/unassigned/40_190.geojson`,
  );
});

await test("a revision answer without a commit sha is a broken contract", async () => {
  network.impl = async () => {
    await roundTrip();
    return ok(new TextEncoder().encode(JSON.stringify({ id: "x", sha: "main" })), 200);
  };
  await assert.rejects(hf.pinRevisions({ onBytes: ignore, onSlow: ignore }), /names no commit sha/u);
});

await test("a permanent failure (a missing file) reaches the crash screen at once, without retries", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    return new Response("gone", { status: 404 });
  };
  const { result } = await drive(
    hf.fetchWithRetry({ url: "https://huggingface.co/x/gone", range: null, onBytes: ignore, onSlow: ignore }),
  );
  await assert.rejects(result, /HTTP 404/u);
  mock.timers.reset();
  assert.equal(counter.calls, 1);
});

await test("an exception of a progress observer reaches the crash screen at once, never retried as a network failure", async () => {
  // Regression: the retry caught every failure of an attempt, so a broken observer of the app's own was retried as a transport failure.
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    return ok(new Uint8Array([1, 2, 3]), 200);
  };
  const broken = new RangeError("the progress bar broke");
  const { result } = await drive(
    hf.fetchWithRetry({
      url: "https://huggingface.co/x/observer",
      range: null,
      onBytes: () => {
        throw broken;
      },
      onSlow: ignore,
    }),
  );
  await assert.rejects(result, (thrown) => thrown === broken);
  mock.timers.reset();
  assert.equal(counter.calls, 1);
});

await test("a body cut short is a dropped connection and is retried, never accepted", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    const body = counter.calls === 1 ? [1, 2] : [1, 2, 3];
    return new Response(new Uint8Array(body), {
      status: 200,
      headers: { "content-length": "3", "content-type": "application/json" },
    });
  };
  const { result } = await drive(
    hf.fetchWithRetry({ url: "https://huggingface.co/x/cut", range: null, onBytes: ignore, onSlow: ignore }),
  );
  const { bytes } = await result;
  mock.timers.reset();
  assert.equal(counter.calls, 2);
  assert.deepEqual([...bytes], [1, 2, 3]);
});
