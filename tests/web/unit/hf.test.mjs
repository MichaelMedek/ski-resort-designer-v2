// The Hugging Face client: bounded retry with linear backoff and the no-progress watchdog; it keeps no download.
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
  } else if (init !== undefined) {
    return init;
  } else {
    throw new Error("unreachable: the request carries options or not");
  }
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
  } else if (!watch.isSettled) {
    await setImmediate();
    mock.timers.tick(250);
    return tickUntilSettled(watch, elapsed + 250);
  } else {
    throw new Error("unreachable: the download is settled or not");
  }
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
  } else if (input instanceof URL) {
    return input.href;
  } else if (input instanceof Request) {
    return input.url;
  } else {
    throw new Error("unreachable: a fetch input is a string, a URL or a request");
  }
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
const byCodeUnits = (left, right) => {
  if (left < right) {
    return -1;
  } else if (left >= right) {
    return Number(left > right);
  } else {
    throw new Error("unreachable: two strings are ordered");
  }
};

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
    } else if (counter.calls >= 3) {
      return ok(new Uint8Array([1, 2, 3]), 200);
    } else {
      throw new Error("unreachable: the network is down or up");
    }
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

await test("a retry reads the body again but its progress never goes back", async () => {
  // Regression: a retry restarted the reported bytes at 0, so the bar of a multi-file stage fell back.
  mock.timers.enable({ apis: ["setTimeout"] });
  const counter = { calls: 0 };
  const whole = new Uint8Array([1, 2, 3, 4]);
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    if (counter.calls === 1) {
      return new Response(whole.slice(0, 3), { status: 200, headers: { "content-length": "4" } });
    } else if (counter.calls > 1) {
      return ok(whole, 200);
    } else {
      throw new Error("unreachable: the first attempt or a later one");
    }
  };
  /** @type {number[]} */
  const seen = [];
  const { result } = await drive(
    hf.fetchWithRetry({
      url: "https://huggingface.co/x/again",
      range: null,
      onBytes: (received) => {
        seen.push(received);
      },
      onSlow: ignore,
    }),
  );
  const { bytes } = await result;
  mock.timers.reset();
  assert.deepEqual([...bytes], [1, 2, 3, 4]);
  assert.equal(counter.calls, 2);
  assert.ok(
    seen.every((received, position) => position === 0 || received >= Number(seen[position - 1])),
    seen.join(", "),
  );
  assert.equal(seen.at(-1), 4);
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
    } else if (counter.calls <= 1) {
      const { signal } = requestInit(init);
      if (signal === undefined || signal === null) {
        throw new Error("the download carries no abort signal");
      } else if (signal !== undefined && signal !== null) {
        const body = new ReadableStream({
          start(controller) {
            signal.addEventListener("abort", () => {
              controller.error(new DOMException("aborted", "AbortError"));
            });
          },
        });
        return new Response(body, { status: 200 });
      } else {
        throw new Error("unreachable: the download carries an abort signal or not");
      }
    } else {
      throw new Error("unreachable: a call is the first or a later one");
    }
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
    } else if (headers !== undefined && !(headers instanceof Headers) && !Array.isArray(headers)) {
      assert.equal(headers["Range"], "bytes=10-13");
      return partial(new Uint8Array([1, 2, 3, 4]), "bytes 10-13/100");
    } else {
      throw new Error("unreachable: the range request carries a plain header object or not");
    }
  };
  const { bytes } = await hf.fetchWithRetry({
    url: "https://huggingface.co/x/d",
    range: [10, 14],
    onBytes: ignore,
    onSlow: ignore,
  });
  assert.equal(bytes.length, 4);
});

await test("a partial answer that names other bytes is a broken contract: no retry, nothing decoded", async () => {
  // Regression: the bytes of a range were decoded without checking which bytes the server sent.
  for (const contentRange of [null, "bytes 0-3/100", "bytes 10-12/100", "bytes 10-13/12", "items 10-13/100"]) {
    const counter = { calls: 0 };
    network.impl = async () => {
      await roundTrip();
      counter.calls += 1;
      const bytes = new Uint8Array([1, 2, 3, 4]);
      if (contentRange === null) {
        return new Response(bytes, { status: 206, headers: { "content-length": "4" } });
      } else if (contentRange !== null) {
        return partial(bytes, contentRange);
      } else {
        throw new Error("unreachable: a partial answer names its bytes or not");
      }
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

await test("nothing is stored beyond the session: every download of a range reaches the network", async () => {
  const counter = { calls: 0 };
  network.impl = async () => {
    await roundTrip();
    counter.calls += 1;
    return partial(new Uint8Array([5, 6]), "bytes 100-101/1000");
  };
  /** @type {Parameters<typeof hf.downloadBytes>[0]} */
  const args = { url: PINNED.dem, range: [100, 102], onBytes: ignore, onSlow: ignore };
  assert.deepEqual([...(await hf.downloadBytes(args))], [5, 6]);
  assert.deepEqual([...(await hf.downloadBytes(args))], [5, 6]);
  assert.equal(counter.calls, 2);
  assert.equal("openCache" in hf, false);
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
  places: [],
});

await test("an area file is checked whole before anything filters it: any broken feature crashes", () => {
  // Regression: a malformed feature far from the resort was clipped away in the browser before the planner saw it.
  assert.equal(hf.parseArea(areaFile([run("a")])).id, "x");
  const broken = [
    { ...run("a"), properties: { ...run("a").properties, lit: "no" } },
    { ...run("a"), properties: { ...run("a").properties, lit: undefined } },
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

await test("the search index is checked whole, in its order by downhill km", () => {
  const row = ["a", "A", "AT", 10, 47, [10, 47, 10.1, 47.1], 3, 12.5];
  assert.equal(hf.parseIndex([row, [...row.slice(0, 7), 2]]).length, 2);
  assert.throws(() => hf.parseIndex([[...row.slice(0, 7), 2], row]), /order by downhill_km/u);
  assert.throws(() => hf.parseIndex([row.slice(0, 7)]), /fields/u);
  assert.throws(() => hf.parseIndex([[...row.slice(0, 6), "3", 12.5]]), /finite number/u);
  assert.throws(() => hf.parseIndex([[...row.slice(0, 5), [10, 47, 10.1], 3, 12.5]]), /finite numbers/u);
  assert.throws(() => hf.parseIndex({}), /no array/u);
  // The data build lists only designable areas inside the terrain; any other row is a broken contract, never filtered.
  // Regression: an empty alpinfans entry ("Silvretta Arena Ischgl/Samnaun", 0 lifts, 0 km) showed as a second Ischgl.
  assert.throws(() => hf.parseIndex([[...row.slice(0, 6), 0, 0]]), /neither a lift nor a downhill kilometre/u);
  assert.equal(hf.parseIndex([[...row.slice(0, 6), 0, 0.5]]).length, 1);
  assert.equal(hf.parseIndex([[...row.slice(0, 6), 1, 0]]).length, 1);
  assert.throws(() => hf.parseIndex([["x", "X", "DE", 18, 50, [18, 50, 18.1, 50.1], 1, 1]]), /outside the terrain/u);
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
    } else if (line !== undefined) {
      return Array.from(line.matchAll(/"(?<key>[a-z_]+)"/gu), (match) => String(match[1]));
    } else {
      throw new Error("unreachable: areas.py defines the tuple or not");
    }
  };
  for (const [kind, prefix] of /** @type {const} */ ([
    ["lift", "LIFT"],
    ["run", "RUN"],
  ])) {
    assert.deepEqual(hf.FEATURE_SCHEMA[kind].texts, names(`${prefix}_TEXTS`));
    assert.deepEqual(hf.FEATURE_SCHEMA[kind].numbers, names(`${prefix}_NUMBERS`));
    assert.deepEqual(hf.FEATURE_SCHEMA[kind].required, names(`${prefix}_REQUIRED`));
  }
  assert.deepEqual(hf.FEATURE_SCHEMA.lift.published, names("LIFT_PUBLISHED"));
});

await test("a feature carries every attribute the source publishes, and null where it omits a number the planner never reads", () => {
  // Regression: the build wrote an invented 0 or "" for an omitted attribute and copied only a fixed key list.
  const omitted = { ...run("a"), properties: { ...run("a").properties, lit: null, operator: "Bergbahnen" } };
  assert.equal(hf.parseArea(areaFile([omitted])).id, "x");
  const lift = {
    type: "Feature",
    geometry: {
      type: "LineString",
      coordinates: [
        [10, 47],
        [10.01, 47.01],
      ],
    },
    properties: {
      kind: "lift",
      id: "l",
      name: "L",
      ref: "",
      type: "chair_lift",
      status: "operating",
      area: "",
      capacity: 2400,
      duration: 300,
      occupancy: 6,
      bubble: 0,
      heating: 0,
      sections: 1,
      length: 1500,
      ele_min: null,
      ele_max: null,
    },
  };
  assert.equal(hf.parseArea(areaFile([lift])).id, "x");
  // A number the planner reads is always published: alpinfans writes 0 for an unpublished one, never null.
  assert.throws(
    () => hf.parseArea(areaFile([{ ...lift, properties: { ...lift.properties, capacity: null } }])),
    /capacity/u,
  );
});

await test("a text the source omits is null and parses, while a feature's identity and a lift's type never are", () => {
  // Regression: the build writes null for an omitted contract text, which the browser took for a broken file.
  const unnamed = { ...run("a"), properties: { ...run("a").properties, name: null, ref: null, groom: null } };
  assert.equal(hf.parseArea(areaFile([unnamed])).id, "x");
  const anonymous = { ...run("a"), properties: { ...run("a").properties, id: null } };
  assert.throws(() => hf.parseArea(areaFile([anonymous])), /id is no string/u);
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
    let sha = AREAS_SHA;
    if (url.includes("alps_eurodem")) {
      sha = DEM_SHA;
    } else if (!url.includes("alps_eurodem")) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    return ok(new TextEncoder().encode(JSON.stringify({ id: "x", sha })), 200);
  };
  const pinned = await hf.pinRevisions({ onBytes: ignore, onSlow: ignore });
  assert.deepEqual(asked.toSorted(byCodeUnits), [hf.revisionUrl(hf.AREAS_REPO), hf.revisionUrl(hf.DEM_REPO)]);
  assert.deepEqual(pinned, PINNED);
  assert.equal(
    hf.areaUrl(pinned, new Set(["7b2a59ce"]), "7b2a59ce"),
    `https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas/resolve/${AREAS_SHA}/areas/7b/7b2a59ce.geojson`,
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
    let body = [1, 2, 3];
    if (counter.calls === 1) {
      body = [1, 2];
    } else if (counter.calls !== 1) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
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

await test("an area file is named only for an id of the search index, so a design file cannot reach another file or dataset", () => {
  const ids = new Set(["7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797"]);
  assert.match(hf.areaUrl(PINNED, ids, "7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797"), /areas\/7b\/7b2a59ce/u);
  // Regression: a traversal id from a design file built a URL into another Hugging Face dataset.
  assert.throws(
    () => hf.areaUrl(PINNED, ids, "../../../../../datasets/attacker/evilds/resolve/main/x"),
    hf.ContractError,
  );
  assert.throws(() => hf.areaUrl(PINNED, ids, "0000000000000000000000000000000000000000"), hf.ContractError);
});

await test("a download starts only at Hugging Face or the app's own folder", async () => {
  network.impl = async () => {
    await roundTrip();
    throw new Error("a foreign download reached the network");
  };
  await assert.rejects(
    hf.fetchWithRetry({ url: "https://evil.example/x", range: null, onBytes: ignore, onSlow: ignore }),
    /outside Hugging Face/u,
  );
});

await test("a vendored runtime file must match the SHA-256 its manifest pins", async () => {
  const bytes = new TextEncoder().encode("abc");
  const sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  assert.equal(await hf.checkedVendored({ path: "pyodide/x.whl", bytes, sha256 }), bytes);
  await assert.rejects(
    hf.checkedVendored({ path: "pyodide/x.whl", bytes: new TextEncoder().encode("abd"), sha256 }),
    hf.ContractError,
  );
});

await test("every controlled download bypasses the browser's HTTP cache, since the browser keeps only the current design", async () => {
  // Regression: downloads used the default HTTP caching, which keeps HF files and the runtime on the device.
  /** @type {(RequestInit | undefined)[]} */
  const inits = [];
  network.impl = async (_input, init) => {
    inits.push(init);
    await roundTrip();
    const isRange = inits.length > 1;
    const isWhole = !isRange;
    if (isWhole) {
      return ok(Uint8Array.from([1, 2]), 200);
    } else if (isRange) {
      return partial(Uint8Array.from([1, 2]), "bytes 0-1/10");
    } else {
      throw new Error("unreachable: a request is a range or a whole file");
    }
  };
  await hf.fetchWithRetry({ url: "https://huggingface.co/x/nostore", range: null, onBytes: ignore, onSlow: ignore });
  await hf.fetchWithRetry({ url: "https://huggingface.co/x/nostore", range: [0, 2], onBytes: ignore, onSlow: ignore });
  assert.deepEqual(
    inits.map((init) => requestInit(init).cache),
    ["no-store", "no-store"],
  );
});
