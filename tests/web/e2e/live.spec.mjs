/*
Live smoke test against the real Hugging Face hosts through the page's own Content-Security-Policy, so a change of the storage redirect hosts fails here instead of crashing for users.
Runs only with LIVE=1.
*/
import { expect, test } from "@playwright/test";
import process from "node:process";

test.skip(process.env["LIVE"] !== "1", "set LIVE=1 to run against the live network");

test("the pinned revisions, an area file and a DEM range load through the deployed CSP", async ({ page }) => {
  /** @type {string[]} */
  const violations = [];
  page.on("console", (message) => {
    if (message.type() === "error") {
      violations.push(message.text());
    } else if (message.type() !== "error") {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  });
  await page.goto("./");
  const result = await page.evaluate(async (specifier) => {
    /** @type {Promise<unknown>} */
    const loading = import(specifier);
    const hf =
      /** @type {typeof import("../../../docs/js/hf.mjs")} */
      (await loading);
    /**
     * Download one file or byte range through the app's client.
     * @param {string} url - the file's address
     * @param {[number, number] | null} range - the half-open byte range, or null for the whole file
     * @returns {Promise<Uint8Array>} the bytes
     */
    const get = async (url, range) => {
      const { bytes } = await hf.fetchWithRetry({ url, range, onBytes: () => {}, onSlow: () => {} });
      return bytes;
    };
    const pinned = await hf.pinRevisions({ onBytes: () => {}, onSlow: () => {} });
    const version = await hf.fetchVersion({ pinned, onBytes: () => {}, onSlow: () => {} });
    /** @type {unknown} */
    const parsed = JSON.parse(new TextDecoder().decode(await get(`${pinned.areas}index.json`, null)));
    const [[firstId]] =
      /** @type {[[string]]} */
      (parsed);
    const area = await get(hf.areaUrl(pinned, new Set([firstId]), firstId), null);
    const dem = await get(pinned.dem, [0, 8]);
    return { version: version.alpinfans_version, area: area.length, dem: [...dem.slice(0, 4)] };
  }, "./js/hf.mjs");
  expect(result.area).toBeGreaterThan(0);
  expect(result.dem).toEqual([0x49, 0x49, 0x2a, 0x00]);
  expect(violations.filter((violation) => violation.includes("Content Security Policy"))).toEqual([]);
});
