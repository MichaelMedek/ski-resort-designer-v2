/*
Local preview of the app on the local data build: serves docs/ and opens Chrome with the Hugging Face dataset answered from data/hf/ and DEM ranges from the cached alps_dem.tif (the dataset is built locally before upload).
Usage: node preview.mjs (close the browser window to stop)
*/
import { LOCAL_HF, TILE_PATTERN, installRoutes } from "./e2e/routes.mjs";
import { chromium } from "@playwright/test";
import process from "node:process";
import { setTimeout as sleep } from "node:timers/promises";
import { spawn } from "node:child_process";

const PORT = "8000";
const POLL_MS = 200;
const INDEX_URL = `http://localhost:${PORT}/index.html`;
const serverScript = new URL("server.mjs", import.meta.url);
const server = spawn(process.execPath, [serverScript.pathname, PORT], { stdio: "inherit" });

/**
 * Whether the server answers its index page.
 * @returns {Promise<boolean>} true once the page loads, false while the connection is refused
 */
const isServerUp = async () => {
  try {
    const response = await fetch(INDEX_URL);
    return response.ok;
  } catch {
    return false;
  }
};

/**
 * Resolve once the server answers, polling at a fixed interval.
 * @returns {Promise<void>} resolves when the server is up
 */
const waitForServer = async () => {
  const up = await isServerUp();
  if (!up) {
    await sleep(POLL_MS);
    await waitForServer();
  } else if (up) {
    // The server answers: the preview opens.
  } else {
    throw new Error("unreachable: the server is up or not");
  }
};

await waitForServer();
const browser = await chromium.launch({ channel: "chrome", headless: false });
const context = await browser.newContext({ viewport: null });
await installRoutes(context, { hfRoot: LOCAL_HF, overrides: {} });
// The preview shows the real OpenTopoMap base map.
await context.unroute(TILE_PATTERN);
const page = await context.newPage();
await page.goto(`http://localhost:${PORT}/`);
browser.on("disconnected", () => server.kill());
