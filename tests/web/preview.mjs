/*
Local preview of the app on the local data build: serves docs/ and opens Chrome with the Hugging Face dataset answered from data/hf/ and DEM ranges from the cached alps_dem.tif (the dataset is built locally before upload).
Usage: npm run preview from the repo root (close the browser window to stop)
*/
import { LOCAL_HF, TILE_PATTERN, installRoutes } from "./e2e/routes.mjs";
import { chromium } from "@playwright/test";
import { withServer } from "./lifecycle.mjs";
import { homedir } from "node:os";
import path from "node:path";

const PORT = "8000";

await withServer(PORT, "inherit", async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: false });
  const closed = new Promise((resolve) => {
    browser.on("disconnected", resolve);
  });
  const context = await browser.newContext({ viewport: null });
  await installRoutes(context, { hfRoot: LOCAL_HF, overrides: {} });
  // The preview shows the real OpenTopoMap base map.
  await context.unroute(TILE_PATTERN);
  const page = await context.newPage();
  // Playwright keeps a download in a temporary folder of its own; a saved design goes to the Downloads folder instead.
  page.on("download", (download) => {
    void download.saveAs(path.join(homedir(), "Downloads", download.suggestedFilename()));
  });
  await page.goto(`http://localhost:${PORT}/`);
  await closed;
});
