import { defineConfig } from "@playwright/test";

const PORT = "8124";
const TEST_TIMEOUT_MS = 300_000;
const EXPECT_TIMEOUT_MS = 120_000;
const VIEWPORT_WIDTH = 1440;
const VIEWPORT_HEIGHT = 900;

export default defineConfig({
  testDir: "./e2e",
  testMatch: /\.spec\.mjs/u,
  timeout: TEST_TIMEOUT_MS,
  expect: { timeout: EXPECT_TIMEOUT_MS },
  // Every test opens its own page against a stateless static server, so the shards split per test, not per file.
  fullyParallel: true,
  workers: 1,
  reporter: "list",
  use: {
    channel: "chrome",
    baseURL: `http://localhost:${PORT}/`,
    viewport: { width: VIEWPORT_WIDTH, height: VIEWPORT_HEIGHT },
    acceptDownloads: true,
  },
  webServer: {
    command: `node server.mjs ${PORT}`,
    url: `http://localhost:${PORT}/index.html`,
    reuseExistingServer: true,
  },
});
