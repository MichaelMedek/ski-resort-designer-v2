// Temporary config of the countdown agent: the ski spec and its diagnostics on a server of their own, removed when done.
import { defineConfig } from "@playwright/test";
import base from "./playwright.config.mjs";

const PORT = "8263";

export default defineConfig({
  ...base,
  testDir: "./",
  testMatch: /(?:e2e\/ski|countdown_diag\/[a-z_]+)\.spec\.mjs/u,
  use: { ...base.use, baseURL: `http://localhost:${PORT}/` },
  webServer: {
    command: `node server.mjs ${PORT}`,
    url: `http://localhost:${PORT}/index.html`,
    reuseExistingServer: false,
  },
});
