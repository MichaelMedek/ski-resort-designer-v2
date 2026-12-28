import base from "./playwright.config.mjs";
import { defineConfig } from "@playwright/test";

const PORT = "8211";

export default defineConfig({
  ...base,
  use: { ...base.use, baseURL: `http://localhost:${PORT}/` },
  webServer: {
    command: `node server.mjs ${PORT}`,
    url: `http://localhost:${PORT}/index.html`,
    reuseExistingServer: false,
  },
});
