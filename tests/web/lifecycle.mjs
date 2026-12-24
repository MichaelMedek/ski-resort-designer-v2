/*
The one lifecycle of the local static server the laptop tools drive: it starts, it answers, the work runs, and the server stops whatever the work does.
A launcher never waits on a server that has died and never takes another failure for "not up yet": only a refused connection is.
*/
import process from "node:process";
import { setTimeout as sleep } from "node:timers/promises";
import { spawn } from "node:child_process";

const POLL_MS = 200;

/**
 * Whether a fetch failed only because nothing listens on the port yet.
 * @param {unknown} error - what the fetch threw
 * @returns {boolean} true for a refused connection
 */
const isRefused = (error) =>
  error instanceof TypeError &&
  typeof error.cause === "object" &&
  error.cause !== null &&
  "code" in error.cause &&
  error.cause.code === "ECONNREFUSED";

/**
 * The server's answer to a page, or null while nothing listens yet; every other failure is thrown.
 * @param {string} url - the page
 * @returns {Promise<Response | null>} the answer
 */
const answer = async (url) => {
  try {
    return await fetch(url, { cache: "no-store" });
  } catch (error) {
    if (isRefused(error)) {
      return null;
    } else if (!isRefused(error)) {
      throw error;
    } else {
      throw new Error("unreachable: a fetch failure is a refused connection or not", { cause: error });
    }
  }
};

/**
 * Resolve once the server answers its index page, polling while nothing listens yet.
 * @param {string} url - the index page
 * @param {{hasExited: boolean}} server - whether the server process has exited
 * @returns {Promise<void>} resolves when the server is up
 * @throws {Error} when the server exits first or answers with an error
 */
const waitUntilUp = async (url, server) => {
  if (server.hasExited) {
    throw new Error("the local server exited before it answered");
  } else if (!server.hasExited) {
    const response = await answer(url);
    if (response === null) {
      await sleep(POLL_MS);
      await waitUntilUp(url, server);
    } else if (response.ok) {
      // The server answers: the work can start.
    } else if (!response.ok) {
      throw new Error(`the local server answered ${String(response.status)}`);
    } else {
      throw new Error("unreachable: the server answers or not");
    }
  } else {
    throw new Error("unreachable: the server has exited or not");
  }
};

/**
 * Run work against the local server on a port: start it, wait until it answers, run the work and stop the server, also when the work fails.
 * @template T
 * @param {string} port - the port
 * @param {"inherit" | "ignore"} stdio - where the server's output goes
 * @param {() => Promise<T>} work - the work
 * @returns {Promise<T>} what the work returns
 */
export const withServer = async (port, stdio, work) => {
  const child = spawn(process.execPath, [new URL("server.mjs", import.meta.url).pathname, port], { stdio });
  const server = { hasExited: false };
  child.on("exit", () => {
    server.hasExited = true;
  });
  try {
    await waitUntilUp(`http://localhost:${port}/index.html`, server);
    return await work();
  } finally {
    child.kill();
  }
};
