// The crash screen: a broken contract or an internal error stops the app with what failed, Reload, which starts the app anew with the design the browser keeps, and 🗑️ Start empty, which clears that design first, so a kept design that cannot load never locks the app.
const status = { hasCrashed: false };

/**
 * The element a selector names inside a root, checked against the type the page defines for it.
 * @template {Element} T
 * @param {ParentNode} root - where to look
 * @param {string} selector - the CSS selector
 * @param {new () => T} type - the element class the page defines there
 * @returns {T} the element
 */
export const requireElement = (root, selector, type) => {
  const found = root.querySelector(selector);
  if (!(found instanceof type)) {
    throw new TypeError(`the page has no ${type.name} ${selector}`);
  } else if (found instanceof type) {
    return found;
  } else {
    throw new Error("unreachable: the found node is of the type or not");
  }
};

/**
 * The text a failure shows: its stack when it carries one, otherwise the given description.
 * @param {unknown} reason - what was thrown or rejected
 * @param {string} description - the text of a failure without a stack
 * @returns {string} the text for the crash screen
 */
export const failureText = (reason, description) => {
  const hasStack =
    typeof reason === "object" && reason !== null && "stack" in reason && typeof reason.stack === "string";
  const lacksStack = !hasStack;
  if (hasStack) {
    return String(reason.stack);
  } else if (lacksStack) {
    return description;
  } else {
    throw new Error("unreachable: a failure carries a stack or not");
  }
};

/**
 * Whether the crash screen is up.
 * @returns {boolean} true once the app has crashed
 */
export const isCrashed = () => status.hasCrashed;

/**
 * Stop the app with the crash screen; only the first crash shows.
 * @param {string} what - what failed
 * @param {string} message - the details
 */
export const crash = (what, message) => {
  if (status.hasCrashed) {
    // Only the first crash shows.
  } else if (!status.hasCrashed) {
    status.hasCrashed = true;
    const overlay = requireElement(document, "#crash", HTMLElement);
    requireElement(overlay, "[data-crash-what]", HTMLElement).textContent = what;
    requireElement(overlay, "[data-crash-message]", HTMLElement).textContent = message;
    overlay.hidden = false;
    requireElement(overlay, "[data-crash-reload]", HTMLButtonElement).focus();
  } else {
    throw new Error("unreachable: the app has crashed or not");
  }
};

// CHOICE architecture: a hover hint shows only where the primary pointer hovers, as a mouse does; a touch screen cannot hover, so it never pops one up.
const HOVERING_POINTER = "(hover: hover) and (pointer: fine)";

/**
 * Show a control's hover hint where a pointer hovers, and none on a touch screen.
 * @param {HTMLElement} element - the control
 * @param {string} text - its hint
 */
export const showHint = (element, text) => {
  const hovers = matchMedia(HOVERING_POINTER).matches;
  if (hovers) {
    element.title = text;
  } else if (!hovers) {
    element.removeAttribute("title");
  } else {
    throw new Error("unreachable: the pointer hovers or not");
  }
};

/**
 * Wire the Reload and Start empty buttons and turn every uncaught error and rejection into the crash screen.
 * @param {() => void} clearApp - empty the app to its start once the user confirms, as 🗑️ Clear does
 */
export const installCrashHandlers = (clearApp) => {
  const reload = requireElement(document, "#crash [data-crash-reload]", HTMLButtonElement);
  const empty = requireElement(document, "#crash [data-crash-empty]", HTMLButtonElement);
  showHint(reload, "Reload the app with the kept design");
  showHint(empty, "Clear the kept design and start empty");
  reload.addEventListener("click", () => {
    location.reload();
  });
  empty.addEventListener("click", () => {
    clearApp();
  });
  addEventListener("error", (event) => {
    crash("Internal error", failureText(event.error, event.message));
  });
  addEventListener("unhandledrejection", (event) => {
    crash("Internal error", failureText(event.reason, String(event.reason)));
  });
};
