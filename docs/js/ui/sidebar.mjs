// The sidebar: search, build-mode buttons, Undo, Reset view, Save and Load, and the resort summary.
import { COLOURS, COLOUR_EMOJI, LIFT_EMOJI } from "../planner.mjs";
import { findObject, fmtKm, fmtM, kmByColour, liftTypeName, liftsByType, searchIndex } from "../state.mjs";
import { itemAt, present } from "../strict.mjs";
import { requireElement } from "../crash.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../state.mjs").IndexRow} IndexRow
 * @typedef {import("../protocol.mjs").State} State
 * @typedef {import("../protocol.mjs").Summary} Summary
 */

const MATCH_LIMIT = 8;

/**
 * A data attribute every element of its kind carries.
 * @param {HTMLElement} element - the element
 * @param {string} key - the data key
 * @returns {string} its value
 * @throws {Error} when the element lacks it
 */
const dataOf = (element, key) => {
  const value = element.dataset[key];
  if (value === undefined) {
    throw new Error(`a sidebar button lacks data-${key}`);
  }
  return value;
};

/**
 * The buttons of the sidebar that carry a data attribute.
 * @param {HTMLElement} root - the sidebar
 * @param {string} selector - the selector
 * @returns {HTMLButtonElement[]} the buttons
 */
const buttons = (root, selector) =>
  [...root.querySelectorAll(selector)].filter((node) => node instanceof HTMLButtonElement);

/**
 * The search with its matches: typing lists them, the arrow keys move the highlight, Enter or a click loads one.
 * @param {App} app - the app
 * @param {HTMLElement} root - the sidebar
 */
const wireSearch = (app, root) => {
  const search = requireElement(root, "#search", HTMLInputElement);
  const list = requireElement(root, "#matches", HTMLElement);
  /**
   * @type {{matches: IndexRow[], highlight: number}}
   */
  const shown = { matches: [], highlight: 0 };

  /**
   * Show the matches with the highlighted one marked.
   */
  function showMatches() {
    list.replaceChildren(
      ...shown.matches.map((row, position) => {
        const item = document.createElement("li");
        item.textContent = `${row[1]} (${row[2]}) · ${row[7]} km`;
        if (position === shown.highlight) {
          item.className = "active";
        }
        item.addEventListener("click", () => {
          choose(row);
        });
        return item;
      }),
    );
  }
  /**
   * Enter on the highlighted match and a click on any match are the same choice.
   * @param {IndexRow} row - the chosen resort
   */
  function choose(row) {
    if (app.busy) {
      return;
    }
    shown.matches = [];
    search.value = "";
    showMatches();
    app.actions.loadResort(row);
  }
  search.addEventListener("input", () => {
    shown.matches = searchIndex(present(app.index, "the index"), search.value, MATCH_LIMIT);
    shown.highlight = 0;
    showMatches();
  });
  search.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (shown.matches.length > 0) {
        shown.highlight =
          (shown.highlight + (event.key === "ArrowDown" ? 1 : shown.matches.length - 1)) % shown.matches.length;
      }
      showMatches();
    } else if (event.key === "Enter" && shown.matches.length > 0) {
      choose(itemAt(shown.matches, shown.highlight));
    }
  });
};

/**
 * Wire the mode, lift, Undo, Reset view, Save and Load buttons.
 * @param {App} app - the app
 * @param {HTMLElement} root - the sidebar
 */
const wireButtons = (app, root) => {
  const fileInput = requireElement(root, "#load-file", HTMLInputElement);
  for (const modeButton of buttons(root, "[data-mode]")) {
    modeButton.addEventListener("click", () => {
      app.actions.toggleMode(dataOf(modeButton, "mode"));
    });
  }
  for (const liftButton of buttons(root, "[data-lift]")) {
    liftButton.addEventListener("click", () => {
      app.actions.liftButton(dataOf(liftButton, "lift"));
    });
  }
  requireElement(root, "#undo", HTMLButtonElement).addEventListener("click", () => {
    app.actions.undo();
  });
  requireElement(root, "#reset-view", HTMLButtonElement).addEventListener("click", () => {
    app.actions.resetView();
  });
  requireElement(root, "#save", HTMLButtonElement).addEventListener("click", () => {
    app.actions.save();
  });
  requireElement(root, "#load", HTMLButtonElement).addEventListener("click", () => {
    fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    const file = present(fileInput.files, "the chosen files").item(0);
    fileInput.value = "";
    app.actions.loadProject(present(file, "the chosen file"));
  });
};

/**
 * The resort summary.
 * @param {State} state - the planner state
 * @returns {HTMLElement} the summary
 */
function summary(state) {
  const totals = state.summary;
  if (totals === null) {
    const prompt = document.createElement("p");
    prompt.textContent = "Search a resort to start.";
    return prompt;
  }
  const div = document.createElement("div");
  /**
   * One summary line.
   * @param {string} text - its text
   * @param {string} [cls] - its class
   */
  const line = (text, cls) => {
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    if (cls !== undefined) {
      paragraph.className = cls;
    }
    div.append(paragraph);
  };
  line(`${totals.n_slopes} slopes · ${totals.n_lifts} lifts`);
  line(`⚠️ ${totals.n_disconnected} disconnected · ${totals.n_one_way} one-way`, "badges");
  if (totals.n_slopes + totals.n_lifts === 0) {
    return div;
  }
  designLines(totals, line);
  return div;
}

/**
 * The elevation, slope and lift lines of a summary of a design with objects.
 * @param {Summary} totals - the summary
 * @param {(text: string) => void} line - appends one line
 */
function designLines(totals, line) {
  const km = kmByColour(totals.km_by_class);
  line(
    `Elevation ${fmtM(present(totals.z_min, "the lowest node"))} – ${fmtM(present(totals.z_max, "the highest node"))}`,
  );
  line(
    `Slopes: ${fmtKm(totals.total_slope_length)}, ${fmtM(totals.total_drop)} drop, greatest descent ${fmtM(totals.greatest_descent)}`,
  );
  line(COLOURS.map((colour) => `${COLOUR_EMOJI[colour]} ${km[colour].toFixed(1)} km`).join("  "));
  line(`Lifts: ${fmtKm(totals.total_lift_length)}, ${fmtM(totals.total_rise)} rise`);
  line(
    liftsByType(totals.lifts_by_type)
      .map(([type, count]) => `${LIFT_EMOJI[type]} ${count} ${liftTypeName(type)}`)
      .join(" · "),
  );
}

/**
 * The sidebar of the app.
 * @param {App} app - the app
 * @returns {{render: (busy: boolean) => void}} its rendering
 */
export const createSidebar = (app) => {
  const root = requireElement(document, "#sidebar", HTMLElement);
  const search = requireElement(root, "#search", HTMLInputElement);
  wireSearch(app, root);
  wireButtons(app, root);

  return {
    /**
     * Disable the input while an action is in flight and mark the active mode, lift type and summary.
     * @param {boolean} busy - whether an action is in flight
     */
    render(busy) {
      search.disabled = busy;
      for (const anyButton of buttons(root, "button")) {
        anyButton.disabled = busy;
      }
      for (const modeButton of buttons(root, "[data-mode]")) {
        modeButton.classList.toggle("active", app.mode === dataOf(modeButton, "mode"));
      }
      const state = present(app.state, "the state");
      const selected = app.selectedId === null ? null : findObject(state, app.selectedId);
      for (const liftButton of buttons(root, "[data-lift]")) {
        const type = dataOf(liftButton, "lift");
        liftButton.classList.toggle("active", app.mode === "lift" && app.liftType === type);
        liftButton.classList.toggle(
          "current",
          selected !== null && selected.kind === "lift" && selected.obj.type === type,
        );
      }
      requireElement(root, "[data-summary]", HTMLElement).replaceChildren(summary(state));
    },
  };
};
