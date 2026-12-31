// The sidebar: search, build-mode buttons, Undo, Save, Load and Clear, and the resort summary.
import { COLOURS, COLOUR_EMOJI, ELEVATION_EMOJI, LIFT_EMOJI, LIFT_TYPES, lookup } from "../planner.mjs";
import {
  assertHintWords,
  builtNeed,
  findObject,
  firstUnmet,
  fmtKm,
  fmtM,
  greyedBecause,
  isEmptyApp,
  isEmptyDesign,
  need,
  REASON,
  TOOL_NEEDS,
  titleOf,
  toolNeed,
  undoNeed,
  kmByColour,
  centreLines,
  liftTypeName,
  liftsByType,
  searchIndex,
} from "../state.mjs";
import { defined, itemAt, present, unreachable } from "../strict.mjs";
import { requireElement, showHint } from "../crash.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../state.mjs").IndexRow} IndexRow
 * @typedef {import("../protocol.mjs").State} State
 * @typedef {import("../protocol.mjs").Figures} Figures
 * @typedef {import("../protocol.mjs").CoreSummary} CoreSummary
 * @typedef {import("../protocol.mjs").LonLatZ} LonLatZ
 * @typedef {Pick<Figures, "total_slope_length" | "total_lift_length">} Lengths
 */

const MATCH_LIMIT = 8;
const PERCENT = 100;
// The mark of slopes in the summary, before its count line and a loose slope in its list; a loose lift shows its own type's.
const SLOPE_EMOJI = "⛷️";

/**
 * The mark of a loose object in the summary's list: a slope's, or its lift type's own.
 * @param {import("../protocol.mjs").LooseObject} object - the object
 * @returns {string} the emoji
 */
const looseEmoji = (object) => {
  const type = object.lift_type;
  if (type === null) {
    return SLOPE_EMOJI;
  } else if (typeof type === "string") {
    return lookup(LIFT_EMOJI, type, "lift type");
  } else {
    throw unreachable(type);
  }
};

/**
 * A data attribute every element of its kind carries.
 * @param {HTMLElement} element - the element
 * @param {string} key - the data key
 */
const dataOf = (element, key) => defined(element.dataset[key], `a sidebar button lacks data-${key}`);

/**
 * The buttons of the sidebar that carry a data attribute.
 * @param {HTMLElement} root - the sidebar
 * @param {string} selector - the selector
 * @returns {HTMLButtonElement[]} the buttons
 */
const buttons = (root, selector) =>
  [...root.querySelectorAll(selector)].filter((node) => node instanceof HTMLButtonElement);

/**
 * How far an arrow key moves the highlighted match, forward with ArrowDown and back with ArrowUp, cycling.
 * @param {string} key - the arrow key
 * @param {number} count - the number of matches
 * @returns {number} the step, as a forward step modulo the matches
 */
const highlightStep = (key, count) => {
  if (key === "ArrowDown") {
    return 1;
  } else if (key === "ArrowUp") {
    return count - 1;
  } else {
    throw new Error(`unreachable: ${key} is no arrow key`);
  }
};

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
        } else if (position !== shown.highlight) {
          // The other case leaves everything as it is.
        } else {
          throw new Error("unreachable: the condition holds or not");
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
    // A match is offered by the search's own rule: a load reads the built design, so it waits for no build either.
    const isOffered = greyedBecause(app.busy, builtNeed(app.building)) === null;
    if (!isOffered) {
      // A choice while an action is in flight or a build is pending loads nothing, as the search is greyed then.
    } else if (isOffered) {
      shown.matches = [];
      search.value = "";
      showMatches();
      app.actions.loadResort(row);
    } else {
      throw new Error("unreachable: a match is offered or not");
    }
  }
  search.addEventListener("input", () => {
    shown.matches = searchIndex(present(app.index, "the index"), search.value, MATCH_LIMIT);
    shown.highlight = 0;
    showMatches();
  });
  search.addEventListener("keydown", (event) => {
    const isArrow = event.key === "ArrowDown" || event.key === "ArrowUp";
    const isEnter = event.key === "Enter";
    const isTyping = !isArrow && !isEnter;
    if (isArrow) {
      event.preventDefault();
      if (shown.matches.length > 0) {
        shown.highlight = (shown.highlight + highlightStep(event.key, shown.matches.length)) % shown.matches.length;
      } else if (shown.matches.length === 0) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      showMatches();
    } else if (isEnter) {
      if (shown.matches.length > 0) {
        choose(itemAt(shown.matches, shown.highlight));
      } else if (shown.matches.length === 0) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    } else if (isTyping) {
      // Any other key types into the search, which its input event answers.
    } else {
      throw new Error("unreachable: a key moves the highlight, chooses or types");
    }
  });
};

/**
 * Show a fold triangle as folded or open, the one fold control of the menu and of the ski simulator's card, whose state alone folds its card to its head by the cards' one fold style: ▴ folds what it holds to its head, ▾ opens it again.
 * @param {HTMLButtonElement} triangle - the triangle
 * @param {{isFolded: boolean, what: string}} fold - whether it is folded, and what it folds, which its title names
 */
export const showFold = (triangle, { isFolded, what }) => {
  if (isFolded) {
    triangle.textContent = "▾";
    showHint(triangle, `Show the ${what}`);
  } else if (!isFolded) {
    triangle.textContent = "▴";
    showHint(triangle, `Hide the ${what}`);
  } else {
    throw unreachable(isFolded);
  }
  triangle.setAttribute("aria-expanded", String(!isFolded));
  triangle.setAttribute("aria-label", triangle.title);
};

/**
 * What each menu button of its own id needs before it can act, as its unmet reason: ↩️ Undo a step kept and no build pending; 💾 Save a design that holds anything, 🗑️ Clear an app not at its start and 📂 Load nothing, each once every build is built, as they read the built design.
 * @type {Readonly<Record<string, (state: State, building: App["building"]) => string | null>>}
 */
const BUTTON_NEEDS = Object.freeze({
  undo: (state, building) => undoNeed(state, building),
  save: (state, building) => firstUnmet([need(!isEmptyDesign(state), REASON.nothingToSave), builtNeed(building)]),
  clear: (state, building) => firstUnmet([need(!isEmptyApp(state), REASON.nothingToClear), builtNeed(building)]),
  load: (_state, building) => builtNeed(building),
});

/**
 * What each menu button does, its hover hint, by its tool, lift type or id, an area's and a loose object's of the summary by their kind; the fold's hint is the label its fold state gives it.
 * @type {Readonly<Record<string, string>>}
 */
const MENU_HINTS = Object.freeze({
  search: "Find a resort by name and load it",
  slope: "Draw a slope by clicking its points",
  surface_lift: "Place a surface lift: click its two stations",
  chairlift: "Place a chairlift: click its two stations",
  gondola: "Place a gondola: click its two stations",
  three_s: "Place a 3S lift: click its two stations",
  aerial_tram: "Place an aerial tram: click its two stations",
  nodes: "Select, drag, merge and cut nodes",
  route: "Plan routes between two nodes",
  ski: "Ski the design, starting at a node",
  connect: "Join resorts by a lasso around them",
  extend: "Fill a lasso with new lifts and slopes",
  undo: "Undo the last change",
  save: "Save the design to a file",
  load: "Load a design file",
  clear: "Empty the app to its start",
  core: "Show this area's summary",
  centre: "Frame this on the map",
  object: "Select this object on the map",
});
assertHintWords(MENU_HINTS, "menu hints");

/**
 * Throw at import where a tool but the lift, whose buttons are its types, or a lift type has no hint, so the hints never drift from either table.
 */
const assertEveryToolHinted = () => {
  const unhinted = [...Object.keys(TOOL_NEEDS).filter((mode) => mode !== "lift"), ...LIFT_TYPES].filter(
    (key) => !Object.hasOwn(MENU_HINTS, key),
  );
  if (unhinted.length > 0) {
    throw new Error(`menu hints lack ${unhinted.join(", ")}`);
  } else if (unhinted.length === 0) {
    // Every tool and lift type has its hint.
  } else {
    throw new Error("unreachable: a tool or lift type lacks its hint or none does");
  }
};
assertEveryToolHinted();

/**
 * Offer a control exactly while it can act, by the one rule of every control: greyed out with the reason it cannot act as its title, else its hint.
 * @param {HTMLButtonElement | HTMLInputElement} control - the button, or the search
 * @param {string} hint - what it does
 * @param {string | null} why - why it is greyed, null while offered
 */
export const showOffer = (control, hint, why) => {
  control.disabled = why !== null;
  showHint(control, titleOf(hint, why));
};

/**
 * The 🎯 Centre of a card or of the resort summary, which flies the map to the lines of what it shows, a slope's or lift's line, every slope and lift of the shown proposal or of the shown resort, so they fill the free part of the screen.
 * @param {App} app - the app
 * @param {readonly (readonly LonLatZ[])[]} lines - the lines it frames
 * @returns {HTMLButtonElement} the button
 */
export const centreButton = (app, lines) => {
  const centre = document.createElement("button");
  centre.className = "pill";
  centre.textContent = "🎯 Centre";
  centre.dataset["centre"] = "";
  centre.addEventListener("click", () => {
    app.actions.centre(lines);
  });
  showOffer(centre, lookup(MENU_HINTS, "centre", "centre"), greyedBecause(app.busy, null));
  return centre;
};

/**
 * A menu button's hover hint, by its tool, lift type, area, loose object, centre or id, and the fold's by its fold state.
 * @param {HTMLButtonElement} button - the button
 * @returns {string} the hint
 */
const hintOf = (button) => {
  if (button.matches("[data-mode]")) {
    return lookup(MENU_HINTS, dataOf(button, "mode"), "tool");
  } else if (button.matches("[data-lift]")) {
    return lookup(MENU_HINTS, dataOf(button, "lift"), "lift type");
  } else if (button.matches("[data-core]")) {
    return lookup(MENU_HINTS, "core", "area");
  } else if (button.matches("[data-object]")) {
    return lookup(MENU_HINTS, "object", "loose object");
  } else if (button.matches("[data-centre]")) {
    return lookup(MENU_HINTS, "centre", "centre");
  } else if (button.id === "fold") {
    return present(button.getAttribute("aria-label"), "the fold's label");
  } else if (button.id !== "fold") {
    return lookup(MENU_HINTS, button.id, "menu button");
  } else {
    throw new Error(
      "unreachable: a menu button is a tool, a lift type, an area, a loose object, a centre, the fold or one of its own id",
    );
  }
};

/**
 * Grey the search and every menu button but the fold while the app boots, each naming why by the one rule of every control, until the sidebar's first render offers each that can act.
 */
export const showStarting = () => {
  const root = requireElement(document, "#sidebar", HTMLElement);
  showOffer(
    requireElement(root, "#search", HTMLInputElement),
    lookup(MENU_HINTS, "search", "menu control"),
    REASON.starting,
  );
  for (const button of buttons(root, "button:not(#fold)")) {
    showOffer(button, hintOf(button), REASON.starting);
  }
};

/**
 * A tool's or lift type's unmet need, none while its tool is active, which its button leaves.
 * @param {boolean} isActive - whether its tool is active
 * @param {string | null} unmet - what entering it needs, null where it can be entered
 * @returns {string | null} the unmet reason
 */
const unlessActive = (isActive, unmet) => firstUnmet([unmet].filter(() => !isActive));

/**
 * What a menu button's own action needs now, as its unmet reason: a tool what entering it needs, none while it is active; a loose object of the summary no tool open, as a click on the map selects only outside every tool; a button of its own id what it needs; every other one, the fold and an area, nothing.
 * @param {App} app - the app
 * @param {HTMLButtonElement} button - the button
 * @returns {string | null} the unmet reason, null while it can act
 */
const unmetOf = (app, button) => {
  const state = present(app.state, "the state");
  const { building } = app;
  const hasNeeds = Object.hasOwn(BUTTON_NEEDS, button.id);
  if (button.matches("[data-mode]")) {
    const mode = dataOf(button, "mode");
    return unlessActive(app.mode === mode, toolNeed(state, building, mode));
  } else if (button.matches("[data-lift]")) {
    const isActive = app.mode === "lift" && app.liftType === dataOf(button, "lift");
    return unlessActive(isActive, toolNeed(state, building, "lift"));
  } else if (button.matches("[data-object]")) {
    return need(app.mode === null, REASON.inTool);
  } else if (hasNeeds) {
    return lookup(BUTTON_NEEDS, button.id, "menu button")(state, building);
  } else if (!hasNeeds) {
    return null;
  } else {
    throw new Error(
      "unreachable: a menu button is a tool, a lift type, a loose object, one of its own needs or another",
    );
  }
};

/**
 * Fold the menu to its title or open it, the one fold of the menu: its triangle's, and entering and leaving 🏂 Ski Mode.
 * @param {HTMLElement} root - the sidebar
 * @param {boolean} isFolded - whether the menu folds
 */
const showMenuFolded = (root, isFolded) => {
  showFold(requireElement(root, "#fold", HTMLButtonElement), { isFolded, what: "menu" });
};

/**
 * Wire the mode, lift, Undo, Save, Load and Clear buttons.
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
  const fold = requireElement(root, "#fold", HTMLButtonElement);
  fold.addEventListener("click", () => {
    // Folding only hides the menu so the map is free on a small screen; it changes no state of the design.
    showMenuFolded(root, fold.getAttribute("aria-expanded") === String(true));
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
  requireElement(root, "#clear", HTMLButtonElement).addEventListener("click", () => {
    app.actions.clear();
  });
};

/**
 * One summary line.
 * @param {string} text - the line
 * @returns {HTMLParagraphElement} the paragraph
 */
const summaryLine = (text) => {
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  return paragraph;
};

/**
 * A summary block that appends its lines to one element.
 * @param {HTMLElement} div - the element
 * @returns {(text: string) => void} appends one line
 */
const linesInto = (div) => (text) => {
  div.append(summaryLine(text));
};

/**
 * A fold of the summary, its title always shown as its head, kept open or closed across every render by its key in the summary's open set.
 * @param {string} title - its head's text
 * @param {{kind: string, key: string, picking: Picking}} fold - its class and data attribute, its key, and the summary's interaction state
 * @returns {HTMLDetailsElement} the fold with its head
 */
const summaryFold = (title, { kind, key, picking }) => {
  const details = document.createElement("details");
  details.className = kind;
  details.dataset[kind] = key;
  details.open = picking.open.has(key);
  details.addEventListener("toggle", () => {
    if (details.open) {
      picking.opened(key);
    } else if (!details.open) {
      picking.closed(key);
    } else {
      throw new Error("unreachable: a fold is open or closed");
    }
  });
  const head = document.createElement("summary");
  head.textContent = title;
  details.append(head);
  return details;
};

/**
 * The figures of some objects: their counts with their lengths, always shown, as the head of a fold that opens their elevation, difficulty and lift type lines, folded at the start; the counts alone while there are no objects, as such a fold would open nothing.
 * @param {Figures} figures - the figures
 * @param {Picking} picking - the summary's interaction state
 * @returns {HTMLElement} the fold, or the counts' line
 */
function figureFold(figures, picking) {
  const counts = `${SLOPE_EMOJI} ${figures.n_slopes} slopes (${fmtKm(figures.total_slope_length)}) · ${figures.n_lifts} lifts (${fmtKm(figures.total_lift_length)})`;
  const hasObjects = figures.n_slopes + figures.n_lifts > 0;
  if (hasObjects) {
    const details = summaryFold(counts, { kind: "figures", key: "figures", picking });
    designLines(figures, linesInto(details));
    return details;
  } else if (!hasObjects) {
    return summaryLine(counts);
  } else {
    throw unreachable(hasObjects);
  }
}

/**
 * A core's entry in the picker: its name and the share of its slope and lift length that is unconnected, its loose objects' length of its own and theirs together.
 * @param {{name: string, figures: Lengths, loose: Lengths}} core - the core's name and the lengths of its own and its loose objects
 * @returns {string} the entry's text
 */
export const coreEntry = (core) => {
  const loose = core.loose.total_slope_length + core.loose.total_lift_length;
  const own = core.figures.total_slope_length + core.figures.total_lift_length;
  return `${core.name} · ${String(Math.round((PERCENT * loose) / (own + loose)))} % unconnected`;
};

/**
 * The summary's interaction state: whether an action is in flight, the chosen core id and its choice, the open loose lists and their toggle, the selected object, whether a name may select its object, and the selection.
 * @typedef {object} Picking
 * @property {boolean} busy - whether an action is in flight
 * @property {string | null} core - the chosen core id
 * @property {(id: string) => void} choose - choose a core
 * @property {ReadonlySet<string>} open - the keys of the open loose lists
 * @property {(key: string) => void} opened - record a loose list opened
 * @property {(key: string) => void} closed - record a loose list closed
 * @property {string | null} selectedId - the selected slope or lift
 * @property {boolean} canSelect - whether a name selects its object: as on the map, only outside every tool and while no action is in flight
 * @property {(id: string) => void} select - select a slope or lift
 * @property {(core: CoreSummary) => HTMLElement} frame - the 🎯 Centre that frames a core's own slopes and lifts
 */
/**
 * The core picker: the chosen core's name, opening the list of every core with its unconnected share, the largest first; choosing one shows its summary.
 * @param {readonly CoreSummary[]} cores - the cores
 * @param {CoreSummary} chosen - the shown core
 * @param {{busy: boolean, choose: (id: string) => void}} picking - whether an action is in flight, and the choice
 * @returns {HTMLDetailsElement} the picker
 */
function corePicker(cores, chosen, picking) {
  const picker = document.createElement("details");
  picker.className = "core-picker";
  picker.dataset["corePicker"] = "";
  const head = document.createElement("summary");
  head.className = "pill";
  head.textContent = `🏔️ ${chosen.name}`;
  const list = document.createElement("div");
  list.className = "core-list";
  for (const core of cores) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "pill";
    option.classList.toggle("active", core.id === chosen.id);
    option.dataset["core"] = core.id;
    option.textContent = coreEntry(core);
    showOffer(option, lookup(MENU_HINTS, "core", "area"), greyedBecause(picking.busy, null));
    option.addEventListener("click", () => {
      picking.choose(core.id);
    });
    list.append(option);
  }
  picker.append(head, list);
  return picker;
}

/**
 * One list of a core's loose objects, collapsed until its title is clicked, and none while it holds no object: its title with their count and length, then their names, each selecting its object as a click on the map does.
 * @param {string} title - the list's title
 * @param {import("../protocol.mjs").LooseList} list - the objects and their figures
 * @param {{key: string, picking: Picking}} where - the list's data key, and the summary's interaction state
 * @returns {HTMLDetailsElement[]} the list, or none
 */
function looseList(title, list, where) {
  if (list.objects.length === 0) {
    return [];
  } else if (list.objects.length > 0) {
    return [looseDetails(title, list, where)];
  } else {
    throw new Error("unreachable: a list holds an object or none");
  }
}

/**
 * One list of a core's loose objects that holds at least one, collapsed until its warning title with their count and length is clicked.
 * @param {string} title - the list's title
 * @param {import("../protocol.mjs").LooseList} list - the objects and their figures
 * @param {{key: string, picking: Picking}} where - the list's data key, and the summary's interaction state
 * @returns {HTMLDetailsElement} the list
 */
function looseDetails(title, list, where) {
  const { key, picking } = where;
  const details = summaryFold(
    `⚠️ ${title}: ${list.n_slopes} slopes, ${fmtKm(list.total_slope_length)} · ${list.n_lifts} lifts, ${fmtKm(list.total_lift_length)}`,
    { kind: "loose", key, picking },
  );
  const names = document.createElement("ul");
  for (const object of list.objects) {
    const item = document.createElement("li");
    const name = document.createElement("button");
    name.type = "button";
    name.className = "loose-object";
    name.dataset["object"] = object.id;
    name.classList.toggle("active", object.id === picking.selectedId);
    name.textContent = `${looseEmoji(object)} ${object.name}`;
    showOffer(
      name,
      lookup(MENU_HINTS, "object", "loose object"),
      greyedBecause(picking.busy, need(picking.canSelect, REASON.inTool)),
    );
    name.addEventListener("click", () => {
      picking.select(object.id);
    });
    item.append(name);
    names.append(item);
  }
  details.append(names);
  return details;
}

/**
 * One core's summary: its own figures, then the loose objects nearest it, counted and named in two collapsed lists, the disconnected ones and the dead ends, each only while it holds an object.
 * @param {CoreSummary} core - the core
 * @param {{div: HTMLElement, picking: Picking}} into - the element the lines go into, and the summary's interaction state
 */
function coreLines(core, into) {
  const { div, picking } = into;
  const { loose } = core;
  div.append(
    figureFold(core.figures, picking),
    ...looseList("Disconnected", loose.disconnected, { key: "disconnected", picking }),
    ...looseList("Dead ends", loose.dead_ends, { key: "dead_ends", picking }),
  );
}

/**
 * The core the summary shows: the chosen one, else the first, the largest; none chosen yet, or one an edit merged into another or removed, leaves the first.
 * @param {readonly CoreSummary[]} cores - the cores, at least one
 * @param {string | null} id - the chosen core id
 * @returns {CoreSummary} the shown core
 */
const chosenCore = (cores, id) => {
  const found = cores.find((core) => core.id === id);
  if (found === undefined) {
    return itemAt(cores, 0);
  } else if (typeof found === "object") {
    return found;
  } else {
    throw unreachable(found);
  }
};

/**
 * The chosen core id while the design still holds that core, else null: a core an edit, an undo or a loaded project removed is forgotten, so it never comes back as the choice when a later state holds a core of that id again.
 * @param {State} state - the planner state
 * @param {string | null} id - the chosen core id
 * @returns {string | null} the id still chosen
 */
const keptCore = (state, id) => {
  const totals = state.summary;
  if (totals === null) {
    return null;
  } else if (typeof totals === "object") {
    const held = totals.cores.some((core) => core.id === id);
    if (held) {
      return id;
    } else if (!held) {
      return null;
    } else {
      throw new Error("unreachable: a core is held or not");
    }
  } else {
    throw unreachable(totals);
  }
};

/**
 * The resort summary: the chosen core area's, or the whole design's while it holds no core.
 * @param {State} state - the planner state
 * @param {Picking} picking - the summary's interaction state
 * @returns {HTMLElement} the summary
 */
export function summary(state, picking) {
  const totals = state.summary;
  if (totals === null) {
    const prompt = document.createElement("p");
    prompt.textContent = "Search a resort to start.";
    return prompt;
  } else if (typeof totals === "object") {
    return summaryOf(totals, picking);
  } else {
    throw unreachable(totals);
  }
}

/**
 * The summary of a design with objects: the chosen core area's, or the whole design's while it holds no core.
 * @param {NonNullable<State["summary"]>} totals - the design's summary
 * @param {Picking} picking - the summary's interaction state
 * @returns {HTMLElement} the summary
 */
function summaryOf(totals, picking) {
  const div = document.createElement("div");
  const hasCores = totals.cores.length > 0;
  const hasNoCore = !hasCores;
  if (hasCores) {
    const chosen = chosenCore(totals.cores, picking.core);
    const head = document.createElement("div");
    head.className = "core-head";
    head.append(corePicker(totals.cores, chosen, picking), picking.frame(chosen));
    div.append(head);
    coreLines(chosen, { div, picking });
  } else if (hasNoCore) {
    div.append(figureFold(totals.whole, picking));
  } else {
    throw new Error("unreachable: a design holds a core or none");
  }
  return div;
}

/**
 * The elevation, difficulty and lift type lines of a summary of a design with objects.
 * @param {Figures} totals - the figures
 * @param {(text: string) => void} line - appends one line
 */
function designLines(totals, line) {
  const km = kmByColour(totals.km_by_class);
  line(
    `${ELEVATION_EMOJI} Elevation ${fmtM(present(totals.z_min, "the lowest node"))} – ${fmtM(present(totals.z_max, "the highest node"))}`,
  );
  line(COLOURS.map((colour) => `${COLOUR_EMOJI[colour]} ${km[colour].toFixed(1)} km`).join(" "));
  line(
    liftsByType(totals.lifts_by_type)
      .map(([type, count]) => `${LIFT_EMOJI[type]} ${count} ${liftTypeName(type)}`)
      .join(" · "),
  );
}

/**
 * The sidebar of the app.
 * @param {App} app - the app
 * @returns {{render: (busy: boolean) => void, forgetCore: () => void, foldMenu: (isFolded: boolean) => void}} its rendering, forgetting the chosen core when a loaded design replaces the current one, and folding the menu or opening it
 */
export const createSidebar = (app) => {
  const root = requireElement(document, "#sidebar", HTMLElement);
  const search = requireElement(root, "#search", HTMLInputElement);
  const box = requireElement(root, "[data-summary]", HTMLElement);
  /**
   * The core the summary shows, null for the first, whether an action is in flight, and the loose lists kept open across every render.
   * @type {{core: string | null, busy: boolean, open: Set<string>}}
   */
  const shown = { core: null, busy: false, open: new Set() };
  /**
   * Show the summary of the shown core.
   */
  const showSummary = () => {
    box.replaceChildren(
      summary(present(app.state, "the state"), {
        busy: shown.busy,
        core: shown.core,
        choose: (id) => {
          shown.core = id;
          showSummary();
        },
        open: shown.open,
        opened: (key) => {
          shown.open.add(key);
        },
        closed: (key) => {
          shown.open.delete(key);
        },
        selectedId: app.selectedId,
        canSelect: !shown.busy && app.mode === null,
        select: (id) => {
          app.actions.select(id);
        },
        frame: (core) =>
          centreButton(app, centreLines(present(app.state, "the state"), new Set([core.slopes, core.lifts].flat()))),
      }),
    );
  };
  wireSearch(app, root);
  wireButtons(app, root);

  return {
    /**
     * Offer each control exactly while it can act, by the one rule of every control, and mark the active mode, lift type and summary.
     * @param {boolean} busy - whether an action is in flight
     */
    render(busy) {
      // The search loads a resort, which reads the built design, so it waits for no build.
      showOffer(search, lookup(MENU_HINTS, "search", "menu control"), greyedBecause(busy, builtNeed(app.building)));
      for (const anyButton of buttons(root, "button")) {
        showOffer(anyButton, hintOf(anyButton), greyedBecause(busy, unmetOf(app, anyButton)));
      }
      for (const modeButton of buttons(root, "[data-mode]")) {
        modeButton.classList.toggle("active", app.mode === dataOf(modeButton, "mode"));
      }
      const state = present(app.state, "the state");
      /**
       * @type {ReturnType<typeof findObject>}
       */
      let selected = null;
      if (app.selectedId !== null) {
        selected = findObject(state, app.selectedId);
      } else if (app.selectedId === null) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      for (const liftButton of buttons(root, "[data-lift]")) {
        const type = dataOf(liftButton, "lift");
        liftButton.classList.toggle("active", app.mode === "lift" && app.liftType === type);
        liftButton.classList.toggle(
          "current",
          selected !== null && selected.kind === "lift" && selected.obj.type === type,
        );
      }
      shown.busy = busy;
      shown.core = keptCore(state, shown.core);
      showSummary();
    },
    /**
     * Forget the chosen core: a loaded design starts with its largest core shown, even where it holds a core of the same id.
     */
    forgetCore() {
      shown.core = null;
    },
    /**
     * Fold the menu to its title or open it, as its triangle does: entering 🏂 Ski Mode folds it so it never covers the skiing, and leaving the mode opens it again.
     * @param {boolean} isFolded - whether the menu folds
     */
    foldMenu(isFolded) {
      showMenuFolded(root, isFolded);
    },
  };
};
