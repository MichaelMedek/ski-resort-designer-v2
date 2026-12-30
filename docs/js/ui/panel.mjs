// The right panel: the selected object's statistics, profile, warnings, notes and actions; the refusal sentence of the last action; and the per-mode content (node editor, route planner, extension proposals).
import { CLASS_CHOICES, COLOURS, COLOUR_EMOJI, LIFT_EMOJI, ROUTE_CRITERIA, colourLabel, lookup } from "../planner.mjs";
import {
  CHANNEL_MAX,
  colourOf,
  extremaOf,
  areNeighbours,
  findObject,
  fmtDuration,
  fmtKm,
  fmtM,
  fmtPct,
  assertHintWords,
  greyedBecause,
  isBrowsable,
  isMergeable,
  isOffered,
  need,
  REASON,
  liftDirection,
  liftTypeName,
  liftWarningSentence,
  lineOf,
  nodeById,
  noteSentence,
  objectWarnings,
  offeredProposals,
  queuedType,
  segmentRows,
  slopeWarnings,
  routeBestFor,
  routeLines,
  routeCount,
  routeRgba,
} from "../state.mjs";
import { defined, itemAt, present, unreachable } from "../strict.mjs";
import { liftProfile, slopeProfile } from "./profile.mjs";
import { showFold, showOffer } from "./sidebar.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../main.mjs").EditDraft} EditDraft
 * @typedef {import("../protocol.mjs").Slope} Slope
 * @typedef {import("../protocol.mjs").Lift} Lift
 * @typedef {import("../protocol.mjs").LonLatZ} LonLatZ
 * @typedef {import("../protocol.mjs").Route} Route
 * @typedef {import("../planner.mjs").RunClass} RunClass
 */
/**
 * The attributes of a panel element: event handlers under on…, the disabled flag, and plain attributes.
 * @typedef {Readonly<Record<string, string | boolean | ((event: Event) => void)>>} Attributes
 */

/**
 * Route-planner caps in display order: the maximum class of each difficulty colour.
 * @type {readonly RunClass[]}
 */
export const ROUTE_CAPS = COLOURS;

/**
 * The shown one of the planned routes: the route of the chosen difficulty cap and criterion, null where none reaches the end.
 * @param {Pick<App, "routeCap" | "routeCriterion">} app - the app
 * @param {NonNullable<App["routes"]>} routes - the planned routes
 * @returns {Route | null} the route
 */
export const shownRoute = (app, routes) => {
  const [criterion] = itemAt(ROUTE_CRITERIA, app.routeCriterion);
  return lookup(lookup(routes, app.routeCap, "route cap"), criterion, "route criterion");
};

/**
 * Add the event handler an attribute under on… names.
 * @param {HTMLElement} node - the element
 * @param {string} key - the attribute
 * @param {Attributes[string]} value - its value
 */
const setHandler = (node, key, value) => {
  if (typeof value !== "function") {
    throw new TypeError(`the handler ${key} is no function`);
  } else if (typeof value === "function") {
    node.addEventListener(key.slice(2), value);
  } else {
    throw unreachable(value);
  }
};

/**
 * Set the disabled flag of an element.
 * @param {HTMLElement} node - the element
 * @param {Attributes[string]} value - its value
 */
const setFlag = (node, value) => {
  if (typeof value !== "boolean") {
    throw new TypeError("disabled is no boolean");
  } else if (typeof value === "boolean") {
    node.toggleAttribute("disabled", value);
  } else {
    throw unreachable(value);
  }
};

/**
 * Set a plain attribute of an element.
 * @param {HTMLElement} node - the element
 * @param {string} key - the attribute
 * @param {Attributes[string]} value - its value
 */
const setPlain = (node, key, value) => {
  if (typeof value !== "string") {
    throw new TypeError(`the attribute ${key} is no string`);
  } else if (typeof value === "string") {
    node.setAttribute(key, value);
  } else {
    throw unreachable(value);
  }
};

/**
 * Set one attribute of an element: an event handler under on…, the disabled flag, or a plain attribute.
 * @param {HTMLElement} node - the element
 * @param {string} key - the attribute
 * @param {Attributes[string]} value - its value
 */
const setAttribute = (node, key, value) => {
  const isHandler = key.startsWith("on");
  const isFlag = key === "disabled";
  const isPlain = !isHandler && !isFlag;
  if (isHandler) {
    setHandler(node, key, value);
  } else if (isFlag) {
    setFlag(node, value);
  } else if (isPlain) {
    setPlain(node, key, value);
  } else {
    throw new Error("unreachable: an attribute is a handler, the disabled flag or plain");
  }
};

/**
 * One element with its attributes and children.
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag - the tag
 * @param {Attributes} attrs - event handlers under on…, the disabled flag and plain attributes
 * @param {...(Node | string)} children - the children
 * @returns {HTMLElementTagNameMap[K]} the element
 */
const h = (tag, attrs, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    setAttribute(node, key, value);
  }
  node.append(...children);
  return node;
};

/**
 * What each panel button does, its hover hint, by its label.
 * @type {Readonly<Record<string, string>>}
 */
const PANEL_HINTS = Object.freeze({
  "🎯 Centre": "Frame this on the map",
  "✖️ Close": "Close this card",
  "✔️ Apply": "Apply the edited properties",
  "✏️ Edit": "Edit this object's properties",
  "🗑️ Delete": "Delete this object",
  "🔗 Merge": "Merge the selected nodes into one",
  "🗑️ Delete node(s)": "Delete the selected nodes",
  "✂️ Cut": "Cut the slope between the two nodes",
  "◀": "Show the previous one",
  "▶": "Show the next one",
  "✅ Accept": "Build this proposal",
  "🗑️ Discard": "Discard this proposal",
  ...Object.fromEntries(
    ROUTE_CAPS.map((cap) => [`max ${COLOUR_EMOJI[colourOf(cap)]}`, "Show routes up to this difficulty"]),
  ),
});
assertHintWords(PANEL_HINTS, "panel hints");

/**
 * A pill button, offered by the one rule of every control: its hint as its title, or while greyed the reason.
 * @param {string} label - its label, which names its hint
 * @param {() => void} onclick - its action
 * @param {string | null} why - why it is greyed now, null while offered
 * @returns {HTMLButtonElement} the button
 */
const button = (label, onclick, why) => {
  const pill = h("button", { class: "pill", onclick }, label);
  showOffer(pill, lookup(PANEL_HINTS, label, "panel button"), why);
  return pill;
};

/**
 * The label of a lift type.
 * @param {Lift["type"]} type - the type
 * @returns {string} its emoji and name
 */
const liftLabel = (type) => `${LIFT_EMOJI[type]} ${liftTypeName(type)}`;

/**
 * A statistics table.
 * @param {readonly (readonly [string, string])[]} rows - label and value of each row
 * @returns {HTMLTableElement} the table
 */
const table = (rows) =>
  h("table", { class: "stats" }, ...rows.map(([key, value]) => h("tr", {}, h("th", {}, key), h("td", {}, value))));

/**
 * A list of warnings or notes.
 * @param {readonly string[]} sentences - the sentences
 * @param {string} cls - the list's class
 * @param {string} icon - the icon before each sentence
 * @returns {HTMLUListElement} the list
 */
const warningsBlock = (sentences, cls, icon) =>
  h("ul", { class: cls }, ...sentences.map((sentence) => h("li", {}, `${icon} ${sentence}`)));

/**
 * The warning sentences of a lift's own warnings.
 * @param {Pick<Lift, "warnings" | "type">} lift - the lift or proposed lift
 * @returns {string[]} the sentences
 */
const liftWarnings = (lift) => lift.warnings.map((warning) => liftWarningSentence(warning, lift.type));

/**
 * The notes of a lift.
 * @param {Pick<Lift, "notes" | "type">} lift - the lift or proposed lift
 * @returns {HTMLUListElement} the list
 */
const liftNotes = (lift) =>
  warningsBlock(
    lift.notes.map((note) => noteSentence(note, lift.type)),
    "notes",
    "ℹ️",
  );

/**
 * One part of a hint: every second part, between a pair of `**`, stands in bold.
 * @param {string} part - the text
 * @param {number} position - its place in the hint
 * @returns {HTMLElement | string} the part
 */
const emphasised = (part, position) => {
  const isBold = position % 2 === 1;
  if (isBold) {
    return h("strong", {}, part);
  } else if (!isBold) {
    return part;
  } else {
    throw new Error("unreachable: a part is bold or not");
  }
};

/**
 * A hint line whose key words, between pairs of `**`, stand in bold.
 * @param {string} text - the hint
 * @returns {HTMLParagraphElement} the line
 */
const hint = (text) =>
  h("p", { class: "hint" }, ...text.split("**").map((part, position) => emphasised(part, position)));

/**
 * The 🎯 Centre of a card, which flies the map to the lines of what the card shows, a slope's or lift's line or every slope and lift of the shown proposal, so they fill the free part of the screen.
 * @param {App} app - the app
 * @param {readonly (readonly LonLatZ[])[]} lines - the lines it frames
 * @returns {HTMLButtonElement} the button
 */
const centreButton = (app, lines) =>
  button(
    "🎯 Centre",
    () => {
      app.actions.centre(lines);
    },
    greyedBecause(app.busy, null),
  );

/**
 * The head of the object panel.
 * @param {string} title - the title
 * @param {HTMLElement} badge - the kind badge
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @returns {HTMLDivElement} the head
 */
const header = (title, badge, app, found) =>
  h(
    "div",
    { class: "panel-head" },
    h("h2", {}, title),
    badge,
    centreButton(app, [lineOf(found)]),
    button(
      "✖️ Close",
      () => {
        app.actions.close();
      },
      greyedBecause(app.busy, null),
    ),
  );

/**
 * The head of a tool's card: its title, any buttons of its own, and the Close that leaves the tool.
 * @param {string} title - the title
 * @param {App} app - the app
 * @param {readonly HTMLButtonElement[]} own - the card's own buttons, before Close
 * @returns {HTMLDivElement} the head
 */
const headWith = (title, app, own) =>
  h(
    "div",
    { class: "panel-head" },
    h("h2", {}, title),
    ...own,
    button(
      "✖️ Close",
      () => {
        app.actions.leaveMode();
      },
      greyedBecause(app.busy, null),
    ),
  );

/**
 * The head of a tool's card: its title and the Close that leaves the tool.
 * @param {string} title - the title
 * @param {App} app - the app
 * @returns {HTMLDivElement} the head
 */
const modeHeader = (title, app) => headWith(title, app, []);

/**
 * What an edit field shows: what the user typed or chose there, else the object's current value, so an untouched field always shows the object as it is now, also once an undo or a type change changed it beneath the open edit.
 * @template T
 * @param {T | null} typed - the typed or chosen value, null while the field is untouched
 * @param {T} current - the object's current value
 * @returns {T} the shown value
 */
const shown = (typed, current) => {
  if (typed === null) {
    return current;
  } else if (typed !== null) {
    return typed;
  } else {
    throw new Error("unreachable: a field is touched or not");
  }
};

/**
 * The difficulty choice of a slope's edit.
 * @param {Slope} slope - the slope
 * @param {EditDraft} draft - the open edit
 * @returns {HTMLSelectElement} the choice
 */
const difficultyChoice = (slope, draft) => {
  const select = h("select", { class: "edit-difficulty", "aria-label": "Difficulty" });
  const chosen = shown(draft.value, slope.class);
  for (const [value, label] of CLASS_CHOICES) {
    const option = h("option", { value }, label);
    if (value === chosen) {
      option.selected = true;
    } else if (value !== chosen) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    select.append(option);
  }
  select.addEventListener("change", () => {
    draft.value = select.value;
  });
  return select;
};

/**
 * A typed capacity held to the greatest its lift may have: a number above it becomes the greatest, anything else stays as typed, and one below the least or between two steps is refused with its reason on Apply.
 * @param {string} typed - the field's text
 * @param {number} greatest - the greatest capacity, persons per hour
 * @returns {string} the field's text
 */
const heldToGreatest = (typed, greatest) => {
  const isAbove = Number(typed) > greatest;
  if (isAbove) {
    return String(greatest);
  } else if (!isAbove) {
    return typed;
  } else {
    throw new Error("unreachable: a capacity is above the greatest or not");
  }
};

/**
 * The capacity field of a circulating lift's edit, bounded to the least and greatest capacity of its type and stepping by its capacity step.
 * @param {Lift} lift - the lift
 * @param {import("../protocol.mjs").CapacityRange} range - the capacities its edit may set
 * @param {EditDraft} draft - the open edit
 * @returns {HTMLInputElement} the field
 */
const capacityField = (lift, range, draft) => {
  const field = h("input", {
    type: "number",
    class: "edit-capacity",
    min: String(range.least),
    max: String(range.greatest),
    step: String(range.step),
    value: shown(draft.value, String(lift.stats.capacity)),
    "aria-label": "Capacity, persons per hour",
  });
  field.addEventListener("input", () => {
    field.value = heldToGreatest(field.value, range.greatest);
    draft.value = field.value;
  });
  return field;
};

/**
 * The labelled capacity field of a lift's edit; an aerial tram has none, as its capacity follows from its length.
 * @param {Lift} lift - the lift
 * @param {EditDraft} draft - the open edit
 * @returns {HTMLLabelElement[]} the field, or none
 */
const capacityFields = (lift, draft) => {
  const range = lift.capacity_range;
  if (range === null) {
    return [];
  } else if (typeof range === "object") {
    return [h("label", {}, "Capacity (p/h)", capacityField(lift, range, draft))];
  } else {
    throw new Error("unreachable: a lift has a capacity range or none");
  }
};

/**
 * A surface lift's hanger by the persons it tows, as ✏️ Edit names it and the simulator draws it: a J-bar for one, a T-bar for two.
 * @type {Readonly<Record<string, string>>}
 */
const HANGER_NAMES = Object.freeze({ 1: "1 person · J-bar", 2: "2 persons · T-bar" });
/**
 * How ✏️ Edit words the persons per carrier of each lift type that sets them: the choice's label and each size's name, a chair by its seats and a hanger by the carrier it is drawn as.
 * @type {Readonly<Record<string, {label: string, size: (persons: number) => string}>>}
 */
const PERSONS_WORDING = Object.freeze({
  chairlift: { label: "Seats per chair", size: (persons) => `${String(persons)} seats` },
  surface_lift: { label: "Persons per bar", size: (persons) => lookup(HANGER_NAMES, String(persons), "hanger") },
});

/**
 * Whether the persons choice of a lift's edit can act: no type change of the lift waits in the planner's queue, as the choice offers its current type's carrier sizes, which the planner would set on the new type.
 * Regression: a chairlift's seats edited while its change to a gondola waited in the queue reached the gondola and crashed the app.
 * @param {App} app - the app
 * @param {Lift} lift - the lift
 * @returns {boolean} true while the choice is the type's the lift will have
 */
export const isPersonsOffered = (app, lift) => queuedType(lift, app.building) === lift.type;

/**
 * The labelled persons choice of a lift's edit, its type's carrier sizes the state names: a chairlift's seats per chair or a surface lift's persons per hanger, greyed out while it is not offered; a gondola and an aerial tram carry their type's persons and have none.
 * @param {Lift} lift - the lift
 * @param {EditDraft} draft - the open edit
 * @param {boolean} offered - whether the choice is offered now
 * @returns {HTMLLabelElement[]} the choice, or none
 */
const personsFields = (lift, draft, offered) => {
  const sizes = lift.person_sizes;
  const isSized = sizes.length > 0;
  if (isSized) {
    const { label, size: named } = lookup(PERSONS_WORDING, lift.type, "lift type with carrier sizes");
    const select = h("select", { class: "edit-persons", "aria-label": label, disabled: !offered });
    const chosen = shown(draft.persons, lift.stats.persons);
    for (const size of sizes) {
      const option = h("option", { value: String(size) }, named(size));
      option.selected = size === chosen;
      select.append(option);
    }
    select.addEventListener("change", () => {
      draft.persons = Number(select.value);
    });
    return [h("label", {}, label, select)];
  } else if (!isSized) {
    return [];
  } else {
    throw unreachable(isSized);
  }
};

/**
 * A switch, the app's one kind of on and off control, in a form whose Apply sets it as in one that takes it at once: a checkbox drawn as a sliding switch, its label after it, greyed out while it is not offered.
 * @param {string} label - its label, which names it
 * @param {{cls: string, isOn: boolean, offered: boolean, flip: (isOn: boolean) => void}} what - its class, whether it is on, whether it is offered now, and what flipping it does
 * @returns {HTMLLabelElement} the labelled switch
 */
const switchControl = (label, { cls, isOn, offered, flip }) => {
  const box = h("input", { type: "checkbox", role: "switch", class: cls, disabled: !offered });
  box.checked = isOn;
  box.addEventListener("change", () => {
    flip(box.checked);
  });
  return h("label", { class: "switch" }, box, label);
};

/**
 * The rides-down switch of a lift's edit, offered by the one rule of every control for every lift of every type: it only sets the open edit, which its Apply carries out.
 * @param {Lift} lift - the lift
 * @param {EditDraft} draft - the open edit
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLLabelElement} the switch
 */
const ridesDownSwitch = (lift, draft, busy) =>
  switchControl("Rides down", {
    cls: "edit-rides-down",
    isOn: shown(draft.ridesDown, lift.rides_down),
    offered: isOffered(busy, true),
    flip: (isOn) => {
      draft.ridesDown = isOn;
    },
  });

/**
 * Press a button when Enter is pressed in a field; a disabled button ignores it, exactly as it ignores a click.
 * @param {HTMLElement} field - the field
 * @param {HTMLButtonElement} target - the button
 */
const onEnter = (field, target) => {
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      target.click();
    } else if (event.key !== "Enter") {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  });
};

/**
 * A new edit of an object, with every field untouched.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @returns {EditDraft} the draft
 */
export const newDraft = (found) => ({ id: found.obj.id, name: null, value: null, persons: null, ridesDown: null });

/**
 * Whether a draft can be applied: an object needs a name.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit
 * @returns {boolean} true when Apply is offered
 */
const isApplicable = (found, draft) => shown(draft.name, found.obj.name).trim() !== "";

/**
 * The value fields of an edit, each labelled: a slope's difficulty choice, or a lift's capacity field, its persons per carrier and its rides-down switch.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLLabelElement[]} the labelled fields
 */
const editFields = (app, found, draft, busy) => {
  if (found.kind === "slope") {
    return [h("label", {}, "Difficulty", difficultyChoice(found.obj, draft))];
  } else if (found.kind === "lift") {
    return [
      ...capacityFields(found.obj, draft),
      ...personsFields(found.obj, draft, isOffered(busy, isPersonsOffered(app, found.obj))),
      ridesDownSwitch(found.obj, draft, busy),
    ];
  } else {
    throw new Error("unreachable: an object is a slope or a lift");
  }
};

/**
 * The difficulty and capacity an edit sets: the edited value of the object's kind, null for the other, for an untouched value and for an aerial tram, which has no capacity to set.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit
 * @returns {{difficulty: string | null, capacity: number | null}} the values
 */
const editedValue = (found, draft) => {
  const { value } = draft;
  if (value === null) {
    return { difficulty: null, capacity: null };
  } else if (found.kind === "slope") {
    return { difficulty: value, capacity: null };
  } else if (found.kind === "lift" && found.obj.capacity_range === null) {
    return { difficulty: null, capacity: null };
  } else if (found.kind === "lift") {
    return { difficulty: null, capacity: Number(value) };
  } else {
    throw new Error("unreachable: an object is a slope or a lift");
  }
};

/**
 * The name an edit sets: the typed one once the user typed in the field, null for an untouched field, so the place name the background naming gives meanwhile stays.
 * @param {EditDraft} draft - the open edit
 * @returns {string | null} the name
 */
const editedName = (draft) => {
  const { name } = draft;
  if (name === null) {
    return null;
  } else if (typeof name === "string") {
    return name.trim();
  } else {
    throw new Error("unreachable: the name was typed in or not");
  }
};

/**
 * The one edit of an object's properties: its name, and a slope's difficulty or a lift's capacity and whether it rides down. A difficulty, capacity or riding down is sent only once the user changed its field, so saving a new name never freezes the terrain's difficulty, the type's capacity or riding down, and re-entering the derived value shown sets it.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit, which every field writes to, so a render keeps what was typed
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the edit
 */
const editBlock = (app, found, draft, busy) => {
  const name = h("input", {
    type: "text",
    class: "edit-name",
    value: shown(draft.name, found.obj.name),
    "aria-label": "Name",
  });
  const fields = editFields(app, found, draft, busy);
  const save = () => {
    app.actions.edit({
      object_id: draft.id,
      name: editedName(draft),
      ...editedValue(found, draft),
      persons: draft.persons,
      rides_down: draft.ridesDown,
    });
  };
  /**
   * Why ✔️ Apply is greyed now, null while the draft can be applied.
   * @returns {string | null} the reason
   */
  const applyWhy = () => greyedBecause(busy, need(isApplicable(found, draft), REASON.noName));
  const apply = button("✔️ Apply", save, applyWhy());
  name.addEventListener("input", () => {
    draft.name = name.value;
    showOffer(apply, lookup(PANEL_HINTS, "✔️ Apply", "panel button"), applyWhy());
  });
  onEnter(name, apply);
  for (const field of fields) {
    onEnter(field, apply);
  }
  // A fresh edit takes the keyboard; a render of a draft already typed in leaves the focus where the user put it.
  const isFresh = draft.name === null && draft.value === null && draft.persons === null && draft.ridesDown === null;
  if (isFresh) {
    queueMicrotask(() => {
      name.focus();
    });
  } else if (!isFresh) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return h("div", { class: "edit" }, h("label", {}, "Name", name), ...fields, apply);
};

/**
 * The edit of an object while one is open, otherwise its name.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLElement} the edit or the name line
 */
const nameOrEdit = (app, found, busy) => {
  const { draft } = app;
  if (draft === null) {
    return h("p", { class: "object-name" }, found.obj.name);
  } else if (draft.id !== found.obj.id) {
    throw new Error(`the open edit of ${draft.id} shows on ${found.obj.id}`);
  } else if (draft.id === found.obj.id) {
    return editBlock(app, found, draft, busy);
  } else {
    throw new Error("unreachable: the open edit belongs to the object or another");
  }
};

/**
 * The Edit and Delete buttons of an object.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const actions = (app, found, busy) =>
  h(
    "div",
    { class: "row" },
    button(
      "✏️ Edit",
      () => {
        app.actions.startEdit();
      },
      greyedBecause(busy, null),
    ),
    button(
      "🗑️ Delete",
      () => {
        app.actions.deleteObject(found.obj.id);
      },
      greyedBecause(busy, null),
    ),
  );

/**
 * A number of persons in words.
 * @param {number} count - the persons
 * @returns {string} e.g. "6 persons"
 */
const personsText = (count) => {
  const isOne = count === 1;
  if (isOne) {
    return "1 person";
  } else if (!isOne) {
    return `${String(count)} persons`;
  } else {
    throw new Error("unreachable: one person or several");
  }
};

/**
 * A lift's carriers as its panel names them, which deliver exactly its capacity: the persons each carries and how far apart they hang along the line, or an aerial tram's two cabins, which shuttle.
 * @param {Lift["stats"]} stats - the lift's statistics
 * @returns {string} the carriers
 */
const carriersText = (stats) => {
  const persons = personsText(stats.persons);
  const spacing = stats.carrier_spacing;
  if (spacing === null) {
    return `two cabins of ${persons}`;
  } else if (typeof spacing === "number") {
    return `${persons} each, ${fmtM(spacing)} apart`;
  } else {
    throw new Error("unreachable: a lift spaces its carriers or shuttles two cabins");
  }
};

/**
 * A slope's segment details, collapsed until its title is clicked: one row per segment between consecutive chain nodes, top first, with its figures and its own warnings.
 * @param {Slope} slope - the slope
 * @returns {HTMLDetailsElement} the expander
 */
export const segmentDetails = (slope) =>
  h(
    "details",
    { class: "segments" },
    h("summary", {}, `📋 Segment details (${String(slope.segments.length)})`),
    h(
      "ol",
      {},
      ...segmentRows(slope).map((row) =>
        h("li", {}, row.text, ...row.warnings.map((warning) => h("div", {}, `⚠️ ${warning}`))),
      ),
    ),
  );

/**
 * The row of a slope's details that states the tunnel part of it and its length; none for a slope on the surface.
 * @param {number | null} tunnel - the length of its tunnels, m, null for none
 * @returns {[string, string][]} the rows
 */
const tunnelRows = (tunnel) => {
  if (tunnel === null) {
    return [];
  } else if (typeof tunnel === "number") {
    return [["Tunnel", `part of the run, ${fmtM(tunnel)} through the rock`]];
  } else {
    throw unreachable(tunnel);
  }
};

/**
 * The panel of a slope.
 * @param {App} app - the app
 * @param {Slope} slope - the slope
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const slopeView = (app, slope, busy) => {
  const colour = colourOf(slope.class);
  const { stats } = slope;
  const width = extremaOf(slope.width);
  const widths = `${Math.round(width.min)}–${Math.round(width.max)} m`;
  const badge = h("span", { class: `badge ${colour}` }, colourLabel(colour));
  /** @type {{kind: "slope", obj: Slope}} */
  const found = { kind: "slope", obj: slope };
  return [
    header("⛷️ Slope", badge, app, found),
    nameOrEdit(app, found, busy),
    table([
      ["Top / bottom elevation", `${fmtM(stats.top_z)} / ${fmtM(stats.bottom_z)}`],
      ["Length", fmtM(stats.length)],
      ["Drop", fmtM(stats.drop)],
      ["Average gradient", fmtPct(stats.mean_grade)],
      ["Steepest section", `${fmtPct(stats.steep300)} over 300 m`],
      ["Cross-slope", fmtPct(stats.cross_slope)],
      ["Width", widths],
      ...tunnelRows(stats.tunnel),
    ]),
    slopeProfile(slope),
    warningsBlock(slopeWarnings(slope), "warnings", "⚠️"),
    segmentDetails(slope),
    actions(app, found, busy),
  ];
};

/**
 * The elevation of a station node.
 * @param {Map<string, import("../protocol.mjs").PlanNode>} nodes - the nodes by id
 * @param {string} id - the station node
 */
const stationZ = (nodes, id) => defined(nodes.get(id), `the state holds no station node ${id}`).z;

/**
 * The panel of a lift.
 * @param {App} app - the app
 * @param {Lift} lift - the lift
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const liftView = (app, lift, busy) => {
  const nodes = nodeById(present(app.state, "the state"));
  const { stats } = lift;
  const badge = h("span", { class: "badge lift" }, liftLabel(lift.type));
  const warnings = [...liftWarnings(lift), ...objectWarnings(lift)];
  /** @type {{kind: "lift", obj: Lift}} */
  const found = { kind: "lift", obj: lift };
  return [
    header(`${lookup(LIFT_EMOJI, lift.type, "lift type")} Lift`, badge, app, found),
    nameOrEdit(app, found, busy),
    table([
      ["Bottom / top elevation", `${fmtM(stationZ(nodes, lift.bottom))} / ${fmtM(stationZ(nodes, lift.top))}`],
      ["Horizontal / inclined length", `${fmtM(stats.length)} / ${fmtM(stats.inclined_length)}`],
      ["Vertical rise", fmtM(stats.rise)],
      ["Inclination", fmtPct(stats.inclination)],
      ["Pylons", String(stats.n_pylons)],
      ["Ride time", fmtDuration(stats.ride_time)],
      ["Line speed", `${String(stats.line_speed)} m/s`],
      ["Capacity", `${String(stats.capacity)} p/h`],
      ["Carriers", carriersText(stats)],
      ["Direction", liftDirection(lift)],
    ]),
    liftProfile(lift),
    liftNotes(lift),
    warningsBlock(warnings, "warnings", "⚠️"),
    hint(
      `To change its **type**, press a **lift type button** (${Object.values(LIFT_EMOJI).join(" ")}) in the menu while it is selected.`,
    ),
    actions(app, found, busy),
  ];
};

/**
 * The number of selected nodes as a line.
 * @param {number} count - the number
 */
const nodeCount = (count) => {
  const isOne = count === 1;
  const isMany = !isOne;
  if (isOne) {
    return "1 node selected";
  } else if (isMany) {
    return `${count} nodes selected`;
  } else {
    throw new Error("unreachable: a count is one or not");
  }
};

/**
 * The prompt of the route planner before its routes: the start first, then the end.
 * @param {App} app - the app
 */
const routePrompt = (app) => {
  const hasStart = app.routeEnds.length > 0;
  const lacksStart = !hasStart;
  if (lacksStart) {
    return "Click a **start node**.";
  } else if (hasStart) {
    return "Click an **end node**.";
  } else {
    throw new Error("unreachable: a route has its start or not");
  }
};

/**
 * The node editor.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const nodesView = (app, busy) => {
  const count = app.selectedNodes.size;
  /**
   * @type {Element[]}
   */
  const out = [
    modeHeader("🔗 Node editor", app),
    hint(
      "**Click** or **tap** nodes to select them. **Drag** a node to move it; on a touch screen, **select it first**. Click a **slope** to add a node on it.",
    ),
    h("p", {}, nodeCount(count)),
    h(
      "div",
      { class: "row" },
      button(
        "🔗 Merge",
        () => {
          app.actions.mergeNodes();
        },
        greyedBecause(busy, need(isMergeable(present(app.state, "the state"), app.selectedNodes), REASON.notMergeable)),
      ),
      button(
        "🗑️ Delete node(s)",
        () => {
          app.actions.deleteNodes();
        },
        greyedBecause(busy, need(count >= 1, REASON.noNode)),
      ),
      button(
        "✂️ Cut",
        () => {
          app.actions.cut();
        },
        greyedBecause(
          busy,
          need(areNeighbours(present(app.state, "the state"), app.selectedNodes), REASON.notNeighbours),
        ),
      ),
    ),
  ];
  if (app.detached.length > 0) {
    out.push(
      h(
        "p",
        { class: "info" },
        `Detached, since they can no longer run downhill to the new position: ${app.detached.join(", ")}.`,
      ),
    );
  } else if (app.detached.length === 0) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return out;
};

/**
 * A ◀ label ▶ row that browses the routes or the proposals, offered while more than one is open.
 * @param {string} label - what is shown
 * @param {(step: number) => void} browse - shows the previous (-1) or next (1)
 * @param {{busy: boolean, count: number}} open - whether an action is in flight, and how many routes or proposals are open
 * @returns {HTMLDivElement} the row
 */
const browseRow = (label, browse, { busy, count }) =>
  h(
    "div",
    { class: "row browse" },
    button(
      "◀",
      () => {
        browse(-1);
      },
      greyedBecause(busy, need(isBrowsable(count), REASON.oneOpen)),
    ),
    h("span", {}, label),
    button(
      "▶",
      () => {
        browse(1);
      },
      greyedBecause(busy, need(isBrowsable(count), REASON.oneOpen)),
    ),
  );

/**
 * The difficulty-cap buttons of the route planner, each offered while its cap holds a route.
 * @param {App} app - the app
 * @param {NonNullable<App["routes"]>} routes - the planned routes
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const capButtons = (app, routes, busy) =>
  h(
    "div",
    { class: "row" },
    ...ROUTE_CAPS.map((cap) => {
      const colour = colourOf(cap);
      const capButton = button(
        `max ${COLOUR_EMOJI[colour]}`,
        () => {
          app.actions.routeCap(cap);
        },
        greyedBecause(busy, need(routeCount(routes, cap) > 0, REASON.noRoute)),
      );
      if (cap === app.routeCap) {
        capButton.classList.add("active");
      } else if (cap !== app.routeCap) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      return capButton;
    }),
  );

/**
 * The colour swatch of a route, matching its line on the map.
 * @param {Route} route - the route
 * @returns {HTMLSpanElement} the swatch
 */
const routeSwatch = (route) => {
  const swatch = h("span", {}, "⬤");
  const [red, green, blue, alpha] = routeRgba(route);
  swatch.style.color = `rgb(${String(red)} ${String(green)} ${String(blue)} / ${String(alpha / CHANNEL_MAX)})`;
  return swatch;
};

/**
 * The route planner's content once routes are planned: the cap and criterion buttons and the shown route.
 * @param {App} app - the app
 * @param {NonNullable<App["routes"]>} routes - the planned routes
 * @param {boolean} busy - whether an action is in flight
 * @param {Element[]} out - the content so far, which this extends
 * @returns {Element[]} its content
 */
const plannedRoute = (app, routes, busy, out) => {
  const [, label] = itemAt(ROUTE_CRITERIA, app.routeCriterion);
  const route = shownRoute(app, routes);
  out.push(
    capButtons(app, routes, busy),
    browseRow(label, app.actions.routeBrowse, { busy, count: routeCount(routes, app.routeCap) }),
  );
  if (route === null) {
    out.push(h("p", { class: "info" }, "No route up to this difficulty."));
    return out;
  } else if (typeof route === "object") {
    out.push(
      h("p", { class: "best-for" }, routeSwatch(route), ` ${routeBestFor(route, app.routeCap)}`),
      table([
        ["Lift rides", String(route.n_lifts)],
        ["Distance skied", fmtKm(route.slope_length)],
      ]),
      h(
        "ol",
        { class: "steps" },
        ...routeLines(route.legs, present(app.state, "the state")).map((line) => h("li", {}, line)),
      ),
      hint("Click a **new start node** to plan another route."),
    );
    return out;
  } else {
    throw unreachable(route);
  }
};

/**
 * The route planner.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const routeView = (app, busy) => {
  /**
   * @type {Element[]}
   */
  const out = [modeHeader("🧭 Route planner", app)];
  if (app.routes === null) {
    out.push(hint(routePrompt(app)));
    return out;
  } else if (typeof app.routes === "object") {
    return plannedRoute(app, app.routes, busy, out);
  } else {
    throw unreachable(app.routes);
  }
};

// Which way a ride goes.
const RIDE_WAY = Object.freeze({ lift: "up", lift_down: "down" });

/**
 * What a skiing guest is on: its run, or off the pistes.
 * @param {ReturnType<typeof import("../skier.mjs").createSkier>} skier - the simulator
 * @param {import("../protocol.mjs").SkiWay | null} way - the run, null off the pistes
 * @returns {string} the line
 */
const skiingLine = (skier, way) => {
  if (way === null) {
    return "⛷️ Off-piste";
  } else if (typeof way === "object") {
    return `⛷️ Skiing ${skier.wayName(way)}`;
  } else {
    throw unreachable(way);
  }
};

/**
 * What the skier does now: the prompt before the start, the run it skis, the ride it rides with its live countdown to its carrier's departure and then to its arrival, its flight or its fall from it.
 * @param {ReturnType<typeof import("../skier.mjs").createSkier>} skier - the simulator
 * @returns {Element[]} the lines
 */
const skierStatus = (skier) => {
  const phase = skier.phase();
  switch (phase.kind) {
    case "idle": {
      return [hint("Click a **node** to start skiing there.")];
    }
    case "skiing": {
      return [h("p", { class: "info" }, skiingLine(skier, phase.way))];
    }
    case "riding": {
      return [
        h(
          "p",
          { class: "info" },
          `${lookup(LIFT_EMOJI, skier.liftType(phase.way), "lift type")} Riding ${skier.wayName(phase.way)} ${lookup(RIDE_WAY, phase.way.kind, "ride")}`,
        ),
        skier.countdown(),
      ];
    }
    case "flying": {
      return [h("p", { class: "info" }, "🦅 Flying over the map")];
    }
    case "falling": {
      return [h("p", { class: "info" }, "🪂 Falling to the snow")];
    }
    default: {
      throw unreachable(phase);
    }
  }
};

// The title of the ski simulator's card.
const SKI_TITLE = "🏂 Ski as a guest";

/**
 * The triangle that folds the ski simulator's card in the 3D view to its head, the menu's fold triangle.
 * @param {ReturnType<typeof import("../skier.mjs").createSkier>} skier - the simulator
 * @returns {HTMLButtonElement} the button
 */
const foldButton = (skier) => {
  const onclick = () => {
    skier.fold();
  };
  const triangle = h("button", { class: "pill card-fold ski-fold", onclick });
  showFold(triangle, { isFolded: skier.isFolded(), what: "panel" });
  return triangle;
};

/**
 * The Fly switch at the bottom of the ski simulator's card in the 3D view, on while the guest flies and offered by the one rule of every control, while a flight can start or end: flipped, it lifts the guest into a flight or ends it, as a double press of the space bar does.
 * @param {ReturnType<typeof import("../skier.mjs").createSkier>} skier - the simulator
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLLabelElement} the switch
 */
const flySwitch = (skier, busy) =>
  switchControl("Fly", {
    cls: "ski-fly",
    isOn: skier.phase().kind === "flying",
    offered: isOffered(busy, skier.canFly()),
    flip: () => {
      skier.toggleFlight();
    },
  });

/**
 * The ski simulator: what the skier does now, and its speed and elevation; in the 3D view also a triangle that folds the card to its head, as the menu's does, and the Fly switch at its bottom, which folds away with it.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const skiView = (app, busy) => {
  const skier = present(app.skier, "the skier");
  const isInView = skier.isInView();
  const status = [...skierStatus(skier), skier.readout()];
  if (isInView) {
    return [headWith(SKI_TITLE, app, [foldButton(skier)]), ...status, flySwitch(skier, busy)];
  } else if (!isInView) {
    return [modeHeader(SKI_TITLE, app), ...status];
  } else {
    throw unreachable(isInView);
  }
};

/**
 * The title and prompt of each lasso tool.
 * @type {Readonly<Record<import("../main.mjs").LassoTool, readonly [string, string]>>}
 */
const LASSO_VIEW = Object.freeze({
  connect: [
    "🤝 Connect",
    "Click **around** the resorts to connect and the terrain between them; **double-click** closes the lasso.",
  ],
  extend: ["🪄 Extend", "Click **around** the terrain you want to open up; **double-click** closes the lasso."],
});

/**
 * The lines describing a proposal; proposed objects get their names when accepted, until then they are described by kind and size, and each lift carries its warnings and notes as the lift panel lists them.
 * @param {import("../protocol.mjs").Proposal} proposal - the proposal
 * @returns {HTMLLIElement[]} one line per slope and lift
 */
const proposalItems = (proposal) => [
  ...proposal.slopes.map((slope) => {
    const colour = colourOf(slope.class);
    return h("li", {}, `${colourLabel(colour)} slope, ${fmtM(slope.stats.length)}, ${fmtM(slope.stats.drop)} drop`);
  }),
  ...proposal.lifts.map((lift) =>
    h(
      "li",
      {},
      `${liftLabel(lift.type)}, ${fmtM(lift.stats.length)}, ${fmtM(lift.stats.rise)} rise`,
      warningsBlock(liftWarnings(lift), "warnings", "⚠️"),
      liftNotes(lift),
    ),
  ),
];

/**
 * The warning of a proposal with a lift skiers also ride down, where no blue or red way leads from its top back to its bottom, as in Connect's join where no lift with its own slope fits; none for any other proposal.
 * @param {import("../protocol.mjs").Proposal} proposal - the proposal
 * @returns {string[]} its warning sentences
 */
const ridingDown = (proposal) => {
  const ridden = proposal.ridden_down;
  if (ridden) {
    return [
      "No blue or red way leads from a top of this proposal back to its lift's bottom, so skiers ride it down as well.",
    ];
  } else if (!ridden) {
    return [];
  } else {
    throw new Error("unreachable: a proposal is ridden down or not");
  }
};

/**
 * The Accept and Discard buttons of the shown proposal, the only ones: each proposal is judged on its own, any of them can be accepted first and takes the proposals it builds on with it, and leaving the tool discards the rest.
 * @param {App} app - the app
 * @param {import("../protocol.mjs").Proposal} proposal - the shown proposal
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const proposalButtons = (app, proposal, busy) =>
  h(
    "div",
    { class: "row" },
    button(
      "✅ Accept",
      () => {
        app.actions.accept(proposal.id);
      },
      greyedBecause(busy, null),
    ),
    button(
      "🗑️ Discard",
      () => {
        app.actions.discard(proposal.id);
      },
      greyedBecause(busy, null),
    ),
  );

/**
 * The shown proposal under its tool's head with the 🎯 Centre that frames all its slopes and lifts, then its browse buttons, lines, warnings and accept and discard buttons.
 * @param {App} app - the app
 * @param {string} title - the tool's title
 * @param {readonly import("../protocol.mjs").Proposal[]} proposals - the open proposals, at least one
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const proposalContent = (app, title, proposals, busy) => {
  const proposal = itemAt(proposals, app.proposal);
  const lines = [...proposal.slopes.map((slope) => slope.coords), ...proposal.lifts.map((lift) => lift.cable)];
  return [
    headWith(title, app, [centreButton(app, lines)]),
    browseRow(`Proposal ${app.proposal + 1} of ${proposals.length}`, app.actions.proposalBrowse, {
      busy,
      count: proposals.length,
    }),
    h("ul", { class: "steps" }, ...proposalItems(proposal)),
    warningsBlock(ridingDown(proposal), "warnings", "⚠️"),
    proposalButtons(app, proposal, busy),
  ];
};

/**
 * The content of a lasso tool: its prompt while no proposal is open, else the shown proposal.
 * @param {App} app - the app
 * @param {readonly [string, string]} view - the tool's title and prompt
 * @param {readonly import("../protocol.mjs").Proposal[]} proposals - the open proposals
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const lassoContent = (app, [title, prompt], proposals, busy) => {
  if (proposals.length === 0) {
    /**
     * @type {Element[]}
     */
    const out = [modeHeader(title, app)];
    if (!busy) {
      out.push(hint(prompt));
    } else if (busy) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    return out;
  } else if (proposals.length > 0) {
    return proposalContent(app, title, proposals, busy);
  } else {
    throw new Error("unreachable: a lasso tool has open proposals or none");
  }
};

/**
 * The prompt of the slope tool: the first point, then the further ones.
 * @param {App} app - the app
 */
const slopePrompt = (app) => {
  const isFirst = app.sketch.length === 0;
  const isLater = !isFirst;
  if (isFirst) {
    return "Click the **first point** of the line you want to ski, at its **top** or its **bottom**.";
  } else if (isLater) {
    return "Click **more points** along the line; **double-click** the **last point** to build the slope.";
  } else {
    throw new Error("unreachable: a sketch has its first point or not");
  }
};

/**
 * The prompt of a lift tool: the first station, then the second.
 * @param {App} app - the app
 */
const liftPrompt = (app) => {
  const isFirst = app.sketch.length === 0;
  const isSecond = !isFirst;
  if (isFirst) {
    return "Click the **first station**, the **top** or the **bottom** one.";
  } else if (isSecond) {
    return "Click the **second station**; the **lower** of the two becomes the **bottom station**, the **first** one where both stand level.";
  } else {
    throw new Error("unreachable: a lift has its first station or not");
  }
};

/**
 * The content of the drawing tools, none without a tool.
 * @param {App} app - the app
 * @returns {Element[]} its content
 */
const drawingContent = (app) => {
  switch (app.mode) {
    case "slope": {
      return [modeHeader("⛷️ Slope", app), hint(slopePrompt(app))];
    }
    case "lift": {
      return [modeHeader(liftLabel(present(app.liftType, "the lift type")), app), hint(liftPrompt(app))];
    }
    case null: {
      return [];
    }
    case "connect":
    case "extend":
    case "nodes":
    case "route":
    case "ski": {
      throw new Error(`unreachable: ${app.mode} is no drawing tool`);
    }
    default: {
      throw unreachable(app.mode);
    }
  }
};

/**
 * The content of the active mode.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const modeContent = (app, busy) => {
  switch (app.mode) {
    case "ski": {
      return skiView(app, busy);
    }
    case "nodes": {
      return nodesView(app, busy);
    }
    case "route": {
      return routeView(app, busy);
    }
    case "extend":
    case "connect": {
      // Proposals are open only while their tool is: leaving it discards them.
      return lassoContent(
        app,
        LASSO_VIEW[app.mode],
        offeredProposals(present(app.state, "the state"), app.building),
        busy,
      );
    }
    case "slope":
    case "lift":
    case null: {
      return drawingContent(app);
    }
    default: {
      throw unreachable(app.mode);
    }
  }
};

/**
 * Everything the panel shows for the current app state; an empty list hides the panel.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} the content
 */
export const panelContent = (app, busy) => {
  /**
   * @type {Element[]}
   */
  const out = [];
  if (app.message !== null) {
    out.push(h("p", { class: "refusal", role: "status" }, app.message));
  } else if (app.message === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  out.push(...modeContent(app, busy));
  if (app.selectedId !== null) {
    const found = present(findObject(present(app.state, "the state"), app.selectedId), "the selected object");
    if (found.kind === "slope") {
      out.push(...slopeView(app, found.obj, busy));
    } else if (found.kind === "lift") {
      out.push(...liftView(app, found.obj, busy));
    } else {
      throw new Error("unreachable: an object is a slope or a lift");
    }
  } else if (app.selectedId === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return out;
};
