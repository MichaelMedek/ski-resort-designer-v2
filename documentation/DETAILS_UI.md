# 🎮 User Guide: Ski Resort Designer v2

Design ski resorts on real Alpine terrain with an interactive 3D map.

![Full resort overview](images/00-hero.png)

> **How it works under the hood:** the mathematics behind routing, difficulty, pylons, connectivity, capacity and auto-extension is in [ALGORITHM.md](ALGORITHM.md).

---

## Quick start

1. **Search** a resort in 🔍 and press **Enter**. Its lifts and slopes load onto the 3D terrain.
2. Click **⛷️ Slope**, then **click two or more points** along your preferred line. **Double-click** the last one. The slope appears with its difficulty colour.
3. Click a **lift button** (🎿 💺 🚡 🚠), click the **bottom station**, then the **top station**. The lift appears with pylons and cable.
4. **Click** any slope or lift to see its statistics in the right panel.

---

## Loading screen

![Loading screen](images/01-loading.png)

The first visit downloads the planner (Python with numpy and scipy, about 30 MB, cached afterwards) and the terrain window of your resort.
The loading card shows each step (runtime → numpy/scipy → planner ready → terrain) with a progress bar driven by the bytes actually downloaded.

- A cold start takes about 10 seconds; a cached start takes a few seconds.
- A failed download is retried automatically; if a download makes no progress for 25 seconds, the card says so.
- If a download still fails after its retries, the app shows the [crash screen](#when-something-goes-wrong).

---

## Interface overview

![Interface overview](images/02-interface.png)

| Area | Purpose |
|---|---|
| **Sidebar (left)** | Search, build-mode buttons, Undo, Reset view, resort data, resort summary |
| **Map (centre)** | 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object's statistics, profile, warnings and actions |

The look is light floating panels over a full-screen map, pill-shaped buttons and a calm green accent.

### Map elements

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Coloured ribbons: 🟢 green, 🔵 blue, 🔴 red, ⚫ black | Ribbon width is the slope's real computed width |
| **Lifts** | Purple 3D cable with pylons and station markers | The cable hangs in a true catenary between pylons |
| **Nodes** | White circles; purple for lift stations | Junctions where slopes and lifts meet |
| **Walk connections** | Thin lines: green where level (walkable both ways), blue where downhill only | Short walking or skating links between stations and slopes; they never lead uphill |
| **Proposals** | Dashed lines | Auto-extension suggestions you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

---

## Choosing a resort

![Searching a resort](images/03-search.png)

Type a resort name into 🔍 at the top of the sidebar and press **Enter**.

- The map flies to the resort and loads its real lifts and slopes, and those of its neighbouring ski areas, from alpinfans.
- Search again to add more resorts; you can load as many as you like and connect them yourself with slopes and lifts, or let 🪄 Extend connect them.
- The terrain window is loaded around them. When you work beyond its edge, a larger window is fetched automatically.
- Everything loaded is fully editable: real objects behave exactly like the ones you draw.
- Real slopes get their colour and width from the terrain too, exactly like the ones you draw, so a slope can show a different colour than on other maps.

The search knows every ski area in the Alps covered by the terrain (4.5–17° E, 42.75–48.5° N).

---

## Resort summary

The sidebar's **📊 Resort summary** gives a whole-resort overview:

- **Counts:** slopes and lifts, plus two connectivity badges (disconnected, one-way).
- **Elevation range** across all nodes.
- **Slopes:** total length and drop, km per difficulty, greatest descent.
- **Lifts:** total length and rise, count per lift type.

---

## Building slopes

### Step 1: Sketch the line

![Sketching a slope](images/04-slope-sketch.png)

1. Click **⛷️ Slope** in the sidebar.
2. Click two or more points **along the line you want to ski**. The number of points never changes how the slope is built, and a sketch drawn bottom-up is turned around automatically.
3. **Double-click** the last point to finish the sketch.

The sketch is a **guide, not a rail**. The planner routes a realistic descending run that stays near your points, holds a skiable grade, avoids heavy cross-slope and never climbs.

### Step 2: The difficulty is discovered, not chosen

![Finished slope](images/05-slope-finished.png)

You never pick a colour. The planner tries every difficulty and keeps the **one whose run follows your sketch most closely**; on a tie, the easier one wins. The colour you see is then measured from the terrain the run actually crosses.

If no difficulty can produce a slope near your sketch, no slope is created and the right panel names the steepest section that cannot be avoided, for example "best 30.4 % over 300 m, cap 19.7 %".

| Colour | Meaning |
|---|---|
| 🟢 Green | Beginner |
| 🔵 Blue | Easy |
| 🔴 Red | Intermediate |
| ⚫ Black | Advanced and expert |

The class boundaries are learned from 5,699 real Alpine runs and are consistent with the Austrian, German and Swiss piste norms (see [ALGORITHM.md](ALGORITHM.md)).
To get a harder slope, sketch it down steeper ground; to get an easier one, sketch a traverse across the slope.

### Step 3: Width follows terrain and traffic

Each slope's width is computed, not drawn:

- **Terrain width:** narrower where the cross-slope is steep, so earthworks stay small.
- **Capacity width:** wider where many skiers arrive from the lifts above.

The slope takes the larger of the two within its difficulty's width band. If even the widest allowed slope cannot carry the traffic, the slope is flagged as a **bottleneck** in its panel.

### Connecting to the network

Start or end your sketch on (or near) a **node** and the slope joins it; endpoints within 30 m snap to existing nodes.

---

## Viewing slope details

![Slope details panel](images/06-slope-details.png)

Click any slope to open the right panel:

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** | Horizontal distance |
| **Drop** | Vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest 300 m window, which sets the difficulty |
| **Cross-slope** | Typical sideways tilt the piste must be graded against |
| **Width** | Computed width and whether terrain or traffic drives it |
| **Traffic** | Skiers per hour flowing down this slope |

Below the metrics, a **profile** shows elevation along the slope, coloured by local steepness.

**⚠️ Warnings** appear on the object itself, never as pop-ups:

- **Disconnected from the core area:** you cannot reach this slope from the main resort network, or cannot get back from it.
- **One-way trip:** after skiing it, no combination of slopes and lifts brings you back to ski it again.
- **Bottleneck:** more skiers arrive than the slope can carry even at its widest.

The connectivity warnings stay silent until the resort has a core network of at least 5 connected lifts.

### Actions

- **✏️ Rename:** give it your own name at any time; the name is saved with the design.
- **🗑️ Delete:** remove it (undoable).
- **✖️ Close:** back to the map.

### Names

Real slopes and lifts keep their alpinfans names.
Every slope and lift you draw or accept gets a generated name: its number, then a terrain word that fits its difficulty or lift type, the compass direction it faces and its kind, for example **1 (Gams Nord Sesselbahn)** or **4 (Adler Süd Abfahrt)**. Short and long lifts and big descents get a size word, such as **Kleine** or **Große**.
The same object always gets the same name, and you can ✏️ Rename it at any time.

---

## Building lifts

### Step 1: Pick the lift type

![Lift type buttons](images/07-lift-types.png)

The lift type is the **only choice you ever make** in the app:

| Button | Type | Typical use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas; pylons every 30–100 m |
| 💺 | **Chairlift** | The standard mountain lift; pylons every 50–200 m |
| 🚡 | **Gondola** | Long or exposed lines; pylons every 75–300 m; runs both ways |
| 🚠 | **Aerial tram** | Very long spans over rough terrain; few, tall pylons; runs both ways |

### Step 2: Click both stations

![Placing a lift](images/08-lift-place.png)

Click one station, then the other. **The order does not matter**: the lower one becomes the bottom station automatically.
Clicking on or near an existing node reuses it.
A lift must be at least three times its type's minimum pylon spacing long (90 m surface lift, 150 m chairlift, 225 m gondola, 300 m aerial tram); a shorter lift, or one for which no pylon layout exists at all, is not built, and the right panel says why.

The lift is built immediately:

- **Pylons** are placed where the terrain needs them, respecting clearance and spacing for the type.
- The **cable** hangs as a real catenary between pylons.
- **Capacity** is sized automatically so the skiers it carries up can ski down the slopes at its top, within the range real lifts of that type have.

### Changing the lift type

While a lift is selected, click another type button. Pylons, cable and capacity are rebuilt; the name is kept.

---

## Viewing lift details

![Lift details panel](images/09-lift-details.png)

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal length / inclined length** | Ground distance and cable distance |
| **Vertical rise** | Elevation gain |
| **Inclination** | Average steepness of the line |
| **Pylons** | Number of towers |
| **Ride time** | At the type's typical speed |
| **Capacity** | Persons per hour uphill (and cabin size for aerial trams) |

A **profile** shows terrain, cable and pylons side by side.

**ℹ️ Notes** compare the lift with real lifts of its type, for example "longer than 90 % of real chairlifts: fine, just large". They are information, not problems.
**⚠️ Warnings** appear only for values outside 98 % of real lifts of the type, when no pylon layout meets the type's full clearance and spacing (a real lift for which no layout exists at all is drawn between its stations without pylons), and for the two connectivity warnings described for slopes.

Actions are the same as for slopes: ✏️ Rename, 🗑️ Delete, ✖️ Close.

---

## 🪄 Extending the resort automatically

![Drawing the extension lasso](images/10-extend-lasso.png)

1. Click **🪄 Extend**.
2. **Click around the terrain** you want to open up; **double-click** closes the lasso.
3. The planner searches the area for good slopes and the lifts that serve them. A progress bar shows how far it has got, stage by stage, and the map stays usable meanwhile.

![Extension proposals](images/11-extend-proposals.png)

Proposals appear as **dashed** slopes and lifts, best first, and the planner proposes every valid system it finds in the area. Browse them with **◀ ▶** in the right panel.
If nothing in the area passes the checks below, the panel says **No valid extension in this area**; the terrain may already be served, or be too flat or too steep.

- **✅ Accept** turns the current proposal into normal, editable slopes and lifts.
- **✅ Accept all** takes every proposal.
- **✖️ Discard** drops them.

Every proposal is guaranteed to:

- **stay strictly inside your lasso:** every station, slope and lift line;
- **keep the resort connected:** you can reach everything by lift up and ski down, and come back;
- **connect your resorts:** if the lasso covers two or more loaded resorts, they end up as one network, by slopes wherever the terrain allows and otherwise by a gondola or aerial tram, which run both ways;
- use **real lift types only**: chairlifts, gondolas and aerial trams sized like real ones, never carpets or surface lifts;
- use **blue, red and black** slopes whose difficulty comes from the terrain.

Capacity is an estimate: it sizes the lifts and slope widths and only decides between otherwise equal proposals; it never blocks one.

Proposals can build on each other. A proposal that depends on an earlier one can only be accepted after it, so its **Accept** button stays disabled until then.

---

## 🔗 Editing nodes

![Node editor](images/12-node-editor.png)

Click **🔗 Node editor** to show every node.

### Drag a node

Drag any station or junction. **Every lift ending there is rebuilt, and every slope ending there or linked to it by a walk connection is re-routed** using its previous line as the sketch, so a moved slope is as realistic as a freshly drawn one.
A lift whose station is merely linked by a walk connection stays where it is.
A slope that can no longer run downhill to the new position stays exactly as it was and detaches from the node, so you can reconnect it, for example with a lift. Dragging never crashes the app.

### Merge nodes into one

Click several nodes to select them, then **🔗 Merge**. They collapse to their median position and everything attached is reconnected. Nodes more than 500 m apart cannot be merged.

### Delete a node

Select nodes and click **🗑️ Delete node(s)**.

- An **interior node** of a slope disappears and its two parts fuse.
- An **end node** of a multi-part slope trims that end.
- Lift stations, junctions shared with another path, and the only segment of a path cannot be deleted this way: delete the lift or path itself.

### Cut a connection

Select **two neighbouring nodes** and click **✂️ Cut**. The slope between them splits into two slopes.

### Add a node on a slope

Click anywhere on a slope to drop a new node there, for example to branch a new slope or a lift off it later.

---

## 🧭 Route planner

![Route planner](images/13-route-planner.png)

1. Click **🧭 Route planner**.
2. Click a **start node**, then an **end node**.
3. The best routes appear for each **maximum difficulty** (🟢 🔵 🔴 ⚫), under two criteria:

| Criterion | Picks the route with |
|---|---|
| **Fewest lifts** | the fewest lift rides |
| **Shortest slope** | the least distance skied |

The difficulty selector means "use only slopes up to this colour". So "shortest, max red" really is the shortest route over green, blue and red slopes.
Browse routes with **◀ ▶**; the map shows the selected route in 3D.

---

## Sidebar controls

### Build modes

| Button | Mode |
|---|---|
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚠 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node editor** | Drag, merge, delete, cut and insert nodes |
| 🧭 **Route planner** | Find routes between two nodes |
| 🪄 **Extend** | Draw a lasso and get proposals |

The active mode is highlighted; clicking it again leaves the mode.

### Always available

| Control | Action |
|---|---|
| 🔍 **Search** | Type a resort name and press Enter |
| ↩️ **Undo** | Reverse the last change, including a whole accepted extension |
| 📷 **Reset view** | Return the camera to the resort overview |

### 💾 Resort data

| Control | Action |
|---|---|
| 💾 **Save** | Download your design as a JSON file (the resorts it builds on, full 3D geometry, slope sketches, lift types) |
| 📂 **Load** | Open a saved design; the resorts it was built on are reloaded and real objects are matched by their geometry |

There is no autosave and no shareable link: save your design before you close the page.

---

## When something goes wrong

![Crash screen](images/14-crash.png)

The app never silently repairs or guesses.
When the planner cannot do what you asked, for example no realistic slope can follow your sketch, nothing changes and the right panel says why.
Only if the data is inconsistent, a download fails for good, a loaded design file does not match the format, or the app itself has an internal error does it stop with a **full-screen message** that says what failed, and a **Reload** button.
Gaps in the real map data, such as a mapped slope that no lift serves, are not errors: they show as the object warnings.
Your last saved file is untouched. Because the planner runs in the background, the map never freezes while it works.

---

## Mouse and keyboard reference

| Action | Input |
|---|---|
| Pan | Drag |
| Rotate / tilt | Right-drag |
| Zoom | Mouse wheel |
| Sketch a slope | Clicks in ⛷️ mode, double-click finishes |
| Place a lift | Two clicks in a lift mode |
| Draw a lasso | Clicks in 🪄 mode, double-click closes |
| Select an object | Click it |
| Move a node | Drag it in 🔗 mode |
| Undo | ↩️ button |

---

## Tips for good designs

- **Slopes:** sketch along the terrain you would ski; a slope sketched straight down a steep face comes out black, a traverse comes out blue.
- **Lifts:** put the top station where a few slopes can start; a lift whose top serves no slope is a one-way trip.
- **Network:** give every area a way back to the core, and let 🪄 Extend find the hard combinations for you.

