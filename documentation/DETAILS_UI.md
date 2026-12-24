# 🎮 User Guide: Ski Resort Designer v2

Design ski resorts on real Alpine terrain with an interactive 3D map.

![Ischgl extended into the Fimbatal by 🪄 Extend](images/extend-fimbatal.jpg)

This guide follows one story: it loads Ischgl/Samnaun – Silvretta Arena, sketches a slope and builds a lift there, extends Ischgl into the Fimbatal, joins it to Scuol and plans a route across, and shows the planner's other examples (Flumserberg, Ski Arlberg with Kappl, See with Serfaus Fiss Ladis) beside the tools that made them.

> **How it works under the hood:** the mathematics behind routing, difficulty, pylons, connectivity, capacity and auto-extension is in [ALGORITHM.md](ALGORITHM.md). The one-minute quick start is in the [README](../README.md).

---

## Loading screen

![Loading screen](images/loading.png)

*The app starting: the card lists its three steps, runtime, numpy/scipy and planner ready, under one progress bar.*

Each visit downloads the planner (Python with numpy and scipy, about 30 MB) once, and each resort you choose then loads its data and its terrain, never from a cache. The app stores nothing on your device: no terrain, no data and no code, and the Save file holds only your design.
The loading card shows each step with a progress bar driven by real progress: runtime → numpy/scipy → planner ready while the app starts, and resort data → terrain by the bytes actually downloaded, then the planner's own steps, while a resort or a design loads; the bar only ever moves forward.

- A start takes about 10 seconds.
- A failed download is retried automatically; if a download makes no progress for 25 seconds, the card says so.
- A session reads the published resort data and terrain at the revision that was current when it started, so a data release during your session reaches you with the next reload.
- If a download still fails after its retries, the app shows the [crash screen](#when-something-goes-wrong).

---

## Interface overview

![Interface overview](images/interface.jpg)

*Ischgl/Samnaun – Silvretta Arena loaded: the sidebar with its summary on the left, the resort's slopes, lifts and stations on the 3D terrain, and one of its real slopes selected with its statistics and profile in the right panel.*

| Area | Purpose |
|---|---|
| **Sidebar (left)** | Search, build-mode buttons, Undo, resort data, resort summary; ▴ beside the title hides everything but the title, so the map is free on a small screen, and ▾ shows it again; on a phone the right panel sits at the bottom of the screen |
| **Map (centre)** | 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object's statistics, profile, warnings and actions |

While the design is empty, a welcome card in the centre of the map names the first steps: search a resort and choose a match (click it or press Enter), load several resorts to join them with 🤝 Connect, and click an edge of the loaded terrain to load more beyond it. The card disappears as soon as a resort is loaded and comes back whenever the design is empty again.

### Map elements

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Coloured ribbons: 🔵 blue, 🔴 red, ⚫ black | Ribbon width is the slope's real computed width |
| **Lifts** | Purple 3D cable with pylons and station markers | The cable hangs in a true catenary between pylons |
| **Nodes** | White circles; purple for lift stations | Junctions where slopes and lifts meet |
| **Walk connections** | Thin lines: dark green where walkable both ways, blue where downhill only | Walking or skating links at lift stations only: each joins a station to a node around it, a slope's node or another station of the same complex, to leave or reach the station; short ones over level ground, longer ones only where the ground is as gentle as the easiest slopes, like a village street, and between two stations of one station complex like its stairs; two slopes never get a walk link between them, and slopes that meet are joined only where they share a point; a station 🪄 Extend builds beside a slope stands on it, or is joined to it by a short connecting slope; never across a ridge or a hollow, however narrow, never steeply uphill, and walking on from one link to the next never climbs a slope either |
| **Proposals** | Dashed lines | Auto-extension suggestions you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

---

## Choosing a resort

![Searching a resort](images/search.png)

*Typing Ischgl lists its one match, Ischgl/Samnaun – Silvretta Arena (AT) with its 156.8 km of downhill slopes, highlighted for Enter.*

Type a resort name into 🔍 at the top of the sidebar and choose a match: **click** it, or press **Enter** for the highlighted one.

- The map flies to the resort and loads exactly that resort from alpinfans: every operating lift except children's lifts (rope tows and moving carpets), material ropeways and railways, which are never imported, and every operating, confirmed downhill piste graded novice, easy, intermediate, advanced or expert that alpinfans lists for it, a novice piste shown blue and an expert piste black. A lift or slope that alpinfans assigns to no ski area comes with the resort only where it continues the resort's own network, its end meeting one of the resort's slopes or lift stations directly or through other such lifts and slopes; one that meets nothing of the resort is never loaded, however close to it it lies. Another resort, even a bordering or overlapping one, loads only when you search and choose it too. A lift or slope that two chosen resorts share is loaded once.
- Search again to add more resorts; you can load as many as you like and connect them yourself with slopes and lifts, or let 🤝 Connect join them.
- The terrain is loaded around them: each resort with a margin of about 5 km. Resorts far apart get a terrain patch each instead of one large rectangle spanning the empty land between them, so the browser holds no more terrain than the resorts need. The 3D terrain you see is exactly the terrain the planner computes on, with OpenTopoMap tiles draped over it; outside the loaded terrain the map shows nothing, no base map and no flat map, so no invented terrain or wall appears.
- **More terrain:** move the mouse onto an edge of the loaded terrain, and the edge lights up as a green line under a hand cursor. Click it to load the next stretch beyond it, 0.05° further (about 5.5 km north or south, about 3.8 km east or west); the work card shows its download and then the planner's steps (classifying slopes, building lifts, building the network) while the design is worked out again on the larger terrain, and its bar only ever moves forward. An edge where the terrain reaches the end of the data does not light up. This click is the only way to add terrain: a sketch, lift or lasso beyond the loaded terrain is refused, and the panel says so.
- Everything loaded is fully editable: real objects behave exactly like the ones you draw.
- Real slopes keep their mapped difficulty and real lifts their published capacity through edits, as ✏️ Edit describes. A real lift without a published capacity has its capacity estimated from its carriers, with the persons per chair or cabin it is mapped with where the map gives them, and otherwise exactly like the ones you draw.

![The lit south edge of Ischgl's terrain](images/terrain-edge.jpg)

*The south edge of the terrain loaded with Ischgl, lit under the mouse, seen from beyond it looking north: a click loads the next stretch to the south, the head of the Fimbatal that the extension below needs.*

The search knows every named ski area in the Alps covered by the terrain (4.5–17° E, 42.75–48.5° N) that has an operating lift or a confirmed downhill piste the planner designs with; an area without a name and one with neither, such as a nordic-only area or one that holds only children's lifts, is not listed.

---

## Resort summary

The sidebar's **📊 Resort summary** shows one connected resort at a time. Each lift circuit a skier can repeat (a core area: lifts with their own ways back down) is one resort of the summary, so two loaded resorts are two entries until slopes and lifts join them, and then one.

![The resort summary with its picker open](images/summary.png)

*Ischgl/Samnaun – Silvretta Arena and Scuol Motta Naluns loaded, not yet joined: the open picker lists both, Ischgl first as the larger, and the summary below shows Ischgl's figures and its unconnected slopes.*

- **Resort picker:** the pill at the top names the shown resort; click it to open the list of every connected resort, the largest by lift length first, each with the share of its slope and lift length that is unconnected ("Ischgl · 20 % unconnected"), and click one to show it. A connected resort that joins several loaded resorts is one entry that counts every slope and lift of all of them and of the slopes and lifts that join them, named after all of them, the one most of its lifts come from first ("Serfaus Fiss Ladis + See"). It shows the largest one until you choose another, and again once the one you chose is joined into another or removed, or a loaded design replaces the current one. This picker is the only way to choose the shown resort.
- **Counts:** its slopes and lifts.
- **Elevation range** across its nodes.
- **Slopes:** total length and drop, km per difficulty, greatest descent.
- **Lifts:** total length and rise, count per lift type.
- **Unconnected:** the slopes and lifts outside every connected resort that belong to this one, in two kinds: **disconnected** ones, which no way from a connected resort reaches, and **dead ends**, which you reach from a connected resort but cannot leave back into one (a run down to a village with no lift back, or a lift you can ride but not get away from). A badge counts both, and two lists, **Disconnected** and **Dead ends**, each show their slopes and lifts with their number and length; each list is collapsed until you click its title, which opens the names. Each unconnected object belongs to exactly one resort, the nearest on the map, so the figures of all resorts with their unconnected objects add up to the whole design.

While the design holds no lift circuit yet, the summary shows the figures of the whole design without a picker.

---

## Building slopes

### Step 1: Sketch the line

![Sketching a slope](images/slope-sketch.jpg)

*A sketch of four points down the open flank below the Gampen in Ischgl, west towards the Fimbatal: three points clicked, the fourth is the double-click that finishes it.*

1. Click **⛷️ Slope** in the sidebar.
2. Click two or more points **along the line you want to ski**. The number of points never changes how the slope is built, and a sketch drawn bottom-up is turned around automatically.
3. **Double-click** the last point to finish the sketch.

The sketch is a **guide, not a rail**. The planner routes a realistic descending run that stays near your points, holds a skiable grade, avoids heavy cross-slope and the earthwork a steep sidehill needs, and climbs as little as the terrain allows; counter-climbs like those of real runs are allowed.

### Step 2: The difficulty is discovered, not chosen

![Finished slope](images/slope-finished.jpg)

*The finished slope, selected: the planner made it red from the terrain and named it after the place nearest its start or its end; it is not yet joined to a lift, so it carries the two connectivity warnings, and its sidehill stretch the heavy-earthwork warning with the vertical side cut it needs.*

You do not pick a colour while drawing. The planner tries every difficulty and keeps the **one whose run follows your sketch most closely**; on a tie, the easier one wins. The colour you see is then measured from the terrain the run actually crosses. You can set a different difficulty afterwards with ✏️ Edit.

If no difficulty can produce a slope near your sketch, no slope is created and the right panel names the least steep 300 m section the planner found, for example "the least steep 300 m section found is 30.4 %, cap 20.0 %".
A sketch too long to route in the browser is refused, and the panel asks for a shorter one.
No slope is ever built steeper over 300 m than the black limit, because there is no difficulty above black and such a slope is no piste: an edit that would make a slope steeper than the black limit and steeper than it was is refused, and the right panel names its steepness and the limit.
A mapped run keeps its mapped line and difficulty however steep it is, and a drag that leaves a mapped run beyond the black limit no steeper than it was is applied, so real runs stay as they are.

| Class | Meaning |
|---|---|
| 🔵 Blue | the gentlest slopes |
| 🔴 Red | steeper slopes |
| ⚫ Black | the steepest slopes |

The class boundaries are learned from the runs of the real Alpine learning resorts and are consistent with the Austrian, German and Swiss piste norms (see [ALGORITHM.md](ALGORITHM.md)).

### Step 3: Width follows the terrain

Each slope's width is computed, not drawn: it is as wide as the terrain allows with small earthworks, up to the widest its difficulty allows, and narrower where the cross-slope is steep, down to the narrowest piste of its difficulty, which is built even where it needs more earthwork; the width shown is the width built.
Traffic never makes a slope wider than its terrain allows.

### Connecting to the network

Start or end your sketch on (or near) a **node** and the slope joins it. This **snap rule** holds everywhere: a sketch end, a lift station or a dropped node within the snap distance of an existing node, the distance at which real slope ends and lift stations meet, learned from real resorts, becomes that node, and real slope ends and lift stations of different lifts that close are one node when a resort loads, so lifts ending close together share one station. A sketch end, a lift station, a dropped node or a real slope end or lift station of a loading resort within the snap distance of a slope's line, measured to the nearest point of the line wherever it lies between the line's vertices, lands on that slope instead, at that point, which becomes a new node with its height from the terrain so skiers on the slope reach it, or, within the snap distance along the slope of one of its nodes, on that node.
A sketch whose two ends snap to the same node would be a loop, so the panel refuses it; a slope always ends somewhere other than where it starts.
Wherever an end snaps, the slope on its final ends is checked again exactly like the routed one: it still runs downhill and keeps its steepest section within its difficulty, or the panel refuses the sketch.

---

## Viewing slope details

![Slope details panel](images/slope-details.jpg)

*The real Ischgl slope 14a seen closer, its panel open: mapped black, with its elevations, length, drop, gradients, cross-slope, width and profile.*

Click any slope to open the right panel:

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** | Horizontal distance |
| **Drop** | Vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest 300 m window, which sets the difficulty |
| **Difficulty** | As mapped or edited, or from the terrain |
| **Cross-slope** | Typical sideways tilt the piste must be graded against |
| **Width** | Computed width, as wide as the terrain allows between the narrowest and the widest its difficulty allows |

Below the metrics, a **profile** shows elevation along the slope, coloured by local steepness.

Below the warnings, **📋 Segment details** lists the slope segment by segment: a slope is a chain of segments between its nodes (its ends and every place where another slope or a lift joins it). The list is collapsed until you click its title; each row shows one segment, top first, with its length, drop, average gradient, steepest 100 m and the colour its own terrain would give it, followed by its own warnings (**Needs pushing** and **🚜 Heavy earthwork**, as below, for that segment alone).

**⚠️ Warnings** appear on the object itself, never as pop-ups:

- Where two slopes cross, skiers can switch from one to the other there, both ways; slopes lie on the ground. A slope that ends or starts beside another slope joins it there. Lifts cross above slopes and other lifts without a connection.
- **Disconnected from the core area:** no way from a resort network reaches this slope (a resort network is any network in which you can ride a lift up and ski back to it, so every loaded resort has its own).
- **One-way trip:** a dead end: you reach this slope from a resort network, but after skiing it no combination of slopes and lifts brings you back into one.
- **Needs pushing: N m:** a skier who sets off at its top, at rest below a lift top and otherwise with the speed the slopes arriving there bring, and who brakes to the speed skiers usually ski at, would stop on its flat or climbing stretches and has to pole or skate; N is the height that pushing makes up for. Only a slope you sketched or edited can carry it.
- **🚜 Heavy earthwork: up to X m vertical side cut over N m:** somewhere across a steep sidehill even the narrowest piste of its difficulty cuts so deep into the slope that the earth dug beyond the depth real pistes of that difficulty are cut to exceeds the whole cut of a normal piste there, which few real slopes ever need; X is the deepest vertical cut at the piste's uphill edge on that ground, at the width the piste is built at, and N how much of the slope crosses such ground. A slope you sketched or edited, and a proposed slope that has to cross a short stretch of such ground because nothing else works, can carry it; a real slope stays as mapped and never does. Your sketch is always built, however much earthwork it needs.

The connectivity warnings stay silent until the design has a core network, a lift you can ski back to.

| | |
|---|---|
| ![A slope that needs pushing](images/slope-needs-pushing.jpg) | ![A slope that needs heavy earthwork](images/slope-earthwork.jpg) |
| *A sketch along the nearly level floor of the Paznaun above Ischgl: a blue slope of 2.7 % average gradient, which a skier pushes along for 34 m of height.* | *A sketch down the steep flank below the Pardatschgrat: the sidehill makes even the narrowest piste of its difficulty cut a vertical side cut far deeper than real pistes cut.* |

### Actions

- **✏️ Edit:** set its name, and its difficulty (a slope) or its capacity in persons per hour (a lift); **✔️ Apply** or Enter keeps the changes, and Apply is offered while the name is not empty. What you type stays in the fields until you apply it or close the panel. A difficulty or capacity you choose is set even when it equals the value the planner worked out, and one you leave untouched stays worked out by the planner. A mapped or set difficulty holds when you move one of the slope's nodes as long as the moved slope stays within that difficulty's steepness limit or gets no steeper than it was; only beyond both, the difficulty is worked out again from the terrain. A published or set capacity holds until you move one of the lift's stations or change its type; then it is worked out again from the new geometry and type, as for a lift you draw, while a drag that puts a station back exactly where it stood, or a change to the type the lift already has, keeps it. The panel shows whether a value is mapped or edited, or worked out by the planner, and a mapped or set capacity exactly as given. A capacity is a whole positive number of persons per hour; any other is refused with its reason in the panel, while the new name is saved all the same.
- **🗑️ Delete:** remove it after you confirm (undoable).
- **✖️ Close:** back to the map.

### Names

Real slopes and lifts keep their alpinfans names.
Every slope and lift you draw or accept, and every real one the map leaves unnamed, is named after the real place nearest to it and the neutral noun of its kind: a lift after the place nearest its top station, a slope after the place nearest its start or its end, for example **Furgler Lift** for a lift to the top of the Furgler, **Fuorcla da Tasna Lift** or **Piz Tasna Run**.
The places are only the named peaks, saddles, cols, ridges, valleys, huts, lakes and localities of OpenStreetMap around the loaded resorts, which the dataset holds next to the alpinfans slopes and lifts; the names of real slopes and lifts and the resorts' names never name a slope or lift.
The noun is Lift for every lift, so a type change keeps the name, and Run for every slope, so the name never states a difficulty; a name you give an object with ✏️ Edit stays its own and never names a place for anything else.
No two generated names share a place: a new name never repeats the place of another generated or renamed object, not even inside a longer word (**Plötza Lift** never stands beside **Plötzaboden Run**), and never equals a real name in its place (no **Plötza Lift** beside a real lift named Plötza or Plötza Lift); the noun may repeat, and a generated name never carries a number.
Proposals carry no names: the right panel describes them by kind and size. On ✅ Accept or ✅ Accept all each new slope and lift is created at once with a friendly placeholder, such as **New funny bear Lift** or **New quiet otter Run**, a combination no other object holds, with a second adjective once a design holds every short one, so no design runs out of them; a moment later the planner renames it after its place, while you go on working, and keeps a route you planned and the field you are typing in; a name you set with ✏️ Edit before that stays yours, also one written like a placeholder, and changing only a difficulty or capacity never brings an old placeholder back. A design saved before the names arrived keeps its placeholders, and they are named when the design is loaded again.
Where every place is already taken, which only a design of very many objects on very few places meets, a new object keeps its placeholder, and the next naming after an accept or a load gives it a place that has become free.
An object keeps the name it got when it was created, through drags, type changes, saving and loading, and you can change it with ✏️ Edit at any time.

---

## Building lifts

### Step 1: Pick the lift type

![Lift type buttons](images/lift-types.png)

*The lift buttons below ⛷️ Slope: 🎿 surface lift, 💺 chairlift, 🚡 gondola, 🚠 aerial tram and 🚞 funicular.*

The lift type is the choice you make when you place a lift:

| Button | Type | Typical use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas; pylons every 30–100 m |
| 💺 | **Chairlift** | The standard mountain lift; pylons every 50–200 m |
| 🚡 | **Gondola** | Long or exposed lines; pylons every 75–300 m; runs both ways |
| 🚠 | **Aerial tram** | Very long spans over rough terrain; few, tall pylons; runs both ways |
| 🚞 | **Funicular** | A straight track between its stations, on or through the terrain (often in a tunnel); no pylons, no cable; runs both ways |

### Step 2: Click both stations

![Placing a lift](images/lift-place.jpg)

*💺 Chairlift active, with its first station clicked on the bottom of the slope sketched below the Gampen; the second click goes on the slope's top.*

Click one station, then the other. **The order does not matter**: the lower one becomes the bottom station automatically.
Clicking on or near an existing node reuses it, and clicking near a slope's line puts the station on that slope, by the snap rule of building slopes.
A lift must be at least three times its type's minimum pylon spacing long (90 m surface lift, 150 m chairlift, 225 m gondola, 300 m aerial tram and funicular); a shorter lift, or one for which no pylon layout exists at all, is not built, and the right panel says why.

The lift is built immediately:

- **Pylons** are placed where the terrain needs them, respecting clearance and spacing for the type.
- The **cable** hangs as a real catenary between pylons.
- **Capacity** is estimated from the lift's carriers, never from the slopes it serves: a chairlift or gondola carries the persons per chair or cabin typical of its type at the interval between carriers real lifts of the type keep, an aerial tram one typical cabin per ride and stop, and a surface lift or funicular the typical capacity of its type; an estimated capacity is rounded to the nearest 100 persons per hour, and a published capacity or one you set with ✏️ Edit stays exactly as given.

### Changing the lift type

While a lift is selected, click another type button. Pylons, cable and capacity are rebuilt; the name is kept.

---

## Viewing lift details

![Lift details panel](images/lift-details.jpg)

*The chairlift built from the bottom to the top of the sketched slope, selected: named after the place nearest its top station, 311 m of rise on 8 pylons, 2,000 persons per hour estimated from its carriers, and its profile of terrain, cable and pylons.*

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal length / inclined length** | Ground distance and cable distance |
| **Vertical rise** | Elevation gain |
| **Inclination** | Average steepness of the line |
| **Pylons** | Number of towers |
| **Ride time** | At the median speed of real lifts of the type |
| **Capacity** | Persons per hour uphill (and cabin size for aerial trams), and what it rests on: as published or edited, estimated from its carriers, or the typical capacity of its type |

A **profile** shows terrain, cable and pylons side by side.

**ℹ️ Notes** compare the lift with real lifts of its type, for example "longer than 90 % of real chairlifts: fine, just large". They are information, not problems.
**⚠️ Warnings** appear only for values outside 98 % of real lifts of the type, when no pylon layout meets the type's full clearance and spacing (a real lift for which no layout exists at all is drawn between its stations without pylons), and for the two connectivity warnings described for slopes.

Actions are the same as for slopes: ✏️ Edit, 🗑️ Delete, ✖️ Close.

---

## 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts to connect and the terrain between them**; **double-click** closes the lasso.
3. The planner searches the lasso for the join with the fewest lifts that connects every resort the lasso holds at least one station or slope end of, using peaks and ridges as stations and slopes wherever they carry you one way without a lift. A progress bar shows how far it has got, and the proposals are there within 15 s.

Each pair of resorts joined is one proposal, so a lasso over three resorts gives two; they are browsed, accepted and discarded exactly like extensions below, each on its own. The connection is guaranteed to:

- **join the resorts by slopes a skier glides down:** every new lift comes with its own slope from its top back down to its bottom, which merges into another slope where the two would otherwise run down one line crossing each other again and again, and further slopes carry you one way where a lift is not needed, so you ski down and ride lifts up between the resorts both ways without ever riding a lift down, across as many valleys and ridges as lie between them; no proposed slope ever needs pushing, and no proposed slope crosses a sidehill that needs unrealistic earthwork for more than a short stretch;
- use **few lifts:** of the joins the planner finds inside the lasso it builds the one with the fewest lifts; of those it prefers the one a skier crosses both ways on the easiest slopes, so a join that needs black to cross ranks below every join crossable on red or blue, then the one with the fewest new lift tops on a rocky crest that falls away on every side, then the one with the least lift and slope length to build, since a longer join that connects the same resorts brings nothing, and the one whose lifts look most like real lifts of their type and whose slopes need the least pushing and the least earthwork;
- use **real ropeway types only**: a chairlift or a gondola wherever one of them can serve the line within the range of real lifts of its type, whichever real lifts of that length and rise together more often are, and an aerial tram only where neither can, each with the capacity of a typical lift of its type; funiculars and surface lifts come only from the map data or your own drawing, and children's lifts (rope tows and moving carpets), material ropeways and railways never appear;
- **stay strictly inside your lasso:** every station, slope and lift line, never on or touching the lasso line itself;
- **top out where the slopes part:** a new lift's top sits where the join's slopes from it split towards different destinations, and a new bottom where its arriving slopes meet, so no lift climbs above the point the connection needs, such as a saddle the slopes cross, and no slope runs down together from a higher peak first;
- **share stations:** a new lift station within a few steps of another lift's station, new or real, and at about its height becomes that station, so lifts ending close together share one station.
- **open varied slopes:** from every new lift top, besides the slopes of its lifts, a blue or red slope down every other side of the top where the terrain allows one, each a piste of its own that leaves the top in its own direction, around another corner or onto another face, and ends where it first meets the resort; no lift is added for them.

Only the resorts with a station or slope end inside the lasso are joined; a part of a resort beyond the lasso is left as it is. A lasso that holds a station or slope end of two or more resorts always joins them. Only where its search, which the 15 s limit bounds, finds no chain of lifts with their own slopes inside the lasso, as where rock walls leave no slope between the resorts, does the planner join them by the fewest gondolas or aerial trams that skiers ride down as well as up, with no slope of their own; such a proposal carries a ⚠️ warning in the right panel saying so, and the three must-join pairs below never need it. If the lasso holds stations or slope ends of fewer than two resorts, the panel says so; if not even such a lift fits inside it, the panel asks you to draw it wider.
In 🤝 Connect and 🪄 Extend alike, a lasso too large to plan in the browser is refused at once, and the panel asks for a smaller one; a lasso with a point where the terrain data holds no height is refused too, and the panel says so.

### Examples: the three must-join pairs

Each pair below is one rectangular lasso around a named top station of each resort; the first picture shows the proposal as the planner offers it, the second the design after ✅ Accept all.

![Ischgl and Scuol: the proposal](images/connect-ischgl-scuol-proposals.jpg)

![Ischgl and Scuol joined](images/connect-ischgl-scuol.jpg)

*Ischgl/Samnaun – Silvretta Arena to Scuol Motta Naluns, between the tops of the Piz Val Grondabahn and Champatsch I: one proposal of 4 gondolas and 4 slopes; after accepting, the summary counts both resorts as one.*

![Ski Arlberg and Kappl: the proposal](images/connect-arlberg-kappl-proposals.jpg)

![Ski Arlberg and Kappl joined](images/connect-arlberg-kappl.jpg)

*Ski Arlberg to Kappl, between the tops of the Gampbergbahn and the Alblittkopfbahn: one proposal of 2 chairlifts, 1 gondola and 3 slopes.*

![See and Serfaus Fiss Ladis: the proposal](images/connect-see-serfaus-proposals.jpg)

![See and Serfaus Fiss Ladis joined](images/connect-see-serfaus.jpg)

*See to Serfaus Fiss Ladis, between the tops of the Furglerblick and the Pezidbahn: one proposal of 2 gondolas and 7 slopes.*

### Example: where rock walls leave no slope

![The Zugspitze and Ehrwald: the proposal](images/connect-zugspitze-ehrwald-proposals.jpg)

![The Zugspitze and Ehrwald joined](images/connect-zugspitze-ehrwald.jpg)

*The Gletscher-Skigebiet Zugspitze and the Skigebiet Ehrwalder Wettersteinbahnen, with a box from the Ehrwalder Alm over the Zugspitze to the Eibsee: the rock walls round the Zugspitzplatt leave no slope down to Ehrwald, so the one proposal is 2 gondolas and 1 aerial tram that skiers ride down as well as up, with no slope, marked ⚠️ in the right panel; it is there within 15 s.*

---

## 🪄 Extending the resort automatically

![Drawing the extension lasso](images/extend-lasso.jpg)

*The lasso over the Fimbatal south of Ischgl, seen from above: its vertices follow the ridges on both sides from the Gampenalp to the Fuorcla Tasna, and the double-click on the last vertex closes it.*

1. Click **🪄 Extend**.
2. **Click around the terrain** you want to open up; **double-click** closes the lasso.
3. The planner searches the area for good slopes and the lifts that serve them, over a valley the size of the Fimbatal within 30 s. A progress bar shows how far it has got, stage by stage; meanwhile you can pan, zoom and rotate the map, and every other action waits until the proposals are there.

![Extension proposals](images/extend-fimbatal-proposals.jpg)

*The Fimbatal lasso's 14 proposals, dashed, with the first one listed in the right panel: a gondola with its black, blue and red slopes.*

Proposals appear as **dashed** slopes and lifts, best first. Each is a lift with its own slope and, from a new top, as much further slope as real resorts hold per length of lift, slopes of the difficulties its own slopes lack coming first until the top offers as many difficulties as the tops of real resorts do; the planner adds first the systems that open the most new terrain and vertical for the length of their lift, weighted by how often real lifts serve what the lift serves (repeating slopes of several difficulties, a connection to another lift, a summit top, a valley-floor bottom), adds one system at a time and plans the next ones on it, and adds as many lifts as real resorts hold on as much terrain as the area holds beyond the reach of your slopes, so it stops once the area holds as many lifts as real resorts do and a slightly different lasso gives about as many lifts. Browse them with **◀ ▶** in the right panel.
If nothing in the area passes the checks below, no system there opens new terrain, or the lasso touches no resort, the panel says **No valid extension in this area**; the terrain may already be served, or be too flat or too steep.

- **✅ Accept** turns the current proposal into normal, editable slopes and lifts.
- **✅ Accept all** takes every proposal.
- **✖️ Discard** drops the current proposal, and any proposal built on it; the right panel names how many proposals built on it went with it.
- **🗑️ Discard all** drops every proposal after you confirm.

Every proposal keeps the guarantees of a connection under 🤝 Connecting resorts (its own slope for every lift, slopes that glide without unrealistic earthwork, real ropeway types at typical capacity, strictly inside the lasso) and is also guaranteed to:

- **climb like real lifts:** no top behind a summit (a chairlift top just past a crest moves back onto it), no line dipping into a valley on the way up, and no lift running beside another, in either direction, closer than real lifts do;
- **be buildable:** slopes avoid steep sidehills that need heavy earthwork wherever they can, and a slope that still needs heavy earthwork shows the warning **Heavy earthwork**;
- **lead somewhere:** every lift's top offers a second way on besides its own slope, another slope, another lift or the resort itself, so no lift ends on an open slope that leads nowhere;
- **be reached without black:** every new lift's top can be reached from the resort by lifts and blue and red slopes, so no connection between lifts is black only; a lift starts or ends only where blue and red skiers already are, a station whose slopes are all black gets a blue or red slope as well wherever one can be built, and a black hill whose lift brings skiers back up to where they came from stays;
- **stand on the slopes beside it:** a new station close to a slope that skiers could not walk to or from is moved onto that slope, so skiers on it can board the lift or ski off onto it; where a slope passes a new station farther away, above or below it, the proposal brings a short connecting slope from that slope down to the station or from the station down to the slope, so no slope ever bends past a station without reaching it and no dead end stays beside a new station; slopes that meet at one point join a station by one connecting slope, never by one copy each;
- **keep one piste per slope:** no proposed slope runs beside or braids with another slope as one piste, whatever the two difficulties, a short slope lying inside a longer one included, so slopes never pile up side by side at a station; where two would, they become one piste of the easier difficulty that splits into branches where they part, and a lift whose own slope would only ride a slope already there is not proposed;
- **stand where real stations stand:** a new station never sits on ground steeper, rising higher above it or rockier than at any real station of its kind (top or bottom) in the resorts the planner learned from, and of the places that pass, those most like real station sites, a col or a shoulder before a rock summit, come first; a station you place yourself is never refused for its ground;
- **keep the resort connected:** you can reach everything by lift up and ski down, and come back; the extension grows every resort the lasso touches, not only the biggest, never cuts a connection inside a resort, and never joins two resorts, neither by a shared station, nor by crossing slopes, nor by a walk between them, which is left to 🤝 Connect;
- **follow the mix of real lifts:** an aerial tram appears only where the area offers no chairlift or gondola system, and where a line admits both a chairlift and a gondola, the further a type lies above its share among real lifts, the lower it ranks for the next lift;
- use **blue, red and black** slopes whose difficulty comes from the terrain.

Capacity never decides which proposals appear.

Proposals can build on each other. A proposal depends on an earlier one when it uses one of that proposal's stations, or when it can only reach the resort through that proposal's slopes and lifts; how close another proposal's slope runs never makes it depend on that proposal. A proposal that depends on an earlier one can only be accepted after it, so its **Accept** button stays disabled until then.
Proposals stay until you accept or discard them or draw a new lasso, and through every edit that leaves the places they attach to as they are. A new lasso replaces the open proposals, so it asks for your confirmation first; a lasso the panel refuses keeps them as they are. An edit that moves or removes a node a proposal attaches to, or changes or removes a slope or lift there, discards that proposal and the proposals built on it, so the planner first asks whether to apply the edit and discard them; declining leaves everything as it was, and if the design changed while you were asked, as when new objects get their names in the background, the panel says so and you repeat the edit. ↩️ Undo brings back the proposals that were open before the step it undoes, and a whole accepted extension is one ↩️ Undo step.

### Examples: two extensions

![Ischgl extended into the Fimbatal](images/extend-fimbatal.jpg)

*Ischgl/Samnaun – Silvretta Arena after ✅ Accept all of the Fimbatal lasso above: 14 lifts (10 chairlifts, 4 gondolas) and 36 slopes from the Gampenalp to below the Fuorcla Tasna.*

![Flumserberg: the proposals](images/extend-flumserberg-proposals.jpg)

![Flumserberg extended onto the Spitzmeilen plateau](images/extend-flumserberg.jpg)

*Flumserberg, with a lasso from the tops of the Leist and the Maschgenkamm south over the high plateau past the Spitzmeilenhütte, the Spitzmeilen, the Magerrain and the Erdisgulmen: 9 proposals, accepted as 9 lifts (5 chairlifts, 4 gondolas) and 20 slopes.*

---

## 🔗 Editing nodes

![Node editor](images/node-editor.jpg)

*The node editor over the Gampen chairlift and its slope: every node shows, white for junctions and purple for lift stations, and the chairlift's top station is selected.*

Click **🔗 Node editor** to show every node. Click or tap a node to select it, and click or tap it again to deselect it; a selected node is drawn larger and filled in the accent colour. The tool's panel card names what each input does, and **✖️ Close** in the card, the tool's button again or another tool's button leaves it.

### Move a node

Drag any station or junction with the left mouse button (the right button still rotates the map), or on a touch screen drag a selected node with one finger, while a finger on any other node pans the map, so panning never moves a node by accident. Without dragging, select exactly one node and click or tap where it should go. A drag released outside the map, or interrupted when the window loses focus, a second finger touches or the system cancels the touch, ends without moving anything. **Every lift ending there is rebuilt, and every slope through it is re-routed** using its previous line as the sketch, so a moved slope is as realistic as a freshly drawn one. It is re-routed as its own difficulty, and as a harder one only where no slope of its difficulty reaches the new position, so a small drag keeps its colour unless the terrain along the new line demands another.
A lift or a slope that is only linked to the node by a walk connection stays where it is.
A slope that can no longer run downhill to the new position stays exactly as it was and detaches from the node, so you can reconnect it, for example with a lift. Dragging never crashes the app.
Drop a node near another node, such as a slope end or a lift station, or near another slope's line, and it snaps there by the snap rule of building slopes, so what you dragged connects there. Such a drop is a connection, so where no slope at the dragged node can follow it there and nothing would connect, the panel refuses the whole drag and nothing changes.

### Merge nodes into one

Click several nodes to select them, then **🔗 Merge**. They collapse to their median position and everything attached is reconnected: every lift there is rebuilt, and every slope there is re-routed to the new position exactly like a dragged one. If a slope cannot run downhill to the new position, the panel refuses the merge and nothing changes. Nodes farther apart than the longest real walk between two places cannot be merged. Two nodes of the same path with other nodes between them cannot be merged, since that would turn the path into a loop. A lift's two stations cannot be merged into one node.

### Delete a node

Deleting asks you to confirm first, and so does cutting a connection.

Select nodes and click **🗑️ Delete node(s)**.

- An **interior node** of a slope disappears and its two parts fuse.
- An **end node** of a multi-part slope trims that end.
- Lift stations, junctions shared with another path, and the only segment of a path cannot be deleted this way: delete the lift or path itself.

### Cut a connection

Select **two neighbouring nodes** and click **✂️ Cut**. The segment between them is removed: inside a slope it splits the slope into two, at an end it trims that end, and a slope of that one segment is deleted.

### Add a node

With no node selected, click or tap a slope to add a node on it there; with one node selected, the same click or tap moves that node instead, and with several selected it does nothing.

### Add a node on a slope

Click anywhere on a slope to drop a new node there, for example to branch a new slope or a lift off it later. Within the snap distance along the slope of a node already on it, the click is that node, and nothing changes.

---

## 🧭 Route planner

![Route planner](images/route-planner.jpg)

*After Ischgl and Scuol are joined: the route from the top of Ischgl's Piz Val Grondabahn to the top of Scuol's Champatsch I, up to black, which wins both the fewest lifts and the shortest slope, with 2 lift rides and 6.4 km skied over the new connection, drawn as the wide cyan line of the fewest lifts and listed leg by leg in the right panel.*

1. Click **🧭 Route planner**.
2. Click a **start node**, then an **end node**; the end must be another node than the start, or the panel says so.
3. The best routes appear for each **maximum difficulty** (🔵 🔴 ⚫), under two criteria:

| Criterion | Picks the route with |
|---|---|
| **Fewest lifts** | the fewest lift rides, and among those the least distance skied and walked |
| **Shortest slope** | the least distance skied and walked, never by riding a lift down where it could ski instead, and among equally short routes the gentlest descent |

A route never leaves a slope to come back to it farther down: where two slopes cross or touch, it stays on the slope it is on.
The difficulty selector means "use only slopes up to this colour". So "shortest, max red" really is the shortest route over blue and red slopes.
Browse the two criteria with **◀ ▶**.
The map draws the selected route as one thick, semi-transparent line that traces its slopes and lifts, 60 m wide and never thinner than 6 pixels with rounded ends, so it reads as an overlay wider than any piste, floating 100 m above the pistes and lifts it follows.
Its colour names its criterion: bright cyan for the fewest lifts and bright gold for the shortest slope; a route that wins both criteria is cyan.
The right panel shows a swatch in the route's colour, then what the route is best for and the difficulty it was planned with (for example "Best for: fewest lifts, shortest slope · max red"), then its lift rides and distance skied, then the route as legs.
A lift leg shows the lift's type icon and name; a gondola, aerial tram or funicular ridden downhill shows as **(down)** and counts as a lift ride, separately from a ride up the same lift.
The slopes between two lifts are one leg that names up to three of them, each after its difficulty's dot, followed by **…** when the leg has more.
A walk between stations and slopes shows in its leg as **🚶 Walk** and is drawn on the route as a straight line from where you set off to where you arrive, so a route that is only a walk still shows its whole way.
When no difficulty has a route, the panel says why: the two nodes lie in networks that nothing joins, the end can only be reached the other way, for example uphill where no lift goes, or the two share a network in which nothing leads from one to the other either way.

---

## Sidebar controls

### Build modes

| Button | Mode |
|---|---|
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚠 🚞 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node editor** | Move, merge, delete, cut and insert nodes |
| 🧭 **Route planner** | Find routes between two nodes |
| 🤝 **Connect** | Draw a lasso over resorts and get the lifts and slopes that join them |
| 🪄 **Extend** | Draw a lasso and get proposals |

The active mode is highlighted; clicking it again leaves the mode. The build modes work on the loaded terrain, so load a resort first.

### Always available

| Control | Action |
|---|---|
| 🔍 **Search** | Type a resort name and choose a match (click it or press Enter) |
| ↩️ **Undo** | Reverse the last change, including a whole accepted extension |

### 💾 Resort data

| Control | Action |
|---|---|
| 💾 **Save** | Download your design as a JSON file (the resorts it builds on, full 3D geometry, slope sketches, lift types, every name and set difficulty or capacity, a real lift's published persons per carrier, and for every real slope and lift, kept or deleted, the line it was loaded with) |
| 📂 **Load** | Open a saved design, after you confirm when the current design holds anything, since the loaded one replaces it, its undo steps and its open proposals; every stored height must be the terrain's at its point; the resorts it was built on are reloaded with their terrain, together with the terrain under everything the design stores and real objects, kept and deleted, are matched one to one by the whole line they were loaded with, so a close parallel slope or lift never takes another one's place and an edited slope or lift keeps its own identity even after the data was rebuilt |

There is no autosave and no shareable link: save your design before you close the page.

---

## When something goes wrong

![Crash screen](images/crash.png)

*The crash screen when Ischgl's data file holds a feature of an unknown kind: what failed, the exact broken item, and the Reload button.*

The app never silently repairs or guesses.
When the planner cannot do what you asked, for example no realistic slope can follow your sketch, nothing changes and the right panel says why.
Only if the data is inconsistent, a download fails for good, a loaded design file does not match the format (including a resort that is not in the search index or a point outside the terrain coverage, which stop it before anything is downloaded, and a stored height that is not the terrain's), the page is shown inside a frame of another page, or the app itself has an internal error does it stop with a **full-screen message** that says what failed, and a **Reload** button.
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
| Draw a lasso | Clicks in 🤝 or 🪄 mode, double-click closes |
| Select an object | Click it |
| Move a node | Drag it in 🔗 mode, a selected one with a finger; or select one node and click or tap where it goes |
| Select a node | Click or tap it in 🔗 mode |
| Leave a tool | ✖️ Close in its card, its button again, or another tool's button |
| Hide the menu | ▴ beside the title, ▾ shows it again |
| Load more terrain | Click an edge of the loaded terrain, in any mode |
| Undo | ↩️ button |

---

## Tips for good designs

- **Slopes:** sketch along the terrain you would ski; a slope sketched straight down a steep face comes out black, a traverse comes out blue.
- **Lifts:** put the top station where a few slopes can start; a lift whose top serves no slope is a one-way trip.
- **Network:** give every area a way back to the core, and let 🪄 Extend find the hard combinations for you.
