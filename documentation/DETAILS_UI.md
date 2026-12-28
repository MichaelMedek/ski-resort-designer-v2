# 🎮 User Guide: Ski Resort Designer v2

Design ski resorts on real Alpine terrain with an interactive 3D map.
The mathematics behind every tool is in [ALGORITHM.md](ALGORITHM.md), and the quick start in the [README](../README.md).

![Ischgl extended into the Fimbatal by 🪄 Extend](images/extend-fimbatal.jpg)

*Ischgl extended over the Fimbatal by 🪄 Extend.*

## Loading

![Loading screen](images/loading.png)

*The loading card with its steps under one progress bar.*

Each visit downloads the planner once, and each resort you choose then loads its data and its terrain; the app stores nothing on your device, and the Save file holds only your design.
The progress bar follows real progress (downloaded bytes, then the planner's steps) and only ever moves forward.
A failed download is retried automatically, the card says so when a download stops making progress, and a download that still fails shows the [crash screen](#when-something-goes-wrong).
A session reads the data published when it started, so a release reaches you with the next reload.

## Interface

![Interface overview](images/interface.jpg)

*A loaded resort with the sidebar on the left, the 3D terrain in the centre and a selected slope in the right panel.*

| Area | Purpose |
|---|---|
| **Sidebar (left)** | Search, build modes, Undo, resort data and resort summary; ▴ beside the title hides everything but the title and ▾ shows it again |
| **Map (centre)** | 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object's statistics, profile, warnings and actions; on a phone it sits at the bottom of the screen |

While the design is empty, a welcome card on the map names the first steps; it gives way to the loading progress as soon as a resort or design starts loading.

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Ribbons: 🔵 blue, 🔴 red, ⚫ black | The ribbon is as wide as the slope's computed width |
| **Lifts** | Purple 3D cable with pylons and station markers | The cable hangs as a true catenary between pylons |
| **Nodes** | White circles; purple for lift stations | Lift stations, ends of runs and junctions where at least three slope pieces meet |
| **Walk connections** | Thin dashed lines: dark green both ways, blue one way only | Walking or skating links between a lift station and another lift's station or a slope node around it, never between two slopes and never beside slopes that already lead there, and beyond a short distance only over gentle ground; a walk leads both ways, downhill only where its ends lie farther apart in height than the height noise or a ridge or hollow lies between them, apart from a short walk up between two real lifts' stations where nothing else joins them; the planner builds every walk itself, anew after every edit, so moving a node or building a lift updates them at once |
| **Proposals** | Dashed lines | Suggestions of 🤝 Connect and 🪄 Extend you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

## Choosing a resort

![Searching a resort](images/search.png)

*A search for Ischgl with its one match highlighted.*

Type a resort name into 🔍 and choose a match: **click** it, or press **Enter** for the highlighted one.
The search lists every named ski area in the Alps that has an operating lift or a confirmed downhill piste.

- The app loads exactly the chosen resort, and the map then flies to it, framed in the part of the screen the menu and the tool card leave free, on a phone as on a desktop. It loads its operating lifts (never children's lifts, material ropeways or railways) and its operating, confirmed downhill pistes, a novice piste shown blue and an expert piste black. A lift or slope that belongs to no ski area comes along only where it continues the resort's own network. A neighbouring resort loads only when you choose it too, and an object two chosen resorts share loads once.
- Search again to add more resorts, and connect them yourself or with 🤝 Connect.
- The terrain loads around the resorts, as separate patches where resorts lie far apart. The map shows only loaded terrain, with OpenTopoMap tiles draped over it, and nothing outside it.
- **More terrain:** an edge of the loaded terrain lights up green under the mouse; click it to load the next stretch beyond it, while the design is worked out again on the larger terrain. An edge at the end of the data does not light up. This is the only way to add terrain: a sketch, lift or lasso beyond the loaded terrain is refused.
- Real objects are as editable as the ones you draw; real slopes keep their mapped difficulty and real lifts their published capacity, as ✏️ Edit describes.

![The lit south edge of Ischgl's terrain](images/terrain-edge.jpg)

*The lit south edge of the terrain loaded with Ischgl, which a click extends to the south.*

## Resort summary

The sidebar's **📊 Resort summary** shows one connected resort at a time: a network in which you ride a lift up and ski back to it.
Two loaded resorts are two entries until slopes and lifts join them into one.

![The resort summary with its picker open](images/summary.png)

*Two loaded resorts, not yet joined, in the open picker above the figures of the larger one.*

- **Resort picker:** the pill at the top names the shown resort; click it for the list of every connected resort, largest first, each with its unconnected share, and click one to show it. A resort that joins several loaded resorts is named after all of them ("Serfaus Fiss Ladis + See"). The largest is shown until you choose another.
- **Figures:** counts of slopes and lifts, the elevation range, slope length and drop with the km per difficulty, and lift length and rise with the count per type.
- **Unconnected:** the slopes and lifts nearest this resort that lie outside every connected resort, as **Disconnected** (no way from a resort reaches them) and **Dead ends** (reached, but they lead back into none), each list shown only while it holds an object and collapsed until you click its title; clicking a name in it selects that slope or lift exactly as clicking it on the map does. The figures of all resorts add up to the whole design.

While the design holds no lift circuit, the summary shows the whole design without a picker.

## Building slopes

![Sketching a slope](images/slope-sketch.jpg)

*A sketch of points down an open flank, finished by a double-click.*

1. Click **⛷️ Slope**.
2. Click two or more points **along the line you want to ski**; until the next click a straight line runs from the last point to the mouse, and nothing is planned before the double-click; a sketch drawn bottom-up is turned around.
3. **Double-click** the last point.

The tool's card, with its **✖️ Close**, names the next click in bold: the first point, then more points and the closing double-click.
The sketch is a **guide, not a rail**: the planner routes a realistic descending run near your points that holds a skiable grade and avoids heavy cross-slope and earthwork.

![Finished slope](images/slope-finished.jpg)

*The finished slope, coloured by its terrain, named after a nearby place and carrying its warnings.*

**The difficulty is discovered, not chosen.** The planner tries blue, red and black and keeps the run that follows your sketch most closely, the easier one on a tie; its colour is then measured from the terrain it crosses, and ✏️ Edit sets another.
The class boundaries are learned from real Alpine runs and compared with the Austrian, German and Swiss piste norms.
If no difficulty fits, nothing is built and the panel names the least steep **steepest section** found and the cap it exceeds; a sketch too long to route is refused too.
Nothing steeper than the black limit is ever built: an edit that makes a slope steeper than both the black limit and what it was is refused, while a mapped run keeps its mapped line however steep.

**Width follows the terrain:** a slope is as wide as small earthworks allow, between the narrowest and the widest piste of its difficulty.

**Snapping:** a sketch end, a lift station or a dropped node close to an existing node becomes that node, and one close to a slope's line lands on that slope at a new node; real slope ends and lift stations that close are one node when a resort loads. Lifts that start or end at one node share it for routes and the network, while their stations stand apart, each a few metres into its own lift's line, so no two overlap; the map draws such a node larger, with a dot per station at its rim on its own lift's side.
A sketch whose two ends snap to the same node is refused, and so is one whose final line no longer descends within its difficulty.

**One run, one slope:** where a loaded resort's mapped run simply passes on into the next one, with no other slope and no lift station meeting there, the two are one slope with no node between them, however they are named; an unbroken chain of such runs is one slope that takes the name, difficulty and identity of its longest run and keeps every run it was loaded from, so a saved design finds each of them again in the data and a deleted one stays deleted. Such a node stays only where a walk from it gives two lifts the only way between them.

## Slope details

![Slope details panel](images/slope-details.jpg)

*A real black slope's panel with its metrics and steepness profile.*

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** / **Drop** | Horizontal distance and vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest stretch of the length the piste classification measures over, which sets the difficulty |
| **Difficulty** | As mapped or edited, or from the terrain |
| **Cross-slope** | Typical sideways tilt the piste is graded against |
| **Width** | Computed width |

A **profile** shows elevation coloured by steepness, and **📋 Segment details** lists each segment between the slope's nodes with its own measures, colour and warnings.

Crossing slopes connect both ways where they cross; lifts cross above everything without a connection.
**⚠️ Warnings** appear on the object itself, once the design has a lift you can ski back to:

- **Disconnected from the core area:** no resort network reaches it.
- **One-way trip:** a resort reaches it, but no way leads back into one.
- **Needs pushing: N m:** a skier who brakes to a usual cruising speed would stop on its flat or climbing stretches; N is the height the pushing makes up for. Only a sketched or edited slope carries it.
- **🚜 Heavy earthwork: up to X m vertical side cut over N m:** across a steep sidehill even its narrowest piste needs an unrealistically deep cut; X is the deepest cut and N the length affected. A sketched, edited or, over a short stretch, proposed slope can carry it; your sketch is built however much earthwork it needs.

| | |
|---|---|
| ![A slope that needs pushing](images/slope-needs-pushing.jpg) | ![A slope that needs heavy earthwork](images/slope-earthwork.jpg) |
| *A slope along a nearly level valley floor that needs pushing.* | *A slope across a steep sidehill that needs heavy earthwork.* |

### Actions

- **✏️ Edit:** set the name, and a slope's difficulty, or a gondola's, chairlift's or surface lift's capacity in persons per hour and with **Rides down** whether skiers also ride a lift down; **✔️ Apply** or Enter keeps the changes. A value you set stays set; a field you leave untouched always shows the object as it is now and stays worked out by the planner, and the panel shows which is which. A set or mapped difficulty holds through a node drag while the slope stays within that difficulty's steepness limit or gets no steeper; a set or published capacity holds until a station moves or the type changes, and a set riding down until the type changes. Where nothing is set, a gondola and an aerial tram ride both ways and a chairlift and a surface lift up only; a surface lift never rides down, so its **Rides down** box is shown but cannot be ticked. A capacity is a whole number from the least to the greatest capacity of the lift's type, learned from the capacities real lifts of the type publish: the field takes no number above the greatest, and one below the least is refused with its reason while the name is saved. An aerial tram's capacity follows from its length, its line speed and the time its cabins stand in the stations, or is the one a real tram publishes, so its edit has no capacity field.
- **🗑️ Delete:** remove it after you confirm.
- **🎯 Centre:** flies the map to the object so it fills the free part of the screen.
- **✖️ Close:** back to the map.

### Names

Real slopes and lifts keep their alpinfans names.
Every other slope and lift is named after the nearest real OpenStreetMap place (a lift after its top station, a slope after its start or end) and the noun Lift or Run, for example **Furgler Lift** or **Piz Tasna Run**, so a type or difficulty change never contradicts it.
No two generated names share a place, even inside a longer word, and none repeats a real name in its place.
An accepted proposal first shows a placeholder such as **New funny bear Lift**, which the planner replaces with its place name a moment later, and again after a load; a name you set with ✏️ Edit is never overwritten.
Where every place is taken, the placeholder stays until a place becomes free.

## Building lifts

![Lift type buttons](images/lift-types.png)

*The four lift type buttons below ⛷️ Slope.*

| Button | Type | Use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas |
| 💺 | **Chairlift** | The standard mountain lift |
| 🚡 | **Gondola** | Long or exposed lines; rides both ways unless ✏️ Edit sets otherwise |
| 🚠 | **Aerial tram** | Very long spans over rough terrain with few, tall pylons; rides both ways unless ✏️ Edit sets otherwise |

![Placing a lift](images/lift-place.jpg)

*A chairlift being placed, its first station clicked at the bottom of a slope.*

Choose a type and click both stations in any order; between the clicks a straight line runs from the first station to the mouse, and nothing is planned before the second click; the tool's card, with its **✖️ Close**, names the station to click next in bold, the lower one becomes the bottom station unless the two are level for the terrain, where the first clicked is the bottom, and the snap rule of building slopes applies.
A lift shorter than its type's minimum length, a fixed multiple of its minimum pylon spacing, is not built, and the panel says why; every other lift always gets its pylons.
The planner places the **pylons** where the terrain needs them and never farther apart than real lifts of the type space their towers, the layout of the least total pylon height, so two low pylons beat one tall one; the rope runs level out of each station to its exit and never climbs from there steeper than a fixed angle above the ground, rising over the cut the station's grading makes under it until it keeps the type's clearance below its carriers, which it then keeps everywhere. The planner hangs the **cable** as a catenary and estimates the **capacity** from its carriers, each carrying the persons of its type's carrier, or as many as a real lift publishes, rounded to a whole multiple of the planner's capacity step in persons per hour. A gondola's, chairlift's or surface lift's capacity, published, set or estimated, spaces its carriers along the line, so they carry exactly that capacity at its line speed; an aerial tram shuttles two cabins.
While a lift is selected, another type button changes its type and rebuilds pylons, cable and capacity, keeping the name, and the lift rides down as its new type does; the lift's panel says so.

## Lift details

![Lift details panel](images/lift-details.jpg)

*A new chairlift's panel with its metrics and its profile of terrain, cable and pylons.*

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal / inclined length** | Ground distance and cable distance |
| **Vertical rise** / **Inclination** | Elevation gain and average steepness |
| **Pylons** | Number of towers |
| **Ride time** | At the typical speed of its type |
| **Capacity** | Persons per hour, as published or edited, or estimated |
| **Carriers** | The persons each chair, cabin or hanger carries and how far apart they hang along the line, which carries exactly the capacity; an aerial tram's two cabins and the persons each holds |

A **profile** shows terrain, cable and pylons.
**ℹ️ Notes** compare the lift with real lifts of its type and are information only.
**⚠️ Warnings** mark values outside nearly all real lifts of the type, a pylon layout that misses the type's clearance or spacing, and the two connectivity warnings of slopes.
The actions are those of slopes.

## 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts and the terrain between them**; **double-click** closes the lasso.
3. A progress bar runs, and the proposals are there within Connect's fixed time limit.

Every resort with a station or slope end inside the lasso is joined, one proposal per pair, browsed and accepted like extensions below. A connection:

- **is skied both ways:** every new lift has its own slope back to its bottom, and further slopes carry you where no lift is needed, so you cross between the resorts both ways without riding a lift down; no proposed slope needs pushing;
- **uses the fewest lifts:** among those, it prefers a crossing on blue and red (black only as an extra slope), then the fewest stations left above where their slopes part, then the fewest tops on a rocky crest, then the least to build;
- **uses real ropeways:** a chairlift or a gondola, and an aerial tram only where neither fits, each at a typical capacity;
- **stays strictly inside the lasso**;
- **tops out where the slopes part:** a new top stands where its slopes split, and a new bottom where its slopes meet, so no lift climbs higher than the join needs;
- **shares stations** with a lift station close by;
- **opens varied slopes:** a blue or red slope down every other side of each new top where the terrain allows one.

Only where no chain of lifts with their own slopes fits inside the lasso, as where rock walls leave no slope, does the planner join the resorts by gondolas or aerial trams you also ride down, marked ⚠️ in the right panel.
The panel says so when the lasso holds fewer than two resorts or needs to be drawn wider.
In 🤝 Connect and 🪄 Extend alike, a lasso too large to plan, or with a point where the terrain holds no height, is refused.

### Examples

Each lasso is a box around a top station of each resort; the first picture shows the proposal, the second the design after ✅ Accept all.
Every connection here but the Zugspitze and Ehrwald joins by blue and red slopes that skiers cross both ways; only the Zugspitze and Ehrwald, where rock walls leave no slope, joins by lifts skiers also ride down.

![Ischgl and Scuol: the proposal](images/connect-ischgl-scuol-proposals.jpg)

![Ischgl and Scuol joined](images/connect-ischgl-scuol.jpg)

*Ischgl and Scuol joined by gondolas, each with its own slope.*

![Ski Arlberg and Kappl: the proposal](images/connect-arlberg-kappl-proposals.jpg)

![Ski Arlberg and Kappl joined](images/connect-arlberg-kappl.jpg)

*Ski Arlberg and Kappl joined over the Rossfallscharte saddle.*

![See and Serfaus Fiss Ladis: the proposal](images/connect-see-serfaus-proposals.jpg)

![See and Serfaus Fiss Ladis joined](images/connect-see-serfaus.jpg)

*See and Serfaus Fiss Ladis joined by a gondola and a blue run below the Furgler.*

![The Zugspitze and Ehrwald: the proposal](images/connect-zugspitze-ehrwald-proposals.jpg)

![The Zugspitze and Ehrwald joined](images/connect-zugspitze-ehrwald.jpg)

*The Zugspitze and Ehrwald, where rock walls leave no slope, joined by lifts you also ride down.*

## 🪄 Extending the resort

![Drawing the extension lasso](images/extend-lasso.jpg)

*A lasso along the ridges of the Fimbatal, closed by a double-click.*

1. Click **🪄 Extend**.
2. **Click around the terrain** to open up; **double-click** closes the lasso.
3. A progress bar runs stage by stage, and a valley the size of the Fimbatal is planned within Extend's fixed time limit; meanwhile you can move the map.

![Extension proposals](images/extend-fimbatal-proposals.jpg)

*The dashed proposals of the Fimbatal lasso, the first one listed in the right panel.*

Proposals appear **dashed**, best first: each is a lift with its own slope and further slopes from its top, the systems that open the most new terrain for their lift length first, as many lifts as real resorts hold on that much terrain.
A proposed lift, of 🪄 Extend or 🤝 Connect, is a straight line between its stations without pylons; its pylons are laid out when you accept it, as for a lift you place.
Browse them with **◀ ▶**; if nothing fits, the panel says **No valid extension in this area**.
- **✅ Accept** turns the current proposal into normal slopes and lifts, and **✅ Accept all** takes every proposal.
- **✖️ Discard** drops the current proposal and those built on it; **🗑️ Discard all** asks you to confirm first.

Every proposal keeps the guarantees of a connection (its own slope for every lift, real ropeway types, strictly inside the lasso) and also:

- **climbs like real lifts:** no top behind a summit, no dip on the way up and no lift closer beside another than real lifts stand;
- **leads somewhere:** every top offers a second way on besides its own slope;
- **is reached without black:** every new top is reached from the resort on lifts and blue and red slopes;
- **joins the slopes beside it:** a station close to a slope stands on it, or a short connecting slope joins them;
- **keeps one piste per slope:** slopes that would run side by side become one piste that splits where they part;
- **stands where real stations stand:** never on ground steeper, higher above it or rockier than at any real station, the commonest sites first;
- **keeps every resort connected:** it grows every resort the lasso touches, cuts no connection and never joins two resorts, which is 🤝 Connect's job;
- **follows the mix of real lifts:** an aerial tram only where no chairlift or gondola fits, and a type above its real share ranks lower.

Capacity never decides which proposals appear.
A proposal that uses another's stations, or reaches the resort only through it, can be accepted only after it.
Proposals stay until you accept or discard them or draw a new lasso, which asks to confirm first; an edit that touches where a proposal attaches asks whether to discard that proposal and those built on it.
An accept that joins a node another proposal attaches to into a node of its own slopes leaves that proposal attached to the joined node, and closes it, with those built on it, only where the accept removed the node it attaches to.
↩️ Undo brings back the proposals open before the step it undoes, and an accepted extension is one undo step.

### Examples

![Flumserberg: the proposals](images/extend-flumserberg-proposals.jpg)

![Flumserberg extended onto the Spitzmeilen plateau](images/extend-flumserberg.jpg)

*Flumserberg's proposals over the Spitzmeilen plateau, and the design after accepting them all.*

## 🔗 Editing nodes

![Node editor](images/node-editor.jpg)

*The node editor showing every node, with a lift's top station selected.*

Click **🔗 Node editor** to show every node; click or tap a node to select or deselect it. **✖️ Close**, the tool's button again or another tool's button leaves it.

- **Move:** drag a node with the left mouse button, or a selected node with one finger. Every lift ending there is rebuilt and every slope through it re-routed at its difficulty, a harder one only where its own no longer reaches. A slope that can no longer descend to the new place stays as it was and detaches; objects joined only by a walk stay put. A drop near another node or slope snaps there by the snap rule, and is refused when nothing at the dragged node can follow it.
- **🔗 Merge:** select several nodes to collapse them to their median position; refused where a slope cannot descend there, where the nodes lie farther apart than the longest real walk, where it would turn a path into a loop or join a lift's two stations.
- **🗑️ Delete node(s):** after you confirm, an interior node of a slope fuses its two parts and an end node trims that end; lift stations, shared junctions and single-segment paths are deleted with their lift or slope instead.
- **✂️ Cut:** select two neighbouring nodes to remove the segment between them, after you confirm.
- **Add a node:** with no node selected, click a slope to add a node there.

## 🧭 Route planner

![Route planner](images/route-planner.jpg)

*A route across two joined resorts, drawn as a wide cyan line and listed leg by leg.*

1. Click **🧭 Route planner**.
2. Click a **start node** and a different **end node**; between the clicks a straight line runs from the start to the mouse, and nothing is planned before the end is clicked.
3. The best routes appear for each **maximum difficulty** (🔵 🔴 ⚫), browsed with **◀ ▶**:

| Criterion | Colour | Picks the route with |
|---|---|---|
| **Fewest lifts** | Cyan | the fewest lift rides, then the least distance |
| **Shortest slope** | Gold | the least distance, never riding a lift down where it could ski, then the gentlest descent |

A metre walked weighs more than a metre skied, uphill more than downhill, so a route walks only where skiing round is longer by that weight.

"Max red" uses only blue and red slopes, and a route never leaves a slope to rejoin it farther down.
The panel lists the route leg by leg: lifts by type and name, a ride down as **(down)**, and slopes by name and colour; walks are the planner's own links between them and are never listed.
When no route exists, the panel says why.

## 🏂 Ski as a guest

1. Click **🏂 Ski**.
2. Click a **node** to start skiing there, standing still and facing down the first slope that leaves it.
3. Ski anywhere on the loaded terrain, on and off the slopes, and board a lift by choice near one of its stations.

| Control | Keyboard | Touch screen |
|---|---|---|
| Turn left or right | **A** and **D**, or **←** and **→** | **◀** and **▶** |
| Push off with one stroke per press, or hold to tuck for speed downhill | **W** or **↑** | **▲** |
| Brake to a stop in a wedge | **S** or **↓** | **▼** |
| Look around the skier | Drag the map with the mouse | Drag the map with a finger |
| Zoom the view in and out | The mouse wheel or a trackpad scroll | Pinch with two fingers |
| Board a lift | Its number key **1** to **9** | Its button |
| Simulation speed | The speed slider on the map, at **×1** for real time when the run starts: its stops are its only speeds, evenly spaced with nothing between them, its label shows the one set, and the slowest is **×0**, which pauses the skier and every lift while you still look around; the keys steer the skier while the slider has the focus | The same slider |

The touch buttons sit like a keyboard's arrow keys: **▲** on top, and **◀**, **▼** and **▶** in a row below it.

**Skiing**

- The skier keeps the heading you give it; left and right turn it on the spot when standing and in a wider carve the faster it runs.
- It speeds up downhill and slows uphill, where it stops rather than climbs.
- Each press of forward is one skating stroke that pushes it along level ground or out of a hollow; holding forward tucks for speed downhill, up to the tucked top speed of a typical slope of its difficulty, lower on a blue slope than on a red or black one.
- Backward brakes to a stop in a wedge, even on the steepest slope.
- Dragging the map looks around the skier without turning it, and the wheel zooms, also while waiting in a station and while riding a lift.

**Riding lifts**

- Near a station, numbered buttons list up to nine lifts to board there, closest first, each with its name, its direction (↑ or ↓) and its distance to that lift's own station, which may stand a little along its line from a node it shares with other lifts.
- Every lift goes up from its bottom station, and a lift that rides down, as ✏️ Edit sets it or else as its type does, also goes down from its top station.
- A button or its number key boards the lift: the skier waits for its chair, cabin or T-bar, rides to the other station and stands there ready to ski on; for a gondola or an aerial tram it takes off its skis and holds them upright beside it while it waits in the station and rides in the cabin, and puts them on again at the other station, and on a chairlift or a surface lift it keeps them on.

**The scene**

- The map becomes a snow scene: pistes at their real width with coloured edge poles and name plates, and every lift with its towers, stations and moving carriers; an aerial tram stands on steel lattice towers whose legs splay wide towards their foot, under a girder carrying its track ropes on their saddles, and every other lift on round steel columns; an aerial tram's station is an open hall whose roof overhangs its open front and rises towards its exit, carried on steel columns that stand on the snow, its floor as at every other station, its track ropes running in level over their saddles to their anchors on its back wall, and its large cabin docks there on the snow, where the skier waits just behind it.
- Only the scene draws the landscape OpenStreetMap maps on the loaded terrain, its forests and lakes, which it downloads each time you enter it, as the map's base map already shows forests, lakes and roads; the scene draws no buildings and no roads: conifers stand on the mapped forest around the skier, a few on each patch of it at the same places every time and never on a piste, a station platform or a lake, nor in a lift's lane, the strip along its line as wide as its carriers plus its type's clearance either side, so no chair, cabin or rope ever passes through a crown, and farther out the forest shows as a dark tint on the snow; lakes lie as flat sheets of winter ice; leaving the mode removes all of it.
- Each chairlift and gondola station carries its lift's name in black letters on both sides of its hood, and each aerial tram station on both sides and its back, in letters as tall on a hall as on a hood and of one size on all of a station's walls; a surface lift's bull wheel carries none.
- Where slopes part, a signpost stands in the fork between them where their pistes have parted, however far below the junction that is, at the pistes' edges and never on any run; every fork has one, and where its pistes never part or the snow between them is another piste's, it stands at the nearest place beside the pistes next to the junction that lies on no piste and in no station: its left boards point left and its right boards right, both sides from the same top row down; each side's top board names the run it branches onto, in that run's colour, and the boards below it list the nearest lifts that run leads to, never back through the junction, up to as many as a side's boards hold, or the side's other runs where it leads to no lift.
- Pistes and stations sit on ground graded as built; the grading is only drawn and never changes the design.
- A final smoothing pass over all groomed pistes together removes the bumps and holes where many slopes meet, and signposts and piste markers stand on that smoothed snow; the markers stand at the outer edges of the groomed area only, so where pistes merge or run side by side no marker stands inside the merged piste; a signpost shows once the terrain under it is drawn and always stands on the snow as drawn, its boards clear of it.
- The panel names the slope you are on, off-piste, or the lift you ride and its direction.
- The camera follows behind the skier, and behind its carrier on a lift; where a station stands between it and the skier, it comes nearer the skier rather than rising over the station, so the first view after a start at a station shows the skier and the horizon.
- Every tower stands on the snow as drawn, and holds its rope as the rope bends over it: from below where the rope bends down over it, from above, as a compression tower, where it bends up over a hollow, and both ways where it runs straight on.

**Starting again and leaving**

- Click another node to start again there; an undo or a load ends the run.
- Names the planner gives new lifts and slopes appear as soon as they arrive.
- **✖️ Close**, 🏂 Ski again or another tool leaves the mode and shows the map where the skier was last.
- The ski simulator is a guest view and never changes the design.

## Sidebar controls

| Control | Action |
|---|---|
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚠 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node editor** | Move, merge, delete, cut and add nodes |
| 🧭 **Route planner** | Find routes between two nodes |
| 🏂 **Ski** | Ski the resort as a guest |
| 🤝 **Connect** | Join resorts inside a lasso |
| 🪄 **Extend** | Get proposals inside a lasso |
| 🔍 **Search** | Load a resort |
| ↩️ **Undo** | Reverse the last change |
| 💾 **Save** | Download your design as a JSON file |
| 📂 **Load** | Open a saved design, replacing the current one after you confirm |

The active mode is highlighted, and clicking it again leaves it.
A loaded design reloads its resorts and terrain and re-matches every real object by the line it was loaded with, so edits keep their identity across data releases.
There is no autosave and no shareable link: save before you close the page.

## When something goes wrong

![Crash screen](images/crash.png)

*The crash screen naming what failed, with its Reload button.*

When the planner cannot do what you asked, nothing changes and the right panel says why.
Only inconsistent data, a download that fails for good, a design file that does not match the format, a page framed by another page or an internal error stops the app with a **full-screen message** and a **Reload** button; your saved file is untouched.
Gaps in the real map data are no errors and show as object warnings.

## Mouse and keyboard

| Action | Input |
|---|---|
| Pan / rotate and tilt / zoom | Drag / right-drag / mouse wheel |
| Sketch a slope | Clicks in ⛷️ mode, double-click finishes |
| Place a lift | Two clicks in a lift mode |
| Draw a lasso | Clicks in 🤝 or 🪄 mode, double-click closes |
| Select | Click an object, or a node in 🔗 mode |
| Move a node | Drag it in 🔗 mode; on a touch screen select it first |
| Load more terrain | Click an edge of the loaded terrain |
