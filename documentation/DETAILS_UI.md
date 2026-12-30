# 🎮 User Guide: Ski Resort Designer v2

Plan ski resorts on real Alpine terrain with an interactive 3D map, then ski them as a guest.
The quick start is in the [README](../README.md), the mathematics in [ALGORITHM.md](ALGORITHM.md).

![Ischgl extended into the Fimbatal by 🪄 Extend](images/extend-fimbatal.jpg)

*🗺️ **Plan:** Ischgl extended over the Fimbatal by 🪄 Extend.*

![Skiing down to the Seebenalp lakes in Flumserberg](images/ski-hero.jpg)

*🏂 **Ski:** a guest on the Seebenpiste in Flumserberg, above the Seebenalp lakes and the Seeben chairlift.*

## Getting started

### Loading

![Loading screen](images/loading.png)

*The loading card with its steps under one progress bar.*

Each visit downloads the planner once, and each resort you choose downloads its data and terrain.
After every change the browser keeps your design, exactly as its Save file holds it, and every start restores it, so a reload or a crash loses nothing; with no design kept, the app starts empty.
The progress bar follows real progress and only moves forward; a failed download is retried, the card says when a download stalls, and one that still fails shows the [crash screen](#when-something-goes-wrong).

### Interface

![Interface overview](images/interface.jpg)

*A loaded resort with the menu on the left, the 3D terrain in the centre and a selected slope in the right panel.*

| Area | Purpose |
|---|---|
| **Menu (left)** | Search, tools, Undo, resort data and resort summary; ▴ beside the title folds it to the title, ▾ opens it again |
| **Map (centre)** | The 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object or the open tool; on a phone it sits at the bottom of the screen, and in the 3D view of 🏂 Ski at the top under the menu |

While the design is empty, a welcome card names the first steps.
Drag pans the map, right-drag rotates and tilts it, the wheel zooms, and a click selects an object.
A button is greyed out exactly while it cannot act, such as ↩️ Undo with nothing to undo or 🤝 Connect with one resort loaded, and comes back the moment it can.
Hovering a button with a mouse shows in a few words what it does, and while it is greyed out why, such as "Nothing to undo" or "Waiting for the planner"; a touch screen never pops these hints up.

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Ribbons: 🔵 blue, 🔴 red, ⚫ black | As wide as the slope's computed width |
| **Lifts** | Purple cable with pylons and station markers | The cable hangs as a catenary between the pylons |
| **Nodes** | White circles; purple for lift stations | Lift stations, ends of runs and junctions where at least three slope pieces meet |
| **Walks** | Thin dashed lines: dark green both ways, blue one way only | Short links the planner builds after every edit from a lift station to a nearby node where no slope leads, downhill only where the way back climbs |
| **Proposals** | Dashed lines | Suggestions of 🤝 Connect and 🪄 Extend you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

### Choosing a resort

![Searching a resort](images/search.png)

*A search for Ischgl with its one match highlighted.*

Type a resort name into 🔍 and choose a match with a click, or press **Enter** for the highlighted one; the search lists every named ski area in the Alps with an operating lift or a confirmed downhill piste.

- The app loads exactly that resort and flies the map to it: its operating lifts, never children's lifts, material ropeways or railways, and its operating, confirmed downhill pistes, novice shown blue and expert black. A piste mapped twice loads once, and an object two chosen resorts share loads once.
- Search again to add more resorts, and connect them yourself or with 🤝 Connect.
- The terrain loads around the resorts, in separate patches where they lie far apart; the map shows only loaded terrain, OpenTopoMap draped over it, and nothing outside it.
- **More terrain:** an edge of the loaded terrain lights up green under the mouse; a click loads the next stretch beyond it. This is the only way to add terrain: a sketch, lift or 🪄 Extend lasso beyond it is refused, and a 🤝 Connect lasso plans on the terrain inside it.
- Real objects are as editable as drawn ones.

![The lit south edge of Ischgl's terrain](images/terrain-edge.jpg)

*The lit south edge of the terrain loaded with Ischgl, which a click extends to the south.*

### Resort summary

![The resort summary with its picker open](images/summary.png)

*Two loaded resorts, not yet joined, in the open picker above the figures of the larger one.*

The menu's **📊 Resort summary** shows one connected resort at a time, a network in which you ride a lift up and ski back to it, so two loaded resorts are two entries until slopes and lifts join them.

- **Resort picker:** the pill at the top names the shown resort, the largest until you choose another; click it for every connected resort, largest first, each with its unconnected share. A resort joining several loaded ones is named after all of them ("Serfaus Fiss Ladis + See").
- **Figures:** the counts of slopes and lifts with their lengths, the elevation range, the km per difficulty and the count per lift type.
- **Unconnected:** the slopes and lifts nearest this resort outside every connected resort, one ⚠️ line for each kind there is, **Disconnected** (no resort reaches them) and **Dead ends** (reached, but leading back into none), each with their counts and lengths; a click on the line opens the list of their names, and a name selects its object.

While the design holds no lift circuit, the summary shows the whole design without a picker.

## 🗺️ Planning

### Building slopes

![Sketching a slope](images/slope-sketch.jpg)

*A sketch down an open flank of the empty Fimbatal, its last point still to come.*

1. Click **⛷️ Slope**.
2. Click two or more points **along the line you want to ski**; a straight line runs from the last point to the mouse, and nothing is planned before the double-click. A sketch drawn bottom-up is turned around.
3. **Double-click** the last point.

The tool's card, with its **✖️ Close**, names the next click in bold.
From the double-click the new slope stands at once along its sketch, until the planner has built it or the right panel names why it is refused; building never waits on a loading screen.
You can place, retype, drag nodes, edit, delete, accept and discard as fast as you click, and no edit waits for another: each stands in at once while the planner builds them one after another, a dragged node where you dropped it with its slopes running straight to it and its lifts as straight lines, a deleted object gone, and an edit whose outcome only the planner knows, such as a new name or a merge, with the design as it stands until it is built.
An edit the planner refuses names its reason in the right panel once its turn comes and leaves the design unchanged, and one whose node, object or proposal an earlier edit took away is refused.
Leaving 🤝 Connect or 🪄 Extend takes their open proposals off the map at once, and ↩️ Undo is offered once every edit you queued is built, then undoes the last change at once.
The search, 📂 Load, 💾 Save, 🗑️ Clear, the route planner and 🏂 Ski read the built design, so they are greyed out until every edit you queued is built.
The sketch is a **guide, not a rail**: the planner routes a realistic descending run near your points that holds a skiable grade and avoids heavy cross-slope and earthwork.

![Finished slope](images/slope-finished.jpg)

*The finished slope, coloured by its terrain and named after a nearby place.*

- **The difficulty is discovered, not chosen.** The planner tries blue, red and black and keeps the run that follows your sketch most closely, the easier one on a tie; its colour is then measured from the terrain it crosses, and ✏️ Edit sets another. If no difficulty fits, nothing is built and the panel names the least steep **steepest section** found and the limit it exceeds; a sketch too long to route is refused too. Nothing steeper than the black limit is ever built, while a mapped run keeps its mapped line however steep.
- **The width follows the terrain,** as wide as small earthworks allow within its difficulty's range.
- **Snapping:** a sketch end, lift station or dropped node near an existing node becomes that node, and one near a slope's line joins that slope at a new node; a sketch whose two ends snap to the same node is refused. Lifts sharing a node stand wall to wall beside it, and the map draws such a node larger, with a dot per station.
- **Slopes that meet share a node,** where they cross or touch and once along each stretch where they pass within the snap distance, so a skier switches between them both ways; lifts cross above everything.
- **One run, one slope:** mapped runs that pass into each other with nothing else meeting there load as one slope, named after the longest.

### Slope details

![Slope details panel](images/slope-details.jpg)

*A real black slope's panel with its metrics and steepness profile.*

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** / **Drop** | Horizontal distance and vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest stretch of the length the piste classification measures over, which sets the difficulty |
| **Cross-slope** | Typical sideways tilt the piste is graded against |
| **Width** | Computed width |
| **Tunnel** | Shown when a ski tunnel is part of the run: its length in metres through the rock |

A **profile** shows elevation coloured by steepness, and **📋 Segment details** lists each segment between the slope's nodes with its own measures, colour and warnings.
A mapped run that would climb over a ridge higher than a gliding skier carries runs through a **ski tunnel**, such as Sölden's between its two glaciers, straight between its portals and with no earthwork.

**⚠️ Warnings** appear on the object itself once the design has a lift you can ski back to:

- **Disconnected from the core area:** no resort network reaches it.
- **One-way trip:** a resort reaches it, but no way leads back into one.
- **Needs pushing: N m:** a skier who brakes to a usual cruising speed would stop on its flat or climbing stretches; N is the height the pushing makes up for. Only a sketched or edited slope carries it.
- **🚜 Heavy earthwork: up to X m vertical side cut over N m:** across a steep sidehill even its narrowest piste needs an unrealistically deep cut; X is the deepest cut and N the length affected. Your sketch is built however much earthwork it needs.

| | |
|---|---|
| ![A slope that needs pushing](images/slope-needs-pushing.jpg) | ![A slope that needs heavy earthwork](images/slope-earthwork.jpg) |
| *A slope along the nearly level floor of the Fimbatal, which needs pushing.* | *A slope across a steep flank of the Fimbatal, which needs heavy earthwork.* |

### Editing slopes and lifts

- **✏️ Edit** sets, kept by **✔️ Apply** or Enter:
  - the name;
  - a slope's difficulty, which, like a mapped one, holds through a node drag while the slope stays within that difficulty's steepness limit or gets no steeper;
  - a gondola's, chairlift's or surface lift's **capacity** in persons per hour, in whole capacity steps within its type's design range, lower for surface lifts; another number is refused with its reason, and a set or published capacity holds until a station moves or the type changes. An aerial tram's capacity follows from its length, line speed and cabin wait, so it has none to set;
  - a chairlift's **Seats per chair**, one of the chair sizes chairlifts are built with, or a surface lift's **Persons per bar**, one on a J-bar or two on a T-bar, holding until the type changes; while a type change of the lift waits for the planner the choice is greyed out, and a pressed type button drops the choice of an open edit, as it offers the old type's sizes;
  - **Rides down**, a switch on every lift type, holding until the type changes: a lift you place rides up only, and a loaded real lift, or one 🤝 Connect or 🪄 Extend builds, rides down only where no blue or red way leads from its top back to its bottom.

  A value you set stays set; an untouched field stays worked out by the planner. A slope is always skied downhill only.
- **🗑️ Delete** removes the object after you confirm.
- **🎯 Centre** flies the map to the object so it fills the free part of the screen.
- **✖️ Close** returns to the map.

Real slopes and lifts keep their alpinfans names.
Every other one is named after the nearest OpenStreetMap place and the noun Lift or Run, such as **Furgler Lift** or **Piz Tasna Run**; no two generated names share a place.
An accepted proposal first shows a placeholder such as **New funny bear Lift**, replaced by its place name a moment later; a name set with ✏️ Edit is never overwritten.

### Building lifts

![Lift type buttons](images/lift-types.png)

*The four lift type buttons beside ⛷️ Slope.*

| Button | Type | Use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas |
| 💺 | **Chairlift** | The standard mountain lift |
| 🚡 | **Gondola** | Long or exposed lines |
| 🚠 | **Aerial tram** | Very long spans over rough terrain with few, tall pylons |

![Placing a lift](images/lift-place.jpg)

*A chairlift being placed, its first station clicked at the bottom of the new slope and its straight line running to the mouse.*

Choose a type and click both stations in any order; a straight line runs from the first station to the mouse, nothing is planned before the second click, and the tool's card names the next station.
The lower station becomes the bottom, and slopes' snapping applies.
A lift shorter than its type's minimum length is refused with the reason; every other lift gets its pylons.
The planner places the **pylons** in the layout of least total pylon height with no span longer than the type's longest, and hangs the **cable** as a catenary that keeps its type's clearance above the ground.
Where two lift lines cross, the lift whose rope runs higher there carries its chairs, cabins or hangers over the other's rope and carriers by its type's clearance, with none of its pylons in the other's lane; where its tallest pylons cannot reach that, it passes as high over the other as they allow.
A gondola, chairlift or surface lift starts at its published **capacity**, rounded to a whole step within its type's design range, else at the middle of that range, and its capacity spaces its carriers; an aerial tram shuttles two cabins.
While a lift is selected, another type button changes its type and rebuilds it, keeping the name; the panel says that it then rides up only.

### Lift details

![Lift details panel](images/lift-details.jpg)

*The new chairlift's panel with its metrics and its profile of terrain, cable and pylons.*

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal / inclined length** | Ground distance and cable distance |
| **Vertical rise** / **Inclination** | Elevation gain and average steepness |
| **Pylons** | Number of towers |
| **Ride time** | The rope's length at its type's line speed |
| **Line speed** | Its type's line speed, the one speed of its ride time, of its carriers in 🏂 Ski and of its capacity |
| **Capacity** | Persons per hour |
| **Carriers** | Each chair's, cabin's or hanger's persons and how far apart they run along the rope, exactly as in 🏂 Ski, or an aerial tram's two cabins. A chairlift seats its published seats rounded to a chair size, a real surface lift tows by its mapped type, one person on a J-bar and two on a T-bar, until ✏️ Edit sets them |
| **Direction** | ⬆️ **Up only**, or ⬆️⬇️ **Up and down** where it rides down |

A **profile** shows terrain, cable and pylons.
**ℹ️ Notes** compare the lift with real lifts of its type and are information only; **⚠️ Warnings** mark values outside nearly all real lifts of the type, a pylon layout that misses the type's clearance or spacing, and the two connectivity warnings of slopes.
The actions are those of slopes.

### 🔗 Editing nodes

![Node editor](images/node-editor.jpg)

*The node editor showing every node, with the new chairlift's top station selected.*

Click **🔗 Node editor** to show every node; click or tap a node to select or deselect it.

- **Move:** drag a node with the left mouse button, or a selected node with one finger. Every lift ending there is rebuilt and every slope through it re-routed at its difficulty, a harder one only where its own no longer reaches; a slope that can no longer descend to the new place stays as it was and detaches. A drop near another node or slope snaps there.
- **🔗 Merge:** select several nodes to collapse them to their median position; refused where a slope cannot descend there, the nodes lie too far apart, or it would make a loop, and greyed out for a lift's two stations, which never become one.
- **🗑️ Delete node(s):** after you confirm, an interior node of a slope fuses its two parts and an end node trims that end; lift stations, shared junctions and single-segment paths are deleted with their lift or slope instead.
- **✂️ Cut:** select two neighbouring nodes to remove the segment between them, after you confirm.
- **Add a node:** with no node selected, click a slope to add a node there.

Merge, Delete node(s) and Cut take their nodes out of the selection at once, so you select the next nodes while the planner works.

### 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts and the terrain between them**; **double-click** closes the lasso.
3. A progress bar runs, and the proposals are there within Connect's fixed time limit.

Every resort with a station or slope end inside the lasso is joined, one proposal per pair, browsed and accepted as extensions are below. A connection:

- **is skied both ways:** every new lift has its own slope back to its bottom and further slopes carry you where no lift is needed, so you never ride a lift down; no proposed slope needs pushing;
- **uses the fewest lifts:** among those, it prefers a crossing on blue and red, black only as an extra slope, then the least to build;
- **uses real ropeways:** a chairlift or a gondola, and an aerial tram only where neither fits;
- **stands inside the lasso:** every new station and slope lies inside it, while a lift's straight line between two stations may cross outside it, as across the gap of a C-shaped lasso;
- **tops out where the slopes part,** so no lift climbs higher than needed, **shares stations** with a lift station close by, and **opens varied slopes,** a blue or red slope down every other side of each new top where the terrain allows one.

Only where no chain of lifts with their own slopes fits inside the lasso, as where rock walls leave no slope, does the planner join the resorts by gondolas or aerial trams you also ride down, marked ⚠️ in the right panel.
The panel says so when the lasso holds fewer than two resorts, or is too small for even such a gondola.

Each example lasso is a box around a top station of each resort; the first picture shows the proposal, the second the design once it is accepted.
Every connection but the Zugspitze and Ehrwald joins by blue and red slopes skiers cross both ways.

![Ischgl and Scuol: the proposal](images/connect-ischgl-scuol-proposals.jpg)

![Ischgl and Scuol joined](images/connect-ischgl-scuol.jpg)

*Ischgl and Scuol joined by gondolas, each with its own slope.*

![Ski Arlberg and Kappl: the proposal](images/connect-arlberg-kappl-proposals.jpg)

![Ski Arlberg and Kappl joined](images/connect-arlberg-kappl.jpg)

*Ski Arlberg and Kappl joined over the Rossfallscharte saddle.*

![See and Serfaus Fiss Ladis: the proposal](images/connect-see-serfaus-proposals.jpg)

![See and Serfaus Fiss Ladis joined](images/connect-see-serfaus.jpg)

*See and Serfaus Fiss Ladis joined below the Furgler by a chairlift and a gondola with their blue and red runs.*

![The Zugspitze and Ehrwald: the proposal](images/connect-zugspitze-ehrwald-proposals.jpg)

![The Zugspitze and Ehrwald joined](images/connect-zugspitze-ehrwald.jpg)

*The Zugspitze and Ehrwald, where rock walls leave no slope, joined by lifts you also ride down.*

### 🪄 Extending a resort

![Drawing the extension lasso](images/extend-lasso.jpg)

*A lasso along the ridges of the Fimbatal, closed by a double-click.*

1. Click **🪄 Extend**.
2. **Click around the terrain** to open up; **double-click** closes the lasso.
3. A progress bar runs stage by stage, and a valley the size of the Fimbatal is planned within Extend's fixed time limit; meanwhile you can move the map.

![Extension proposals](images/extend-fimbatal-proposals.jpg)

*The dashed proposals of the Fimbatal lasso, the first one shown in the right panel.*

Proposals appear **dashed**, those opening the most new terrain for their lift length first, each a lift with its own slope and further slopes from its top, as many lifts as real resorts hold on that much terrain.
A proposed lift is a straight line between its stations; its pylons are laid out when you accept it.
The panel shows one proposal at a time, browsed with **◀ ▶**; if nothing fits, it says **No valid extension in this area**, and a lasso too large to plan, or with a point where the terrain holds no height, is refused.

- **🎯 Centre** flies the map to the shown proposal so all its slopes and lifts fill the free part of the screen, exactly as it does for a slope or lift, so a proposal lost among many is found again.
- **✅ Accept** turns the shown proposal, with the proposals it builds on, into normal slopes and lifts; any proposal can be accepted first.
- **🗑️ Discard** drops the shown proposal and those built on it, without asking.
- **✖️ Close**, the tool's button again or another tool's button leaves the tool and discards every proposal still open, without asking; no undo brings them back.

Every proposal keeps the guarantees of a connection, stays inside the lasso with its lift lines too, and also:

- **climbs like real lifts:** no top behind a summit, no dip on the way up and no lift closer beside another than real lifts stand;
- **leads somewhere:** every top offers a second way on besides its own slope, and is reached from the resort on lifts and blue and red slopes;
- **joins the slopes beside it,** and slopes that would run side by side become one piste that splits where they part;
- **stands where real stations stand,** the commonest sites first;
- **keeps every resort connected:** it cuts no connection and never joins two resorts, which is 🤝 Connect's job;
- **follows the mix of real lifts:** a type above its real share ranks lower, and capacity never decides which proposals appear.

A proposal that uses another's stations, or reaches the resort only through it, builds on it: accepting it accepts that one with it, and discarding that one discards it too.
Proposals stay until you accept or discard them, draw a new lasso or leave the tool; an edit that touches where a proposal attaches discards it, without asking.
While the tool is open, ↩️ Undo brings back the proposals open before the step it undoes, and an accept is one undo step with every proposal accepted with it.

![Flumserberg: the proposals](images/extend-flumserberg-proposals.jpg)

![Flumserberg extended onto the Spitzmeilen plateau](images/extend-flumserberg.jpg)

*Flumserberg's proposals over the Spitzmeilen plateau, and the design after accepting them all.*

### 🧭 Route planner

![Route planner](images/route-planner.jpg)

*A route across two joined resorts, drawn as a wide cyan line and listed leg by leg.*

1. Click **🧭 Route planner**.
2. Click a **start node** and a different **end node**; a straight line runs from the start to the mouse, and nothing is planned before the end click.
3. The best routes appear for each **maximum difficulty** (🔵 🔴 ⚫), browsed with **◀ ▶**:

| Criterion | Colour | Picks the route with |
|---|---|---|
| **Fewest lifts** | Cyan | the fewest lift rides, then the least distance |
| **Shortest slope** | Gold | the least distance, never riding a lift down where it could ski, then the gentlest descent |

"Max red" uses only blue and red slopes; a route skis every slope downhill only, never leaves a slope to rejoin it farther down, and rides a lift down only where it rides down.
A metre walked weighs more than a metre skied, uphill more than downhill, so a route walks only where skiing round is longer by that weight.
The panel lists the route leg by leg: lifts by type and name, a ride down as **(down)**, and slopes by name and colour; walks are never listed. When no route exists, the panel says why.

## 🏂 Skiing

![Skiing the Fimbatal extension](images/ski-fimbatal.jpg)

*Skiing the design 🪄 Extend built in the Fimbatal, from the top of one of its new lifts.*

### Starting

1. Click **🏂 Ski**.
2. Click a **node**: the guest starts there, standing and facing down the first slope that leaves it. A loading card with a real progress bar covers the start while the scene's terrain, forests, lakes, signposts and models load; until all of it is loaded, the guest and every lift stand still and the controls steer nothing.
3. Ski anywhere on the loaded terrain, on and off the slopes, and board a lift by choice near one of its stations.

Click another node to start again there.
Leaving the mode, by **✖️ Close**, its button again, another tool or any other action such as a search, a load or an undo, shows the map where the guest was last; the guest view never changes the design.

### Controls

| Control | Keyboard | Touch screen |
|---|---|---|
| Turn left or right | **A** and **D**, or **←** and **→** | **◀** and **▶** |
| Push off with one press, or hold to tuck | **W** or **↑** | **▲** |
| Brake to a stop in a wedge | **S** or **↓** | **▼** |
| Look around the guest | Drag the map with the mouse | Drag the map with a finger |
| Zoom the view in and out | The wheel or a trackpad scroll | Pinch with two fingers |
| Fly over the map, and land again | The **space bar** twice, or the **Fly** switch | The **Fly** switch |
| Board a lift or pass through a tunnel | Its number key **1** to **9** | Its button |
| Simulation speed one stop down or up | **−** and **+** (or **=**, + unshifted), or the speed slider | The speed slider |

The keys steer the guest at all times in the 3D view, even while the speed slider or the Fly switch has the focus.
The on-screen controls always show, on every device: the arrows sit at the left like a keyboard's arrow keys, **▲** above **◀**, **▼** and **▶**, and the speed slider stands at the right.
No panel covers them, and on a touch screen the page never zooms or scrolls: a pinch zooms only the view.

- **Zoom:** every entry starts at the middle zoom, and the wheel, a trackpad and a pinch zoom the same way in every orientation of the screen, the guest always at its true size.
- **Speed slider:** every entry starts at **×1**, real time; the slider has evenly spaced stops and its label shows the one set, and the slowest, **×0**, pauses the guest and every lift while you still look around and fly.

### The panel

The 🏂 Ski card names what the guest does now, with its speed and elevation: the slope it skis or **Off-piste**, the lift it rides and its direction, **Flying over the map** or **Falling to the snow**.
In the 3D view it adds:

- **Fly**, a switch at its bottom that is on while the guest flies: flipped, it lifts the guest into a flight or ends it, as the space bar pressed twice does, which flips it too;
- **▴** beside ✖️ Close, which folds the card to its head, as narrow as the head, just as the menu's **▴** folds the menu, the Fly switch with it, and **▾**, which opens it again; every entry starts unfolded.

On an upright phone the card stands at the top under the menu, and the view frames the guest in the room the menu, the card and the controls leave free, so neither panel ever covers the guest or the controls.

The map shows the credits; the scene, which shows no map, shows none.

### Skiing and flying

- The guest keeps its heading and never turns on its own; left and right turn it on the spot when standing and in a wider carve the faster it runs.
- It speeds up downhill and slows uphill, where it stops rather than climbs.
- One forward press is a skating push that brings a slower guest straight to a surface lift's line speed and leaves a faster one as it is, enough for level ground and out of a hollow; held, forward tucks for speed downhill, up to the tucked top speed of a typical slope of its difficulty, lower on blue than on red or black.
- Backward brakes to a stop in a wedge, even on the steepest slope.
- Looking around and zooming never turn the guest and work while riding too; the camera follows behind and keeps the angle and distance you set.
- **Flying:** the space bar pressed twice, or the **Fly** switch at the bottom of the 🏂 Ski card, lifts the guest into a flight, rising smoothly to a little above where it was with the camera following, from the snow or from a lift, its skis held upright beside it. Left and right turn it, forward and backward fly it along its heading, climbing as you look up and diving as you look down, never below the ground, at every simulation speed. A single press never flies, and the same double press or the switch ends the flight: the guest falls to the snow as fast as a real fall and skis on from where it lands, the switch off again.

### Riding lifts

![Boarding at the Seeben bottom station](images/ski-boarding.jpg)

*Near the Seeben bottom station the numbered buttons list every lift to board there, closest first.*

- Near a station, numbered buttons list up to nine lifts to board there, each with its name, direction (↑ or ↓) and distance to its own station.
- First, highlighted, come the rides the design allows: every lift up from its bottom station, a lift that rides down also down from its top, and a tunnel near its portal. Then, as plain buttons, come the other lifts down from their tops, as a guest may ride any lift down. Each group is listed closest first, and the numbers run on through both.
- A button or its number key boards the lift: the guest waits for its chair, cabin, T-bar or J-bar, rides to the other station and stands on the snow where its carrier sets it down, facing the way the lift carried it, ready to ski on. In a gondola or an aerial tram it holds its skis upright beside it; on a chairlift or a surface lift it keeps them on.
- While the guest waits and rides, the panel counts down in whole seconds of simulation time, held at **×0**: **Departs in** to the pick-up by the next carrier, or an aerial tram cabin's departure, then **Arrives in** to the other station.
- Near a tunnel's portal, an arch in the rock at each end, the list offers **Tunnel to the other portal** with the tunnel's length; its button or number key takes the guest through to the other portal, facing out along the run.

![Riding the Seeben chairlift](images/ski-chairlift.jpg)

*Riding the Seeben chairlift, the panel counting down to the top station.*

### The scene

![Flying over the Seebenalp](images/ski-flying.jpg)

*Flying over the Seebenalp: the forest of the real landscape, the Seeben chairlift with its chairs and the lifts on the slopes beyond.*

- The map becomes a snow scene of the design: pistes at their real width on groomed snow, with edge poles and name plates, and every lift with its stations, towers, rope and moving carriers, each chairlift, gondola and tram station carrying its lift's name.
- A signpost stands beside the pistes, facing the skiers arriving, at every fork whose choice matters: where a wrong turn would miss a lift whose station is not right at the fork, or the two runs differ in difficulty. Each side's top board names the run it branches onto in that run's colour, and the boards below list the nearest lifts that run leads to.
- Only the scene draws the forests and lakes OpenStreetMap maps on the loaded terrain: trees on the mapped forest, flat lakes along the mapped water, on open ground sparse rocks and small bushes, and snow cannons in a row along each piste's left edge looking downhill, just beside its piste markers and facing across the piste, left out wherever another piste meets that edge or a lift's lane, a lake, a station or a signpost stands there. Nothing stands on a piste or in a lift's lane, and the scene draws no buildings or roads.
- The ground is graded as built, and only drawn: each piste lies level across with cut and fill banks, stations stand on level platforms, every surface lift has a groomed track up its line, and each tunnel portal stands at the back of a level platform.
- Names the planner gives new lifts and slopes appear as soon as they arrive.

## Menu controls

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
| 💾 **Save** | Download your design as a file for another browser or device |
| 📂 **Load** | Open a saved design, replacing the current one after you confirm |
| 🗑️ **Clear** | Empty the app, the kept design too, after you confirm |

The active tool's button is highlighted; ✖️ Close in its card, its button again or another tool's button leaves it.
A loaded design reloads its resorts and terrain and finds each real object again, so edits survive data releases.
Where local storage has no room for a very large design, the right panel says so after each change and a reload restores the last design that fitted; save such a design as a file.

## When something goes wrong

![Crash screen](images/crash.png)

*The crash screen naming what failed, with its Reload and Start empty buttons.*

When the planner cannot do what you asked, nothing changes and the right panel says why.
Only inconsistent data, a download that fails for good, a design file that does not match the format or an internal error stops the app with a **full-screen message**: **Reload** restarts it with the kept design, and **🗑️ Start empty** clears that design first, after you confirm, so a kept design that cannot load never locks the app; your saved file is untouched.
Gaps in the real map data are no errors and show as object warnings.
