# 🏔️ Algorithms: Ski Resort Designer v2

The mathematical theory of the planner: terrain, slope routing, difficulty, width, lifts and pylons, connectivity, capacity, automatic extension and connection, and their validation.

**Provenance tags.** Every constant carries exactly one tag, and every planning value is learned (LRN) or derived from engineering, norms and theory (ENG, W). A learned or measured quantity is stated by its symbol and the statistic that defines it, never by its value.

| Tag | Meaning |
|---|---|
| ENG | Established ski-area engineering design value or exact geometry |
| LRN | Learned from the real Alpine learning resorts (*Learning from real resorts*) |
| W | Literature or norm, listed in *References* |
| MEAS | Measured on the held-out validation set (*Validation*) |
| CHOICE | Protocol value of the learning and validation experiment, never a planning value (*Protocol register*) |

## Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $`\lambda, \varphi`$ | Longitude, latitude | ° |
| $`x, y`$ | Local east/north coordinates | m |
| $`z`$ | Elevation | m |
| $`S`$ | Terrain steepness $`100\,\lVert\nabla z\rVert`$ | % |
| $`g`$ | Along-track grade (positive = downhill) | % |
| $`c`$ | Cross-slope perpendicular to travel | % |
| $`L`$ | Horizontal length | m |
| $`Q`$ | Lift capacity | persons per hour (pph) |
| $`n`$ | Persons per carrier (hanger, chair or cabin) | — |
| $`W`$ | Slope width | m |
| $`\kappa`$ | Run class (blue, red, black) | — |

Grades are percentages, $`100\%`$ being $`45°`$.
A **run** is a directed polyline $`\mathbf{p}_0, \dots, \mathbf{p}_n`$ in the plane with a class; a **lift** is a directed straight segment between two stations with a type.

## Terrain model

### Elevation grid

Terrain is a geographic elevation grid $`z_{i,j}`$ with square cells of side $`\Delta_{\text{cell}}`$ in arc-seconds, the published spacing of the product (W EuroDEM), and an upper-left tie point $`(X_0, Y_0)`$ in arc-seconds read from the grid.
A geographic point maps to fractional grid coordinates by $`\text{col} = \frac{3600\,\lambda - X_0}{\Delta_{\text{cell}}}, \qquad \text{row} = \frac{Y_0 - 3600\,\varphi}{\Delta_{\text{cell}}}`$.

### Bilinear interpolation

Elevation is interpolated **bilinearly on cell centres** (W bilinear interpolation).
With $`u = \text{col} - \tfrac12`$, $`v = \text{row} - \tfrac12`$, $`i = \lfloor v \rfloor`$, $`j = \lfloor u \rfloor`$, $`\xi = u - j`$ and $`\eta = v - i`$:

```math
z = (1-\xi)(1-\eta)\,z_{i,j} + \xi(1-\eta)\,z_{i,j+1} + (1-\xi)\eta\,z_{i+1,j} + \xi\eta\,z_{i+1,j+1}
```

**Domain.** $`z`$ is defined only where all four cells are known and undefined elsewhere, never clamped.

### Local metric frame

Around a reference point $`(\lambda_0, \varphi_0)`$, the equirectangular approximation with $`M`$ metres per degree of arc (W equirectangular approximation) gives $`x = M \cos\varphi_0 \cdot (\lambda - \lambda_0), \qquad y = M \cdot (\varphi - \varphi_0)`$.

Planning grids are regular in this frame: the routing step $`h`$, and $`2h`$ for extension fields.
The routing step samples the coarser post spacing twice, as the learning resample does (W sampling theorem): with $`d_y = M\,\Delta_{\text{cell}} / 3600`$ the north–south post spacing in metres, $`h = h_1 = \tfrac12\, d_y`$.

No step is exact: a sampled profile cuts across the slope breaks of the bilinear surface by up to $`h\,\Delta s / 4`$ for a slope break $`\Delta s`$.

### Gradient, fall line, along-grade and cross-slope

Central differences on a grid of spacing $`h = h_1 / 2`$ give $`\nabla z = (\partial_x z, \partial_y z)`$ (W Zevenbergen & Thorne 1987). Steepness and fall line are $`S = 100\,\lVert\nabla z\rVert, \qquad \theta_{\text{fall}} = \mathop{\mathrm{atan2}}\!\left(-\partial_x z,\; -\partial_y z\right) \quad (0° = \text{north})`$.

For travel along a unit vector $`\hat{u}`$, the **along-grade** and **cross-slope** are $`g = -100\,\nabla z \cdot \hat{u}, \qquad c = \sqrt{S^2 - g^2}`$.
With traverse angle $`\theta`$ off the fall line, $`g = S\cos\theta`$ and $`c = S\sin\theta`$, so a target grade $`t < S`$ needs $`\theta = \arccos(t/S)`$ and leaves a cross-slope $`\sqrt{S^2 - t^2}`$ to be graded away.

## Learning from real resorts

All learned values are order statistics of the real lifts and runs of the $`N_{\text{learn}}`$ **largest non-overlapping Alpine domains** (CHOICE), draped on the terrain.
Domains are taken in order of descending piste length and kept if their country is AT, CH, FR, IT, DE or SI, their centre lies in the learning centre window of longitude and latitude, they have at least the piste length $`L_{\text{learn}}`$, their bounding box lies in the learning box of longitude and latitude, they are no umbrella pass (Dolomiti Superski, Ski amadé), and at least the share $`u_{\text{learn}}`$ of their features are not yet taken by an earlier domain (CHOICE).
The validation resorts share no feature with them, and no learned value reads a feature of theirs.
A feature is identified by its kind, base id and geometry: a feature several domains hold enters every per-feature statistic once, and a relationship (a nearest distance, two lifts side by side) is taken over the union of the domains holding it.

**One pass of raw statistics.** Every learned value is a statistic of the mapped lifts and runs and the terrain plus theory alone: no learning step reads another learned value, an earlier learning run or anything the planner computes, so two learning runs agree exactly.
A **derived value** is a function of learned values that theory fixes, never a statistic, and is listed with its derivation (*Derived values*).
Where a statistic needs a radius, it is the **place radius** $`r_{\text{place}} = d_y`$ (ENG, W sampling theorem: the grid resolves no relief closer than one post spacing).

### Sample of meaningful runs

Every operating, confirmed downhill piste is a real run, except connectors and ski paths by name or use, and runs shorter than the long window $`w_{\text{long}}`$ (ENG, *Polyline geometry*).
A piste mapped again (*Imported runs and nodes*) is read as the data holds it.
Each run is oriented downhill by the sign of its raw end heights and each lift with its lower station as its bottom, a tie keeping the mapped order; a run's tunnels are found by the rule of *Ski tunnels* with the larger height uncertainty $`e`$ of the run's own two ends (*Height tolerance*) in place of $`\varepsilon_z`$; each run is resampled at $`h_1`$.
A measurement that is no number breaks the learning; an infinite one lies beyond every percentile.

### Learned run rules

Per class $`\kappa`$, over the kept real runs labelled $`\kappa`$, with grades in % (LRN; steep100 and steep300 are defined in *Polyline geometry*):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`t_\kappa`$ | Along-grade target | p50 of the along-grade of all resampled segments |
| $`\text{cap100}_\kappa`$ | Short-window cap | p75 of steep100 |
| $`\text{cap300}_\kappa`$ | Long-window cap | p75 of steep300 |
| $`c_{\text{ok},\kappa}`$ / $`c_{\max,\kappa}`$ | Cross-slope ok / max | p50 / p90 of the cross-slope of all resampled points |

### Aspect weights

The weight of each compass sector $`d \in \{\text{N}, \text{NE}, \dots, \text{NW}\}`$ is the frequency $`n_d`$ of fall-line bearings of real run points in it over that of the most frequent sector (LRN; W Mitterwallner et al. 2024 on snow reliability).

```math
\alpha_d = \frac{n_d}{\max_{d'} n_{d'}}
```

### Learned lift rules

Per lift type $`\tau`$ (*Types*), over the real lifts of that type (LRN):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`[L_{p10}, L_{p90}]_\tau`$, $`[i_{p10}, i_{p90}]_\tau`$, $`[v_{p10}, v_{p90}]_\tau`$ | Typical range | p10–p90 of horizontal length, inclination (vertical ÷ length, %) and vertical |
| $`[L_{p1}, L_{p99}]_\tau`$, $`[i_{p1}, i_{p99}]_\tau`$, $`[v_{p1}, v_{p99}]_\tau`$ | Extreme range | p1–p99 of the same; for a generatable type read off $`F_{f,\tau}`$ |
| $`F_{f,\tau}`$ | Commonness distribution | every whole percentile of each line measure $`f`$ of the generatable types: length, inclination, vertical, steepness at the top and the bottom station, top elevation and profile sag (*Commonness of a lift line*) |
| $`X_\tau`$ | Joint line sample | every real lift of a generatable type as the point $`(\ln L, v)`$ (*Type posterior*) |
| $`o_{\max,\tau}`$ / $`\bar c_\tau`$ | Line climb | p95 of the overshoot and of the counter-descent (*Line of a generated lift*) |
| $`\pi_\tau`$ | Type mix | share of the type among real chairlifts, gondolas and aerial trams, the generatable types, a real 3S lift counted as the gondola it is mapped as |
| $`d_{\text{opp}}`$ / $`d_{\text{par}}`$ | Side-by-side gaps | p5 of the mean common-stretch separation to the nearest other lift running the other / the same way (*Line of a generated lift*) |
| $`r_{\text{serve}}`$ | Serving radius | median distance from a point of the square lattice of step $`h_1`$ inside the convex hull of a domain's lifts and runs to the nearest run of the domain, over every domain with runs and generatable lifts |
| $`\nu_{\text{run}}`$ | Run length per lift length | median over the same domains of their mapped run length over the length of their generatable lifts |
| $`n_{\text{lift}}`$ | Lifts per area | median over the same domains of their generatable lifts per area of their hull, the lattice points times $`h_1^2`$ |

### Design patterns

Each learning domain's **raw network** joins its mapped lines only where two of them stand on one place: its nodes are the vertices of its runs, each oriented downhill, and its lifts' stations, and a skier **reaches on skis** what these moves lead to, riding no lift: along a run from vertex to vertex, from a run's end onto every vertex of another run within $`r_{\text{place}}`$, from a vertex onto another run starting within $`r_{\text{place}}`$, from a lift's top onto every run vertex and every other lift's bottom within $`r_{\text{place}}`$, and from a run vertex into a lift's bottom within $`r_{\text{place}}`$.
A lift's top **serves** the runs with a vertex within $`r_{\text{place}}`$ of it, each of the class of its mapped difficulty. A lift holds any of four **purposes**:

- **repeat**: the runs its top serves from whose vertex there its own bottom is reached on skis hold at least two classes;
- **connect**: its top reaches on skis the bottom of another lift farther than $`r_{\text{place}}`$ from its own bottom;
- **summit**: the grid post nearest its top is the highest of every post within $`r_{\text{place}}`$ of it;
- **valley**: the grid post nearest its bottom is the lowest of every post within $`r_{\text{place}}`$ of it.

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`\beta_P`$ | Purpose weight | for each set $`P`$ of purposes, the number of real generatable lifts holding exactly $`P`$ plus one (W Laplace's rule of succession), over the largest such number, so $`\beta_P \in (0, 1]`$ |
| $`n_{\text{cls}}`$ | Classes per top | median number of classes among the runs a real top serves |

### Height tolerance

For a run or lift end point $`\mathbf{p}`$ with nearest grid post $`\mathbf{q}`$, at most half a cell away on each axis, $`e(\mathbf{p}) = \lvert z(\mathbf{p}) - z_{\mathbf{q}} \rvert, \qquad \varepsilon_z = \mathop{\mathrm{p95}}\, e \quad \text{(LRN: over the end points of all real runs and lifts)}`$.

$`e`$ is the height uncertainty of a place known only to the resolution of the grid, not a vertical error of the terrain: on an exact inclined plane $`e = \lvert \nabla z \cdot (\mathbf{p} - \mathbf{q}) \rvert > 0`$.

### Derived values

No value is fitted, and no learning step runs any part of the planner.
The routing step is the theory step $`h_1`$ (*Local metric frame*), and the router weights and grade-term constants of *Edge cost* are theory values: the unit weights, and the coefficients that standardise a term by the flat grade $`g_f`$ or the turn limit $`\delta_{\max}`$.
The escalation count of *Penalty escalation for the long-window cap* follows from the unit weights and the sketch's precision, and the route budget $`E_{\max}`$ of *State graph* is the corridor bound at the longest real sketch length $`L_{\max}`$ (LRN: the longest sketch of $`n_{\text{sk}}`$ points of a real learning run), the learned corridor and the turn limit.
The planner derives every one of them from the learned values it reads; none is stored beside them.
The over-cap and below-flat grade terms have a single coefficient each, per squared percentage point, a weight and a scale entering only as their ratio $`w / s^2`$.

## Polyline geometry

- **Resample and drape.** Planned and imported runs are resampled at the routing step and draped by *Bilinear interpolation*.
- **Same object.** A stored line and a line of the data are one object when their symmetric Hausdorff distance is at most $`\tau = h/2 + d_{\text{chain}}`$, with $`d_{\text{chain}}`$ the data's endpoint chaining tolerance (ENG). Stored and data objects of one kind are paired one to one by the assignment that matches the most pairs at the least total distance (W Kuhn 1955).
- **Steepest window.** For a draped polyline with cumulative distance $`s`$ and window length $`w`$, $`S_{\max}(w) = \max_{s_0} \; 100 \cdot \frac{z(s_0) - z(s_0 + w)}{w}`$ is exact over the starts $`s_0 \in \{s_i\} \cup \{s_i - w\}`$ inside $`[0, s_n - w]`$. steep100 and steep300 are $`S_{\max}`$ at the short window $`w = w_{\text{short}}`$ and at the long window $`w = w_{\text{long}}`$ (ENG).
- **Chaikin smoothing** (W Chaikin 1974). Each edge $`P_iP_{i+1}`$ becomes $`Q_i = \tfrac34 P_i + \tfrac14 P_{i+1}`$ and $`R_i = \tfrac14 P_i + \tfrac34 P_{i+1}`$, endpoints kept, in $`n_{\text{Ch}}`$ passes.
- **Point in polygon.** A cell lies inside a polygon iff a ray from it crosses the boundary an odd number of times.

## Sketch → slope routing

The router turns a sketch into **one** realistic descending run near it; the sketch is a soft corridor, not waypoints.

### State graph

- The grid is the lattice of step $`h`$ within $`W_c = \mathop{\mathrm{clip}}(\sigma\,L_{\text{sketch}},\ \sigma L_1,\ \sigma L_{99})`$ of the sketch (LRN: $`\sigma`$ is the p99 over real learning runs of the largest distance from the straight line between their ends per metre of their sketch of $`n_{\text{sk}}`$ points, and $`L_1`$, $`L_{99}`$ the p1 and p99 sketch lengths; $`n_{\text{sk}}`$ is the sketch size the corridor is learned on and every sketch the planner builds has, CHOICE).
- With $`R = W_c + \sqrt 2\,h`$, the $`n`$ corridor cells satisfy $`n h^2 \le 2RL + \pi R^2`$, and with $`k`$ turns per cell the graph holds at most $`nk`$ edges; a sketch is routed when this bound is at most the **route budget** $`E_{\max}`$, the bound at the longest real sketch length $`L_{\max}`$ (derived, *Derived values*).
- States are (cell × 16 headings) plus a start state; moves are the 8 king and 8 knight steps.
- A turn of more than $`\delta_{\max}`$ per step is forbidden (LRN: p99 turn between consecutive routing steps of real learning runs); a lattice turn $`\delta`$ counts as $`\delta - \arctan\tfrac12`$ (ENG, the widest gap between neighbouring headings).
- The run is the least-cost path (W Dijkstra 1959).

### Edge cost

For a move of length $`\Delta s`$ with along-grade $`g`$, cross-slope $`c`$, distance $`d`$ to the sketch, backtracking indicator $`b`$ and heading change $`\Delta\theta`$:

```math
\text{cost} = \Delta s\left[1 + w_g P_g(g) + w_x\,P_x(c) + w_e\,e_\kappa(c) + w_d\left(\frac{d}{s_d}\right)^2 + w_b\,b\right] + w_\theta\,h\left(\frac{16\,\Delta\theta}{360°}\right)^2
```

with $`w_g = 1`$ initially, $`360° / 16`$ the mean spacing of the 16 headings and $`s_d`$ the sketch's precision: the merge distance $`d_{\text{merge}}`$ (LRN reuse) for a drawn sketch, within which a line is the sketched line, and the corridor half-width $`W_c`$ for a generated line, which only its corridor bounds.
Every term costs one metre per metre at the bound real runs keep (ENG, unit weight): $`w_x = w_e = w_d = w_b = 1`$ and $`w_\theta = \left(360° / (16\,\delta_{\max})\right)^2`$, a turn at the turn limit costing one routing step.

**Grade term** around the class target $`t`$ and cap $`\bar g = \text{cap100}`$, with the flat grade $`g_f`$ (LRN: p5 along-grade of real learning runs) and the constants $`a_0, \dots, a_5`$ of theory (ENG): $`a_2 = a_3 = 1`$; $`a_4 = a_5 = 1 / g_f^2`$; $`a_0 = a_2 + a_5\,g_f^2`$ and $`a_1 = 2\,a_5\,g_f`$, carrying the below-flat part on uphill:

```math
P_g(g) =
\begin{cases}
a_0 + a_1\lvert g\rvert & g < 0 \quad \text{(uphill)}
\\ a_2\left(\dfrac{t - g}{t}\right)^2 + F(g) & 0 \le g < t
\\ a_3\left(\dfrac{g - t}{\bar g - t}\right)^2 + F(g) & t \le g \le \bar g
\\ a_3 + a_4\,(g - \bar g)^2 & g > \bar g
\end{cases}
\qquad
F(g) = a_5 \max\!\left(0, g_f - g\right)^2
```

$`P_g`$ is continuous at $`\bar g`$ and at $`g = 0`$ and minimal at $`t`$: a quadratic deviation cost whose climb grows with its grade (W Tobler 1993, Alberti 2019).

**Cross-slope term** with the learned tolerances (W ÖNORM S 4611, SKUS RABU): $`P_x(c) = \max\!\left(0,\ \frac{c - c_{\text{ok}}}{c_{\max} - c_{\text{ok}}}\right)^2`$.

**Earthwork term.** $`e_\kappa(c)`$ is the excavation beyond the class's cut limit in metres of normally graded piste per metre (*Earthwork*), zero wherever the narrowest piste keeps within the limit.

### Penalty escalation for the long-window cap

While the path has steep300 > cap300, $`w_g \leftarrow 2w_g`$ and the search runs again (W exterior penalty method; doubling as in exponential search, W Bentley and Yao 1976).
Doubling stops at the escalation count $`n_{\text{esc}} = \min\{n : a_3\,2^n > 1 + w_x + w_d\,(W_c / s_d)^2 + w_b\}`$ (ENG, from the unit weights), when the grade weight at the cap outweighs every other term at its bound, the sketch term at the corridor's edge, a heuristic without guarantee.
If the last escalation misses the cap, the class is refused and the refusal reports the smallest steep300 found next to cap300.

Each escalated search is bounded by the cost $`U`$ of the previous path at the doubled weight, and the first by exponential search from $`U_0 = \max(\lVert x_{\text{end}} - x_{\text{start}} \rVert, h)`$, every edge costing at least its length (ENG, exact); a search bounded by $`U \ge d^*`$ returns the unbounded path, and beyond the sum of all edge costs runs unbounded, so an unsettled end is unreachable.

### Post-processing

The path is smoothed by $`n_{\text{Ch}}`$ Chaikin passes, resampled at $`h`$ and draped; its drop must be positive, and a generated run must glide (*Glide*). A climb refuses no line; the uphill grade term prices it.

### Glide

Along a line with horizontal steps $`\Delta s_i`$, height changes $`\Delta z_i`$ and slope lengths $`L_i = \sqrt{\Delta s_i^2 + \Delta z_i^2}`$, the energy head $`\eta = v^2 / 2g`$ of a skier of mass $`m`$ with ski–snow friction $`\mu`$ and air drag obeys, exactly over each step,

```math
\frac{d\eta}{d\ell} = a_i - \beta\,\eta, \qquad a_i = \frac{-\Delta z_i - \mu\,\Delta s_i}{L_i}, \qquad \beta = \frac{\rho\, c_D A}{m}, \qquad \eta(\ell) = \frac{a_i}{\beta} + \Big(\eta_0 - \frac{a_i}{\beta}\Big) e^{-\beta \ell}
```

Skiers brake to their cruising speed $`v_c`$, so $`\eta \leftarrow \min(\eta, \eta_c)`$ with $`\eta_c = v_c^2 / 2g`$.
A run is entered with the head of its start node: zero at a lift top and at a node no run reaches, and otherwise the best head $`\eta(u) = \max_r \eta_r(u)`$ of the runs passing or ending at $`u`$, between two vertices the lower of their heads, found in at most as many passes as runs share nodes with a run.
Where the head of a step with $`a_i < 0`$ reaches 0 after $`\ell_0 = \beta^{-1} \ln\!\big((a_i - \beta\eta_0) / a_i\big)`$, the skier pushes $`-a_i`$ per metre, and the **push** is $`P = \sum_{i:\ \eta \text{ reaches } 0} -a_i\,(L_i - \ell_0), \qquad \text{the run glides} \iff P \le \varepsilon_z`$ in metres of head.
Every generated run glides from its start node's head (physical rule, *Run gates*); routing holds a line to the glide rule at the entry head $`\eta_c`$, escalating the grade weight as for the cap.
A sketched run is never refused for its push and **needs pushing** where $`P > \varepsilon_z`$. A real run on its mapped line is skied as mapped, and held to the push like a sketched run once an edit changes its line; it lies on its mapped line where:

- each end lies within $`d_{\text{link}} + \tau`$ of the imported line;
- every other vertex lies within $`\tau`$ (*Same object*) of the imported line, in order along it within $`\tau`$, or is a chain vertex a meeting led through a node beside it within $`d_{\text{merge}} + \tau`$ (*Junctions*), or, before the first and after the last such vertex, lies on a stretch carried on to a station within $`d_{\text{link}} + \tau`$ of the imported line carried straight on to the two ends.

The imported line of a run joined at pass-through nodes is its pieces' imported lines in skiing order (*Pass-through nodes*).

| Symbol | Meaning | Source |
|---|---|---|
| $`\mu`$ | ski–snow friction | the high end of the range for alpine skis on winter snow (W Wolfsperger, Meyer and Gilgien 2021) |
| $`c_D A`$ | drag area of a skier | wind-tunnel value (W, same study) |
| $`\rho`$ | air density | at ski-area altitude (W, same study) |
| $`m`$ | skier mass | W, same study |
| $`v_c`$ | cruising speed | mean skier speed on alpine slopes (W Shealy, Ettlinger and Johnson 2005) |
| $`g`$ | gravity | standard gravity (ENG) |

- **Glide factor** (definition). $`\gamma = e^{-P/\varepsilon_z}`$, and the deficit is $`1 - \gamma`$.
- **Energy bound** (definition). $`P \ge \mu\,d - \Delta z - \eta_c`$ for ends $`d`$ apart dropping $`\Delta z`$, so two points with $`\Delta z + \varepsilon_z + \eta_c < \mu\,d`$ hold no run that glides.
- **Validation.** The share of real learning runs, re-routed along their own lines, whose push exceeds $`\varepsilon_z`$ (MEAS).

### Automatic difficulty

The class is not an input. For each class $`\kappa`$ the router returns $`r_\kappa`$; with $`K`$ the classes whose routing meets its cap and $`D_\kappa`$ the mean deviation of $`r_\kappa`$ from the sketch, $`D^* = \min_{\kappa \in K} D_\kappa, \qquad \kappa^\dagger = \text{easiest } \kappa \in K \text{ with } D_\kappa = D^*`$.

If $`K = \varnothing`$, no run is produced. The result is $`r_{\kappa^\dagger}`$, labelled by its **terrain classification** (*Difficulty classification*), not by $`\kappa^\dagger`$; it is never farther from the sketch than the forced-class run of the mapped label.
Mapped labels often disagree with their terrain class (MEAS), so the bar is agreement within one class (*Regression thresholds*).

### Router accuracy with a forced class

The validation runs with a length inside the router validation range and a drop of at least the router validation drop are re-routed with their mapped class forced, from $`n_{\text{sk}}`$-point sketches whose inner points are jittered by up to the sketch jitter $`j_{\text{sk}}`$ either way (CHOICE). Per class (MEAS):

| Metric | Definition (MEAS) |
|---|---|
| Routed share | share of sketches for which a run is returned |
| Distance to real | p50 and p90 of the mean distance from routed to real run |
| Cap compliance | share of routed runs, and of real runs, with steep300 ≤ cap300 |
| Label agreement | share of routed runs, and of real runs, whose terrain class equals the label |
| Cross-slope | median over routed runs, and over real runs, of each run's median cross-slope |

Real mapped lines are less cap-compliant through mapping noise and the short steep pitches the norms exempt (W *Piste*).

## Difficulty classification

A run is classified by its **steepest long window**, steep300 (ENG, *Polyline geometry*), into exactly three classes, against boundaries midway between neighbouring class medians $`m_\kappa`$ of steep300 (LRN), classes numbered 1 (blue) to 3 (black): $`b_\kappa = \tfrac12\left(m_\kappa + m_{\kappa+1}\right), \qquad \kappa = 1, 2`$.

The alpinfans grades fold into the classes for learning and import: novice and easy as blue, intermediate as red, advanced and expert as black.

| steep300 | Class |
|---|---|
| $`< b_1`$ | 🔵 blue |
| $`b_1`$ to $`b_2`$ | 🔴 red |
| $`b_2`$ to $`\text{cap300}_{\text{black}}`$ | ⚫ black |
| $`> \text{cap300}_{\text{black}}`$ | no piste |

Black has no upper boundary, so its cap $`\text{cap300}_{\text{black}}`$ alone bounds a piste.
Nothing built is steeper than the black cap, while a mapped real run that steep keeps its published difficulty (*Graph edits*).
The boundaries are compared with the norms (W): ÖNORM S 4611 and DIN 32912 give the greatest grade of blue and of red, SKUS RABU 2025 the greatest inclination of each, short sections exempt.

## Slope width

A run is built at the terrain-feasible width, bounded by its class's narrowest and widest piste; traffic never widens it.

**Belt model.** Grading a piste of width $`W`$ across cross-slope $`c`$ cuts and fills each edge by (W Medek) $`H_{\text{edge}} = \frac{c}{100}\cdot\frac{W}{2}`$.

The cut limit of class $`\kappa`$ is the edge cut of its full width on its median cross-slope, $`H_{\text{th},\kappa} = c_{\text{ok},\kappa} W_{\max,\kappa} / 200`$, so

```math
W_{\text{terrain}} = \frac{200\,H_{\text{th},\kappa}}{\lvert c\rvert} = W_{\max,\kappa}\,\frac{c_{\text{ok},\kappa}}{\lvert c\rvert}, \qquad W = \min\!\left(\max\!\left(W_{\text{terrain}},\ W_{\min,\kappa}\right),\ W_{\max,\kappa}\right)
```

with $`W_{\text{terrain}} = \infty`$ at $`c = 0`$.
Per class, the widest piste $`W_{\max,\kappa}`$ is the FIS course width (W FIS ICR) and the narrowest $`W_{\min,\kappa}`$ the class's minimum belt width (W Medek); no width is learned, as mapped runs carry none.

### Earthwork

Where the terrain-feasible width falls below $`W_{\min,\kappa}`$, the piste is built at $`W = W_{\min,\kappa}`$ and its edge cut $`H = \lvert c\rvert\,W / 200`$ exceeds $`H_{\text{th},\kappa}`$. The part of the triangular half-cut deeper than the limit is the similar triangle scaled by $`(H - H_{\text{th}})/H`$, so per metre (ENG, geometry)

```math
V = \frac{W\,(H - H_{\text{th},\kappa})^2}{4H} \quad (H > H_{\text{th},\kappa}), \qquad V = 0 \text{ otherwise}, \qquad e_\kappa(c) = \frac{V}{V_{\text{ok},\kappa}}, \qquad V_{\text{ok},\kappa} = \frac{H_{\text{th},\kappa} W_{\max,\kappa}}{4}
```

$`e_\kappa`$ is the excavation beyond the limit in metres of normally graded piste per metre, and $`L_e = \int e_\kappa\,ds`$ (trapezoid rule) a run's earthwork as an equivalent length.

- **Graded share** (definition). $`\chi = L / (L + L_e)`$ ranks generated systems and rejects none.
- **Unrealistic earthwork** is $`e_\kappa > 1`$. A generated run may cross such ground only on stretches no longer than the short window $`w_{\text{short}}`$ (ENG, *Polyline geometry*), a stretch being a maximal sequence of segments whose both ends have $`e_\kappa > 1`$.
- **Heavy earthwork**. A built slope not on its mapped line with $`\max e_\kappa > 1`$ carries the warning with the deepest edge cut $`\max H`$ over those points and the length of the segments touching them; a sketch is never refused for its earthwork.
- **Validation.** The shares of real learning runs, re-routed along their own lines, that cut beyond the limit, that need unrealistic earthwork anywhere, and that hold an unrealistic stretch longer than $`w_{\text{short}}`$ (MEAS).

### Graded surface

Every slope, real, drawn or proposed, is graded by its belt model, which no warning, change, refusal or measure reads; a tunnel's stretch (*Ski tunnels*) has no belt.

**Lakes.** The water mask $`M`$ marks pixels of one arc second, $`M_{ij} \in \{0, 1\}`$ at the pixel centres, and a lake is a 4-connected set of marked pixels. Its shore is the level set $`\tilde M = \tfrac12`$ of the bilinear interpolation $`\tilde M`$ of $`M`$: in every square of four neighbouring pixel centres it runs straight between the midpoints of the square's edges that join a marked and an unmarked centre, and a square whose marked centres meet only diagonally holds two pieces. Through these midpoints $`P_k`$, in their order along the shore with the water on the left, the shore is rounded by the uniform Catmull-Rom spline

```math
C_k(t) = \tfrac12\Bigl(2P_k + (P_{k+1} - P_{k-1})\,t + (2P_{k-1} - 5P_k + 4P_{k+1} - P_{k+2})\,t^2 + (3P_k - 3P_{k+1} + P_{k+2} - P_{k-1})\,t^3\Bigr), \qquad t \in [0, 1],
```

sampled at $`n_\ell`$ points per span (CHOICE). It passes through every midpoint and each span stays inside its square, so the shore lies within half a pixel of the half level and no water lies farther than half a pixel from a marked pixel. Only the marked pixels whose centres lie on the loaded terrain count, while a lake is the 4-connected set of the whole mask: where the loaded terrain ends inside a lake, its water ends at the half level towards the pixels beyond, which form no shore. A lake's level is its lowest shore on the loaded terrain, $`z_\ell = \min_{C} T`$ over the natural terrain $`T`$ at the points of its shore $`C`$ that the loaded terrain holds, one level for all its parts there; a lake with no shore on the loaded terrain has none. The graded surface starts from the terrain sunk under every lake: on a grid of spacing $`h`$, with $`d_\ell`$ a sample's distance from the water of lake $`\ell`$ and $`h_s`$ the reference spacing (*Final smoothing*), each basin lies at its floor $`z_\ell - \delta_\ell`$ within $`r_b = \sqrt{2}\,\max(h, h_s)`$ of its water, and its rim rises from there to the terrain over $`h_s`$,

```math
T_b = \min\Bigl(T,\ \min_\ell \bigl((1 - \omega_\ell)\,(z_\ell - \delta_\ell) + \omega_\ell\,T\bigr)\Bigr), \qquad \omega_\ell = \min\Bigl(1,\ \max\Bigl(0,\ \frac{d_\ell - r_b}{h_s}\Bigr)\Bigr),
```

with $`\delta_\ell`$ (CHOICE) less than the height the skis ride above the snow. Each of the four samples a point of the water is interpolated from lies within $`h`$ of it along both axes, so within $`\sqrt{2}\,h \le r_b`$, and the ground under the whole water lies at its floor. On every grid with $`h \le h_s`$ the rim's height varies continuously with $`d_\ell`$ across at least one sample spacing, so the rim follows the water's rounded outline, and every such grid yields the same basin. Every later step grades on $`T_b`$. The water is a level sheet at $`z_\ell`$ over the lake's region less every surface lift's track, slope belt and portal or station platform, which override it, its edge reaching $`e_\ell`$ (CHOICE) into the ground. A basin only lowers the surface, $`T_b \le T`$, so a cable keeps its clearance $`h_{\min}`$ at height $`h_c`$: $`h_c - T_b \ge h_c - T \ge h_{\min}`$.

**Belt.** At each point $`s`$ of a slope's line, with height $`z(s)`$ on the terrain and width $`W(s)`$, the surface across the line is level: $`G = z(s)`$ for $`\lvert x\rvert \le W/2`$, with $`x`$ across the bisector of the line's directions in and out of its vertex.

**Banks** (ENG, the regular road-works bank slope $`m_b`$ of RAL, ZTV E-StB and RVS, height per metre across). From each edge $`x_e = \pm W/2`$ a bank of slope $`m_b`$ runs out, rising where the terrain at the edge lies above the belt (a cut) and falling where it lies below (a fill), $`\sigma = \mathrm{sign}\bigl(T(x_e) - z\bigr)`$:

```math
B(u) = z + \sigma\,m_b\,u, \qquad u^\ast = \min\bigl\{u > 0 : \sigma\,\bigl(T(x_e + u) - B(u)\bigr) \le 0\bigr\}
```

The bank ends at its toe $`u^\ast`$, where it first meets the natural terrain $`T`$, or at the last known terrain where the loaded terrain ends first. The search samples $`T`$ at the difference step $`h_1 / 2`$ and bisects the step that brackets the toe.

**Vertical banks.** A bank lies $`g(u) = \sigma\,\bigl(T(x_e + u) - B(u)\bigr)`$ inside the terrain, $`g(0) = \lvert T(x_e) - z\rvert`$ at its edge. Where, before its toe, the terrain beyond the edge seen from the edge rises or falls at least as steeply as the bank,

```math
\sigma\,\bigl(T(x_e + u) - T(x_e)\bigr) \ge m_b\,u \iff g(u) \ge g(0) \qquad \text{for some } 0 < u < u^\ast,
```

the bank is sheer there: at the norm slope it would never meet the terrain or meet it only by running on into or off the rock farther from it than at its edge. A bank is one cut or one fill unbroken round the outline of its belt, $`\sigma`$ the same all along it: along an edge from where the edge leaves the terrain to where it returns, and on round a corner onto an end bank where the edge does not return there. A bank sheer at any point stands vertical along its whole length, a rock cut or a retaining wall from the belt to the terrain: $`u^\ast = 0`$ and its toe is $`T(x_e)`$ at every point of it; a bank sheer nowhere runs out at the norm slope all along. Judged at the samples of the search, no bank so lies farther from the terrain than its edge, $`0 \le g(u) \le g(0)`$. Decided as a whole, a bank's outer edge never steps between the belt's edge and the terrain from one point to the next, and a wall dies away only where the belt's edge returns to the terrain.

**End banks.** At both ends of the line the same bank runs out along the line's direction from each edge of the belt, except at an end where the belt runs on into a tunnel or onto a portal's platform (*Portal platform*).

**Junctions and overlaps.** Each graded belt is both an upper and a lower bound of the surface, a bank below the terrain an upper bound $`U_i`$ and a bank above it a lower bound $`L_i`$; a cut bank at the norm slope continues beyond its toe as the upper bound $`\max(B, T)`$, capping another slope's fill, and a vertical bank bounds nothing beyond its edge. With $`U = \min_i U_i`$ and $`L = \max_i L_i`$ the surface is

```math
G = \min\bigl(U,\ \max(T, L)\bigr),
```

the terrain raised to the highest fill and lowered to the lowest cut, continuous: two belts at different heights join by the lower one's bank, and where belts overlap the lower prevails.

**Surface lift track.** Every surface lift's track is a belt of its own, graded by the same belt and banks before every slope: its centre line runs straight from station to station on the terrain $`T`$, sampled at the difference step $`h_1 / 2`$, as wide as its station's plan and level across at $`G = T(s)`$. It is graded on the lakes' surface and the slopes on its surface, a slope's belt or bank prevailing wherever it reaches the track.

**Station platform.** Every station stands level on a platform graded by the same belt, its centre line along the lift from the plan's back to its front and its width the plan's.

- **Level.** A platform lies at its station's terrain height unless a neighbouring platform at the same end, its plan within the merge distance $`d_{\text{merge}}`$ (LRN reuse) of this one, stands closer than $`|\Delta z| / m_b`$ for the difference $`\Delta z`$ of their terrain heights: the connected groups of such neighbours share the highest of their terrain heights at tops and the lowest at bottoms, so no shared level reaches beyond $`d_{\text{merge}}`$ of a group's members.
- **Order.** Platforms are graded after the slopes and notches and prevail over them, each belt at its own level over the carved surface with banks a cut or a fill as against the natural terrain $`T`$, so a cut bank never fills a notch or a slope's cut below $`T`$; a top platform prevails over a bottom one or a portal's where they meet, and two of the others share the lower level.
- **Notch.** Where the rope leaves a chairlift, gondola, 3S lift or aerial tram station, a notch follows it (*Carrier motion*) to the end of the station's protected box (*Pylon placement*), at most $`L/2`$, its floor $`H_s`$ below the rope at the plan's width, an upper bound only.
- **Moved stations.** Stations of lifts that share a node stand apart by *Station placement*. A moved station takes its line end, docking point and platform with it, and the lift's line is built anew between its moved ends, its cable clearing the top of every other lift's station it crosses by the clearance; where no layout holds over those stations, the layout over the terrain alone stands, and where the moved line holds no layout, the line between the nodes stands.
- **Slopes.** A slope that ends or starts at a station node takes the platform's level there; where one lift's top and another's bottom share the node, a slope starting there takes the top's level and every other slope the bottom's.
- **Housing.** A chairlift's, gondola's or 3S lift's housing encloses the rope's turn at $`H_s`$ above the platform, its carriers hanging $`H_c`$ below it, so they board $`H_s - H_c`$ above the platform.

**Portal platform.** Each portal of a tunnel (*Ski tunnels*) stands level on a platform graded by the same belt as a station's, at the height $`z_p`$ of its run's line at the portal and as wide as the run's width $`W`$ there. Its centre line runs from the portal out of the tunnel along the run's segment out of it, of length $`\ell`$, for $`\min(W/2,\ \ell/2)`$, so the platforms at a segment's two ends never meet, and for $`W/2`$ along the run's last segment carried on out of the tunnel where the run ends at the portal; a portal where the run goes from one tunnel straight into the next has none. The run's stretch on the surface ends at the platform's front at $`z_p`$, so the run reaches the platform at its level, and neither has an end bank where they meet; the platform has none behind the portal, where the tunnel runs on under the ground, nor has any other slope at its end where it meets the tunnel's run at a portal, so no earthwork reaches over the tunnel's line beyond its portals. A portal's platform ranks with the bottom stations' (*Order*).

**Final smoothing**. Once every slope, notch and platform is graded, one last pass smooths the groomed area, the union of all slopes' belts, as a whole. Off every platform, each groomed point $`p`$ relaxes $`n_s (h_s / h)^2`$ times on a grid of spacing $`h`$, $`n_s`$ times (CHOICE) on the reference grid of spacing $`h_s`$, by a damped Jacobi step of the discrete Laplacian, $`G_p \leftarrow G_p + \tfrac{1}{2}\bigl(\overline{G}_{N(p)} - G_p\bigr)`$, the mean taken over its four grid neighbours that are groomed or on a platform, and, where another slope's bank cuts through the belt, also over the bank beyond it. After $`n`$ such steps a height has spread by $`h\sqrt{n}/2`$, so the smoothing spreads $`h_s\sqrt{n_s}/2`$ on every grid and yields the same ground at every spacing. A lone belt, level across and falling evenly, stays as it is, and every platform holds its level.

**Guard**. Last, one deterministic guard holds every graded height between the lowest and the highest height the terrain and the earthwork reaching its point were built with, whatever produced it. Each quad between two neighbouring graded rows, a belt, bank or end bank of a slope, track, notch or platform, has the plane $`P_q`$ through its corners over its footprint $`F_q`$, and a point holds the heights

```math
\Lambda(p) = \{T(p)\} \cup \{P_q(p) : p \in F_q\}.
```

The final smoothing carries a height as far as its reach $`r_s = n_s h_s`$, $`2\sqrt{n_s}`$ times its spread: exactly on the reference grid, where each of its steps carries a height one sample on, and on a finer grid with a weight beyond it far below the heights' precision. So a point $`p`$ of the groomed area $`\Gamma`$ is reached by every point $`p'`$ with $`\lVert p' - p\rVert_\infty \le r_s`$ and any other point by itself alone, $`\Lambda^\ast(p)`$ the union of their $`\Lambda(p')`$, and

```math
G(p) \leftarrow \min\Bigl(\max\bigl(G(p),\ \min \Lambda^\ast(p)\bigr),\ \max \Lambda^\ast(p)\Bigr).
```

Every graded height interpolates a quad's plane or keeps the surface under it, and every smoothing step takes a mean of heights, so every height the grading makes lies in $`\Lambda^\ast`$: the guard flattens only a spike, wall or trench beyond it, and a point no earthwork reaches shows the terrain.

## Lifts: types, catenary, pylons, capacity

### Types

The planner has five lift types (ENG). Real lifts map onto four of them; railways, material ropeways and children's lifts (rope tows and moving carpets) are not imported, except as *Imported runs and nodes* admits them. A real gondola that publishes at least $`n_{3S}`$ places per cabin is a 3S lift (owner design), whose own ranges are learned from those lifts alone, while every learned value the extension and the connection plan by counts it as the gondola it is mapped as (owner design). Automatic extension and connection generate chairlifts, gondolas and aerial trams, a generated gondola becoming a 3S lift by the type rule's last step, and never a surface lift.

| Lift type | Real lifts | Direction |
|---|---|---|
| surface_lift | drag lifts, T-bars, J-bars, platters | up only |
| chairlift | chairlifts | up only |
| gondola | gondolas of fewer places per cabin, mixed lifts | both ways |
| three_s | gondolas of at least $`n_{3S}`$ places per cabin, 3S tricable gondolas and funitels among them | both ways |
| aerial_tram | reversible aerial tramways | both ways |

**Known limitation.** The planner has no rail type: a real funicular, such as the Pitztal Glacier's Gletscherexpress, is imported as an aerial tram, planned, drawn and ridden as one, its data feeding the tram's learned ranges.

### Per-type parameters

No value is taken from EN 12929-1, which is not freely published.
Each lift type $`\tau`$ has its own value of every parameter (ENG, design values, never learned). A 3S lift takes the aerial tram's tallest pylon, spans and sag, and the gondola's station height, carrier hang, station plan and rope gauge scaled by the 3S scale (ENG, owner design), its cabin a gondola's scaled the same, and its clearance is its own carrier hang plus the tram's ground margin:

| Symbol | Parameter per lift type | Source |
|---|---|---|
| $`H_p`$ | tallest pylon | ENG |
| $`H_s`$ | station height, the rope's height above its platform; an aerial tram's its cabin's hang and the height a gondola cabin's floor rides above its platform, $`H_{s,\text{tram}} = H_{c,\text{tram}} + H_{s,\text{gondola}} - H_{c,\text{gondola}}`$ | ENG, owner design |
| $`H_c`$ | carrier hang, how far a carrier hangs below the rope from its grip to its point: a chair's point, a cabin's floor or a hanger's point; a chair's and a gondola cabin's their body on a rod | ENG, owner design; a hanger's CHOICE |
| $`s_{\min}`$ | shortest span between two pylons | ENG |
| $`s_{\max}`$ | longest span between two towers, none for an aerial tram | ENG |
| $`h_{\min}`$ | clearance of the cable above the ground: the drop of the carriers below the rope and the ground margin under them, for a surface lift of a stowed T-bar | ENG |
| sag | sag factor, the design mid-span sag per span length | ENG |
| $`v_\tau`$ | line speed of the ride time, the carriers and the capacity, whatever ride time a real lift publishes | ENG; a 3S lift's owner design |
| $`[Q_{\min}, Q_{\max}]`$ | design capacity range of a circulating lift, holding its set and derived capacity, a 3S lift's the chairlift's and gondola's; none for an aerial tram | ENG; a 3S lift's owner design |
| $`S_\tau`$ | the carrier sizes lifts of a type are built with, the persons per chair of a chairlift and per hanger of a surface lift, one of which an edit sets, none for a gondola, a 3S lift or an aerial tram | ENG, W Wikipedia *Sesselbahn*, *Schlepplift* |
| $`n_\tau`$ | carrier size, the persons per hanger, chair or cabin: always a gondola's, 3S lift's and aerial tram's, and a chairlift's or surface lift's where it holds no published or set size of $`S_\tau`$ | ENG, the type's current carrier (W Wikipedia *Schlepplift*, *Chairlift*, *Gondola lift*, *Aerial tramway*); a 3S lift's owner design |

A carrier hangs $`H_c`$ below the rope, a chair and a gondola cabin less than $`H_s`$, so they ride $`H_s - H_c`$ above their platform, and an aerial tram's cabin by its station height as far above its hall's floor.
A pylon stands a whole number of metres tall, from $`h_{\text{low}} = \lceil h_{\min} \rceil`$ to $`H_p`$.
The minimum lift length is $`k_L\,s_{\min}`$ for placed and generated lifts, with $`k_L`$ a whole number (ENG); a real lift keeps its mapped stations. The first station, mapped or clicked first, is the bottom unless it lies more than $`\varepsilon_z`$ above the second (W OpenStreetMap *aerialway*), as for runs (*Imported runs and nodes*).

### Cable: a true catenary

The cable between anchors $`(x_0, z_0)`$ and $`(x_1, z_1)`$, span $`L = x_1 - x_0`$, is the exact catenary $`z(x) = z_c + a\cosh\!\left(\frac{x - x_m}{a}\right), \qquad z_c = z_0 - a\cosh\!\left(\frac{x_0 - x_m}{a}\right)`$ (W *Catenary*), its mid-span sag below the chord the design sag $`f = \text{sag}\cdot L`$ on every span. With the chord slope $`r = (z_1 - z_0)/L`$ and $`t = L/2a`$, $`t`$ is the unique root of

```math
\frac{\cosh t - 1}{t}\,\sqrt{1 + \left(\frac{r\,t}{\sinh t}\right)^2} = 2\,\text{sag}, \qquad a = \frac{L}{2t}, \qquad x_m = x_0 + \frac{L}{2} - a\,\mathop{\mathrm{asinh}}\!\left(\frac{r\,t}{\sinh t}\right)
```

The left side rises strictly with $`t`$ from 0; Newton's method starts from the small-sag limit $`t_0 = 4\,\text{sag}/\sqrt{1 + r^2}`$ and converges quadratically.

### Pylon placement

- **Profile:** the ground along the straight line between the stations at every step $`h_1`$, exact between them on the bilinear terrain.
- **Exit:** the rope runs level at $`H_s`$ above its station out to the exit $`E`$, the exit tower of a surface lift, chairlift, gondola or 3S lift, or the station itself for an aerial tram, whose track ropes run straight; the spans start at the exits.
- **Places:** a pylon may stand at every profile position between the two exits and at both edges of every other station's plan the line crosses, never inside such a plan, a whole number of metres tall from $`h_{\text{low}}`$ to $`H_p`$. Where no layout over these places keeps $`h_{\min}`$, a pylon may also stand halfway between two neighbouring profile positions, at the difference step $`h_1/2`$, and every layout of *Layout* and *Best clearance* is sought over both: at the step $`h_1`$ a span between two pylons is a whole number of steps, its shortest up to a step longer than $`s_{\min}`$, so below a station whose rope angle caps the pylon next to it no pylon could otherwise stand near enough to carry the cable over a knee of the terrain.
- **Station rope angle:** the rope never climbs steeper than the station rope angle $`\theta`$ (ENG, design value) above the ground line under it, the terrain's chord from the exit. A rope from $`E`$ may stand at most $`\ell_\phi(x) = z_E + x\tan\bigl(\arctan\frac{z_g(x) - z_g(E)}{x} + \phi\bigr)`$ at a distance $`x`$ from the exit, the ground line to $`x`$ steepened by $`\phi`$; the first pylon's top, and mirrored the last, stands under $`\ell_\theta`$ at its foot, $`z_{P} \le \ell_\theta(x_{P})`$, and so, sagging under its chord, does the whole station span.
- **Protected box:** each station's one fixed box is its plan and the stretch to $`b^* = \min\{x > 0 : \ell_{\theta/2}(x) - z_g(x) \ge h_{\text{low}}\}`$, which always ends; inside it the rope rises over the cut the station's grading makes under it, which reaches exactly that far, and no two stations' boxes overlap (*Station placement*).
- **Shown ground:** beyond the boxes the ground under the line is $`\bar G(x) = \max\bigl(T(x),\ \max_{x \in \tau} P_\tau(x)\bigr)`$, the exact terrain $`T`$ raised to the plane $`P_\tau`$ of every triangle $`\tau`$ of the slopes', portal platforms' and station platforms' graded rows (*Graded surface*) that covers $`x`$. With a knot at both ends of every stretch and wherever two $`P_\tau`$, or one and the terrain's quadratic, cross, $`\bar G`$ is exact, and off every slope's belt it bounds the shown surface from above, $`G = \min(U, \max(T, L)) \le \max(T, L)`$. Every pylon beyond the boxes stands on $`\bar G`$; the exits, the boxes and the station rope angle stand on $`T`$.
- **Holding span:** a span between two pylons lies in $`[s_{\min}, s_{\max}]`$, a station span at most $`s_{\max}`$. With $`d_\theta`$ the distance past the exit at which $`\ell_\theta(x) - \bar G(x) \ge h_{\min}`$ first holds, $`\bar G`$ taken from the exit on and so inside the box too, where a platform's fill bank may lie under the rope, and $`k_r`$ the rise factor (ENG), the cable keeps $`h_{\min}`$ above $`\bar G`$ and above every other station's top beyond the boxes from $`k_r\,d_\theta`$ past the exit on, and nearer the exit only stays above $`\bar G`$, as does a surface lift's span from a station to its first pylon, whose hangers ride on the snow.
- **Crossing lines:** where two lift lines cross in plan between their stations, at the angle $`\psi`$, the one whose cable runs higher at the crossing, each laid out without the other, passes over the other. A lift's lane is its line widened either side by its station plan's half width $`w`$, which holds its ropes and its widest carrier. Along the upper line the upper lane covers the lower lane within $`\frac{w_l + w_u \lvert\cos\psi\rvert}{\sin\psi}`$ of the crossing and the line itself runs inside the lower lane within $`\frac{w_l}{\sin\psi}`$. The cross-section of the upper lane at a distance $`a`$ past the crossing lies over a stretch of the lower line, both of whose ends move linearly with $`a`$, and over it the lower cable stands at most $`z_l(a)`$, the top the upper carriers clear there, as the lower carriers hang below their cable; between the places where a bound of that stretch changes or one of its ends passes a vertex of the lower cable, $`z_l`$ is convex, so the line through its values at those places bounds it from above. Beyond the boxes, from $`k_r\,d_\theta`$ past each exit on, the upper cable keeps its own $`h_{\min}`$ above $`z_l`$ over the covering stretch, and none of its pylons stands inside the lower lane. Each lift passing over another is laid out after every lift it passes over, so it clears their final cables; a cycle of crossings, which straight lines can close, is broken at the lift waiting on the fewest others, of equal ones the first in a fixed order, which clears the cables it passes over as they stand then. Where no layout keeping $`h_{\min}`$ above $`\bar G`$ and the other stations keeps it above every $`z_l`$ too, the one keeping the greatest clearance $`c^* \in [0, h_{\min})`$ above them stands, found by bisection on $`c`$ to the step $`\delta_c`$, and where none keeps its cable above them at all, its layout without the crossings; *Strictness* judges $`\bar G`$ and the stations only.
- **Layout:** of all layouts over holding spans, the one of least total pylon height $`\sum_k h_k`$, then the fewest pylons, found exactly by dynamic programming over every place and whole-metre height (W Mitra and Wolfenden 1968). A cable only rises with its ends, so the heights a span holds at form a staircase, per start height the least end height; a station span, capped by the station rope angle, is judged at each height of its pylon.
- **Best clearance:** where no layout keeps $`h_{\min}`$, only the pieces no holding span passes over at $`h_{\min}`$ at any pylon heights ask less: the greatest clearance $`c^* < h_{\min}`$ any layout keeps there while every other piece keeps $`h_{\min}`$, found by bisection on $`c`$ to the step $`\delta_c`$ (CHOICE) from a bound below the highest terrain and station top under the line; the least total pylon height chooses among those layouts. Where no layout holds so, the whole line asks the greatest clearance any layout keeps, found the same way, and a line no layout holds under the station rope angle even below its whole relief drops the angle there.

On the exact bilinear terrain the line crosses patch edges at known positions, and between them the ground is a quadratic $`g(x)`$; the gap $`f = z_{\text{cable}} - g`$ has $`f'' = \cosh\frac{x - x_m}{a}/a - 2\gamma/L^2`$ for the piece's quadratic coefficient $`\gamma`$, so its minimum lies at a piece end or the one root of $`f'`$, and $`f \ge c`$ there, on the terrain raised by $`c`$, makes the cable keep the clearance $`c`$ everywhere.

**Strictness.** Every lift has a layout; it is strict where it keeps $`h_{\min}`$ above $`\bar G`$ wherever a holding span asks it, and only a real lift shorter than $`k_L\,s_{\min}`$ keeps a straight cable where no strict layout exists.
The placer is validated by the share of real lifts with a strict layout and the median pylons per km of each type (MEAS, *Regression thresholds*).

### Station placement

Each station $`k`$ has its protected box $`R_k`$ (*Pylon placement*), the rectangle of its plan and the stretch ahead along its lift's axis, with centre $`\mathbf{c}_k`$, and the unit axis $`\mathbf{d}_k`$ from its line's end into its line. Two boxes of different lifts overlap where no edge normal of either parts them by more than the resolution $`\delta_s`$ (CHOICE) (W separating axis theorem). Every overlapping pair is parted by the least displacement that parts it, shared equally, each station moving by $`\mathbf{u}_k`$ only sideways or forward into its own lift's line, $`\mathbf{u}_k \cdot \mathbf{d}_k \ge 0`$, its line end with it.

**Direction.** The relative motions both stations allow form the cone $`C_{ij} = \{\mathbf{r} : \mathbf{r} \cdot \mathbf{d}_i \ge 0,\ \mathbf{r} \cdot \mathbf{d}_j \le 0\}`$. The pair parts along the unit direction $`\mathbf{e}_{ij} \in C_{ij}`$ nearest in angle to the line through the centres, $`\mathbf{c}_i - \mathbf{c}_j`$: that line itself where it lies in $`C_{ij}`$, and where it would move a station back the edge of $`C_{ij}`$ nearest it, square to one station's axis. Two lifts whose bottom stations share one node and whose top stations share another have one line, of unit direction $`\mathbf{a}`$ from bottom to top, and their stations at either end part along $`\mathbf{e}_{ij} = \pm\mathbf{a}_\ell`$, the left normal $`\mathbf{a}_\ell`$ for the lift ranked further left, so the same lift stands left at both ends and the two lines stay parallel and never cross. The lifts sharing both nodes form groups, each ranked once from left to right by the signed mean offset $`\bar o = \overline{(\mathbf{p} - \mathbf{p}_0) \cdot \mathbf{a}_\ell}`$ of their imported stations $`\mathbf{p}`$ from their bottom $`\mathbf{p}_0`$; lifts whose offsets chain within $`\delta_s`$ of each other, and every lift of a group holding one without imported stations, tie and rank by their id number, so one order holds over the whole group and no three lifts stand in a cycle. That direction is the pair's own, and a third lift at one of the nodes parts against each of the pair's stations by the line through the centres.

**Least displacement.** The least relative motion along $`\mathbf{e}_{ij}`$ that parts the boxes is the least, over the edge normals $`\mathbf{k}`$ of both boxes with $`\mathbf{e}_{ij} \cdot \mathbf{k} > 0`$, of

```math
b_{ij} = \min_{\mathbf{k}} \frac{\max_{\mathbf{q} \in R_j} \mathbf{q} \cdot \mathbf{k} - \min_{\mathbf{p} \in R_i} \mathbf{p} \cdot \mathbf{k}}{\mathbf{e}_{ij} \cdot \mathbf{k}},
```

so the boxes just touch, and a lone pair moves $`\mathbf{u}_i = \tfrac12 b_{ij}\,\mathbf{e}_{ij} = -\mathbf{u}_j`$: lines arriving side by side stand wall to wall, lines meeting head on each stop short of the node by half the overlap of their backs, and $`\mathbf{e}_{ij}`$ turns continuously between.

**Several stations** (W Lawson and Hanson 1974, least distance programming). The displacements are the least in total square that part every overlapping pair:

```math
\min \sum_k \lVert \mathbf{u}_k \rVert^2 \quad \text{subject to} \quad (\mathbf{u}_i - \mathbf{u}_j) \cdot \mathbf{e}_{ij} \ge b_{ij}, \qquad \mathbf{u}_k \cdot \mathbf{d}_k \ge 0.
```

Where the solution leaves a pair overlapping, or makes one overlap, that pair's bound becomes its motion along $`\mathbf{e}_{ij}`$ so far plus the least further motion along it that parts the moved boxes, and the programme is solved again. Each round raises some bound by more than $`\delta_s`$, and no bound passes the overlap $`\max_{R_j} \mathbf{q} \cdot \mathbf{e}_{ij} - \min_{R_i} \mathbf{p} \cdot \mathbf{e}_{ij}`$ of the pair's extents along $`\mathbf{e}_{ij}`$, so the rounds end. The programme is always feasible, and its objective strictly convex, so the placement is unique and independent of the stations' order.

### Ride time and capacity

The ride time is $`T = L_{\text{incl}} / v_\tau`$ with $`L_{\text{incl}} = \sqrt{L^2 + \Delta z^2}`$ and $`v_\tau`$ the type's line speed (*Per-type parameters*).
A circulating lift's published capacity $`Q_{\text{pub}}`$ starts rounded (*Rounding*) and held to its type's design range $`[Q_{\min,\tau}, Q_{\max,\tau}]`$ (ENG), $`\min\!\left(Q_{\max,\tau},\ \max\!\left(Q_{\min,\tau},\ \hat Q_{\text{pub}}\right)\right)`$ (owner design), and a capacity the user sets on one is a whole multiple of the capacity step $`\Delta Q`$ in that range; either is then taken as given, and an aerial tram's capacity is never set or read from the data. Every other capacity follows from its type alone, never from the runs, the network or a learned statistic. A carrier carries $`n`$ persons, the persons $`n_c \in S_\tau`$ a chairlift or surface lift holds where it holds them and $`n_\tau`$ otherwise; a real chairlift's are its published occupancy rounded to the nearest size of $`S_\tau`$, halves up and beyond the largest to the largest, and a real surface lift's follow its mapped type alone, whatever it publishes, the least of $`S_\tau`$ on a J-bar or button lift and $`n_\tau`$ on every other, unless the user sets them.

- **Gondolas, 3S lifts, chairlifts and surface lifts:** with none published or set, the capacity is the middle of the type's design range, $`Q = \tfrac12\left(Q_{\min,\tau} + Q_{\max,\tau}\right)`$ rounded (*Rounding*) (ENG, owner design).
- **Aerial tram** (reversible jig-back): one cabin departs uphill per ride plus dwell, $`Q = \frac{3600\,n}{T + t_{\text{dwell}}}, \qquad T = \frac{L_{\text{incl}}}{v_{\text{aerial\_tram}}}`$ with $`t_{\text{dwell}}`$ the time its cabins wait in each station (ENG, a design value, never learned), the one dwell of its capacity and cabin motion (*Carrier motion*); its capacity, a real tram's too, is always this one rounded (*Rounding*).
- **Carrier spacing:** the capacity $`Q`$, published, set or derived, the persons $`n`$ and the line speed $`v_\tau`$ along the rope fix the one free quantity, the spacing along the rope in whole metres, halves up, $`d = \left\lfloor \frac{3600\,v_\tau\,n}{Q} + \frac12 \right\rfloor`$ (ENG, the capacity definition read backwards), at least one metre; the capacity stays as it is. An aerial tram shuttles two cabins and has none.
- **Headway:** one circulating carrier leaves the bottom station every $`h = d / v_\tau`$, so on the line, at $`v_\tau`$, the carriers run exactly $`d`$ apart (ENG).
- **Carrier motion** (W Wikipedia *Detachable chairlift*). Every rope reaches straight into its stations, fixed to them: a surface lift's haul rope to its bull wheel at the line's end, a chairlift's, gondola's or 3S lift's level at the rope height into its housing to the bull wheel at the line's end, and an aerial tram's track ropes straight on at the line's end slope until they rest tangentially on their saddles, over which they bend down to anchors at the station's back. On a surface lift, chairlift, gondola or 3S lift the rope leaves each station level at $`H_s`$ above the platform, round a level bull wheel, to a deflection tower $`e`$ beyond the station front (ENG, the exit tower of detachable and surface lifts), from whose head it follows the lift's cable; an aerial tram's rope runs straight from station to station, leaving each at $`H_s`$ above its platform. Stations, ropes and carriers stand on the platform level (*Station platform*); where a shared level differs from the station's terrain, the cable's station end moves onto the rope height above that level and the offset fades linearly to nothing at the next pylon, or at the other station where none stands. A chair or cabin follows the rope at the line speed $`v`$, hanging $`H_c`$ below it, and inside a station runs level at $`H_s - H_c`$ above the platform: at the station speed $`v_s`$ of a detached carrier, one for chairs and cabins (W, same source), from the line's end to the station's round pillar at a distance $`p`$, and from the pillar to the front at $`f`$ with its speed changing uniformly in time, $`u(x)^2 = v_s^2 + \frac{x - p}{f - p}\,\left(v^2 - v_s^2\right)`$ at a distance $`x`$ from the line's end; the pillar stands between half and two thirds of the way from the plan's back to its front (ENG, the acceleration section of a detachable terminal), and on a lift shorter than its two stations' fronts both stretches end at $`L/2`$. Carriers at speed $`u`$ stand $`d\,u/v`$ apart. A surface lift's hangers follow the rope at $`v`$ to its bull wheel. Every tower, pylon or exit tower, holds the rope by the sign of its bend over the head, the slope just after less the slope just before, each read one-sided to second order: bent down, the rope rests on sheaves under it (support tower); bent up, as over a hollow, sheaves hold it down from above (compression tower); straight on, both hold it (combined tower). An aerial tram's two cabins follow the rope at $`v`$ to its end positions and stand there for $`t_{\text{dwell}}`$; a guest who boards rides the next cabin to stand at that station.
- **Rounding**. Every derived capacity is rounded to the nearest whole multiple of the capacity step $`\Delta Q`$ in pph, halves up, and is at least one step: $`\hat Q = \max\!\left(\Delta Q,\ \Delta Q\,\left\lfloor \frac{Q}{\Delta Q} + \frac12 \right\rfloor\right)`$.

### Typical and extreme ranges

A lift value is **typical** inside p10–p90 and **extreme** outside p1–p99 of its type in length, inclination and vertical (W statistical convention, values LRN).
**Type rule**. A generated lift is a chairlift or a gondola wherever its line lies inside that type's extreme range, and an aerial tram only where neither may serve, its line inside the tram's own extreme range and no longer than $`L_{\max} = \max_\tau L_{p99,\tau}`$ over the generatable types; every other learned measure only ranks. Of the admitted types, the highest posterior $`\pi_\tau \hat f_\tau(\ln L, v)`$ comes first (*Type posterior*), then the type mix of *Build loop* and the score. **Last step** (owner design): once a generated gondola's line is final, it becomes a 3S lift where its fit under the 3S lift's own ranges is lexicographically less than under the gondola's, the fit of a type being the pair of how many of the line's length, inclination and vertical lie outside that type's extreme range and how many lie inside it but outside its typical range, the very judgement a lift's details show; on a tie, or where the 3S lift's own line checks refuse the line, it stays a gondola, and its stations stay as they are.

### Commonness of a lift line

A percentile table $`q_0 \le \dots \le q_{100}`$ defines a distribution function $`F`$, linear between percentiles and at the middle share of a run of equal ones. Beyond the extreme percentiles the tail falls geometrically at the rate it falls from the p95 (p5) to the p99 (p1) percentile, continuous there (ENG, parameter-free):

```math
1 - F(x) = \bigl(1 - F(q_{99})\bigr) \cdot 5^{-(x - q_{99}) / (q_{99} - q_{95})} \quad (x > q_{99}), \qquad F(x) = F(q_1) \cdot 5^{-(q_1 - x) / (q_5 - q_1)} \quad (x < q_1),
```

with $`F(q_{99})`$ and $`F(q_1)`$ the interior's values. A tail without spread, $`q_{95} = q_{99}`$ (or $`q_1 = q_5`$), holds no mass beyond it.

A measure rare at both ends (length $`L`$, inclination $`i`$, vertical $`v`$) has the tail probability $`p = \min(1, 2\min(F, 1 - F))`$, one rare only where large (station steepness at top and bottom, top elevation, profile sag) $`p = 1 - F`$. The profile sag is $`\max_s(\text{chord}(s) - g(s)) / \Delta z`$, the deepest ground below the chord as a share of the rise. Length, inclination and vertical count once: $`C_\tau = \min(p_L, p_i, p_v) \cdot p_{S_{\text{top}}} \cdot p_{S_{\text{bottom}}} \cdot p_{z_{\text{top}}} \cdot p_{\text{sag}}, \qquad \rho = -\ln C_\tau \ge 0`$.

Each factor is the share of real lifts at least as unusual; $`\rho`$ is the rarity.

### Type posterior

For a line $`x = (\ln L, v)`$, the type follows the joint frequency of length and vertical:

```math
P(\tau \mid x) \propto \pi_\tau \hat f_\tau(x), \qquad \hat f_\tau(x) = \frac{1}{n_\tau} \sum_{i=1}^{n_\tau} \varphi_{H_\tau}(x - x_i), \qquad H_\tau = n_\tau^{-2/(d+4)}\, \hat\Sigma_\tau, \quad d = 2,
```

a Gaussian kernel density over $`X_\tau`$ with Scott's bandwidth (W Scott 1992) and $`\hat\Sigma_\tau`$ the sample covariance, over the types the type rule admits.

### Line of a generated lift

Along the straight line from bottom to top, with $`g_i`$ the ground at the profile positions, the overshoot and the counter-descent are $`o = \max_i g_i - g_{\text{top}}, \qquad c = \sum_i \max(0,\ g_i - g_{i+1})`$ and a generated lift keeps $`o \le o_{\max,\tau}`$ and $`c \le \bar c_\tau`$ (LRN).
A new top whose chairlift fails the climb moves back along the line onto its highest ground, repeatedly until $`o = 0`$, and is offered there first, at its own place second.
A proposed lift is the straight chord between its stations without pylons, which *Pylon placement* lays out once it joins the design.

**Side by side.** The common stretch of two lift lines is the part of each whose perpendicular foot falls inside the other; with $`a^\ast`$, $`b^\ast`$ the two parts, the separation is

```math
\bar d(a, b) = \frac{\int_{a^\ast} \mathop{\mathrm{dist}}(x, b)\,ds + \int_{b^\ast} \mathop{\mathrm{dist}}(y, a)\,ds}{\lvert a^\ast \rvert + \lvert b^\ast \rvert},
```

exact; they run the same way when $`(a_1 - a_0) \cdot (b_1 - b_0) > 0`$. A generated lift crosses no lift and keeps $`\bar d \ge d_{\text{par}}`$ to lifts running the same way and $`\bar d \ge d_{\text{opp}}`$ to the others (LRN).

**Leading somewhere**. A generated lift's top offers at least two ways on, counting the top being a design node and every slope start and other lift's station within $`d_{\text{walk}}`$ and no higher than $`z(t) + \varepsilon_z`$, its own slope included:

```math
W(t) = [\,t \in N\,] + \#\{ r : \lVert s(r) - t \rVert \le d_{\text{walk}} \} + \#\{ x \text{ a station of a lift } q \ne \ell : \lVert x - t \rVert \le d_{\text{walk}} \} \ge 2,
```

with $`N`$ the design's nodes and $`s(r)`$ the start of slope $`r`$; a lift through which a later system reaches the network leads somewhere whatever $`W(t)`$ counts. The share of real chairlift and gondola tops with $`W \ge 2`$ is a learning check (MEAS).

## Resort graph and connectivity

### Directed graph

The nodes are the design's nodes plus one node at every crossing of two runs; the edges are directed:

- a run: a sub-edge between consecutive stops, downhill along the run;
- a lift: bottom → top, and also top → bottom exactly where it rides down, whatever its type;
- a walk (*Walks*): in each direction its ground allows, built anew with the graph after every edit.

The graph is a multigraph, every edge weight strictly positive.
A run is skied downhill only, never both ways.

**Riding down.** A lift rides up only unless set to ride down by an edit, which may set or clear it on any type and holds until the type changes, or by the way-back check for every lift the import of real resorts or a lasso tool builds; a lift placed by hand or whose type changes rides up only.

**Way-back check.** Let $`E^{\uparrow}`$ be the edges of the design's graph, its walks built, that a skier capped at red uses without riding a lift down: every run sub-edge of a blue or red run, every walk and every lift's bottom → top edge. A lift $`\ell`$ from $`b_\ell`$ to $`t_\ell`$ rides down exactly where no path of $`E^{\uparrow}`$ without $`b_\ell \to t_\ell`$ leads from $`t_\ell`$ to $`b_\ell`$. A path from $`t_\ell`$ that rides $`\ell`$ reaches $`b_\ell`$ before it, so one search from every top over $`E^{\uparrow}`$ decides every lift alike, whatever their order, exactly where the route planner finds a route from $`t_\ell`$ to $`b_\ell`$ at the red cap without riding a lift down (*Route planning*). The import decides each lift on the design it builds them into, and a lasso tool each lift of a proposal on the design with that proposal and the proposals it builds on.

### Imported runs and nodes

**Members of a resort** (definition). A resort holds every lift and run the data assigns it, plus every unassigned operating lift and confirmed downhill piste joined to it by a chain of such features, each end within $`d_{\text{merge}}`$ of the next feature's run line or lift stations; only the mapped geometry decides.

**A piste mapped again** (definition). The operating, confirmed downhill pistes of a resort are taken longest first and, at equal length, in the order the data lists them, every line in the local metric frame centred on the bounding box of them all (*Local metric frame*). A piste $`r`$ is that piste mapped again, and the planner never designs with it, when every point of its line lies within $`d_{\text{merge}}`$ of the line of one piste $`r'`$ taken before it and kept,

```math
\max_{\mathbf{p} \in r}\ \min_{\mathbf{q} \in r'} \lVert \mathbf{p} - \mathbf{q} \rVert \le d_{\text{merge}},
```

the directed Hausdorff distance over every point of the lines. It is decided exactly: a segment $`\mathbf{a} + t\,(\mathbf{b} - \mathbf{a})`$, $`t \in [0, 1]`$, of $`r`$ meets the convex capsule within $`d_{\text{merge}}`$ of a segment of $`r'`$ in one interval of $`t`$, the union of its meetings with the capsule's two end discs and its band, and $`r`$ lies within $`d_{\text{merge}}`$ of $`r'`$ where these intervals cover $`[0, 1]`$ for every segment of $`r`$. Only a kept piste keeps another out, so the longest piste always stays.

**An unclassified continuation** (definition). An operating downhill piece without a piste grade, never a backcountry route, is imported where it bears the name of a kept graded piste and one of its ends lies within the merge distance of one of that piste's ends, unless it is a piste mapped again beside the kept ones; it has no published class, so its class is the terrain's (*Automatic difficulty*).

**A joining route or lift** (definition). An operating freeride route, black whatever use it is mapped for, and an operating children's lift, a surface lift, are candidates. With the slopes and lifts of the areas that list a candidate and every candidate of those areas imported together, independent of the rest of the design, let $`\Lambda_0`$ be the length of the slopes and lifts outside every core area (*Core resort*) on the ways without any candidate, and $`\Lambda_c`$ that length with candidate $`c`$ alone added; $`c`$ is imported where $`\Lambda_0 - \Lambda_c`$ is at least its own length.

**Section share** $`f_{\text{sec}}`$ (ENG, owner design value): the least share of a real lift's line length, and of the rise of the lift it parts from, that a section needs to stand as a lift of its own; a smaller section is never split off, and drops off a surface lift.

**An inner station of a lift line** (definition). Of a mapped lift line of length $`L`$ along its vertices between its stations, an inner vertex $`\mathbf{v}`$ is a valley station where a run of a loaded area that lists the lift, loaded now or before, ends within the merge distance of it and it lies more than the height noise below both stations, else a summit station where a run starts there and it lies more than the height noise above both, else an angle station where a run starts or ends there and it lies farther than the merge distance off the straight line between the stations, the lowest, highest and farthest such vertex each. With $`a`$ its arc from one station, a chairlift or gondola, the only lifts with mid stations, is two lifts there, each with its own source and each judged again, where $`\min(a, L - a) \ge f_{\text{sec}} L`$ and, at a valley or summit station, each section rises at least $`f_{\text{sec}}`$ of what the other rises. A surface lift whose valley or summit station has $`\min(a, L - a) < f_{\text{sec}} L`$ ends there, its shorter side cut off. Every other line is one lift.

**A surface lift's station on its slopes** (definition). A real surface lift's station that no run of its resort passes within the merge distance of moves along its line to the first point a run passes within it, at arc distance $`s`$ from the station, where $`s \le f_{\text{sec}} L`$; every other station stays. The same cut of the line moves a station and cuts off a short side. The source keeps the mapped stations.

An imported run is turned round only when its mapped end lies more than $`\varepsilon_z`$ above its start (W OpenStreetMap *piste:type*).
A run piece whose ends lie within $`\varepsilon_z`$ of each other has no direction of its own: once every other piece runs its way, each of its ends ranks as an arrival end, a departure end or neither by the sign of the arrivals less departures there, and the piece turns only where its mapped end ranks above its mapped start, keeping its mapped direction where both ends rank alike.
Ends are joined into nodes on their mapped coordinates, nearest pairs first, within the merge distance $`d_{\text{merge}}`$, the p75 gap from a real end point to the nearest end of another object (LRN), which is also the snap distance of new, moved and generated ends (*Graph edits*).
A node holds at most one existing node and never both ends of one object, and sits on its existing node, else at the component-wise median of its lift stations, else of its ends. Its existing node and lift stations lie pairwise within $`d_{\text{merge}}`$; a node of run ends alone holds them pairwise within $`d_{\text{merge}}`$; and every end lies within $`d_{\text{merge}}`$ of its node, on which its run's line then ends.

**Runs carried on to a station** (a real resort is one network). A new node holding run ends but no lift station gives way to a station of a real lift that shares a resort with each of its runs, lies within the link distance $`d_{\text{link}}`$ (*Walks*) of each of its run ends, ahead of each end along its run's direction there, and is joined to the node by no run: the nearest such station, by the distance of the farthest run end, nodes in the order of that distance. Every run end at the node then ends at the station's node, its line carried straight on to it.

**A station no run reaches** (a real resort is one network). A new real lift station that no slope holds, and that lies farther than the merge distance from every slope line, gets a node on the nearest real run of its resort whose line passes within the link distance of it, at the run's point closest to the station; the run's line is unchanged and holds that node as a chain node, which is no pass-through node (*Pass-through nodes*), and the station's completing transfer leads only to that node.

### Ski tunnels

A skier entering a stretch at the cruising head $`\eta_c`$ (*Glide*) glides over a rise of at most $`\eta_c + \varepsilon_z`$, so a mapped run that would climb more over its terrain runs through the rock, judged on the mapped line and the terrain alone.

**Tunnel segment** (physical rule). Of a run's mapped vertices $`\mathbf{p}_0, \dots, \mathbf{p}_n`$ in its skiing direction, a vertex within the chaining tolerance $`d_{\text{chain}}`$ (*Same object*) of the one before being one point with it, a segment from $`\mathbf{p}_k`$ to $`\mathbf{p}_{k+1}`$ with terrain heights $`z_k, z_{k+1}`$, its terrain sampled every $`h_1`$ (*Local metric frame*), rises

```math
r_k = \max_{0 \le t < 1} z\big(\mathbf{p}_k + t\,(\mathbf{p}_{k+1} - \mathbf{p}_k)\big) - \max(z_k, z_{k+1}), \qquad \text{in the rock} \iff r_k > \eta_c + \varepsilon_z .
```

**Portals.** A tunnel $`[i, j]`$ starts as such a segment and grows by the neighbouring vertex $`\mathbf{p}_{i-1}`$, else $`\mathbf{p}_{j+1}`$, while every vertex strictly inside the grown span stands more than $`\eta_c + \varepsilon_z`$ above the straight grade between its ends; tunnels that overlap are one. Its ends $`\mathbf{p}_i, \mathbf{p}_j`$ are the portals and its length $`\ell_T`$ is the mapped line's between them.

**Floor.** Inside, the run keeps its straight mapped line and lies on the floor $`z_f(\sigma) = z_i + (z_j - z_i)\,\sigma / \ell_T`$ at the distance $`\sigma`$ along the tunnel's line, level across, with zero cross-slope and bend. A slope's vertex lies inside where it lies within $`\tau`$ (*Same object*) of the tunnel's line strictly between the portals; class, glide and routes follow the floor, and the stretch inside takes no earthwork, no graded surface and no heavy earthwork warning; each portal stands on a level platform (*Graded surface*).
The tunnels are found anew from each real run's imported line on every import, and in learning by the same rule with the larger height uncertainty $`e`$ of the run's own two ends in place of $`\varepsilon_z`$ (*Sample of meaningful runs*).

- **Validation.** Of every run of the learning, validation and connect sets, the runs with a tunnel are exactly the mapped ski tunnels among them (MEAS).

### Junctions

1. **Ends that share a node** are joined by it.
2. **A node beside a run's interior** within $`d_{\text{merge}}`$ becomes a stop of the run at its nearest point. A lift station moves onto that point only where each of its lifts keeps a strict pylon layout there, or, being real, stays shorter than $`k_L\,s_{\min}`$ (*Per-type parameters*); otherwise it stays where it is. An end or a station whose point lies within $`d_{\text{merge}}`$ along the run of a chain node, itself within $`d_{\text{merge}}`$ of that node, becomes that node on the same terms.
3. **Crossings.** Two runs that cross or touch between their chain nodes get one common node at the terrain height there; where each holds a node of its own at the crossing, the two merge. Meetings closer along both runs than the position resolution are one place (ENG), and one within that resolution of a chain node of the other run is that node, judged where the other run is led through. A meeting within $`d_{\text{merge}}`$ of a chain node or stop of each run that is not a node both hold is that node too; beside a node both hold, which no landing moves, a meeting is one of its own. Two runs that coincide along a stretch are one piste there, met at the stretch's upper end, every stop on it a stop of both and no node along it or at its lower end.
   **Near meetings.** Two runs whose lines come within $`d_{\text{merge}}`$ without meeting share a node too. Segments $`a`$ and $`b`$ of the two runs are close where $`\min_{\mathbf{p} \in a,\ \mathbf{q} \in b} \lVert \mathbf{p} - \mathbf{q} \rVert \le d_{\text{merge}}`$, exact at an end of one and its foot on the other. Close segments form stretches, joined through every close pair and through consecutive close segments of one run. A stretch holding a chain node of both runs is joined already; every other is met once, at its closest approach $`(\mathbf{p}^\ast, \mathbf{q}^\ast)`$ over its close segment pairs, with midpoint $`\mathbf{m} = \tfrac12 (\mathbf{p}^\ast + \mathbf{q}^\ast)`$. The meeting node is the node nearest $`\mathbf{m}`$ that either run holds as a chain node or stop, or that lies within $`d_{\text{merge}}`$ of $`\mathbf{m}`$, and that lies within $`d_{\text{merge}}`$ of the closest place $`\mathbf{p}^\ast`$ or $`\mathbf{q}^\ast`$ of each run not passing through it; where no node lies within $`d_{\text{merge}}`$ of $`\mathbf{m}`$ it is a new node at $`\mathbf{m}`$ at the terrain height, and a stretch with a node within $`d_{\text{merge}}`$ of $`\mathbf{m}`$ but none such makes no node. Each line not passing through the meeting node is led through it, its vertex at the node's foot moving onto it; where a run's nearest place to that node is a chain node of its own, both runs keep their nodes. Near meetings are sought once no crossing is left; a meeting within $`d_{\text{merge}}`$ of a node an earlier meeting of the same search joined at waits for the next search, and crossings and near meetings are sought again until a search changes nothing.

Lift lines cross above the ground and meet nothing (ENG).

### Walks

Many connection ways are unmapped (W OpenStreetMap *piste:type=connection*), so a walk joins two places in the directions the ground allows:

| Symbol | Scale | Definition (LRN) |
|---|---|---|
| $`d_{\text{link}}`$ | Link distance | p95 of the distance from a real lift station to its nearest run end |
| $`d_{\text{walk}}`$ | Longest walk | p99 of the length of the operating mapped connection ways of no validation resort |
| $`\varepsilon_z`$ | Height noise | *Height tolerance* |
| $`h_{\text{transfer}}`$ | Transfer height | p95 of the height difference of two stations of different lifts at most $`r_{\text{place}}`$ apart (*Learning from real resorts*) |

Walks exist only at lift stations: between a station and another lift's station or a node within $`d_{\text{walk}}`$, never between the two stations of one lift, never between two nodes neither of which is a station and never to a point of a run's line that is no node of it; runs join only by sharing a node.
For a pair at distance $`d`$ whose end lies $`\Delta z`$ above its start, it is

- **gentle** when $`100\,\lvert\Delta z\rvert \le t_{\text{blue}}\, d`$;
- a **cliff** when $`100\,(\lvert\Delta z\rvert - \varepsilon_z) > \text{cap100}_{\text{black}}\, d`$;
- a **transfer** when both ends are stations of lifts no single lift joins and $`d \le d_{\text{link}}`$.

The climb $`c = \max_{0 \le t_1 \le t_2 \le 1} \big(h(t_2) - h(t_1)\big)`$ along the straight line over the bilinear terrain is exact from its values at the ends, the patch edges and each piece's stationary point; a line over unknown terrain is no walk.
A direction $`u \to v`$ is a walk when its ends are one place, or when its line lies over known terrain, is no cliff, is gentle wherever $`d > d_{\text{link}}`$ and climbs $`c \le \varepsilon_z`$, and no path of run sub-edges alone leads from $`u`$ to $`v`$.

**Completing transfer**. For the import of real resorts only, once these walks stand, a second pass builds a walk $`u \to v`$ climbing beyond $`\varepsilon_z`$ whose ends lie within the link distance of each other, each end's place being its node or the mapped station of one of its real lifts within the merge distance of it, over known terrain and no cliff, that no path of runs, rides and walks joins, where $`u`$ is a station riders leave a real lift at or the end of a real run and $`v`$ a real lift's station where riders board a lift or a real run starts, or where one end is a real lift station no slope holds and the other a node of a real run, $`u`$ being that station only where riders leave a lift there and $`v`$ only where riders board one; candidates go least rise $`z_v - z_u`$ first, each built only where no path leads from $`u`$ to $`v`$ after those before it. Any other slope node, drawn lifts and proposed lifts never take part.

The distance of two points is $`d = M \sqrt{(\Delta\lambda \cos\bar\varphi)^2 + \Delta\varphi^2}`$ at their mean latitude $`\bar\varphi`$ (*Local metric frame*); a lift's horizontal length is this distance of its stations.

### Pass-through nodes

**Degree** (definition). Counted over the slope pieces and never over walks, a node $`n`$ has an in-degree $`\delta^-(n)`$ and an out-degree $`\delta^+(n)`$: each slope adds one to the out-degree of its first chain node, one to the in-degree of its last and one to both at each inner chain node. A node that is no lift station with $`\delta^-(n) = \delta^+(n) = 1`$ is a **pass-through node**, unless it is the node of a real run nearest a real lift station no slope holds within $`d_{\text{link}}`$ (*Imported runs and nodes*).

**Lift reach.** With $`L`$ the stations where riders leave a lift, $`B`$ those where riders board one and $`W`$ a set of walks of the walk rule, $`R(W) \subseteq L \times B`$ holds the pairs $`(u, v)`$ such that a path of run sub-edges and walks of $`W`$, no ride and no completing transfer, leads from $`u`$ to $`v`$.

**Joining** (the import of real resorts only). Once the ends are joined, carried on and landed and every crossing shares a node, and before the completing transfers, let $`p_1, \dots, p_m`$ be the pass-through nodes the import made, in the order of their ids, $`W_0`$ the walks of the walk rule and $`W_p`$ those with an end at $`p`$. With $`W \leftarrow W_0`$, each $`p_i`$ in turn is removed with its walks, $`W \leftarrow W - W_{p_i}`$, where $`R(W - W_{p_i}) = R(W_0)`$, and stays with them otherwise. Every unbroken chain of slopes, each next one starting at a removed node the last one ends at, becomes one slope: its chain nodes are its pieces' in order without the removed ones, its line their lines in order, and its sources all of theirs in skiing order; its name, identity and difficulty are those of its single longest original piece, the higher of equal ones, the difficulty held as an edit holds a mapped class (*Graph edits*). A chain stops before a piece that would lead it back to one of its own nodes.

### Core resort

Strongly connected components follow from Tarjan's algorithm (W Tarjan 1972); every component holding both stations of a lift is a **circuit** (definition), $`\mathcal{K} = \{\, K \text{ SCC} : \#\{\ell : \ell \subset K\} \ge 1 \,\}`$, and the circuits that are resorts are the **core areas** $`\mathcal{A} \subseteq \mathcal{K}`$, with $`\mathcal{C} = \arg\max_{K \in \mathcal{A}} \lvert K \rvert`$.

**Resort parts** (ENG, owner design). The islands $`K_1, \dots, K_m`$ of a loaded resort $`r`$ are the circuits holding a real lift it lists, in the order of core areas (*Objects of a core area*). With every circuit counted as a core area, let $`\lambda(r)`$ be the slope and lift length of the objects of its islands and of the loose entities nearest them, and $`\lambda(K_j)`$ the island's own length: that of its objects and of the loose entities a way joins to $`K_j`$ and to no other circuit. $`K_1`$ is a part of $`r`$, and each further island, judged alone, is one where its own share is above the island share $`s_{\text{isl}}`$ (ENG, owner design):

```math
\lambda(K_j) > s_{\text{isl}}\, \lambda(r) .
```

The core areas are the circuits that are a part of some loaded resort or hold no real lift a loaded resort lists; a smaller island is none, so its objects are loose objects of the nearest core area.

With $`R`$ the nodes reached from a core area and $`F`$ the nodes from which a way leads into one, an entity is judged by one stretch $`e = (u \to v)`$: a lift by its stations, and a slope by its stretch of greatest plan length between two consecutive chain nodes, the first of equal ones, so a short tail never marks a slope whose longest stretch lies in a core area. Each entity is exactly one of:

| Property | Definition |
|---|---|
| In core | $`\text{scc}(u) = \text{scc}(v) \in \mathcal{A}`$ |
| Dead end (one-way trip) | not in core, and $`u \in R`$ or $`v \in F`$ |
| Disconnected | not in core, $`u \notin R`$ and $`v \notin F`$: no way from $`v`$ into a core area |

A lift that rides down always lies in a circuit; the properties are undefined while $`\mathcal{A}`$ is empty.

- **Objects of a core area** (definition). An entity in core belongs to its core area, and a loose entity to the core area nearest it in the plane,
- ```math
K(e) = \arg\min_{K \in \mathcal{A}} \; \min\Big(\min_{p \in V(e)} d\big(p, S(K)\big),\; \min_{q \in V(K)} d\big(q, S(e)\big)\Big) ,
```
- with $`V`$ the vertices and $`S`$ the segments of the plan lines. Core areas are ordered by summed lift length, longest first, breaking exact ties, so the figures of all core areas add up to the whole design.
- **Name of a core area** (definition). The names of the loaded resorts it is a part of, joined by a plus, the one listing most of its real lifts first and the first loaded on a tie, and a name two of them share once; a core area that is a part of no loaded resort takes the nearest free place to its highest lift station (*Names*). A name several core areas hold, as the parts of one resort do, is followed in each by its number among them, from 1 in their order, so no two core areas share a name.

## Automatic extension

Inside a polygon $`A`$ the planner searches for **slopes first** and then the lifts that serve them, one round at a time on the extension grid of step $`2h`$.

### Run fields

1. **Sources.** Every network $`A`$ touches (an SCC holding a lift and a node inside $`A`$, grown by earlier rounds); its places a skier without black reaches (*Design patterns*) are the sources: the cells of each non-black run starting at such a place and of such nodes and stations.
2. **Fields.** Per class, two multi-source least-cost fields with the length, grade and cross-slope terms of *Edge cost*, whose predecessor pointers are the slopelines (W Douglas 1994): $`\Phi^{\downarrow}_\kappa`$ on the reversed graph, the cost to ski from $`\mathbf{x}`$ into the network (a new top), and $`\Phi^{\uparrow}_\kappa`$ on the forward graph, the cost to ski from the network down to $`\mathbf{x}`$ (a new valley station). The earthwork term enters when a slopeline is re-routed.

### Candidate stations

With $`\Delta z`$ the drop to the network, $`\alpha`$ the aspect weight and realism $`\psi = \Phi_{\text{ideal}} / \Phi`$, the cost at the target grade over the field cost:

```math
\text{typicality}(\mathbf{x}) = \Delta z \cdot \alpha \cdot \min(\psi, 1) \cdot \min(1, 2F(\Delta z)) \cdot \max_{\tau \in \{\text{chairlift}, \text{gondola}\}} p_{S_{\text{top}},\tau}\, p_{z_{\text{top}},\tau}
```

with $`F`$ the vertical distribution of real chairlifts and the last factor the station commonness (*Commonness of a lift line*).
Candidates are the local maxima of typicality within the suppression radius $`r_{\text{nms}}`$ (LRN: median distance from a real lift top to the nearest other top farther than $`r_{\text{place}}`$), inside $`A`$, with $`\Delta z > 0`$ and $`\psi > 0`$, and at least $`r_{\text{in}} = \min_\tau L_{p1,\tau}`$ from the network.

### Run gates

A slopeline is **re-routed by the router of *Sketch → slope routing***, its ends snapped onto its stations within $`d_{\text{merge}}`$, and draped, measured, labelled and gated on that final line:

| Gate | Threshold |
|---|---|
| Drop | > 0 |
| steep300 | ≤ class cap300 |
| Glide | push $`P \le \varepsilon_z`$ (*Glide*) |
| Earthwork | no unrealistic stretch longer than $`w_{\text{short}}`$ (*Earthwork*) |
| Inside $`A`$ | the whole run |

Length, cross-slope and climbs reject and rank no run beyond the push and earthwork they cost.

**Strictly inside.** A line lies strictly inside $`A`$ iff it meets $`\partial A`$ nowhere and a vertex lies inside. Two closed segments meet iff they cross properly, $`\mathop{\mathrm{orient}}(b_0, b_1, a_0)\cdot\mathop{\mathrm{orient}}(b_0, b_1, a_1) < 0`$ and $`\mathop{\mathrm{orient}}(a_0, a_1, b_0)\cdot\mathop{\mathrm{orient}}(a_0, a_1, b_1) < 0`$, or an endpoint of one lies on the other.

### Lift and system

1. **Type.** The lift runs from the run's network end to its fresh end, of the fitting type (the type rule of *Typical and extreme ranges*) that ranks first by the type mix of *Build loop*.
2. **Lift constraints.** Both stations and the line lie inside $`A`$, the line crosses no lift, the new station lies farther than $`d_{\text{merge}}`$ from every other station (else it is that station), and its line keeps the climb of *Line of a generated lift*. The station separation $`s_{\text{sep}}`$ (LRN: median distance from a real lift top to the nearest station of another lift farther than $`r_{\text{place}}`$) never rejects.
3. **More runs.** Further runs of other classes from or to a new station:
   - are added when distinct (mean gap > $`\delta_{\text{run}}`$, LRN: the p5 mean gap between distinct real runs starting within $`r_{\text{place}}`$ of one top), no shorter than $`w_{\text{short}}`$ and gated, and at an all-black station the first non-black one even when not distinct;
   - include from a new top, per class, the cheapest slopeline to every node of the grown networks below it;
   - fill about $`\nu_{\text{run}} \ell`$ of run at a station whose lift spans $`\ell`$: after its own runs, the shortest slopeline of each lacking class up to $`n_{\text{cls}}`$ classes, then the rest shortest first, each when distinct and unless it overshoots by more than the length still lacking;
   - count once where several classes find the same cells, routed as each;
   - are offered only to a station whose own run and lift form a system.

   **Stations beside a run.**
   - A new station stands on a run of the grown design passing farther than $`d_{\text{merge}}`$ and at most $`d_{\text{link}}`$ away, or at most $`d_{\text{walk}}`$ where the connecting slope would be one piste with a run of its class, moved onto its nearest place; one left beside a run within $`d_{\text{link}}`$ that no connecting slope joins places no system.
   - Every station and run end of a proposal stands where accepting lands it (*Graph edits*): within $`d_{\text{merge}}`$ of a slope line on the line's chain node within $`d_{\text{merge}}`$ along it, the proposal's own nodes on that line counting, else at its foot; a system that accepting would still move a node of, judged with its nodes so landed, places no system.

   **Connecting slopes.** A place on a run and a station inside $`A`$ get a straight connecting slope from the upper end down, gated as a generated run at the class of its steep300, where:
   - they lie within $`d_{\text{walk}}`$, with no cliff and no climb beyond $`\varepsilon_z`$ between them, on gentle ground beyond $`d_{\text{link}}`$;
   - the station is new and the run the grown design's, or the run is new, a station nearest a new run at an end being left to that end's node, and never a station riders do not board beside a new end of the run's own that is no station, which no walk joins to it (*Walks*);
   - a place within $`d_{\text{merge}}`$ of a node is that node, so runs meeting at a node get one connecting slope.

   So no unjoined dead end stays beside a new station: a failing further run is not proposed, a failing station or own run places no system, and a system beside a run of a system admitted in the same round waits for the next round.
   **One piste per run in a system.** The system's runs are merged by *One piste per run* exactly as a join's, easiest class and longest first, in the first of the two orders that keeps its own run. Its **own way down** is its own run's pieces with the runs they ride; a system without one places no system.
4. **Capacity** is that of *Ride time and capacity* at $`n_\tau`$ and never rejects or ranks.
5. **Station sites.** A station's site is every DEM cell centre within $`r_{\text{place}}`$ of its cell's centre:
   - its learned measures are the steepest grade $`g_{\max}`$ and the relief $`h_{\text{rel}} = \max z - z_{\text{station}}`$, each distributed over the stations of the generatable real learning lifts per role, top or bottom (LRN);
   - its rock share $`\rho`$ is the share of its cells steeper than the rock grade $`g_{\text{rock}}`$ (LRN: the steepest DEM-cell grade any real learning run crosses, since ground steeper than every built piste is not skiable), read when a station is planned and never learned, so no learned value depends on another;
   - a proposed station beyond the observed maximum of $`g_{\max}`$ or $`h_{\text{rel}}`$ for its role, or not wholly loaded, is not buildable;
   - within that support, the upper tail of $`g_{\max}`$ times the two-sided tail of $`h_{\text{rel}}`$ ranks a fresh station, and $`\rho`$ ranks only a join's tops (*Connecting resorts*);
   - a station the user places is never refused for its site.
6. **Score.** What a system opens for what its lift costs:

```math
\text{score} = \frac{|A_{\text{new}}|}{\ell_{\text{lift}}} \cdot \Delta z_{\text{lift}} \cdot \alpha \cdot \beta_{P} \cdot \gamma \cdot \chi
```

with

- $`|A_{\text{new}}|`$ the area of the skiable cells in its runs' strip, within $`r_{\text{serve}}`$ of a run and nearest a vertex that is not an end (no half discs beyond its ends), and within $`r_{\text{serve}}`$ of no run of the grown design;
- $`\ell_{\text{lift}}`$ and $`\Delta z_{\text{lift}}`$ its lift's plane length and rise, and $`\alpha`$ the aspect weight of its main run;
- $`\beta_P`$ the purpose weight of its lift on the grown networks, a station within $`d_{\text{merge}}`$ of a run being a stop of it;
- $`\gamma = e^{-\bar P / \varepsilon_z}`$ the glide factor of its runs' mean push and $`\chi`$ their graded share.

No tail probability enters.

### Build loop

- Each round plans its systems on the networks earlier rounds grew and admits its best one; a system only an aerial tram may serve ranks after every system a chairlift or a gondola may serve.
- **Type mix.** Of $`n`$ lifts with $`c_\tau`$ of type $`\tau`$ before the next, the mix with the next of type $`\tau`$ is as common as $`M_\tau = \min\bigl(1,\ 2\,P(X_\tau \ge c_\tau + 1)\bigr), \qquad X_\tau \sim \mathrm{Bin}(n, \pi_\tau)`$, and the fitting types of a line rank, never capped, by $`\pi_\tau \hat f_\tau \cdot M_\tau`$; the score carries no mix factor, and joining lifts count toward their own tool's mix.
- **SCC gate.** Both ends of each run and lift of a system lie in one SCC holding a network $`A`$ touched; every network keeps a component of its own (no SCC of the grown design holds nodes of two networks, and all of a network's nodes lie in one); and every generated top is reached from a network without black, while a black hill whose bottom only black reaches stays. A system whose further runs fail the gate keeps those the gate admits in order and is ranked again.
- **Ranking.** Each system takes the fitting type whose climb its line keeps that ranks first under the current mix and is scored for it; the highest score is picked, systems whose top leads somewhere on the proposals before it first, exact ties in a fixed order.
- **Room.** The skiable cells of a round are those its run fields reach from the grown networks in either direction. The extension holds $`n_{\text{lift}} |S_0|`$ lifts (LRN), with $`|S_0|`$ the area of the lasso's cells within $`r_{\text{serve}}`$ of no run of the design before it, every cell skiable or not, as $`n_{\text{lift}}`$ counts lifts per area of a real domain's hull, and a round admits a system only while $`N_{\text{gen}} + \tfrac{1}{2} < n_{\text{lift}} |S_0|`$ and the system newly serves a cell. The rounds stop when the room is filled or nothing is admitted.
- **Leading somewhere.** On the finished extension, every lift whose top has fewer than two ways on and through which no later system reaches the network is removed with the runs from its top, proposals that then lack a station or fail the SCC gate go too, dependencies are found anew, and this repeats to a fixed point.
- **Dependencies.** A system depends on the earlier systems whose stations it uses and their dependencies, and otherwise on the fewest earlier systems it reaches the network through, found by leaving out groups latest first and halving any group it cannot do without.

### Connecting resorts

On a lasso $`A`$ touching $`m \ge 2`$ networks that hold a whole lift, the planner joins all of them into one network a skier crosses both ways by skiing, walking and riding lifts up, never down, except by the two-way lifts of the last resort. Every new node of a join and every run lies strictly inside $`A`$; a lift's straight line between two stations may pass outside it.
A join is a set of **systems**, each a lift with its own run from its top back to its bottom, offering an arc up by its lift and an arc down by its run alone, and of **runs skied alone**.

- **Stations** are the networks' nodes inside $`A`$, the cells of a square lattice over $`A`$ of spacing $`s_{\text{sep}}/\sqrt{2}`$, or $`s_{\text{sep}}`$ where that lattice holds more pairs within $`L_{\max}`$ than the pair budget $`P_{\max}`$, and the peaks of $`A`$, the highest cells within $`r_{\text{nms}}`$; a lattice cell or peak holding a node is that node, one within $`d_{\text{merge}}`$ of a slope line stands where accepting lands it (*Graph edits*), at its foot or on the chain node it lands on, and one a lift ends at stands on a buildable site for its role (*Station sites*). A station holding nodes of both networks is a start.
- **A system edge** joins two stations within $`L_{\max}`$ whose run could glide, $`\Delta z + \varepsilon_z + \eta_c \ge \mu\,\ell`$ (*Glide*); it offers its lift arc only where the type rule admits a lift whose line keeps its climb, measured at the stations' own positions, and its run arc alone otherwise. Its rarity is $`\rho = -\ln C_\tau`$ of the type of highest posterior.
- **The systems in view.** Systems leaving a top within each compass sector form a group ranked from the lowest bottom up, and those reaching a bottom a group ranked from the highest top down, chairlift and gondola lines before tram-only lines; at depth $`d`$ the first $`d + 1`$ of every group still held are in view, and a system that fails or is excluded brings the next one into view, its run arc staying.
- **The join** is the cheaper of two unions, the cheapest directed path between the networks and then the cheapest path back with the first path's lifts free, or the reverse (W Dijkstra 1959), at the least depth where both exist, found by bisection. With $`n`$ stations, $`\rho_{\max}`$ the largest rarity and $`\delta = 1 - \gamma\chi`$ the deficit of a system's run (1 until routed), a lift arc costs $`1 + (\rho / \rho_{\max} + \delta) / (2(2n + 1)^2)`$, a run arc $`(1 + \delta)/(2(2n + 1)^2) + \beta/(2n + 1)`$ with $`\beta = 1`$ while its run is black or unrouted and 0 once routed blue or red, and a lift ridden free costs $`(1 + \delta)/(2(2n + 1)^2)`$. As the two paths hold at most $`2n`$ arcs, the fewest lifts come first, then the fewest black runs across, then common lifts, gliding and normally graded runs and the fewest runs; an unrouted run ranks as the worst routed one, and every bound restarts when a cost is learned. Run arcs of edges no lift may serve join only where no other join exists.
- **Each system's run** is the cheapest slopeline of an admitted class from top to bottom, re-routed and gated by *Run gates* on its final line, its ends on the system's stations, entered at rest at its lift's top (*Glide*): first the easiest of blue and red whose slopeline keeps that class's cap on the planning terrain, else the hardest of them with a slopeline, black only where neither has one, then the others in the order blue, red, black; the first that passes is kept. The slopelines from one top come from one search bounded by a cost doubling from the plane distance to the farthest bottom until every bottom is reached or no new cell is. Each lift is the joining lift of the admitted types, highest posterior first, the one the type mix admits else the first, whose line keeps its climb, its stations inside $`A`$ and its line in conflict with no lift, at $`n_\tau`$.
- **Failures.** Lifts are checked before runs: one with a station outside $`A`$, conflicting with a design lift or fails its climb loses its lift arc. A system with no admitted run leaves the graph, and a lift conflicting with an earlier join's lift loses its arc for this join only. Each step builds the cheapest join together with one alternative per system it uses, and every bound of the search restarts from depth 0 and cost 0 when a system comes into view.
- **Conflicting pairs.** Two systems of one chain whose lifts conflict exclude only the chains riding both: the branch splits into one without each (W Lawler 1972), each from depth 0, and a branch leaves when no chain is left with everything in view.
- **One run per line.** A run of a built join that a longer run from the same start follows within $`\delta_{\text{run}}`$ on average and passes at its end within $`d_{\text{merge}}`$ is left out, its end becoming a stop of the longer run; runs are compared longest first.
- **No braids.** A run braids with a longer run of the join or a design run that it properly crosses at least twice beyond $`d_{\text{merge}}`$ from its start, each crossing farther down both lines; the braid spans the first to the last crossing, widened to the stretch where the two are one piste.
  - **Nodes.** The run meets the other line at a node near the foot of the first contact and leaves it at a node near the foot of the last, a node within $`d_{\text{merge}}`$ being that node; the piece above or below is left out where the other line carries the skier past the run's start or end.
  - **Pieces.** A piece is the run's own line up to where it leaves it, within the short window around the contact, then a crossing routed for its class along the straight sketch to the node, or straight where closer than one step.
  - **Gates.** Every piece passes *Run gates*, a piece below entered with the head carried down the other line, and is no piste with that line; a branch, a piece below or one above from a node where the run left another line, is no shorter than the short window. Otherwise the node steps along the other line by $`d_{\text{merge}}`$ out to the short window, nearest first.
  - **Fallback.** Where no piece below holds or it is shorter than the short window, the skier continues on the other line; where no other piece holds, the run is refused.
  - Runs are taken longest first, and every piece is examined again.
- **One piste per run**.
  - **Overlap.** A run's belt is its centreline widened by half its width $`W`$ (*Slope width*); two belts overlap where the centrelines lie closer than the sum of the half-widths, measured from every vertex of each to the other's segments and ending exactly where that margin crosses zero. Overlaps parted for less than the short window are one braid, unless the ground between the branches rises more than $`\varepsilon_z`$ above both (a hill).
  - **Side by side.** Two runs lie side by side where they braid, both running down, for more than the short window along either line; there the run is one piste with the other, ending at a stop where its belt meets the other's and starting again as a branch where they part, its pieces built and held as in *No braids*.
  - **Riding the design's pistes.** Once the joins are chosen, a run of a join that ends on the interior of a piste of the design, farther than $`d_{\text{merge}}`$ along it from the piste's ends, and whose vertices before that end stay within $`\delta_{\text{run}}`$ of the piste, running down it the same way, for longer than the short window, ends instead at a new node on the piste at the foot of the first of those vertices and rides the piste from there; a run that leaves such a piste starts likewise at the foot of the last of its vertices within $`\delta_{\text{run}}`$ of it, as two runs closer than distinct runs are one piste. A piece that fails the run gates, or whose node lies outside $`A`$, leaves its run as it was, and no join chosen changes.
  - **Order.** Runs are taken easiest class and longest first, and a refused run is left out whole. Where runs are left out, the merge runs again with them first in their class, and the first order that holds is taken: one that still joins the networks, keeps every lift's own way down and crosses at no harder class. A join holding in neither order is none; of the runs the first order leaves out, those the design's pistes refuse on their own leave the search of that pair with their systems, and one refused only beside another run of the join leaves it only together with that join's lifts, as two conflicting lifts do.
- **Shared stations.** A new station within $`d_{\text{link}}`$ of another lift's station, over known ground climbing $`c \le h_{\text{transfer}}`$ in each direction (*Walks*), moves onto it, nearest first, and the join is built again, kept only when every system still builds and the networks are joined.
- **Landing.** Every node a join makes or moves lands as an extension's nodes do (*Stations beside a run*); a station that would land on a chain node of a line is that node or is not moved there, and a node where runs meet (*No braids*) stands on a line's chain node within $`d_{\text{merge}}`$ along it, else at its foot. A run of the join passing a node of the join within $`d_{\text{merge}}`$, farther than $`d_{\text{merge}}`$ along it from its ends, is led through that node and split there into pieces, each gated, the lower entered with the head carried down the upper; a last piece shorter than the short window leading to a node nothing else of the join reaches is left out, the run ending at the node it passes, and where another piece fails or is shorter than the short window the run stays whole; the pieces are kept only while the networks stay joined and no more runs lie side by side. A join of which accepting would still move a node, merge it into another or lead a line through one, all nodes landed as accepting lands them, is no candidate; such a two-way lift cannot be built, and such a further run is not kept.
- **The search budget.** Each verifying round routes its runs in one or two passes, promising classes first; the search routes at most $`B_{\max}`$ passes (the bound within which the must-join pairs join on every lasso), a round that could pass it is not started, and from then on no chain search runs again; a pair left unjoined is joined by the last resort.
- **Stations where the runs part**: after one piste per run, a new top moves down to where its runs split and then a new bottom up to where they meet.
  - **Paths.** A station's paths are every way along the join's runs away from it, down from a top and up from a bottom, branching into every run leaving within $`d_{\text{merge}}`$; of two or more, the first is the **trunk**.
  - **Split point.** The least arc $`s`$ along the trunk of its last vertex before its belt parts from another path's belt, capped by the first point within $`d_{\text{merge}}`$ of an end of another run of the join, of a path's unconnected far end or of another lift's station; within $`d_{\text{merge}}`$ of the station it is the station.
  - **Move.** The station moves to the trunk at $`s`$, else to $`s - d_{\text{merge}}`$, $`s - 2 d_{\text{merge}}`$ and on while beyond $`d_{\text{merge}}`$; a top also tries the crest point its lift lines move it back to when that lies within $`d_{\text{merge}}`$ of the trunk point. Runs wholly above the new point go, runs passing it are cut and gated anew, runs below stay, and every lift is rebuilt as the joining lift of its new line, never a tram where a chairlift or gondola stood.
  - **Hold.** A move holds when the cuts pass, every lift keeps its climb and own run, the networks join and no two runs become one piste; otherwise the station stays, ranking its join lower. A mid-station, and a station a run of the join reaches at a top or leaves at a bottom, stays.
- **The join built** (least landscape development, W Alpine Convention Tourism Protocol Art. 14(2)).
  - **Candidates.** The first chain that builds whole opens them: each built chain is excluded, and the search builds every further chain of no more lifts whose runs are routed already and, while every candidate needs black, every chain of any number of lifts that skis no routed black run, stopping at a chain of more lifts or one needing an unpromising route. A candidate crossed only on black is no join, and the runs routed black it skis across leave the search.
  - **Order.** The fewest lifts; the easiest crossing, the least class $`c`$ at which the networks lie in one SCC over the lifts ridden up, the walks and the slopes up to $`c`$; the fewest stations left above where their runs part; the fewest new tops on a rocky crest, a site with $`\rho > 0`$ and $`h_{\text{rel}} \le \varepsilon_z`$, ranked and never refused; the least built length $`\sum_{\text{lifts}} \ell + \sum_{\text{runs}} L`$; the first found.
- **Further runs from the new tops**. Once joined, every new top opens the blue and red runs the terrain offers in every other direction, each ending where it first meets the design; no lift is added for them.
  - **Slopelines.** Per class, one per king step off the top, continued by the class's field down to the nearest place within $`d_{\text{merge}}`$ of a node or run not leaving the top, plus the top's least-cost slopeline to every such place, cut where it first meets one.
  - **Parting.** A line's heading points to its point the short window $`L_w`$ down it; two lines at angle $`a`$ with half-widths $`h`$, $`h'`$ part within the short window where $`2 \sin(a/2) > (h + h') / L_w`$.
  - **Choice.** Slopelines are taken farthest heading first, with the narrowest half-width, and one not parting from all taken before is not routed; the rest are routed, snapped and gated, then kept, farthest heading first, when blue or red, no shorter than the short window, parting by the built half-widths, beyond $`\delta_{\text{run}}`$ on average from each run of the top, and neither braiding nor lying beside a run of the design or the joins.

The networks are joined pair by pair, the largest pair first. When the networks left cannot all be joined and lifts of a join conflicted with systems their searches tried, that join is searched again for its cheapest chain without all of those lifts and every later join anew; otherwise the next pair is joined first, and when no pair is left the step before is searched again, each repeat excluding the chain it replaces.

**Two-way lifts, the last resort** (a lasso touching two or more networks always joins them). When no sequence of joins ends with one network within the budget, the search runs again and a pair no chain of systems joins may be joined by **two-way lifts** of the generatable types (gondola and aerial tram, a gondola becoming a 3S lift by the type rule's last step), ridden down as well as up and without a run of their own: the cheapest undirected path at the lift-arc cost with $`\delta = 0`$ (W Dijkstra 1959) over the system edges and the station pairs whose run could not glide, each lift of a two-way type its line admits, highest posterior first, its stations inside $`A`$, conflicting with no earlier lift and keeping its climb. Where no such path exists, the pair is joined by the fewest two-way lifts a user could place: one between nodes of the two networks inside $`A`$, else two through a station holding no node, of equally many those conflicting with no lift first and then the shortest, each of the two-way type of highest posterior whose line lies on known terrain and holds its type's shortest length (*Graph edits*); only a lasso where not even such a lift fits is refused. Two conflicting lifts of one chain branch the search, each branch without one of them.

## Graph edits

Every derived quantity (route, class, width, capacity, pylons, core membership) is recomputed from the geometry after every edit.
A real slope's mapped difficulty, a real lift's published capacity, a real chairlift's or surface lift's published persons per carrier, and a difficulty, a circulating lift's capacity or a chairlift's or surface lift's persons per carrier the user sets are taken as given instead; a capacity holds until an edit changes the lift's geometry or type, and persons per carrier until an edit changes its type.
An edit makes a line of steep300 $`s`$ **steeper** when its new $`s'`$ satisfies $`(s' - s) \cdot w_{\text{long}} / 100 > \varepsilon_z`$.
A mapped or set class $`\kappa`$ holds while the edited line keeps $`s' \le \text{cap300}_\kappa`$ or is not made steeper, and beyond both the slope takes its class from the terrain; an edit that leaves a line beyond the black cap that it made steeper or newly built is refused.

- **Node move.** Every endpoint in the moved node's cluster moves with it: each lift ending there is rebuilt, and each run through it is re-routed with its previous line resampled to the $`n_{\text{sk}}`$-point sketch the corridor is learned on and only the moved end replaced, as its own class and as the next steeper class only where its own has no admitted route.
A run or lift joined to the node only by a walk stays. A run with no descending route to the new position keeps its geometry exactly and detaches at its old end; nothing is interpolated.
- **Snapping.** A node moved within $`d_{\text{merge}}`$ of another node merges with it; else within $`d_{\text{merge}}`$ of a path's centreline, the nearest such path is split there by an insert and the node merged onto it, and a placed station lands the same way.
On every change, every station and slope end lands so on each path passing within $`d_{\text{merge}}`$, nearest first (an imported run end stays where landing would add more than $`\varepsilon_z`$ of push, *Glide*), and slopes that cross share a node, so a saved design loads as saved.
- **The final line.** Wherever a routed run's end is placed onto a node after routing, its final line must pass the router's admission: drop > 0 and steep300 ≤ cap300 of its class, on known terrain. A sketch whose two ends snap to one node is infeasible.

**Chain operations.** A path is a chain $`[n_0, \dots, n_N]`$ whose segments each join two distinct nodes:

- **Merge:** the nodes become one at the median of their positions; infeasible above a span of $`d_{\text{walk}}`$ and when a re-routed incident segment has no descending route; zero-length segments collapse.
- **Delete:** an interior node fuses its two segments, a clean endpoint of a multi-segment path trims that end; lift stations, shared junctions and sole segments are infeasible.
- **Cut:** removes the segment between two adjacent nodes, splitting the path.
- **Insert:** splits the centreline at a projected point by a new node, or yields the chain node within $`d_{\text{merge}}`$ along it.

## Route planning

For a difficulty cap $`\kappa_{\max}`$, harder slopes are **removed before searching**; walks and lifts stay. Each criterion is a lexicographic order of whole-number costs, counted in units of the position resolution (ENG):

| Criterion | Costs, most important first |
|---|---|
| Fewest lifts | lift rides, a ride down counted as one; rides down; distance skied and weighed distance walked |
| Shortest slope | rides down; distance skied and weighed distance walked; total drop $`\sum_e \lvert\Delta z_e\rvert`$ over its slopes |

A walk $`u \to v`$ of length $`L`$ weighs $`w_\downarrow L`$ where $`z_v \le z_u`$ and $`w_\uparrow L`$ where it climbs, with the prescribed walk weights $`1 < w_\downarrow < w_\uparrow`$.

Each order is solved exactly with shortest-path searches (W Dijkstra 1959): with $`n`$ nodes, the $`k`$-th search minimises $`c_k(e)\,n + 1`$ over the edges left, $`D_k(v) = \lfloor \mathrm{dist}_k(v) / n \rfloor`$ is the least total of $`c_k`$, and only the edges with $`D_k(u) + c_k(e) = D_k(v)`$ go on to the next cost.
A route never leaves a slope to rejoin it farther down, enforced in the search as a shortest path with resource states (W Irnich and Desaulniers 2005): where the least route breaks the rule, the edge it left the slope by is remembered, and the search repeats over states of a node and the highest point each remembered slope was left at, dropping a state dominated by an earlier one at its node, until no rule is broken.
A route needs two different nodes; where no cap has one, the components name the cause: no chain joins the networks, only the way back exists, or no chain leads between the nodes in their shared network.

### Signs for a guest

A guest leaves a node along a slope edge or a lift ride, never a walk, and may ride any lift down from its top; a lift's boarding stations, which the signs count, are those the design allows: its bottom and, for a lift that rides down, its top.
**Sides.** At a node where slopes part, a skier facing the leaving slopes looks against the middle of the widest gap between their directions; ordered left to right by their turn from that heading, they split into a left and a right side at the widest gap between neighbours that lead on to different nodes. A side $`S`$ lists the lifts $`\ell`$ along its innermost slope way $`e = (u, v)`$, the one its top board names, in increasing order of $`D_\ell(S) = L_e + \min_{b \in B_\ell} d(v, b)`$, with $`L_e`$ the length of $`e`$, $`B_\ell`$ the boarding stations of $`\ell`$ and $`d`$ the least total length of a path over slope and walk edges alone that never touches $`u`$ again, $`D_\ell(S) = \infty`$ where none exists (W Dijkstra 1959); equal distances go by name, and the side keeps the first $`n_{\text{sign}}`$ distinct lifts of finite distance; a side reaching no lift names its own runs.
**Which forks.** A sign stands at a fork exactly where its choice matters, judged by the two ways its top boards name, the left side's innermost slope edge and the right side's, $`S \in \{L, R\}`$ with $`\bar S`$ the other. With $`c_S(x)`$ the least cost from the node $`u`$ to a node $`x`$ along way $`S`$, its edge out of $`u`$ and then any path over slope and walk edges, each walk weighed as in *Route planning* and a loop back through $`u`$ allowed (W Dijkstra 1959), and the ramp $`\mathrm{ramp}(x; a, b) = \min\bigl(1, \max\bigl(0, \tfrac{x - a}{b - a}\bigr)\bigr)`$, which is 1 at $`x = \infty`$:
- **Commitment.** A lift $`\ell`$ that only side $`S`$'s board lists costs a wrong turn $`\omega_\ell = \mathrm{ramp}\bigl(\min_{b \in B_\ell} c_{\bar S}(b) - c_S(b^\ast);\ d_{\text{link}}, d_{\text{walk}}\bigr)`$, with $`b^\ast`$ the boarding station of $`\ell`$ that $`c_S`$ reaches first, and nothing where the centre of the plan of $`b^\ast`$ stands within $`d_{\text{merge}}`$ of $`u`$, a station at the fork. The commitment is $`C = \max\bigl(\max_\ell \omega_\ell,\ [\kappa_L \ne \kappa_R]\bigr)`$: all of it where the two top boards differ in difficulty $`\kappa`$, so a skier chooses between them.
- **Length.** A way's own places are the nodes $`x \ne u`$ it reaches along slope edges alone, never through $`u`$, each at a slope length $`s_S(x) < c_{\bar S}(x)`$ by a shortest way through its own places, so it runs on through every fork and a short way into the next fork counts with its ways on; it runs $`\zeta_S = \min\bigl(d_{\text{link}}, \max_x s_S(x)\bigr)`$, and the fork's length is $`\Omega = \mathrm{ramp}\bigl(\min(\zeta_L, \zeta_R);\ d_{\text{merge}}, d_{\text{link}}\bigr)`$.
- **Apart.** The two ways meet again after $`m = \min_{x \ne u} \max\bigl(c_L(x), c_R(x)\bigr)`$; two ways with $`m \le d_{\text{link}}`$ are pistes of one groomed area that all reach each other.

A sign stands where $`m > d_{\text{link}}`$ and $`C\,\Omega \ge u_{\text{sign}}`$, the keep share (ENG, owner design); the signs of such forks then merge as *Place* states.
**Place.** The sign stands where the two sides' innermost slopes first lie apart, each continued from its slope's end along the straightest slope leaving it that it has not yet run along, until none leads on. Along both, at equal distances $`s`$ from the node in steps $`\Delta s`$ (CHOICE), the foot stands at the first $`s`$ where the gap between their centre lines exceeds the sum of their half widths and the middle of the snow between their edges lies off every slope's belt (farther from each segment than half its width there), inside no station's plan, and in the fork, right of the left slope and left of the right one, each judged at its nearest point by its direction there; its left side's boards point left and its right side's right, both sides from the same top row down. Where no such $`s`$ exists, the foot stands at the place nearest the node off every belt and inside no station's plan, sought on circles of radii $`k\,\Delta s`$, $`k = 1, 2, \dots`$, each with places $`\Delta s`$ apart taken outward both ways from the bisector of the slopes' directions at the node, first within the angle between the two directions, out to the farther slope's end, and only then all round, at the node's height. Signs whose feet lie within the wider piste width of a sign of more slopes merge into that sign. Each sign faces the skiers arriving from above: its reader looks along the sum of the directions of the runs arriving at the node, each over its last piste width; where no run arrives, along the sum of the directions of the lifts arriving there, each from the station it leaves to the one it reaches; where neither, along the bisector of the two slopes' directions that places its foot.

**Piste markers.** A slope's markers stand on its two edges, its centre line offset by half its width either side, square to the line, only where that edge lies off the belt of every other slope of the design, judged every $`\Delta m`$ (CHOICE) along the slope.
A ride shows its own lift.
The guest's speed along its heading follows the glide model (*Glide*): gravity along the snow's grade, the ski–snow friction $`\mu`$ and the air drag $`\beta`$; each skating push sets its speed $`v`$ to $`\max(v, v_{\text{push}})`$ with $`v_{\text{push}} = v_{\text{surface}}`$, the surface lift's line speed.
A guest holding forward tucks, with the lower drag $`\beta_t`$ and no push of its own, and tops out where $`g(\sin\theta - \mu\cos\theta) = \tfrac12 \beta_t v_t^2`$ on a grade $`\tan\theta`$; untucked it runs with the upright drag $`\beta`$, never braked to $`v_c`$.
Its top speed is the prescribed tucked top speed $`v_{\text{blue}}`$ on the typical blue grade $`t_{\text{blue}}`$ and $`v_{\text{rb}}`$ on the typical red or black grade $`\tfrac12(t_{\text{red}} + t_{\text{black}})`$, the class targets $`t_\kappa`$ (*Learned run rules*); $`\beta_t`$ fits both alike in log speed:

```math
\beta_t = \sqrt{\beta_{\text{blue}}\,\beta_{\text{rb}}}, \qquad \beta_k = \frac{2g\,(\sin\theta_k - \mu\cos\theta_k)}{v_k^2}, \qquad \theta_k = \arctan\frac{t_k}{100}
```

A guest set down in the air falls straight down by the same glide model on a vertical way with no snow under it, $`\dot v = g - \tfrac12 \beta v^2`$, its speed approaching $`\sqrt{2g/\beta}`$, until it reaches the snow, where it stands at rest.
A guest lifting off into a flight rises straight up by the same model mirrored, $`\dot v = -g - \tfrac12 \beta v^2`$, from the speed $`v_0 = \sqrt{(2g/\beta)\,(e^{\beta h_f} - 1)}`$ that brings it to rest at the lift height $`h_f`$ (CHOICE) above where it lifted off.
A guest boards a lift only by choice, within the merge distance $`d_{\text{merge}}`$ of its station in plan, whatever their heights.

## Names

Every generated slope and lift is named after a real point of the map near it and the neutral noun of its kind, with a place no other generated name holds and never a number.

- **Segments.** A name is read in NFC without format characters (Unicode category Cf). It splits into station segments at a spaced hyphen or dash and at the commas of a list of places, and a trailing Arabic or Roman number of a segment is its ordinal.
- **Places.** A real point is a named peak, saddle, col, ridge, valley, hut, lake or locality of the map within the terrain window of a resort of the design, at its mapped position (a line or outline at its vertex nearest its mean vertex). Real points are the only places of generated objects; a resort name's segments name only core areas.
- **Choice.** A lift is named from its top, a slope from its start and end, places ordered by distance from the nearest anchor (W equirectangular) and a place holding a digit naming nothing. Each place gives the candidate place + Lift or place + Run.
- **Uniqueness.** The **place parts** of a name are its segments without type noun and ordinals, in lower case. The name is the first candidate whose place parts equal none of a real name and neither contain nor lie inside any of another generated or user-set name; when every place is taken, the object gets no name. Unnamed lifts, then slopes, are named in id order.

## Validation

### Protocol

- **Validation set:** continuing the learning order, the first $`N_{\text{val}}`$ areas in AT/CH/FR/IT/DE with a piste length inside the validation range, at least $`n_{\text{val}}`$ lifts and a bounding box in the validation box of longitude and latitude, sharing no feature with the learning set or an earlier validation area (CHOICE). No learned value is fitted on it, and every threshold below is MEAS on it.
- **Router:** *Router accuracy with a forced class*.
- **Pylons:** every real validation lift (*Pylon placement*).
- **Half rebuild:** with each feature at its length-weighted centroid, the features on one side of the median lift centroid along their long axis are kept, and the box of the hidden ones is $`A`$. An attempt is an *opportunity* when a kept core area has a node in $`A`$ and the hidden half holds a real generatable lift; an *empty* attempt proposes nothing and is counted apart. *Recall* is the share of hidden serious lift tops matched one to one (W Kuhn 1955) to generated tops within the recall radius $`r_{\text{rec}}`$; *coverage* the share of hidden run length within the coverage radius $`r_{\text{cov}}`$ of a generated run (both match radii CHOICE) and *precision* the reverse, over pieces of at most one routing step; *usefulness* the share of opportunity attempts proposing a system.
- **Names:** every real lift and run whose map name yields a place is named by the rule from every other place, its own left out; the *score* is the share named after a place of its real name, beside the *baseline* chance of a random place no farther than the nearest right one and the score of one-segment lift names anchored at the bottom; the extraction *precision* is the share of real places in a random sample of $`n_{\text{pl}}`$ extracted places (CHOICE), labelled by inspection; and the *distance* from each new object of the half rebuilds and connect cases to its place is reported (MEAS).
- **Connecting resorts:** each must-join pair names a top station in each of two resorts: Piz Val Grondabahn (Ischgl) and Champatsch I (Scuol), Gampbergbahn (Ski Arlberg) and Alblittkopfbahn (Kappl), and Furglerblick (See) and Pezidbahn (Serfaus Fiss Ladis). The lasso is the box around the two stations padded by the pair's own padding, plus $`n_{\text{seed}}`$ lassos whose sides each shift by up to the jitter share $`j_c`$ of the padding, one per seed (CHOICE). A pair is *joined* when afterwards both stations lie in one SCC of the graph without downhill lift rides.

### Half-rebuild results

| Metric | Definition (MEAS) |
|---|---|
| Attempts | half-rebuild attempts, opportunity and empty ones counted apart |
| Usefulness | share of opportunity attempts that propose a system |
| SCC gate | non-empty attempts whose proposal passes the SCC gate, out of all non-empty attempts |
| Systems per resort | median admitted systems per attempt |
| Recall @ $`r_{\text{rec}}`$, Coverage @ $`r_{\text{cov}}`$, Precision @ $`r_{\text{cov}}`$ | medians over the attempts |
| Generated mix | count and share of generated chairlifts, gondolas, 3S lifts among them, and aerial trams, against $`\pi_\tau`$ |

Medians include empty attempts.

### Regression thresholds

The minimum bar every re-learning and model change keeps, each threshold $`\theta`$ MEAS (*Protocol*):

| Model | Threshold |
|---|---|
| Learning | every learned and derived value of a fresh learning pass within the relative tolerance $`\theta_{\text{learn}}`$ of the published value (class boundaries within $`\theta_b`$ percentage points), every text equal; two passes write the same values |
| Router | routed share ≥ $`\theta_{\text{routed}}`$; median distance to the real run ≤ $`\theta_{\text{dist}}`$; every returned run within its class cap300; automatic difficulty within one class of the mapped label for a share ≥ $`\theta_{\text{label}}`$ |
| Lifts | a share $`\ge \theta_{\text{strict}}`$ of the real validation lifts of $`k_L\,s_{\min}`$ or more strictly feasible over the shown ground of their whole loaded resort; clearance and span per type; catenary mid-span sag $`f = \text{sag}\cdot L`$; the reversible-tram capacity formula |
| Connectivity | SCC gate cases; every automatic walk keeps the walk rule, a climb beyond $`\varepsilon_z`$ only on a completing transfer (*Walks*) |
| Automatic extension | usefulness ≥ $`\theta_{\text{use}}`$; SCC gate in every non-empty attempt; every generated element strictly inside $`A`$; every generated lift strict and in its type's extreme range; the generated mix over lines both a chairlift and a gondola may serve within $`m_\tau(n)`$, the p99 of $`X_\tau`$ (*Build loop*), of the learned shares, reported and never a bar |
| Names | every generated object of the half rebuilds and connect cases keeps the naming rule (*Names*) |
| Connecting resorts | each must-join pair joined on its own lasso, every time, by built slopes and never by a lift ridden down, with both top stations in one SCC over the lifts ridden up, the walks and the slopes, a crossing only on black a warning, never a miss; the Zugspitze and Ehrwald alone joined with no slope, by lifts ridden down; no pair of proposed runs lying side by side as one piste, with each other or with a run of the design |

## Protocol register

These values fix only the experiment, never a planning value, except the terrain resolution.

| Area | Protocol values (CHOICE) |
|---|---|
| Terrain resolution | the routing and resample step $`h_1`$ and the difference step $`h_1 / 2`$ (*Local metric frame*) |
| Learning and validation | the learning set (*Learning from real resorts*); the validation set, the half split, the match radii and the connect lassos (*Validation*); the router validation runs and sketches (*Router accuracy with a forced class*) |

## References

- Medek, M., *Ski Resort Designer*: belt model, side slope, edge cut and fill, minimum and maximum belt widths per difficulty: https://github.com/MichaelMedek/ski-resort-designer
- FIS, *International Competition Rules, Book IV, Joint Regulations for Alpine Skiing* (2022), rules 702.3, 802.2, 902.1 and 1002.1, course widths: https://assets.fis-ski.com/f/252177/7e44d6152b/icr_nov2022_1.pdf
- SKUS RABU 2025 (Richtlinien Schneesportanlagen) §14, §18, §20–24: https://www.skus.ch/de/recht-2.html
- ÖNORM S 4611 classification excerpt, Tirol Pistengütesiegel report: https://www.tirol.gv.at/fileadmin/themen/sport/berg-und-ski/downloads_berg_und_ski/guetesiegel/Pistenguetesiegel_Bericht.pdf
- DIN 32912 / ÖNORM S 4610: https://de.wikipedia.org/wiki/Skipiste
- Alpine Convention, Tourism Protocol (2005), Art. 12 and 14: *Official Journal of the European Union* L 337, 43–48: https://www.alpconv.org/fileadmin/user_upload/Convention/EN/Protocol_Tourism_EN.pdf
- *Piste*: https://en.wikipedia.org/wiki/Piste
- Wikipedia: *Schlepplift* https://de.wikipedia.org/wiki/Schlepplift, *Sesselbahn* https://de.wikipedia.org/wiki/Sesselbahn, *Pendelbahn* https://de.wikipedia.org/wiki/Pendelbahn
- EN 12929-1:2015+A1:2022 (title and scope only; not freely published, so none of its clearances is used)
- OpenStreetMap, *piste:type=connection*: https://wiki.openstreetmap.org/wiki/Tag:piste:type%3Dconnection
- OpenStreetMap, *Piste Maps* (piste:type, direction of downhill ways): https://wiki.openstreetmap.org/wiki/Piste_Maps
- EuroGeographics, *EuroDEM*: https://eurogeographics.org/maps-for-europe/
- Wolfsperger, F., Meyer, F., Gilgien, M. (2021). The snow-friction of freestyle skis and snowboards predicted from snow physical quantities. *Frontiers in Mechanical Engineering* 7:728722. doi:10.3389/fmech.2021.728722
- Shealy, J. E., Ettlinger, C. F., Johnson, R. J. (2005). How fast do winter sports participants travel on alpine slopes? *Journal of ASTM International* 2(7). doi:10.1520/JAI12092
- Catenary: https://en.wikipedia.org/wiki/Catenary
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. doi:10.1007/BF01386390
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. doi:10.1137/0201010
- Mitra, G., Wolfenden, K. (1968). A computer technique for optimizing the sites and heights of transmission line towers — a dynamic programming approach. *The Computer Journal* 10(4), 347–351. doi:10.1093/comjnl/10.4.347
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2(1–2), 83–97. doi:10.1002/nav.3800020109
- Bentley, J. L., Yao, A. C. (1976). An almost optimal algorithm for unbounded searching. *Information Processing Letters* 5(3), 82–87. doi:10.1016/0020-0190(76)90071-5
- Lawler, E. L. (1972). A procedure for computing the K best solutions to discrete optimization problems and its application to the shortest path problem. *Management Science* 18(7), 401–405. doi:10.1287/mnsc.18.7.401
- Irnich, S., Desaulniers, G. (2005). Shortest path problems with resource constraints. In *Column Generation*, Springer, 33–65. doi:10.1007/0-387-25486-2_2
- Penalty method: https://en.wikipedia.org/wiki/Penalty_method
- Chaikin, G. M. (1974). An algorithm for high-speed curve generation. doi:10.1016/0146-664X(74)90028-8
- Catmull, E., Rom, R. (1974). A class of local interpolating splines. In *Computer Aided Geometric Design*, Academic Press, 317–326. doi:10.1016/B978-0-12-079050-0.50020-5
- Douglas, D. H. (1994). Least-cost path in GIS using an accumulated cost surface and slopelines. *Cartographica* 31(3). doi:10.3138/D327-0323-2JUT-016M
- Tobler, W. (1993). *Three presentations on geographical analysis and modeling*, NCGIA Technical Report 93-1; Tobler's hiking function: https://en.wikipedia.org/wiki/Tobler%27s_hiking_function
- Alberti, G. (2019). *movecost*. doi:10.1016/j.softx.2019.100331
- Zevenbergen, L. W. & Thorne, C. R. (1987). Quantitative analysis of land surface topography. doi:10.1002/esp.3290120107
- Mitterwallner, V., Steinbauer, M., Mathes, G., Walentowitz, A. (2024). Global reduction of snow cover in ski areas under climate change. *PLOS ONE* 19(3). doi:10.1371/journal.pone.0299735
- Scott, D. W. (1992). *Multivariate Density Estimation: Theory, Practice, and Visualization*. Wiley, New York.
