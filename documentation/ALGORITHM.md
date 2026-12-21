# 🏔️ Algorithms: Ski Resort Designer v2

This document is the mathematical theory of the planner: terrain, slope routing, difficulty, width, lifts and pylons, connectivity, capacity and automatic extension, and how each model was validated.

**Provenance tags.** Every constant carries exactly one tag. Final values are only learned from real data (LRN) or derived from engineering practice, norms and theory (ENG, W); a hand-tuned CHOICE value is not final and is replaced by a learned or derived one.

| Tag | Meaning |
|---|---|
| ENG | Established ski-area engineering design value (lift types, pylon spacing and clearance, cable sag, piste width, snap distances) |
| LRN | Learned from 60 real Alpine resorts (*Learning from real resorts*) |
| W | Literature or norm, listed in *References* |
| MEAS | Measured on the held-out validation set (*Validation*) |
| CHOICE | Hand-tuned value awaiting replacement by a learned or derived one, listed in *Free-parameter register* |

**Numbers.** A learned (LRN) or measured (MEAS) quantity is stated by its symbol and its definition, the statistic, population and percentile that fix it, and its value is a result of the data, not of the theory. Every number in this document is an engineering or norm value (ENG, W), a free parameter (CHOICE), a regression threshold, a fixed property of the terrain grid or a mathematical constant; where a norm or a published source gives a typical range for a learned quantity, that range is stated with its source.

---

## Table of contents

- [Notation](#notation)
- [Terrain model](#terrain-model)
- [Learning from real resorts](#learning-from-real-resorts)
- [Polyline geometry](#polyline-geometry)
- [Sketch → slope routing](#sketch--slope-routing)
- [Difficulty classification](#difficulty-classification)
- [Slope width](#slope-width)
- [Lifts: types, catenary, pylons, capacity](#lifts-types-catenary-pylons-capacity)
- [Resort graph and connectivity](#resort-graph-and-connectivity)
- [Automatic extension](#automatic-extension)
- [Graph edits](#graph-edits)
- [Route planning](#route-planning)
- [Names](#names)
- [Validation](#validation)
- [Free-parameter register](#free-parameter-register)
- [References](#references)

---

## Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $\lambda, \varphi$ | Longitude, latitude | ° |
| $x, y$ | Local east/north coordinates | m |
| $z$ | Elevation | m |
| $S$ | Terrain steepness $100\,\lVert\nabla z\rVert$ | % |
| $g$ | Along-track grade (positive = downhill) | % |
| $c$ | Cross-slope perpendicular to travel | % |
| $L$ | Horizontal length | m |
| $Q$ | Lift capacity | persons per hour (pph) |
| $n$ | Persons per carrier (chair or cabin) | — |
| $W$ | Slope width | m |
| $\kappa$ | Run class (novice, easy, intermediate, advanced, expert) | — |

Grades are percentages throughout: $100\%$ is $45°$.
A **run** is a directed polyline $\mathbf{p}_0, \dots, \mathbf{p}_n$ in the plane with a class; a **lift** is a directed straight segment between two stations with a type.

---

## Terrain model

### Elevation grid

Terrain is a geographic elevation grid $z_{i,j}$ with 2″ cells, the published grid spacing of the product (W EuroDEM), which is ≈ 42 m × 62 m at 47° N, and an upper-left tie point $(X_0, Y_0)$ in arc-seconds of longitude and latitude, a property of the published grid that is read from it, never set.
A geographic point maps to fractional grid coordinates by

```math
\text{col} = \frac{3600\,\lambda - X_0}{2}, \qquad \text{row} = \frac{Y_0 - 3600\,\varphi}{2}
```

### Bilinear interpolation

Elevation is interpolated **bilinearly on cell centres**; nearest-cell lookup would terrace a routing grid finer than a cell into steps of a whole cell (W bilinear interpolation).
With $u = \text{col} - \tfrac12$, $v = \text{row} - \tfrac12$, $i = \lfloor v \rfloor$, $j = \lfloor u \rfloor$, $\xi = u - j$ and $\eta = v - i$:

```math
z = (1-\xi)(1-\eta)\,z_{i,j} + \xi(1-\eta)\,z_{i,j+1} + (1-\xi)\eta\,z_{i+1,j} + \xi\eta\,z_{i+1,j+1}
```

**Domain.** $z$ is defined only where all four cells are known; elsewhere $z$ is undefined.
Extending $z$ by clamping to the domain edge would create artificial plateaus that a least-cost router exploits, for example a "blue" run with a long dead-flat section.

### Local metric frame

Around a reference point $(\lambda_0, \varphi_0)$, the equirectangular approximation gives

```math
x = 111\,320 \cdot \cos\varphi_0 \cdot (\lambda - \lambda_0), \qquad y = 111\,320 \cdot (\varphi - \varphi_0)
```

Planning grids are regular in this frame: the routing step $h$, the largest candidate step whose re-routed learning runs stay within one class boundary of a 5 m route (LRN, *Completing the calibration*), and $2h$ for extension fields.

### Gradient, fall line, along-grade and cross-slope

On a grid of spacing $h$, central differences give $\nabla z = (\partial_x z, \partial_y z)$ (W Zevenbergen & Thorne 1987); bilinear interpolation already smooths the cell noise, so Horn's (1981) wider 3 × 3 stencil is not needed (W).
Measurements use $h = 15.5$ m, a quarter of the coarser cell side of 61.8 m (ENG, sampling theorem).

```math
S = 100\,\lVert\nabla z\rVert, \qquad \theta_{\text{fall}} = \operatorname{atan2}\!\left(-\partial_x z,\; -\partial_y z\right) \quad (0° = \text{north})
```

For travel along a unit vector $\hat{u}$, the **along-grade** and **cross-slope** are

```math
g = -100\,\nabla z \cdot \hat{u}, \qquad c = \sqrt{S^2 - g^2}
```

so $g^2 + c^2 = S^2$.
With traverse angle $\theta$ off the fall line this is the traverse identity $g = S\cos\theta$, $c = S\sin\theta$.
A target grade $t$ on terrain of steepness $S > t$ therefore needs $\theta = \arccos(t/S)$ and leaves a cross-slope of $\sqrt{S^2 - t^2}$ to be graded away.

---

## Learning from real resorts

All learned values are order statistics of real lifts and runs of the **60 largest non-overlapping Alpine domains**, draped on the terrain of *Terrain model*.
Domains are taken in order of descending piste length and kept if their country is AT, CH, FR, IT, DE or SI, their centre lies in 5.5–16.5° E and 44–48.2° N, they have at least 25 km of piste, their bounding box lies in 4.6–16.9° E and 42.8–48.4° N inside the terrain grid, they are not an umbrella pass (Dolomiti Superski, Ski amadé), and at least 60 % of their feature ids (the base id of a multi-part feature) are not yet taken by an earlier domain; selection stops at 60 (CHOICE).
The 20 validation resorts (*Validation*) share no feature with the 60.
Each domain is measured with every feature it holds, so a relationship between features (the nearest run start of a lift top, the gap to the nearest end of another object, the runs starting below one top, two lifts side by side) sees the whole neighbourhood the domain maps.
A feature several domains hold is one feature, identified by its kind, base id and geometry: it enters every per-feature statistic once, and a relationship of a feature or a pair is its value over the union of the domains holding it, which for a nearest distance is the least distance in any of them; no learned value depends on the order in which the domains are taken.

### Sample of meaningful runs

Runs are the core of a resort and lifts serve them, so learning starts from runs. A run piece is kept unless one of these exclusion rules applies (CHOICE):

| Excluded because |
|---|
| Connector or ski path by name or use |
| Length < 300 m |
| Drop < 50 m |
| Mean grade < 5 % |
| Sinuosity > 2 |

Each run is oriented downhill by $z$ and resampled every 31 m, half the coarser cell side (ENG, sampling theorem).

### Learned run rules

Per class $\kappa$, each rule is an order statistic over the kept real runs labelled $\kappa$, with grades in % and lengths in m (LRN; cap300 is defined in *Difficulty classification*):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $t_\kappa$ | Along-grade target | p50 of the along-grade of all resampled segments |
| $\text{cap100}_\kappa$ | Short-window cap | p75 of steep100 |
| $\text{cap300}_\kappa$ | Long-window cap | $\min(\text{p75 of steep300},\ b_\kappa)$ |
| $c_{\text{ok},\kappa}$ / $c_{\max,\kappa}$ | Cross-slope ok / max | p50 / p90 of the cross-slope of all resampled points |
| $[S_{\text{lo},\kappa}, S_{\text{hi},\kappa}]$ | Terrain band | p10–p90 of the terrain steepness of all resampled points |
| $L_{\min,\kappa}$ | Min generated length | p25 of the run length |
| $\sigma_{\max,\kappa}$ | Max sinuosity | p90 of the sinuosity |

The norms' grade limits (W), against which these rules are compared, are listed in *Difficulty classification*.

### Aspect weights

The weight $\alpha_d$ of each of the eight compass sectors $d \in \{\text{N}, \text{NE}, \dots, \text{NW}\}$ is the frequency of fall-line bearings in that sector among the resampled points of real runs, divided by the frequency of the most frequent sector, so $0 \le \alpha_d \le 1$ and the most frequent sector has weight 1 (LRN):

```math
\alpha_d = \frac{n_d}{\max_{d'} n_{d'}}
```

North-facing terrain is named as a snow-reliability option for new ski terrain (W Mitterwallner et al. 2024).

### Learned lift rules

Per lift type $\tau$ (*Types*), each rule is an order statistic over the real lifts of that type (LRN):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $[L_{p10}, L_{p90}]_\tau$ | Typical length | p10–p90 of the horizontal length |
| $[i_{p10}, i_{p90}]_\tau$ | Typical inclination | p10–p90 of vertical ÷ horizontal length, in % |
| $[v_{p10}, v_{p90}]_\tau$ | Typical vertical | p10–p90 of the vertical |
| $[L_{p1}, L_{p99}]_\tau$, $[i_{p1}, i_{p99}]_\tau$, $[v_{p1}, v_{p99}]_\tau$ | Extreme bounds | p1–p99 of length, inclination and vertical |
| $S_{\text{top},\tau}$ / $S_{\text{bottom},\tau}$ | Station slope | p75 of the terrain steepness at the top / bottom station |
| $z_{\text{top},\tau}$ | Top elevation | p95 of the top-station elevation |
| $o_{\max,\tau}$ / $\bar c_\tau$ | Line climb | p95 of the overshoot and of the counter-descent (*Line of a generated lift*) |
| $Q_{p1}, Q_{p10}, Q_{p50}, Q_{p90}, Q_{p99}$ | Capacity | p1, p10, p50, p90 and p99 of the published capacity |
| $n_{p10}, n_{p50}, n_{p90}$ | Occupancy | p10, p50 and p90 of the published persons per chair or cabin |
| $\pi_\tau$ | Type mix | share of the type among real chairlifts, gondolas and aerial trams, the generatable types |
| $d_{\text{opp}}$ / $d_{\text{par}}$ | Side-by-side gaps | p5 distance between real lifts running side by side in opposite / the same direction (*Line of a generated lift*) |

**Topology.** The median number of classified run pieces starting within 150 m (CHOICE) of a chairlift top, the p75 distance from a lift top to the nearest run start, and the p75 distance from a lift bottom to the nearest run end describe how real stations meet their runs (LRN); the two distances are compared with the 30 m snap distance (ENG, *Walks*).

### Height tolerance $\varepsilon_z$

For a run or lift end point $\mathbf{p}$ with nearest grid post $\mathbf{q}$, the offset $\mathbf{p} - \mathbf{q}$ is at most half a cell on each axis (about 21 m × 31 m at 47° N), and

```math
e(\mathbf{p}) = \lvert z(\mathbf{p}) - z_{\mathbf{q}} \rvert, \qquad \varepsilon_z = \operatorname{p95}\, e \quad \text{(LRN: over the end points of all real runs and lifts)}
```

$e$ is not the vertical error of the terrain: on an exact inclined plane $e = \lvert \nabla z \cdot (\mathbf{p} - \mathbf{q}) \rvert > 0$. It is the height uncertainty of a place whose position is known only to the resolution of the grid, the height change over a horizontal displacement of at most half a cell, and $\varepsilon_z$ bounds it for 95 % of the real end points.
The heights of two nearby end points are no reference for it, because their difference also holds the real relief between them.
A walk other than a station transfer rises at most $\varepsilon_z$, and by the chain bound of *No climbing chain* a whole chain of walks through a climbing walk over steeper ground climbs at most $\varepsilon_z$ as well; on ground of steepness $S$ this is the rise of a walk of $100\,\varepsilon_z / S$ m straight up the fall line.

### Completing the calibration

The calibrated values are of three kinds:

- **Fitted** on the learning set: the routing step and the router weights and grade-term constants of *Edge cost*. The over-cap grade term $(g - \bar g)^2$ has a single coefficient, per percentage point squared, because a weight and a scale of the excess enter only as their ratio $w / s^2$ and cannot be fitted apart. The resolution study evaluates every candidate step of 5, 7.5, 10, 12.5, 15 and 20 m and takes the largest whose re-routed runs all stay within one class boundary of their 5 m routes; it does not assume that a step finer than an acceptable one is acceptable too.
- **Learned or derived**: every other value tagged LRN or ENG, an order statistic of real runs and lifts or a function of other values.
- **CHOICE**: the twelve hand-set values of *Free-parameter register* (the uphill grade limit, the corridor share and its two bounds, the peak count, the systems per round, the spacing between systems, the blue bonus, the two typicality weights and the two score weights); they are neither fitted nor learned.

Every parameter vector, the published one and every candidate of the fit, is completed in dependency order: first the values that depend only on real runs and lifts and on the routing step (the flat grade, the uphill limit of a run, the turn limit, the band share, the drop minimum and the lift layout distances), then those that read other calibrated values, the escalation count from the router weights by the heuristic stopping rule of *Penalty escalation for the 300 m cap* and the realism threshold, the p5 realism of real runs under the completed grade and cross-slope terms, so no value is derived from a different version of another.

---

## Polyline geometry

**Resample and drape.** Planned and imported runs are resampled at the routing grid step, and every vertex gets $z$ from *Bilinear interpolation*.

**Same object.** A stored line and a line of the data are one object when their symmetric Hausdorff distance is at most $\tau = h/2 + 3$ m, with $h$ the routing grid step: resampling at $h$ moves no point of a line farther than $h/2$ from the mapped line, and the data chains the parts of one feature within 3 m (ENG). The stored and the data objects of one kind are paired one to one by the assignment that matches the most pairs at the least total distance (W Kuhn 1955), so a close parallel object never takes the identity of its neighbour.

**Steepest window.** For a draped polyline with cumulative distance $s$ and window length $w$:

```math
S_{\max}(w) = \max_{s_0} \; 100 \cdot \frac{z(s_0) - z(s_0 + w)}{w}
```

With $z$ linear between vertices, the drop $z(s_0) - z(s_0 + w)$ is piecewise linear in $s_0$ and bends only where $s_0$ or $s_0 + w$ meets a vertex, so the maximum is exact over the window starts $s_0 \in \{s_i\} \cup \{s_i - w\}$ inside $[0, s_n - w]$.

Both $w = 100$ m and $w = 300$ m are used: steep100 and steep300 (ENG).

**Sinuosity.** For a run of length $L$ between endpoints $\mathbf{p}_0$ and $\mathbf{p}_n$:

```math
\sigma = \frac{L}{\lVert \mathbf{p}_n - \mathbf{p}_0 \rVert}
```

**Chaikin smoothing** (W Chaikin 1974). Each edge $P_iP_{i+1}$ is replaced by $Q_i = \tfrac34 P_i + \tfrac14 P_{i+1}$ and $R_i = \tfrac14 P_i + \tfrac34 P_{i+1}$, with the endpoints kept. Three passes are used.

**Point in polygon.** A grid cell lies inside a polygon iff a ray from it crosses the boundary an odd number of times (crossing-number test).

---

## Sketch → slope routing

The router turns a free polyline sketch into **one** realistic descending run near it; the sketch defines a soft corridor, not waypoints the run must hit.

### State graph

- The grid is the lattice of the routing step $h$ restricted to the corridor: cells within $W_c$ of the sketch, with $W_c = \operatorname{clip}(0.3\,L_{\text{sketch}},\ 160,\ 450)\ \text{m}$ (CHOICE; a corridor fitted to how far real runs stray from their sketches, even at their p99, is too narrow for the switchbacks a capped run needs on steep ground and routes fewer than 99 % of the validation runs).
- States are (cell × 16 headings) plus a start state.
- Moves are the 8 king steps and 8 knight steps, which give the 16 headings; a turn of more than $\delta_{\max}$ per step is forbidden (LRN: $\delta_{\max}$ is the p99 turn between consecutive segments of one routing step along real learning runs). A heading of the lattice stands for every real heading up to half the gap to its neighbours, so a step's lattice turn $\delta$ counts as the smallest real turn it can represent, $\delta - \arctan\tfrac12$, where $\arctan\tfrac12 \approx 26.6°$ is the widest gap between neighbouring headings (ENG).
- The run is the least-cost path in this directed graph (W Dijkstra 1959).

### Edge cost

For a move of length $\Delta s$ with along-grade $g$, cross-slope $c$, distance $d$ to the sketch, backtracking indicator $b$ and heading change $\Delta\theta$:

```math
\text{cost} = \Delta s\left[1 + w_g P_g(g) + w_x\,P_x(c) + w_d\left(\frac{d}{W_c}\right)^2 + w_b\,b\right] + w_\theta\,h\left(\frac{\Delta\theta}{22.5°}\right)^2
```

with $w_g = 1$ initially and grid step $h$. The weights $w_x$, $w_d$, $w_b$ and $w_\theta$ come from a coordinate search (factors ½ and 2, two passes) that minimises the median distance between re-routed and real learning runs without routing fewer of them within their cap (LRN). Every candidate is evaluated as the complete parameter vector it would be published as: its turn limit, its escalation and every other learned value follow from it, at the precision it is published with, before its runs are routed. The routing step and the weights are fitted in turn until the step that the fitted weights choose is the step they were fitted at. The search uses 150 learning runs drawn uniformly at random, the resolution study the first 40 of them, and the fitted vector is reported on another 150 learning runs drawn the same way that no fitting decision used. The 16 move directions are not evenly spaced (each 45° octant splits into gaps of 26.6° and 18.4°, mirrored in the next octant), so $22.5°$ is their mean spacing.

**Grade term** around the learned class target $t$ and cap $\bar g = \text{cap100}$ (*Learned run rules*), with the uphill limit $-6\%$ (CHOICE), the constants $a_0$, $a_1$, $a_2$, $a_3$ and $a_4$ (LRN: the same coordinate search; the over-cap coefficient $a_4$ is per squared percentage point) and the flat grade $g_f$ (LRN: the p5 along-grade of real learning runs):

```math
P_g(g) =
\begin{cases}
\infty & g < -6\% \\
a_0 + a_1\lvert g\rvert & -6\% \le g < 0 \quad \text{(uphill)} \\
a_2\left(\dfrac{t - g}{t}\right)^2 + F(g) & 0 \le g < t \\
a_3\left(\dfrac{g - t}{\bar g - t}\right)^2 + F(g) & t \le g \le \bar g \\
a_3 + a_4\,(g - \bar g)^2 & g > \bar g
\end{cases}
\qquad
F(g) = \max\!\left(0, \frac{g_f - g}{2}\right)^2
```

$P_g$ is continuous at $\bar g$ and equals $a_3$ there, because $F(\bar g) = 0$ for $\bar g \ge g_f$; at $t$ it reaches its minimum $F(t) = 0$. It jumps at $g = 0$ by design. $F$ penalises grades below the flat grade that real runs rarely go below (the minimum skiable grade is about 5 %, ENG).
It is a quadratic deviation cost with an "against direction" penalty, in the anisotropic slope-cost tradition (W Tobler 1993, Alberti 2019).

**Cross-slope term**, using the learned tolerances $c_{\text{ok}}$ and $c_{\max}$ (*Learned run rules*):

```math
P_x(c) = \max\!\left(0,\ \frac{c - c_{\text{ok}}}{c_{\max} - c_{\text{ok}}}\right)^2
```

ÖNORM S 4611 and SKUS RABU limit cross-slope as well as longitudinal slope (W).

### Penalty escalation for the 300 m cap

An edge cost cannot see a 300 m window. If the path has steep300 > cap300, set $w_g \leftarrow 2w_g$ and solve again (W exterior penalty method). Doubling follows a heuristic stopping rule: it stops once $a_3\,w_g > 1 + w_x + w_d + w_b$, the over-cap grade term at the cap against the sum of the other per-metre coefficients, which fixes the escalation count $n_{\text{esc}} = \min\{n : a_3\,2^n > 1 + w_x + w_d + w_b\}$ (LRN, derived from the fitted weights). The sum bounds the length, sketch-distance and backtracking terms but not the cross-slope term, whose $P_x(c)$ exceeds 1 wherever $c > c_{\max}$, nor the turn term, and dominance per metre does not guarantee a path within the 300 m cap, which is a property of a window and not of a metre.

If the last escalation still misses the cap, the class is refused for this sketch, and the refusal reports the smallest steep300 the escalated searches achieved next to the class's cap300; it is the best these bounded searches found, not a proof that no path within the cap exists.

### Post-processing

The path is smoothed by Chaikin ×3, resampled at the grid step $h$ and draped. The run must descend: its cumulative uphill is at most $u_{\max}$ (LRN: the p99 cumulative uphill of real learning runs).

### Automatic difficulty

The class is not an input. For each class $\kappa$, route $r_\kappa$; let $K$ be the set of classes whose routing meets its cap, and $D_\kappa$ the mean deviation of $r_\kappa$ from the sketch. Then:

```math
D^* = \min_{\kappa \in K} D_\kappa, \qquad \kappa^\dagger = \text{easiest } \kappa \in K \text{ with } D_\kappa = D^*
```

If $K = \varnothing$, no run is produced, and the refusal reports the smallest steep300 found by *Penalty escalation for the 300 m cap*.

The class whose run follows the sketch most closely wins, and only exact ties go to the easier class; there is no tolerance constant. The result is $r_{\kappa^\dagger}$, and its **label is the terrain classification of that run** (*Difficulty classification*), not $\kappa^\dagger$ itself.

Since $D_{\kappa^\dagger} = D^* \le D_\kappa$ for every $\kappa \in K$, the chosen run is never farther from the sketch than the forced-class run of the mapped label, whose accuracy is given in *Router accuracy with a forced class*.
Mapped labels often disagree with their own terrain class (MEAS: the share of real validation runs whose terrain class equals their mapped label), so agreement with the mapped label is a weak target; *Regression thresholds* fixes the bar for the share of validation sketches whose automatic difficulty lands within one class of the mapped label (MEAS).

### Router accuracy with a forced class

The validation runs of 400–2500 m with ≥ 60 m drop (CHOICE) are re-routed with their mapped class forced. Each sketch has 6 points of the real run, with the inner 4 jittered by ±40 m (CHOICE). Per class, the metrics are (MEAS):

| Metric | Definition (MEAS) |
|---|---|
| Routed share | share of the validation sketches for which the router returns a run |
| Distance to real | p50 and p90 over the routed runs of the mean distance from the routed to the real run |
| Cap compliance | share of routed runs, and of the real runs, with steep300 ≤ cap300 of the class |
| Label agreement | share of routed runs, and of the real runs, whose terrain class equals the mapped label |
| Cross-slope | median over the routed runs, and over the real runs, of each run's median cross-slope |

Real mapped lines are less cap-compliant because of mapping noise and genuinely short steep pitches, which the norms exempt; European grading is only loosely tied to slope (W *Piste*).
The bars these metrics must keep are the router row of *Regression thresholds*.

---

## Difficulty classification

A run is classified by its **steepest 300 m window** (ENG), against boundaries learned as midpoints between neighbouring class medians $m_\kappa$ of steep300 (LRN):

```math
b_\kappa = \tfrac12\left(m_\kappa + m_{\kappa+1}\right), \qquad \kappa = 1, \dots, 4
```

with the classes numbered from 1 (novice) to 5 (expert).

| steep300 | Class | Colour |
|---|---|---|
| $< b_1$ | novice | 🟢 |
| $b_1$ to $b_2$ | easy | 🔵 |
| $b_2$ to $b_3$ | intermediate | 🔴 |
| $b_3$ to $b_4$ | advanced | ⚫ |
| $b_4$ to $\text{cap300}_{\text{expert}}$ | expert | ⚫ |
| $> \text{cap300}_{\text{expert}}$ | no piste | — |

The learned caps are $\text{cap300}_\kappa = \min(\text{p75}_\kappa,\ b_\kappa)$, with $b_\kappa$ the upper boundary of class $\kappa$, and the expert cap is $\text{cap300}_{\text{expert}} = \text{p75}_{\text{expert}}$.

A run steeper over 300 m than the expert cap is no safe piste of any class: no sketch, extension, connection or edit ever builds one, because every built run is routed or checked within the cap of its class and the steepest cap is the expert one. A mapped real run of that steepness keeps its published difficulty; it is never classified by its terrain.

The norms against which these boundaries are compared give these typical limits (W):

- ÖNORM S 4611 and DIN 32912: blue ≤ 25 %, red ≤ 40 %, for longitudinal and cross slope, with short sections exempt.
- SKUS RABU 2025 §18: blue ≤ 15° and red ≤ 25°, that is $\tan 15° = 26.8\%$ and $\tan 25° = 46.6\%$.

---

## Slope width

The width is the terrain-feasible width, bounded above by the class's maximum width; neither traffic nor the class minimum ever widens a run beyond what the terrain allows, because demand does not make larger earthworks feasible.

**Terrain width (belt model).** Grading a piste of width $W$ across cross-slope $c$ cuts and fills each edge by

```math
H_{\text{edge}} = \frac{c}{100}\cdot\frac{W}{2}
```

Limiting this to $H_{\text{th}} = 2.5$ m (ENG) gives

```math
W_{\text{terrain}} = \frac{200\,H_{\text{th}}}{\lvert c\rvert}
```

with $W_{\text{terrain}} = \infty$ for $c = 0$, which the bound below limits to $W_{\max,\kappa}$.
It is the largest width the earthworks limit permits, so it is an upper bound, never a target to be exceeded.

**Result**, at every point of the run:

```math
W = \min\!\left(W_{\text{terrain}},\ W_{\max,\kappa}\right) \le W_{\text{terrain}}
```

| Class | $W_{\min}$–$W_{\max}$ (ENG) |
|---|---|
| novice | 10–25 m |
| easy | 20–35 m |
| intermediate | 25–40 m |
| advanced | 20–35 m |
| expert | 20–35 m |

Traffic never sets a width: demand makes no larger earthworks feasible, so a run is never wider than its terrain allows.

---

## Lifts: types, catenary, pylons, capacity

### Types

Real lifts map onto five lift types (ENG); railways and children's lifts (rope tows and moving carpets) are not imported:

| Lift type | Real lifts | Direction |
|---|---|---|
| surface_lift | drag lifts, T-bars, J-bars, platters | up only |
| chairlift | chairlifts | up only |
| gondola | gondolas, mixed lifts | both ways |
| aerial_tram | cable cars (incl. 3S) | both ways |
| funicular | funiculars | both ways |

Railways are excluded. Automatic extension generates chairlifts, gondolas and aerial trams only.

A **funicular** runs on a track, on or through the terrain and often in a tunnel: its line is the straight segment between its two stations at the terrain, with no pylons, no spans and no cable sag, so clearance does not apply to it. Its learned ranges, capacity and names follow from real funiculars like those of every other type (LRN).

### Per-type parameters

Pylon and cable design values (ENG) and typical line speeds (W Leitner; Wikipedia *Schlepplift*, *Sesselbahn*, *Umlaufseilbahn*, *Pendelbahn*):

| Type | Pylon height $H_p$ | Station height $H_s$ | Span $[s_{\min}, s_{\max}]$ | Clearance $h_{\min}$ | Sag factor | Speed $v$ |
|---|---|---|---|---|---|---|
| surface_lift | 15 m | 5 m | 30–100 m | 10 m | 0.05 | 3 m/s |
| chairlift | 25 m | 6 m | 50–200 m | 15 m | 0.06 | 5 m/s |
| gondola | 35 m | 6 m | 75–300 m | 20 m | 0.06 | 6 m/s |
| aerial_tram | 60 m | 10 m | ≥ 100 m | 30 m | 0.06 | 10 m/s |

The minimum lift length is $3\,s_{\min}$ (ENG) for placed and generated lifts; a real lift keeps its mapped stations whatever its length. The bottom station is the lower of the two stations.

### Cable: a true catenary

The common engineering shortcut is a parabola between anchors at $\tau = x/L \in [0,1]$ (ENG):

```math
z(\tau) = (1-\tau)\,z_0 + \tau\,z_1 - 4f\,\tau(1-\tau), \qquad f = \text{sag}\cdot L
```

The planner uses the exact catenary through both anchors $(x_0, z_0)$ and $(x_1, z_1)$, with span $L = x_1 - x_0$ (W *Catenary*):

```math
z(x) = z_c + a\cosh\!\left(\frac{x - x_m}{a}\right)
```

Subtracting the two anchor equations and using $\cosh A - \cosh B = 2\sinh\frac{A+B}{2}\sinh\frac{A-B}{2}$ gives the vertex in closed form:

```math
x_m = x_0 + \frac{L}{2} - a\,\operatorname{asinh}\!\left(\frac{z_1 - z_0}{2a\,\sinh\!\left(L/2a\right)}\right), \qquad z_c = z_0 - a\cosh\!\left(\frac{x_0 - x_m}{a}\right)
```

The parameter $a$ is solved so that the mid-span sag below the chord is the design sag $f = \text{sag}\cdot L$ on level and inclined spans alike. With the chord slope $r = (z_1 - z_0)/L$ and $t = L/2a$, the mean anchor height exceeds the cable at mid-span by $a\cosh\frac{u}{a}\,(\cosh t - 1)$ with $\sinh\frac{u}{a} = \frac{r\,t}{\sinh t}$, so $t$ is the root of

```math
\frac{\cosh t - 1}{t}\,\sqrt{1 + \left(\frac{r\,t}{\sinh t}\right)^2} = 2\,\text{sag}, \qquad a = \frac{L}{2t}, \qquad x_m = x_0 + \frac{L}{2} - a\,\operatorname{asinh}\!\left(\frac{r\,t}{\sinh t}\right)
```

The left side rises strictly with $t$ from 0, so the root is unique. Newton's method starts from the small-sag limit $t_0 = 4\,\text{sag}/\sqrt{1 + r^2}$, which lies within 0.5 % of the root for $\text{sag} \le 0.06$ and any slope, and converges quadratically: three steps reach double precision. For a level span the condition is $a(\cosh\frac{L}{2a} - 1) = \text{sag}\cdot L$, whose small-sag limit is $a = L/(8\,\text{sag})$; on an inclined span that level-span value would sag below the chord by 12 % more than designed at $r = 0.5$ and by 41 % more at $r = 1$, because the vertical sag grows with $\cosh\frac{u}{a}$.

### Pylon placement

The classic three-phase placer of ropeway layout (ENG): pylons go where the cable would touch the ground, then where spans grow too long, then once more where the new spans touch.

- **Profile:** the ground height along the straight line between the stations every 31 m, half the coarser DEM cell side (ENG, sampling theorem, as for real runs). Stations attach at the station height $H_s$ and pylons at the pylon height $H_p$ of the type (*Per-type parameters*); between two attachments the cable is the catenary of *Cable: a true catenary*.
- **Station ramp:** near a station, at distance $d$, the required clearance ramps linearly from the station height $H_s$ to $h_{\min}$ over $s_{\min}$, because points near a station are exempt from the line clearance (ENG; the ramp uses no free factor):

```math
h_{\text{req}}(d) = H_s + \left(h_{\min} - H_s\right)\min\!\left(1, \frac{d}{s_{\min}}\right)
```

1. **Clearance.** In a span at least $2\,s_{\min}$ long, the profile position with the largest shortfall $h_{\text{req}} - (z_{\text{cable}} - z_{\text{ground}})$ among those at least $s_{\min}$ from both ends gets a pylon if the shortfall is positive, and the two spans it creates are treated the same way.
2. **Spacing.** Every span longer than $s_{\max}$ gets a pylon at the profile position nearest its middle, until no span is longer.
3. **Re-check.** The clearance phase runs once more over every span.

The verdict judges the whole final cable at every profile position strictly between two attachments: where a pylon may stand, at least $s_{\min}$ from both attachments, $z_{\text{cable}} - z_{\text{ground}} \ge h_{\text{req}}$; closer to an attachment, where the line clearance is exempt, the cable stays above the ground, $z_{\text{cable}} \ge z_{\text{ground}}$; and no span is longer than $s_{\max}$. A cable that would run through the ground where no pylon may stand therefore rejects the layout on its rung. The attachments themselves clear by construction, since $H_p \ge h_{\min}$ for every type and $h_{\text{req}} = H_s$ at a station.

Between profile positions the cable stays above the ground too. The ground is linear between neighbouring profile positions and the cable convex, so on each interval the gap $z_{\text{cable}} - z_{\text{ground}}$ is smallest at an end or where the cable slope equals the ground slope $m$, at $x = x_m + a\operatorname{asinh} m$; the verdict requires the gap there to be non-negative as well, which makes $z_{\text{cable}} \ge z_{\text{ground}}$ hold along the whole cable.

The exemption next to every attachment, pylons as well as stations, is a modelling choice of the original design: the line clearance is required where the placer could restore it with a pylon, and closer than $s_{\min}$ to an attachment no pylon may stand, so a shortfall there could only reject the layout, never be repaired. Real lifts confirm the choice: requiring $h_{\text{req}}$ next to pylons as well, or between profile positions as well, leaves markedly fewer of the real validation lifts strict than the exemption does (MEAS: the share of real validation lifts with a strict solution under each variant). The station ramp sets $h_{\text{req}}$ only within $s_{\min}$ of a station, where the exemption applies, so wherever the required clearance is judged it equals $h_{\min}$.

**Feasibility ladder:** strict → 50 % clearance → 2× span; a solution found on a relaxed rung is a relaxed solution. Automatic extension admits strict solutions only. A real lift with no solution on any rung keeps its mapped stations and a pylon-free cable and is marked infeasible; a placed lift with no solution does not exist.

The placer is validated on every real validation lift by the share with a feasible and the share with a strict solution, and by the median pylons per km of each type (MEAS); the bar is the lifts row of *Regression thresholds*.

### Ride time and capacity

The ride time is $T = L_{\text{incl}} / v$, with the inclined length $L_{\text{incl}} = \sqrt{L^2 + \Delta z^2}$.
A real lift's published capacity, and a capacity the user sets, is taken as given.
Every other capacity follows from the lift's carriers alone, never from its runs or the network: real capacities do not follow the skier flow their runs could carry, but the carrier an operator chose.
Carriers leave a station at a fixed interval $\tau$, so a lift carries $n$ persons per carrier times its carriers per hour (ENG, the ropeway capacity definition):

```math
Q = \frac{3600\,n}{\tau}
```

Here $n$ is the lift's published occupancy where it has one and the median occupancy $n_{p50,\tau}$ of its type otherwise (*Learned lift rules*); a placed or generated lift has none, so it takes $n_{p50,\tau}$. A published occupancy, like a published capacity, holds until an edit changes the lift's geometry or type.

**Chairlifts and gondolas** (circulating carriers): the interval is a fixed headway plus a boarding time per person,

```math
Q = \frac{3600\,n}{a_\tau + b_\tau\,n}
```

with the headway $a_\tau > 0$ and the time per person $b_\tau > 0$ of each type minimising $\sum_\ell \lvert \ln\big(3600\,n_\ell / (a_\tau + b_\tau n_\ell)\big) - \ln Q_\ell \rvert$ over the learning-set lifts of the type with a published capacity $Q_\ell$ and a published occupancy $n_\ell$ (LRN). Least absolute deviations in log space is the estimator consistent with the median $\lvert \ln \rvert$ error the capacity validation measures. $Q$ grows with $n$ and saturates at $3600 / b_\tau$, so an implausible mapped occupancy still gives a bounded capacity; chair passengers board side by side and gondola passengers file through one door, so $b_\tau$ is a time per seat for chairs and per person for gondolas.

**Aerial tram** (reversible jig-back, two cabins of $n$ persons). One cabin departs uphill every ride plus dwell, so

```math
Q = \frac{3600\,n}{T + t_{\text{dwell}}}, \qquad T = \frac{L_{\text{incl}}}{10\ \text{m/s}}
```

The dwell $t_{\text{dwell}}$ minimises the median relative error of this formula over the learning-set trams with known occupancy and capacity, in 1 s steps (LRN).
The cabin holds $n$ persons; with a published or set capacity it holds the published occupancy where there is one, and otherwise the fewest persons that carry $Q$ in one cycle, $\lceil Q\,(T + t_{\text{dwell}}) / 3600 \rceil$.

**Surface lifts and funiculars:** $Q = Q_{p50,\tau}$, the median published capacity of the type (LRN); their mapped occupancy is sparse and predicts the published capacity no better than the type median.

### Typical and extreme ranges

A lift value is **typical** inside p10–p90 of real lifts of its type, so 20 % of real lifts are atypical by construction, and **extreme** outside p1–p99, both over length, inclination and vertical (*Learned lift rules*; percentiles W statistical convention, values LRN).
A generated lift, of automatic extension or of *Connecting resorts*, is a chairlift or a gondola wherever one of them can serve its line, and an aerial tram only where neither can: a chairlift or gondola may serve a line whose length, inclination and vertical lie inside the type's extreme range and whose stations keep the type's station slope and top elevation limits; an aerial tram may serve a line inside its typical range that neither of them may serve. Of the types that may serve a line, those whose typical range holds it come first, then chairlift before gondola; the type mix of *Build loop* and the score decide among them. A generated lift therefore lies inside the extreme range of its type and may lie outside its typical one.

### Line of a generated lift

Real lifts climb all the way: along the straight line from bottom to top, with $g$ the ground height at the profile positions of *Pylon placement*, the ground rises above the top station by

```math
o = \max_i g_i - g_{\text{top}}
```

and descends on the way up by the counter-descent

```math
c = \sum_i \max(0,\ g_i - g_{i+1})
```

A generated lift of type $\tau$ keeps both within the p95 of real lifts of its type, $o \le o_{\max,\tau}$ and $c \le \bar c_\tau$ (LRN, *Learned lift rules*), so its top is the high point of the line and it neither crosses a summit nor dips into a valley on the way up.
Its bottom station stands on terrain no steeper than $S_{\text{bottom},\tau}$, the p75 slope of real bottom stations of the type (LRN), as its top does for $S_{\text{top},\tau}$ of real top stations.
Two lifts run side by side when their lines lie within 25° of parallel or antiparallel (CHOICE) and overlap along their direction. Real such pairs stand at least the gaps $d_{\text{opp}}$ apart in opposite directions and $d_{\text{par}}$ in the same direction, the p5 distances of those pairs (LRN); a generated lift crosses no lift and runs beside none closer.

---

## Resort graph and connectivity

### Directed graph

The nodes are the design's nodes, then one node at every crossing of two runs and one at every place on a run's interior that a node walks to; the edges are directed:

- a run $r$: a sub-edge between every two consecutive stops along it, downhill along the run;
- a lift $\ell$: bottom → top, and additionally top → bottom for gondolas, aerial trams and funiculars (ENG);
- a walk (*Walks*): in each direction its ground allows.

Two edges between the same two nodes are never added into one: a path search keeps the cheapest of them and names the object it used, and the weights it searches are strictly positive.

### Imported runs and nodes

Piste maps draw a downhill run downhill (W OpenStreetMap *piste:type*). An imported run keeps its mapped direction unless its mapped end lies more than $\varepsilon_z$ above its mapped start, in which case it is turned round; two ends within $\varepsilon_z$ of each other are level for the terrain (*Height tolerance*), so their height difference is no evidence against the mapper.
Ends are joined into nodes on their mapped coordinates, nearest pairs first, within the merge distance $d_{\text{merge}}$, the p75 gap from a real end point to the nearest end of another object (LRN; compared with the 30 m snap distance). A node holds at most one lift station and at most one node that existed before, never both ends of one object, and its ends lie at most $d_{\text{merge}}$ apart pairwise, so a chain of ends each close to the next never spans more than one merge distance. A node sits on its lift station or on its existing node where it has one, and otherwise at the component-wise median of its ends.

### Junctions

Lines that meet on the ground meet in the graph, in three separate mechanisms decided on the lines themselves:

1. **Ends that share a node** are joined by it (*Imported runs and nodes*).
2. **A node beside a run's interior.** A node within $d_{\text{merge}}$ of the interior of a run it is no stop of becomes a stop of that run at its nearest point there: the run splits at the node, so a skier on the run arrives at the node and leaves it only downhill along the run.
3. **Crossings.** Where two runs cross or touch between their chain nodes, both get one common node at the crossing, at the terrain height of that place, so a skier switches there both ways and every place on the ground has one height. Slopes lie on the ground, so two runs that cross always meet. A meeting at a chain node of either run is that node: the runs share it, it is a stop of the other run, or a walk joins the two nodes there; only a meeting at the very node both runs share makes no new node. Meetings closer than one unit of the last coordinate decimal along both runs are one place, since the positions resolve no finer (ENG).

Lift lines cross above the ground and meet nothing they pass over (ENG).

### Walks

Real maps model walks between stations and pistes as connection ways, "ways that connect ski lifts with each other", with a one-way restriction where the incline demands it, but many are unmapped, which leaves gaps that do not exist in reality (W OpenStreetMap *piste:type=connection*).
A blind merge closes those gaps, but it also makes steep gaps walkable *uphill*, which no skier can do. A walk therefore joins two places only in the directions the ground allows, under these scales:

| Symbol | Scale | Definition (LRN) |
|---|---|---|
| $d_{\text{link}}$ | Link distance | p95 of the distance from a real lift station to its nearest run end |
| $d_{\text{walk}}$ | Longest walk | p99 of the length of the operating mapped connection ways outside the validation resorts; the learning resorts alone hold too few of them for a p99 |
| $\varepsilon_z$ | Height noise | *Height tolerance* |
| $h_{\text{transfer}}$ | Transfer height | p95 of the height difference of two stations of different lifts at most $d_{\text{link}}$ apart |

The candidates are every pair of nodes at most $d_{\text{walk}}$ apart and every node with its nearest place on each run within $d_{\text{walk}}$ that it is no stop of; a place at a chain node is that node. A place on a run takes the terrain height there. With $d$ the distance of a pair, $\Delta z$ the height of its end over its start, $\kappa_{\text{novice}}$ the easiest class's target grade and $\text{cap100}_{\text{expert}}$ the steepest class cap, a pair is

- **gentle** when $100\,\lvert\Delta z\rvert \le \kappa_{\text{novice}}\, d$, the mean grade of the easiest runs;
- a **cliff** when $100\,(\lvert\Delta z\rvert - \varepsilon_z) > \text{cap100}_{\text{expert}}\, d$: only the height beyond the noise counts, since two places a few metres apart differ by noise and relief within one cell, not by a cliff;
- a **transfer** when both ends are stations of lifts that no single lift joins and $d \le d_{\text{link}}$: a walk through one station complex.

With $h(t)$, $t \in [0, 1]$, the bilinear terrain height along the straight line from start to end, the climb on the way is $c = \max_{0 \le t_1 \le t_2 \le 1} \big(h(t_2) - h(t_1)\big)$. Between the edges of the bilinear patches it crosses, the line meets one patch, on which $h$ is a quadratic in $t$; so $h$ is monotone between its ends, the patch edges and the stationary point of each piece, and its values there give $c$ exactly, however short the line. A line over unknown terrain is no walk.

A direction of a pair is walkable when the two ends are one place ($d = 0$), or when

- the pair is a transfer and $c \le h_{\text{transfer}}$, like stairs and ramps of a station; or
- the pair is no transfer and no cliff, it is gentle wherever $d > d_{\text{link}}$, it rises $\Delta z \le \varepsilon_z$, and $c \le h_{\text{transfer}}$ where it is gentle, as on a village street, and $c \le \varepsilon_z$ otherwise.

Ends on either side of a ridge or a ravine therefore get no walk either way, and neither does a long walk over steeper ground, which would be skiing off piste. A walk is a *link* within $d_{\text{link}}$, a *long walk* beyond it, or a *transfer*.

### No climbing chain

Each walk over steeper ground may rise up to $\varepsilon_z$, so a chain of $k$ of them could climb $k\,\varepsilon_z$ up a slope no skier walks. A transfer and a gentle walk are *free*: each is kept as its own rule decides, since one walks through a station and the other at the grade of the easiest runs. Every other walk is *bounded*, and the walks satisfy the chain bound: every chain of walks from $s$ to $t$ that holds a bounded climbing walk has $z_t \le z_s + \varepsilon_z$.
Every bounded walk $a \to b$ that does not climb is kept, and one that rises more than $\varepsilon_z$ is a chain of its own that climbs too far. A bounded climbing walk with rise $r = z_b - z_a \le \varepsilon_z$ is kept if and only if

```math
\max_{t \in R_r^+(b)} z_t - \min_{s \in R_r^-(a)} z_s \le \varepsilon_z
```

where $R_r^+(b)$ is $b$ with every node it reaches and $R_r^-(a)$ is $a$ with every node that reaches it, both along the free walks, the walks that do not climb and the bounded candidates that climb no more than $r$, rises compared to one unit of the last coordinate decimal. A chain of kept walks through a bounded climbing walk lies entirely among the walks its largest bounded climbing walk was tested on and passes through that walk, so it climbs at most $\varepsilon_z$. Each walk is decided on the candidates alone, so the result depends on no order. The extremes are dynamic programmes over the condensation of those walks, one strong component reaching all of itself.

Every distance compared with a threshold depends only on the objects it compares: the distance of two points is $d = M \sqrt{(\Delta\lambda \cos\bar\varphi)^2 + \Delta\varphi^2}$ with $M = 111\,320$ m per degree (W) and $\bar\varphi$ their mean latitude, a point's distance to a run is measured at the point's latitude, and a distance along a run in the run's own frame, so loading terrain or resorts elsewhere never changes a walk.

New and generated entities snap to existing nodes within 30 m (ENG).

### Core resort

Strongly connected components follow from Tarjan's algorithm (W Tarjan 1972). A design can hold several resorts, each a network of its own until it is joined to the others, so every component with at least 5 lifts is a **core area**; the 5-lift threshold only decides which networks count as resorts (CHOICE):

```math
\mathcal{A} = \{\, K \text{ SCC} : \#\{\ell : \ell \subset K\} \ge 5 \,\}, \qquad \mathcal{C} = \arg\max_{K \in \mathcal{A}} \lvert K \rvert
```

For an entity $e = (u \to v)$ with SCC label function $\text{scc}(\cdot)$:

| Property | Definition |
|---|---|
| In core | $\text{scc}(u) = \text{scc}(v) \in \mathcal{A}$ |
| Disconnected | not in core |
| One-way trip | $\text{scc}(u) \ne \text{scc}(v)$ |

A bidirectional lift is never one-way, because its reverse edge keeps both ends in one SCC.
Both properties are undefined while $\mathcal{A}$ is empty.
Automatic extension grows every network its lasso touches and joins none of them; its **strict gate** is the *SCC gate* of automatic extension.

### Connectivity of real data

The **core share** of a resort is the share of its runs and lifts with both ends in the core (MEAS: its mean over the validation resorts).
A blind merge (endpoints within 100 m merged, run ends within 200 m pulled onto lifts, all two-way; CHOICE, a comparison baseline) reaches a high mean core share on the validation resorts, partly through false steep two-way merges, so a high share alone is no proof of a correct graph.
The data also has real gaps: at Grimentz–Zinal a valley run ends beyond the longest walk from the lift stations it leads to, almost level with them, and the two valley stations of the Espace Weisshorn trams lie beyond the longest walk from each other and from any mapped piste, walks that exist in reality but are unmapped.
Valley runs into villages without a lift, whose way back is a ski bus, and runs whose only continuation is an excluded freeride or backcountry piece are real-world incompleteness and stay outside the core.
The remaining outside-core ends are gaps in the data, not in reality, and the model does not invent edges to close them.

---

## Automatic extension

Inside a given polygon $A$, the planner searches for **slopes first** and then the lifts that serve them (W Douglas 1994).
One round runs on the extension grid of step $2h$ (*Local metric frame*).

### Run fields

1. **Sources.** Every network $A$ touches: each strongly connected component that holds a lift and at least one node inside $A$, with what earlier rounds added to it; field sources are the run cells and lift stations of these grown networks only.
2. **Fields.** For each class $\kappa \in \{\text{easy}, \text{intermediate}, \text{advanced}\}$ (blue, red, black), two multi-source least-cost fields with the cost of *Edge cost*:
   - on the **reversed** graph, $\Phi^{\downarrow}_\kappa(\mathbf{x})$ is the cost to ski from $\mathbf{x}$ *into* the network: the *new-top* pattern, where a new lift brings skiers up to $\mathbf{x}$;
   - on the **forward** graph, $\Phi^{\uparrow}_\kappa(\mathbf{x})$ is the cost to ski *from* the network down to $\mathbf{x}$: the *new-valley* pattern, where a new lift brings skiers back up from $\mathbf{x}$.

   This is Douglas's accumulated cost surface, and its predecessor pointers are the slopelines (W Douglas 1994).

### Candidate stations

With $\Delta z$ the drop to the network, $v_{\text{cap}}$ the chairlift vertical p90 (in the score of *Lift and system*, the vertical p90 of the system's own lift type), $\alpha$ the aspect weight (*Aspect weights*), $\nu$ the Euclidean distance to existing infrastructure capped at $\nu_{\max}$ (LRN: the p95 distance from a real lift top to the nearest other top), and realism $\rho = \Phi_{\text{ideal}} / \Phi$ (the cost at the learned target grade divided by the actual field cost; a positive ratio that can exceed 1 where a line runs steeper than the target, so it is capped at 1 in the typicality and its threshold is a non-negative ratio, not a share):

```math
\text{typicality}(\mathbf{x}) = \min(\Delta z,\ v_{\text{cap}}) \cdot \alpha \cdot \left(0.4 + 0.6\,\frac{\nu}{\nu_{\max}}\right) \cdot \min(\rho, 1)
```

The weights 0.4 / 0.6 are CHOICE.

Candidates are the local maxima of typicality within the suppression radius $r_{\text{nms}}$ (non-maximum suppression, 14 peaks; radius LRN: the median distance from a real lift top to the nearest distinct top, peak count CHOICE), inside $A$ and within the ring $[r_{\text{in}}, r_{\text{out}}]$ of the network (LRN: the median and p95 of the distance from a real lift top to the other lifts' stations).
Stations closer than the merge distance count as one hub in both distributions.
They must also satisfy all of:

- $\Delta z \ge v_{p10,\text{chairlift}}$ (LRN: the chairlift vertical p10);
- $\rho \ge \rho_{\min}$ (LRN: the p5 realism of real learning runs);
- top-station slope ≤ the learned p75 and top elevation ≤ the learned p95 (*Learned lift rules*).

### Run gates

The slopeline is traced and **re-routed with the router of *Sketch → slope routing*** on its routing grid. Its ends snap onto the stations it joins (within the 30 m snap distance), and the run is draped, measured, labelled and gated on that one final line, so every measure it carries is of the line that is built. A run is admitted only if:

| Gate | Threshold |
|---|---|
| Drop | > 0 |
| steep300 | ≤ class cap300 |
| Uphill | ≤ $u_{\max}$ |
| Length | ≥ learned p25 |
| Sinuosity | ≤ learned p90 (no zig-zag reds on black terrain) |
| On learned terrain band | ≥ $\beta_{\text{band}}$ of length (LRN: the p5 share of a real run's length on its class's terrain band) |
| Cross-slope | median ≤ the class's learned $c_{\max}$ (*Learned run rules*) |
| Inside $A$ | the whole run |

The first three rows are the router's own admission of a run of its class, applied again to the final line, since moving an end onto its station can change the drop, the uphill and the steepest 300 m window.

**Strictly inside.** A line lies strictly inside $A$ iff it meets the boundary $\partial A$ nowhere and one of its vertices lies inside by the crossing-number test; a connected line that starts inside and never meets $\partial A$ cannot leave $A$. Two closed segments meet iff they cross properly, $\operatorname{orient}(b_0, b_1, a_0)\cdot\operatorname{orient}(b_0, b_1, a_1) < 0$ and $\operatorname{orient}(a_0, a_1, b_0)\cdot\operatorname{orient}(a_0, a_1, b_1) < 0$, or an endpoint of one lies on the other, with orientation 0 and inside its bounding box. The second case holds every touching end, every boundary vertex on a segment's interior (a tangency) and every collinear overlap, so a line on the boundary is never inside.

### Lift and system

1. **Type.** The lift runs from the run's network end to its fresh end. The fitting types are the types that may serve its line by the type rule of *Typical and extreme ranges*, in its order; the system takes the first fitting type the type mix of *Build loop* admits.
2. **Lift constraints.** Both stations and the whole line lie inside $A$. It must not cross existing lifts, its new station must keep at least the station separation $s_{\text{sep}}$ to every other station (LRN: the median distance from a real lift top to the other lifts' stations, equal to $r_{\text{in}}$; a fresh end that falls on an existing node is no new station), and it must have a strict pylon solution (*Pylon placement*).
3. **More runs.** Further runs of other classes from or to the same new station are added when distinct (mean gap > $\delta_{\text{run}}$, LRN: the p5 mean gap between distinct real runs from one lift top) and admitted by the gates.
4. **Capacity.** The lift carries the capacity of *Ride time and capacity* at the median occupancy $n_{p50,\tau}$ of its type; capacity never rejects or ranks a system.
5. **Score**, with $n_r$ the number of runs and $n_p$ the pylon count:

```math
\text{score} = \min(\Delta z, v_{\text{cap}}) \cdot \text{skiable share} \cdot \alpha \cdot (\text{novelty term}) \cdot \pi_{\text{type}} \cdot \beta_{\text{blue}} \cdot \frac{1 + 0.1\,(n_r - 1)}{1 + 0.01\,n_p}
```

Here $\pi_{\text{type}}$ is the learned type prior and $\beta_{\text{blue}} = 1.15$ for systems that include a blue run; 1.15, 0.1 and 0.01 are CHOICE.

### Build loop

- Each round admits at most 2 systems, at least 500 m apart and non-crossing.
- Generated type counts follow the learned type mix $\pi_\tau$ (*Learned lift rules*, LRN). With $c_\tau$ lifts of type $\tau$ among the generated ones and $n$ the count including the next, a fitting type $\tau$ is admissible for the next lift when $c_\tau + 1 \le \pi_\tau n + \tfrac12$, the count rounded to the nearest lift; when no fitting type is, the fitting type with the largest deficit $\pi_\tau n - c_\tau$ is admissible while $c_\tau + 1 \le \pi_\tau n + 1$. So every type stays within one lift of its share, and the first aerial tram can only be the $\lceil 1/(2\pi_{\text{aerial tram}}) \rceil$-th generated lift or a later one unless only a tram fits a line. Joining lifts of *Connecting resorts* count toward the mix of their own tool.
- Every admitted system must pass the **SCC gate**: both ends of each of its runs and lifts lie in one strongly connected component that holds a network $A$ touched, and every network of the design, a strongly connected component that holds a whole lift before the extension starts, keeps a component of its own: all its nodes lie in one strongly connected component of the grown design, and no strongly connected component of the grown design holds nodes of two networks. A new run or lift can replace a walk connection as well as add one, so the condition is required of every node of every network, not of one node standing for it: automatic extension never splits a network, so every skier connection inside a network survives, and never joins two networks, whether they would meet at a shared station, at crossing runs or by a walk connection; joining them is *Connecting resorts*.
- Systems are ranked by the score of the type they are built as. Every admission changes the type mix, so before each pick every remaining system is typed anew: it takes the first fitting type the current mix admits, its lift, pylons and capacity are built for that type and it is scored for it, and the highest such score is picked next. A system the current mix admits no fitting type for waits, as a later admission can admit one. Of systems of exactly equal score the first in a fixed order is picked.
- Each round re-plans on the grown networks, so lifts chain, and the rounds continue until a round admits no system, so every valid system in $A$ is proposed.
- A system built on an earlier one passes the gates only together with it. A system depends on the earlier systems whose stations it uses, together with the systems these depend on, and on nothing else when on these alone every one of its runs and lifts has both ends in one strongly connected component that holds a network $A$ touched. Otherwise it reaches the network through other earlier systems: starting from all of them, each is left out, latest first and together with the systems that depend on it, whenever the system still reaches the network without it, so every system it depends on is needed beside the others. Dependence is reference or connectivity only; how close another system's run passes never makes one.

### Connecting resorts

Connecting is its own tool on a lasso $A$: if $A$ touches $m \ge 2$ networks (at least one node of each inside the polygon $A$), it joins all of them into one network a skier crosses both ways by skiing, walking and riding lifts up, never riding a lift down; only networks that hold a whole lift take part, not a station left only by riding down.
A join is a chain of **systems**, each a lift up from a bottom station to a top station together with its own run from that top straight back down to that bottom; a system is used both ways, up by its lift and down by its run, so every lift of a join has its own run.

- **Stations** are the networks' nodes inside $A$, each node its own station even where several lie in one planning cell, and the cells of a square lattice over $A$ of spacing $s_{\text{sep}}/\sqrt{2}$ that hold no such node, so every point of $A$ lies within half the station separation of a station (*Lift and system*). A station is a start or an end of the chain for the network its node belongs to; a station holding nodes of both networks is a start, so every chain rides at least one system.
- **A system edge** joins two stations where a lift of some generatable type may serve the line between them: a chairlift or a gondola with its length, inclination and vertical inside its extreme bounds, an aerial tram only with them inside its typical ranges where neither a chairlift nor a gondola may serve the line; and with station slopes and top elevation within the type's limits, and a line that climbs as real lifts do (*Line of a generated lift*), all measured exactly as for the lift that is then built, at the stations' own positions (a network's own node where the station is one).
- **The systems in view:** the systems leaving a top station within each of the eight compass sectors form a group ranked from the lowest bottom up, and those reaching a bottom station within each sector a group ranked from the highest top down; in every group the systems a chairlift or a gondola may serve come first and those only an aerial tram may serve after them, so a line beyond the chairlift and gondola extremes comes into view only when no chain exists without it. Of the systems a search still holds (those that have not left the graph and that its branch does not exclude), it sees at depth $d$ the first $d + 1$ of every group, so at depth 0 runs end as low and lifts reach as high as the terrain allows. A system that leaves the graph or that a branch excludes brings the next one of each of its groups into view, so a shorter line stands in for an extreme one whose run or lift fails or conflicts. Groups are ranked once, ties in a fixed order.
- **The chain** is the cheapest path between a station of one network and a station of the other on the undirected graph of the systems in view at the least depth at which such a path exists (W Dijkstra 1959); a deeper view holds every system of a shallower one, so that depth is found by bisection between depth 0 and the depth at which every system held is in view, and a weaker system serves only where the stronger ones leave no chain. A system costs $1 + (1 - \Delta z / \Delta z_{\max}) / (n + 1)$ with $n$ the number of stations and $\Delta z_{\max}$ the largest vertical of all systems, so the fewest systems come first and the most vertical decides between equally many.
- **Each system's run** is the cheapest slopeline of an admitted class from its top to its bottom (*Run fields*), re-routed and admitted by *Run gates*: first as the easiest class whose slopeline keeps within that class's 300 m cap on the planning terrain, then as the others; the system keeps the first run that passes. The slopelines from one top to the bottoms of its systems in view come from one least-cost search bounded by a cost that starts at the plane distance to the farthest bottom, which no slopeline can undercut, and doubles until every bottom is reached or a doubling reaches no new cell while half the bound is at least the costliest step of the class, which proves every cell left unreached unreachable. Each lift is the joining lift of the types that may serve its line, those whose typical ranges hold it first: the one the type mix of *Build loop* admits, counting the chain's earlier lifts, else the first of them, with a strict pylon solution, inside $A$ and in conflict with no lift. Each lift of a join carries the capacity of *Ride time and capacity* at the median occupancy $n_{p50,\tau}$ of its type.
- Each search builds the cheapest chain's runs together with those of one alternative chain per system it rides, each alternative avoiding the systems not yet built.
- A system fails **on its own** when no admitted class gives it a run, or its run with its ends on the stations fails *Run gates*, or its lift line leaves $A$, conflicts with a lift of the design or has no strict pylon solution; it leaves the graph. A system whose line conflicts with a lift of an earlier join leaves the graph of this join only. Either way the next systems of its groups come into view; a system coming into view may make a chain cheaper or shallower than a bound the search holds, so every bound of the search restarts from depth 0 and cost 0 and is raised again on its next evaluation.
- Two systems of one chain whose lift lines conflict with each other fail only **as a pair**: they exclude the chains that hold both, not either system. The search keeps a set of branches, each the systems it excludes, and takes the chain of the least depth and then the least cost over all of them; a chain that holds an excluded pair replaces its branch by two, one without each of the two systems (W Lawler 1972), each starting at depth 0 since its exclusion may bring weaker systems into view. The chain built is thus the cheapest one that holds no excluded pair, and either system of a pair still serves in a chain without the other.
- A branch leaves the search only when no chain is left even with every system it holds in view; systems only leave the graph and exclusions only grow, so such a branch never has a chain again. Every search step removes a system or excludes a pair held by the chain before it, so the search ends.

The networks are joined pair by pair, the largest pair first, until one remains. When the networks left after a join cannot all be joined and lifts of that join conflicted with systems their searches tried, that join is searched again for its cheapest chain that does not hold all of those lifts, and every join after it anew; when no such chain is left, or no lift of that join was in the way, the next pair is joined first at that step, and when no pair is left the step before it is searched again in the same way. Each repeat excludes the chain it replaces, so the search ends. A join whose lifts stand in the way of the rest is therefore replaced while its pair has another chain without all of them; joins are not varied for any other reason, such as their stations or the type mix. When no sequence of joins so searched ends with one network, the tool proposes nothing and says so.

---

## Graph edits

All derived quantities (route, class, width, capacity, pylons, core membership) are functions of the geometry alone, so every edit determines them anew. A real slope's mapped difficulty (novice, easy, intermediate, advanced or expert; only confirmed downhill pistes of these grades are imported) and a real lift's published capacity and occupancy are taken as given instead, and so is a difficulty or capacity the user sets; such a value holds until an edit changes the object's geometry or a lift's type, and a slope without a set difficulty takes its class from the terrain.

**Node move.** A node is an endpoint cluster, and every endpoint in it moves with it:

- each lift ending there is rebuilt by *Lifts: types, catenary, pylons, capacity*;
- each run ending there or at a node a walk within the link distance joins to it is re-routed by *Sketch → slope routing*, with its previous line resampled to 6 points as the sketch and only the moved end replaced.

A moved run is therefore exactly as realistic as a drawn one. A run for which no descending route to the new position exists keeps its previous geometry exactly and detaches: its end stays at its old position as a node of its own, ready to be reconnected, for example by a lift. Nothing is interpolated.

**Snapping.** A node moved to within the 30 m snap distance of another node is placed exactly on it and merged with it, so the moved objects connect there.

**The final line.** Wherever an end of a routed run is placed onto a node after routing (a sketch end snapped to a node, a moved node, a merged node), the run is admitted only if its final line passes the router's own admission: drop > 0, cumulative uphill ≤ $u_{\max}$ and steep300 ≤ cap300 of the class it was routed as, on known terrain. A sketch whose two ends snap to the same node is infeasible, since a run joins two distinct nodes.

**Chain operations.** A path is a chain $[n_0, \dots, n_N]$, and every operation keeps the invariant that each segment joins two distinct existing nodes and the chain stays connected:

- **Merge:** the merged nodes become one node at the component-wise median of their positions, and every segment incident to them becomes incident to it; infeasible above a 500 m span (CHOICE); zero-length segments collapse. Every incident segment whose end moves is re-routed exactly as in a node move, and the merge is infeasible when one of them has no descending route to the merged node; a segment whose ends stay keeps its line.
- **Delete:** an interior node fuses its two segments; a clean endpoint of a multi-segment path trims that end; lift stations, shared junctions and sole segments are infeasible.
- **Cut:** removes the segment joining two adjacent nodes, splitting the path into before and after chains.
- **Insert:** projects a point onto the centreline and splits there; infeasible within 30 m of an endpoint (the snap distance, ENG).

---

## Route planning

For a difficulty cap $\kappa_{\max}$, slopes harder than the cap are **removed from the graph before searching**, so "shortest, max red" is a true optimum over green/blue/red slopes, not a filtered result; walks and lifts are never removed.
Each criterion is a lexicographic order of whole-number costs per edge, most important first:

| Criterion | Costs, most important first |
|---|---|
| Fewest lifts | lift rides, a ride down counted as one; rides down; distance skied and walked |
| Shortest slope | rides down; distance skied and walked; total drop $\sum_e \lvert\Delta z_e\rvert$ over its slopes |

Distances and drops are counted in units of the last coordinate decimal, since the positions resolve no finer (ENG). Riding a lift down comes first in the shortest-slope order, so a route never shortens its way by riding a gondola down where some route skis instead.
Each order is solved exactly with shortest-path searches (W Dijkstra 1959). With costs $c_1, \dots, c_K$ and $n$ nodes, the $k$-th search minimises $c_k(e)\,n + 1$ over the edges left; a least path has fewer than $n$ edges, so $D_k(v) = \lfloor \mathrm{dist}_k(v) / n \rfloor$ is the least total of $c_k$ from the start, and exactly the edges with $D_k(u) + c_k(e) = D_k(v)$ lie on some least path, so the next cost is minimised over them alone; the fewest edges decide last. Every weight is strictly positive and every total a whole number inside the exact range of double precision.
A route needs two different nodes; a route from a node to itself is refused. Where no cap has a route, the components name the cause: the two nodes lie in networks that no chain of edges joins either way, or only the way back exists, as for an end that lies uphill where no lift goes.

---

## Names

Every generated slope and lift is named after the real place nearest to it, written as the bare place name, numbered when the design already holds an object of the same kind with that name.
Every word and number the rule reads is learned from the real names of the learning set (LRN), and each statistic is a one-sided binomial test at the 1 % level (ENG):

```math
\operatorname{sig}(x, n, p) \iff P\left[\operatorname{Bin}(n, p) \ge x\right] \le 0.01
```

### Words of a name

A name splits into station segments at a spaced hyphen, en dash or em dash; a trailing Arabic or Roman number of a segment is its ordinal and no part of it.
A word is a maximal run of at least two letters, compared in lower case; a single letter is a label or an initial, not a word.
The learning statistics count presences, never repetitions: a word on one kind of object in one learning area, or a distinct word or segment of one area, so a name repeated along a mapped tour and a local place that names many objects of one area count once.
The kinds are the five lift types and the slope; the groups are the lift, of any type, and the slope.
Learning reads only the features the planner designs with: operating lifts and operating, confirmed downhill pistes.

### Facility words and suffixes

With $x_k$ the presences of an item on kind (or group) $k$, $n = \sum_k x_k$ and $p_k$ the share of kind $k$ among all word presences, the item is **almost only** on $k$ when

```math
\operatorname{sig}(x_k, n, p_k) \;\wedge\; \operatorname{sig}(x_k, n, \tfrac12)
```

so it is both more frequent on $k$ than the kind's share predicts and present there more often than on all other kinds together, which needs presences in many areas.
A **facility word** is a word almost only on one kind (LRN).
A cut of a word into a stem and an ending, each at least a word long, joins a compound when the stem is a free word, one the names write on their own; with $p_{\text{free}}$ the share of free stems among all cuts of all words, an ending $e$ closing $n_e$ words, $c_e$ of them after a free stem, is **productive** when $\operatorname{sig}(c_e, n_e, p_{\text{free}})$.
A **facility suffix** is a productive ending whose closed words are almost only on one group, counted as distinct words per area (LRN); a suffix that ends in another suffix of its group is no new suffix.

### Toponymic generics

A **function word** is a word written in lower case after the first word of a segment significantly more often than not, $\operatorname{sig}(x_{\text{lower}}, n, \tfrac12)$.
A **head word** heads segments of several words more often than the share of heads among all word positions predicts.
A **toponymic generic** is a productive ending or a head word that is no facility word, no function word and is or ends in no facility suffix, whose forms (the distinct words it closes and the distinct segments it heads, per area) lie on lifts and on slopes alike, almost only on neither group, in so many areas $m$ that the sign test of presence alone is significant, $\operatorname{sig}(m, m, \tfrac12)$ (LRN).

### Places and anchors

A segment loses its facility words, every word loses the longest facility suffix it ends in, and words starting in lower case at either end of what remains are dropped as the name's function words; what remains, as written, is a **place** when one of its words is or ends in a toponymic generic.
A place sits where its name puts it: the first and the last segment of a lift name at its bottom and top station, the single segment of a lift name at its top station, every segment of a run name at its start, and every segment of a resort name of the search index at its index point.
The places are those of the design's real slopes and lifts and of the whole search index; an index that yields no place breaks the data contract.

### Choice and numbering

A lift takes the place nearest its top station and a slope the place nearest its start, by plain distance: the chord between the two points on the sphere whose degree of arc is the frame's metres per degree (W derived).
The name is the place as written; when the design already holds an object of the same kind with exactly that name, the name takes the smallest free ordinal of the learned form from the learned first number on.
The **ordinal form** is the more frequent of the Arabic and the Roman ordinal among real names that differ from another name of their area and kind only by an ordinal, and the **first number** is the most frequent smallest number beside a bare name in those groups, the smaller one on a tie (LRN).
Unnamed objects are named in id order, each against the names its kind holds so far, once, when they are created; the name stays until the user changes it.

---

## Validation

### Protocol

- **Validation set:** continuing in the same order as the learning set, the first 20 areas in AT/CH/FR/IT/DE with 15–120 km of piste, ≥ 8 lifts and a bounding box in 4.7–16.9° E and 42.9–48.4° N, sharing no feature id with the learning set or an earlier validation area (CHOICE). On source data build 202612170004 they are Bad Kleinkirchheim, Wildkogel, Obergurgl-Hochgurgl, Villars/Gryon/Les Diablerets, Ski Juwel Alpbachtal Wildschönau, Seiser Alm – Mont de Sëuc – Alpe di Siusi, Auron, Villard de Lans – Corrençon, Corviglia, Les 7 Laux, Schönried – Saanenmöser – Zweisimmen – St. Stephan, Flumserberg, Schmittenhöhe Zell am See, Le Grand-Bornand, Belvedere – Col Rodella – Passo Pordoi, Stubaier Gletscher, Ponte di Legno – Passo Tonale, Les Contamines, Saint-Luc – Chandolin and Pila ski.
- **Isolation:** no learned or fitted value is fitted on the validation set: the router weights, the grade-term constants and the routing step are selected on learning runs only, and the fitted vector is reported on further learning runs. The validation set did inform design decisions: the router corridor stays a hand-set CHOICE because a corridor fitted to how far learning runs stray from their sketches routed fewer than 99 % of the validation runs, and every regression threshold below is a value measured on the validation set.
- **Router:** the sketch protocol of *Router accuracy with a forced class*.
- **Capacity:** every validation resort is loaded with the published capacity of each of its lifts hidden, as unpublished; every real lift with a published capacity $Q$, counted once however many resorts hold it, is compared with the planner's capacity $\hat Q$ by the median $\lvert \ln(\hat Q / Q) \rvert$, the shares with $\lvert \hat Q / Q - 1 \rvert \le 0.25$ and $\le 0.5$, and the bias $\exp(\operatorname{median} \ln(\hat Q / Q)) - 1$, over all lifts and per type, beside the baseline $\hat Q = Q_{p50,\tau}$ of the same lifts (MEAS).
- **Pylons:** every real validation lift (*Pylon placement*).
- **Half rebuild:** each lift and run is placed at its length-weighted centroid, so its side does not depend on how densely it is mapped. The features on one side of the median lift centroid along the long axis of the lift centroids are kept, and the bounding box of the hidden features is $A$. A feature is identified by its kind, base id and geometry, and the kept half holds exactly the kept features and none of the hidden ones. An attempt is an *opportunity* when, before the extension runs, a kept strongly connected component that holds both stations of a lift has a node inside $A$ and the hidden half holds a real chairlift, gondola or aerial tram. This is a screen and no feasibility proof: the first condition is necessary, since the extension grows only a network the lasso touches, while the second only shows that real terrain in $A$ carries a real system, not that a strict, typical system with its own descent fits inside $A$ under the learned rules, so a non-opportunity attempt is not judged infeasible and an opportunity attempt may rightly propose nothing. An attempt that proposes nothing is *empty*: it is counted apart and judged by no gate, since every gate holds vacuously for an empty proposal. The metrics are:
  - *recall*: the share of hidden serious lift tops matched one to one to distinct generated tops within 400 m, by the assignment that matches the most pairs at the least total distance (W Kuhn 1955);
  - *coverage*: the share of hidden run length within 150 m of a generated run, with every run cut into pieces of at most the routing grid step that count with their own length;
  - *precision*: the share of generated run length within 150 m of a hidden run, measured the same way;
  - *usefulness*: the share of opportunity attempts that propose at least one system.
- **Names:** every real lift and run of the validation areas whose map name yields a place is named by the rule from every other place, the places of its own mapped feature left out; the *score* is the share whose chosen place is a place of its real name, beside the *baseline*, the mean chance that a uniformly random place no farther from its anchor than the nearest right place is right, and the same score of one-segment lift names anchored at the bottom station instead of the top. The *precision* of the extraction is the share of real places in a random sample of 300 extracted places of the validation areas and the search index, labelled by inspection. The *distance* is the distribution of the distance from each new object of the half rebuilds and the connect cases to the place that names it, and the *load time* the time of reading every name into places and building their k-d tree for the largest design of the backtest (MEAS).

### Half-rebuild results

| Metric | Definition (MEAS) |
|---|---|
| Attempts | number of half-rebuild attempts, with the opportunity and the empty ones counted apart |
| Usefulness | share of opportunity attempts that propose at least one system |
| SCC gate | number of non-empty attempts whose proposal passes the SCC gate, out of all non-empty attempts |
| Systems per resort | median number of admitted systems per attempt |
| Recall @ 400 m | median recall over the attempts |
| Coverage @ 150 m | median coverage over the attempts |
| Precision @ 150 m | median precision over the attempts |
| Generated mix | the count and share of generated chairlifts, gondolas and aerial trams over all attempts, against the learned mix $\pi_\tau$ |

Medians are taken over the validation resorts, empty attempts included.

**Interpretation.** One real layout is one plausible answer among many, so exact reproduction is not the goal.
What matters is:

1. The connectivity gate is never violated.
2. Every generated lift has a strict pylon solution, values inside the extreme range of its type and the carrier capacity of its type.
3. Generated runs fall where real runs exist (precision).
4. Where the inputs pass the opportunity screen, it usually proposes something (usefulness); since the screen proves no feasibility, the bar is a share below one.

**Failure modes:** very high-alpine resorts drift toward trams (the quota limits this); hidden halves that lie low produce little (below the drop minimum or outside the terrain band); hairpin reds on steep flanks are rejected by the sinuosity gate.

**Connecting resorts.** Each must-join pair names one top station in each of two resorts: Piz Val Grondabahn in Ischgl and Champatsch I in Scuol, Gampbergbahn in Ski Arlberg and Alblittkopfbahn in Kappl, and Furglerblick in See and Pezidbahn in Serfaus Fiss Ladis. Both resorts are loaded whole, the lasso is the axis-aligned box around the two named top stations padded by 0.02°, 0.01° and 0.02° respectively (CHOICE), the connect runs on it and every proposal is accepted. The pair is *joined* when afterwards both top stations lie in one strongly connected component of the graph without downhill lift rides, so a skier gets from either top to the other by skiing, walking and riding up alone. The metric is the share of joined pairs, and the bar is all of them.

### Regression thresholds

These thresholds are the minimum bar every re-learning and model change must keep:

| Model | Threshold |
|---|---|
| Learning | every learned table and every learned or derived calibration value, regenerated from the learning set under the published fitted and CHOICE values, within ±5 % of the published value (class boundaries within ±1 point), every text equal; the fitted values themselves are reproduced by repeating the deterministic fit, not by this regeneration |
| Router | ≥ 99 % routed; median distance to the real run ≤ 30 m; 100 % of returned runs within their class cap300; automatic difficulty within one class of the mapped label ≥ 85 % |
| Lifts | ≥ 85 % of real validation lifts strictly feasible; clearance and span per type; catenary mid-span sag below the chord equal to $f = \text{sag}\cdot L$ on level and inclined spans; the reversible-tram capacity formula |
| Connectivity | SCC gate cases; no walk ever rises beyond its rule and no chain of walks over steeper ground climbs more than $\varepsilon_z$; mean core share of the validation resorts under the learned network scales ≥ 0.94; Grimentz–Zinal ≥ 0.95 |
| Automatic extension | usefulness ≥ 0.85: at least 85 % of the opportunity half-rebuild attempts propose a system, empty attempts counted apart; SCC gate in every non-empty attempt, never violated; every generated element strictly inside $A$; every generated lift strict, inside the extreme range of its type and at the carrier capacity of its type, with capacity never a gate; generated type mix within the learned shares ± one lift |
| Capacity | with every published capacity hidden: median $\lvert \ln(\hat Q / Q) \rvert \le 0.16$, at least 65 % within ±25 % and 88 % within ±50 %, $\lvert$bias$\rvert \le 8$ %; per type median $\lvert \ln \rvert$ ≤ 0.13 for chairlifts, ≤ 0.14 for gondolas and ≤ 0.20 for surface lifts, aerial trams and funiculars (fewer than 10 validation lifts each) reported, not gated; every gated median at most that of the type-median baseline of the same run |
| Names | every generated object of the half rebuilds and the connect cases is named after a place; every extracted place holds a word that is or ends in a generic and only words of its name, cut before a facility suffix |
| Connecting resorts | for Ischgl (Piz Val Grondabahn) and Scuol (Champatsch I), Ski Arlberg (Gampbergbahn) and Kappl (Alblittkopfbahn), and See (Furglerblick) and Serfaus Fiss Ladis (Pezidbahn), a connect lasso around the two top stations joins them into one network a skier crosses both ways without riding a lift down, every time |

---

## Free-parameter register

Every other constant is learned (LRN), derived (ENG, W) or measured (MEAS) as tagged where it is defined.

| Area | Parameters (CHOICE) |
|---|---|
| Router | uphill grade limit −6 %; corridor $0.3L$ in [160, 450] m |
| Graph | core-warning threshold 5 lifts; node-merge span 500 m |
| Extension | 14 peaks; 2 systems per round; 500 m between systems; blue bonus 1.15; typicality weights 0.4 / 0.6; score weights 0.1 / 0.01 |
| Connecting | the side-by-side angle of two lift lines 25° |
| Mapping and protocol | learning set: AT/CH/FR/IT/DE/SI, centre 5.5–16.5° E and 44–48.2° N, ≥ 25 km of piste, ≥ 60 % untaken features, 60 domains; learning runs: connectors and ski paths, length < 300 m, drop < 50 m, mean grade < 5 % and sinuosity > 2 excluded; runs within 150 m of a lift top; validation set: 20 areas in AT/CH/FR/IT/DE, 15–120 km of piste, ≥ 8 lifts; router validation runs of 400–2500 m with ≥ 60 m drop; half split at the median; recall within 400 m, coverage and precision within 150 m; the blind-merge baseline of 100 m and 200 m; the connect lassos 0.02°, 0.01° and 0.02° beyond the two top stations; 6-point sketches with ±40 m jitter; the coordinate search with factors ½ and 2 in two passes; the candidate routing steps 5, 7.5, 10, 12.5, 15 and 20 m against a 5 m reference; the router-weight search on 150 random learning runs, the resolution study on the first 40 of them and the report on another 150 |

---

## References

**Norms and grading**

- SKUS RABU 2025 (Richtlinien Schneesportanlagen) §14, §18, §20–24: https://www.skus.ch/de/recht-2.html
- ÖNORM S 4611 classification excerpt, Tirol Pistengütesiegel report: https://www.tirol.gv.at/fileadmin/themen/sport/berg-und-ski/downloads_berg_und_ski/guetesiegel/Pistenguetesiegel_Bericht.pdf
- DIN 32912 / ÖNORM S 4610: https://de.wikipedia.org/wiki/Skipiste
- *Piste*: https://en.wikipedia.org/wiki/Piste

**Ropeways and lifts**

- Leitner: https://www.leitner.com
- Wikipedia: *Schlepplift* https://de.wikipedia.org/wiki/Schlepplift, *Sesselbahn* https://de.wikipedia.org/wiki/Sesselbahn, *Umlaufseilbahn* https://de.wikipedia.org/wiki/Umlaufseilbahn, *Pendelbahn* https://de.wikipedia.org/wiki/Pendelbahn
- EN 12929-1:2015+A1:2022 (title and scope only; paywalled, so the ENG clearances are used)
- OpenStreetMap, *piste:type=connection*: https://wiki.openstreetmap.org/wiki/Tag:piste:type%3Dconnection

**Terrain**

- EuroGeographics, *EuroDEM*: https://eurogeographics.org/maps-for-europe/eurodem/

**Mathematics**

- Catenary: https://en.wikipedia.org/wiki/Catenary
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. doi:10.1007/BF01386390
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. doi:10.1137/0201010
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2(1–2), 83–97. doi:10.1002/nav.3800020109
- Lawler, E. L. (1972). A procedure for computing the K best solutions to discrete optimization problems and its application to the shortest path problem. *Management Science* 18(7), 401–405. doi:10.1287/mnsc.18.7.401
- Penalty method: https://en.wikipedia.org/wiki/Penalty_method
- Chaikin, G. M. (1974). An algorithm for high-speed curve generation. doi:10.1016/0146-664X(74)90028-8
- Douglas, D. H. (1994). Least-cost path in GIS using an accumulated cost surface and slopelines. *Cartographica* 31(3). doi:10.3138/D327-0323-2JUT-016M
- Tobler's hiking function: https://en.wikipedia.org/wiki/Tobler%27s_hiking_function
- Alberti, G. (2019). *movecost*. doi:10.1016/j.softx.2019.100331
- Zevenbergen, L. W. & Thorne, C. R. (1987). Quantitative analysis of land surface topography. doi:10.1002/esp.3290120107
- Horn, B. K. P. (1981). Hill shading and the reflectance map. doi:10.1109/PROC.1981.11918
- Mitterwallner et al. (2024). doi:10.1371/journal.pone.0299735
