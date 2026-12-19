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
- [Capacity as maximum flow](#capacity-as-maximum-flow)
- [Automatic extension](#automatic-extension)
- [Graph edits](#graph-edits)
- [Route planning](#route-planning)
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
| $W$ | Slope width | m |
| $\kappa$ | Run class (novice, easy, intermediate, advanced, expert) | — |

Grades are percentages throughout: $100\%$ is $45°$.
A **run** is a directed polyline $\mathbf{p}_0, \dots, \mathbf{p}_n$ in the plane with a class; a **lift** is a directed straight segment between two stations with a type.

---

## Terrain model

### Elevation grid

Terrain is a geographic elevation grid $z_{i,j}$ with 2″ cells (≈ 42 m × 62 m at 47° N) and upper-left tie point $(X_0, Y_0) = (16198.1489″, 174601.8472″)$ (MEAS).
A geographic point maps to fractional grid coordinates by

```math
\text{col} = \frac{3600\,\lambda - X_0}{2}, \qquad \text{row} = \frac{Y_0 - 3600\,\varphi}{2}
```

### Bilinear interpolation

Elevation is interpolated **bilinearly on cell centres**; nearest-cell lookup would terrace a 10 m routing grid into 60 m steps (CHOICE).
With $u = \text{col} - \tfrac12$, $v = \text{row} - \tfrac12$, $i = \lfloor v \rfloor$, $j = \lfloor u \rfloor$, $\xi = u - j$ and $\eta = v - i$:

```math
z = (1-\xi)(1-\eta)\,z_{i,j} + \xi(1-\eta)\,z_{i,j+1} + (1-\xi)\eta\,z_{i+1,j} + \xi\eta\,z_{i+1,j+1}
```

**Domain.** $z$ is defined only where all four cells are known; elsewhere $z$ is undefined.
Extending $z$ by clamping to the domain edge would create artificial plateaus that a least-cost router exploits, for example a "blue" run with a 4 km dead-flat section (MEAS).

### Local metric frame

Around a reference point $(\lambda_0, \varphi_0)$, the equirectangular approximation gives

```math
x = 111\,320 \cdot \cos\varphi_0 \cdot (\lambda - \lambda_0), \qquad y = 111\,320 \cdot (\varphi - \varphi_0)
```

Planning grids are regular in this frame: 10 m for routing, 20 m for extension fields (CHOICE).

### Gradient, fall line, along-grade and cross-slope

On a grid of spacing $h$, central differences give $\nabla z = (\partial_x z, \partial_y z)$ (W Zevenbergen & Thorne 1987); bilinear interpolation already smooths the cell noise, so Horn's (1981) wider 3 × 3 stencil is not needed (CHOICE).
Learning uses $h = 15$ m (CHOICE).

```math
S = 100\,\lVert\nabla z\rVert, \qquad \theta_{\text{fall}} = \operatorname{atan2}\!\left(-\partial_x z,\; -\partial_y z\right) \quad (0° = \text{north})
```

For travel along a unit vector $\hat{u}$, the **along-grade** and **cross-slope** are

```math
g = -100\,\nabla z \cdot \hat{u}, \qquad c = \sqrt{S^2 - g^2}
```

so $g^2 + c^2 = S^2$.
With traverse angle $\theta$ off the fall line this is the traverse identity $g = S\cos\theta$, $c = S\sin\theta$.
Example: a target of 22 % on 50 % terrain needs $\theta = \arccos(22/50) \approx 64°$ and leaves a cross-slope of $50\sin 64° \approx 45\%$ to be graded away.

---

## Learning from real resorts

All learned values are order statistics of real lifts and runs of the **60 largest non-overlapping Alpine domains**, draped on the terrain of *Terrain model*.
Domains are taken in order of descending piste length and kept if their country is AT, CH, FR, IT, DE or SI, their centre lies in 5.5–16.5° E and 44–48.2° N, they have at least 25 km of piste, their bounding box lies in 4.6–16.9° E and 42.8–48.4° N inside the terrain grid, they are not an umbrella pass (Dolomiti Superski, Ski amadé), and at least 60 % of their feature ids (the base id of a multi-part feature) are not yet taken by an earlier domain; selection stops at 60 (CHOICE).
The 20 validation resorts (*Validation*) share no feature with the 60.

### Sample of meaningful runs

Runs are the core of a resort and lifts serve them, so learning starts from runs. Of all run pieces, 5,699 are kept (LRN):

| Excluded because | Count |
|---|---|
| Connector or ski path by name | 304 |
| Freeride or unclassified | 634 |
| Length < 300 m | 5,398 |
| Drop < 50 m | 661 |
| Mean grade < 5 % | 2 |
| Sinuosity > 2 | 329 |

Each run is oriented downhill by $z$ and resampled every 20 m (CHOICE).

### Learned run rules

Per class, with grades in % and lengths in m (LRN; cap300 is defined in *Difficulty classification*):

| Class | Along-grade target (p50) | cap100 (p75) | cap300 | Cross-slope ok / max (p50 / p90) | Terrain band (p10–p90) | Min generated length (p25) | Max sinuosity (p90) | n |
|---|---|---|---|---|---|---|---|---|
| novice | 13.0 | 25.0 | 19.7 | 12.5 / 35.0 | 11.8–37.8 | 510 | 1.52 | 245 |
| easy | 16.7 | 32.7 | 26.8 | 13.7 / 38.7 | 13.9–43.1 | 553 | 1.58 | 2233 |
| intermediate | 23.3 | 42.3 | 36.2 | 12.9 / 37.2 | 17.2–46.6 | 535 | 1.47 | 2451 |
| advanced | 31.1 | 53.8 | 44.6 | 12.4 / 35.5 | 20.4–54.7 | 499 | 1.31 | 732 |
| expert | 33.4 | 61.2 | 53.4 | 11.8 / 38.3 | 18.5–61.3 | 563 | 1.44 | 38 |

### Aspect weights

The normalised frequency of fall-line bearings among real runs (LRN):

| N | NE | E | SE | S | SW | W | NW |
|---|---|---|---|---|---|---|---|
| 0.98 | 0.97 | 0.84 | 0.60 | 0.41 | 0.45 | 0.83 | 1.00 |

North-facing slopes dominate, consistent with north-facing terrain being named as a snow-reliability option for new ski terrain (W Mitterwallner et al. 2024).

### Learned lift rules

Per lift type (*Types*), p10–p90 unless noted (LRN):

| Type | Length (m) | Inclination (%) | Vertical (m) | Top slope (p75) | Top elevation (p95) | Capacity p50 / p10 (pph) | n |
|---|---|---|---|---|---|---|---|
| chairlift | 556–1814 | 18.4–38.4 | 132–554 | 29.2 % | 2724 m | 2400 / 1400 | 1054 |
| gondola | 757–2546 | 16.9–40.7 | 184–784 | 28.2 % | 2784 m | 2400 / 1500 | 466 |
| aerial_tram | 174–2584 | 12.6–48.8 | 46–900 | 41.2 % | 3293 m | 1030 / 500 | 99 |
| surface_lift | 111–989 | 8.4–30.7 | 10–251 | 27.9 % | 2548 m | 770 / 550 | 967 |

Capacity distribution (LRN):

| Type | p1 | p10 | p50 | p90 | p99 | n |
|---|---|---|---|---|---|---|
| Gondola | 578 | 1500 | 2400 | 3200 | 3900 | 393 |
| Chairlift | 700 | 1400 | 2400 | 3000 | 4080 | 761 |
| Surface lift | 300 | 550 | 770 | 1029 | 1646 | 478 |
| Aerial tram | 376 | 500 | 1030 | 1870 | 2600 | 53 |

Occupancy: chairs 2–6 seats, gondola cabins 6–12, aerial tram cabins p10 20 / p50 75 / p90 125 persons (LRN).

**Topology.** A median of 2 meaningful runs start within 150 m of a chairlift top.
The p75 distance from a lift top to the nearest run start is 36 m, and from a lift bottom to the nearest run end 26 m, consistent with the 30 m snap distance (ENG, *Hubs and walk connections*) (LRN).

### Skier-flow constant $k$

Published skier-density norms are paywalled, so the flow one metre of piste width carries is learned (LRN).
For each of 1,166 serious lifts with a known capacity, with $\mathcal{R}(\ell)$ the runs starting within 150 m of its top and $\bar{W}$ the mid-band width of each run's class (*Slope width*):

```math
k_\ell = \frac{Q_\ell}{\sum_{r \in \mathcal{R}(\ell)} \bar{W}_r}, \qquad k = \operatorname{p90}(k_\ell) = 50.9\ \text{pph per metre}
```

Choosing p90 means that 90 % of real lift tops are carried by their runs at mid-band width.
p75 (33 pph/m) makes a single blue run unable to carry even a small chairlift, so the extension degenerates into low-capacity aerial trams (MEAS).

---

## Polyline geometry

**Resample and drape.** Polylines are resampled at a fixed step (10 m for runs, CHOICE), and every vertex gets $z$ from *Bilinear interpolation*.

**Steepest window.** For a draped polyline with cumulative distance $s$ and window length $w$:

```math
S_{\max}(w) = \max_{s_0} \; 100 \cdot \frac{z(s_0) - z(s_0 + w)}{w}
```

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

- The grid is the 10 m lattice restricted to the corridor: cells within $W_c$ of the sketch, with $W_c = \operatorname{clip}(0.3\,L_{\text{sketch}},\ 160,\ 450)\ \text{m}$ (CHOICE).
- States are (cell × 16 headings) plus a start state.
- Moves are the 8 king steps and 8 knight steps; a turn of more than 70° per step is forbidden (CHOICE).
- The run is the least-cost path in this directed graph (W Dijkstra 1959).

### Edge cost

For a move of length $\Delta s$ with along-grade $g$, cross-slope $c$, distance $d$ to the sketch, backtracking indicator $b$ and heading change $\Delta\theta$:

```math
\text{cost} = \Delta s\left[1 + w_g P_g(g) + 1.5\,P_x(c) + 2.5\left(\frac{d}{W_c}\right)^2 + 3.0\,b\right] + 0.35\,h\left(\frac{\Delta\theta}{22.5°}\right)^2
```

with $w_g = 1$ initially and grid step $h = 10$ m. The weights 1 / 1.5 / 2.5 / 3 / 0.35 come from a five-variant ablation (CHOICE). The 16 move directions are not evenly spaced (each 45° octant splits into gaps of 26.6° and 18.4°, mirrored in the next octant), so $22.5°$ is their mean spacing.

**Grade term** around the learned class target $t$ and cap $\bar g = \text{cap100}$ (*Learned run rules*), with the constants $-6\%$, 30, 4, 0.6, 4, 2.5 and 3 chosen by the same ablation (CHOICE):

```math
P_g(g) =
\begin{cases}
\infty & g < -6\% \\
30 + 4\lvert g\rvert & -6\% \le g < 0 \quad \text{(uphill)} \\
0.6\left(\dfrac{t - g}{t}\right)^2 + F(g) & 0 \le g < t \\
4\left(\dfrac{g - t}{\bar g - t}\right)^2 + F(g) & t \le g \le \bar g \\
4 + 2.5\left(\dfrac{g - \bar g}{3}\right)^2 & g > \bar g
\end{cases}
\qquad
F(g) = \max\!\left(0, \frac{4 - g}{2}\right)^2
```

$P_g$ is continuous at $\bar g$ and equals 4 there, because $F(\bar g) = 0$ for $\bar g \ge 4\%$; at $t$ it reaches its minimum $F(t) = 0$. It jumps at $g = 0$ (from 30 to 4.6) by design. $F$ penalises grades below 4 % (CHOICE; the minimum skiable grade is about 5 %, ENG).
It is a quadratic deviation cost with an "against direction" penalty, in the anisotropic slope-cost tradition (W Tobler 1993, Alberti 2019).

**Cross-slope term**, using the learned tolerances $c_{\text{ok}}$ and $c_{\max}$ (*Learned run rules*):

```math
P_x(c) = \max\!\left(0,\ \frac{c - c_{\text{ok}}}{c_{\max} - c_{\text{ok}}}\right)^2
```

ÖNORM S 4611 and SKUS RABU limit cross-slope as well as longitudinal slope (W).

### Penalty escalation for the 300 m cap

An edge cost cannot see a 300 m window. If the path has steep300 > cap300, set $w_g \leftarrow 2w_g$ and solve again, up to 3 times (W exterior penalty method; CHOICE).
This is needed for 42 of 848 validation runs (MEAS).

If three escalations still miss the cap, the class is infeasible for this sketch, and the certificate is the smallest steep300 achieved, for example 30.4 % against a cap of 19.7 %.

### Post-processing

The path is smoothed by Chaikin ×3, resampled at 10 m and draped. The run must descend: net uphill is at most 30 m (CHOICE).

### Automatic difficulty

The class is not an input. For each class $\kappa$, route $r_\kappa$; let $K$ be the set of classes whose routing meets its cap, and $D_\kappa$ the mean deviation of $r_\kappa$ from the sketch. Then:

```math
D^* = \min_{\kappa \in K} D_\kappa, \qquad \kappa^\dagger = \text{easiest } \kappa \in K \text{ with } D_\kappa = D^*
```

If $K = \varnothing$, no run is produced, and the certificate is the steepest unavoidable section of *Penalty escalation for the 300 m cap*.

The class whose run follows the sketch most closely wins, and only exact ties go to the easier class; there is no tolerance constant. The result is $r_{\kappa^\dagger}$, and its **label is the terrain classification of that run** (*Difficulty classification*), not $\kappa^\dagger$ itself.

Since $D_{\kappa^\dagger} = D^* \le D_\kappa$ for every $\kappa \in K$, the chosen run is never farther from the sketch than the forced-class run of the mapped label, whose accuracy is given in *Router accuracy with a forced class*.
Mapped labels agree with their own terrain only 39–64 % of the time (MEAS), so agreement with the mapped label is a weak target; *Regression thresholds* fixes the bar.

### Router accuracy with a forced class

849 validation runs of 400–2500 m with ≥ 60 m drop. Each sketch has 6 points of the real run, with the inner 4 jittered by ±40 m (MEAS):

| Class | n | Distance to real p50 / p90 | steep300 ≤ cap: routed / real | Terrain class = label: routed / real | Cross-slope: routed / real |
|---|---|---|---|---|---|
| novice | 22 | 27 / 47 m | 100 / 68 % | 100 / 64 % | 18.7 / 18.4 % |
| easy | 311 | 26 / 53 m | 100 / 85 % | 63 / 41 % | 17.9 / 17.6 % |
| intermediate | 378 | 26 / 58 m | 100 / 79 % | 69 / 48 % | 17.0 / 16.2 % |
| advanced | 137 | 26 / 61 m | 100 / 69 % | 69 / 39 % | 17.2 / 16.5 % |

848 of 849 runs are routed (1 infeasible corridor).
Real mapped lines are less cap-compliant because of mapping noise and genuinely short steep pitches, which the norms exempt; European grading is only loosely tied to slope (W *Piste*).
The routed run stays within about one piste width of the real one.

---

## Difficulty classification

A run is classified by its **steepest 300 m window** (ENG), against boundaries learned as midpoints between neighbouring class medians $m_\kappa$ of steep300 (LRN):

```math
b_\kappa = \tfrac12\left(m_\kappa + m_{\kappa+1}\right) \quad \Rightarrow \quad b = 19.7,\ 26.8,\ 36.4,\ 44.6\ \%
```

| steep300 | Class | Colour |
|---|---|---|
| < 19.7 % | novice | 🟢 |
| 19.7–26.8 % | easy | 🔵 |
| 26.8–36.4 % | intermediate | 🔴 |
| 36.4–44.6 % | advanced | ⚫ |
| ≥ 44.6 % | expert | ⚫ |

The learned caps are $\text{cap300}_\kappa = \min(\text{p75}_\kappa,\ b_\kappa)$, with $b_\kappa$ the upper boundary of class $\kappa$ and $b_{\text{expert}} = \infty$, so $\text{cap300}_{\text{expert}} = \text{p75}_{\text{expert}}$.

These boundaries are consistent with the norms (W):

- ÖNORM S 4611 and DIN 32912: blue ≤ 25 %, red ≤ 40 %, for longitudinal and cross slope, with short sections exempt.
- SKUS RABU 2025 §18: blue ≤ 15° and red ≤ 25°. Since $\tan 15° = 26.8\%$, this is exactly the learned blue/red boundary; the red limits (40 %, $\tan 25° = 46.6\%$) lie above the learned 36.4 %.

---

## Slope width

The width is the larger of a terrain-driven and a traffic-driven width, clamped to the class's width band.

**Terrain width (belt model).** Grading a piste of width $W$ across cross-slope $c$ cuts and fills each edge by

```math
H_{\text{edge}} = \frac{c}{100}\cdot\frac{W}{2}
```

Limiting this to $H_{\text{th}} = 2.5$ m (ENG) gives

```math
W_{\text{terrain}} = \frac{200\,H_{\text{th}}}{\lvert c\rvert}
```

with $W_{\text{terrain}} = \infty$ for $c = 0$, which the clip below bounds by $W_{\max,\kappa}$.

**Capacity width.** With $F_r$ the skier flow through the run from the maximum flow (*Capacity as maximum flow*) and $k$ from *Skier-flow constant $k$*:

```math
W_{\text{cap}} = \frac{F_r}{k}
```

**Result:**

```math
W = \operatorname{clip}\!\left(\max(W_{\text{terrain}},\ W_{\text{cap}}),\ W_{\min,\kappa},\ W_{\max,\kappa}\right)
```

| Class | $W_{\min}$–$W_{\max}$ (ENG) |
|---|---|
| novice | 10–25 m |
| easy | 20–35 m |
| intermediate | 25–40 m |
| advanced | 20–35 m |
| expert | 20–35 m |

Since the run edge capacity is $k\,W_{\max,\kappa}$ (*Capacity as maximum flow*), $W_{\text{cap}} \le W_{\max,\kappa}$ always holds; a run whose edge is saturated in a minimum cut, so that $W_{\text{cap}} = W_{\max,\kappa}$ and the arriving demand exceeds it, is a **bottleneck**.

---

## Lifts: types, catenary, pylons, capacity

### Types

Real lifts map onto four lift types (ENG; rope tows, moving carpets and funiculars are CHOICE):

| Lift type | Real lifts | Direction |
|---|---|---|
| surface_lift | drag lifts, T-bars, J-bars, platters, rope tows, moving carpets | up only |
| chairlift | chairlifts | up only |
| gondola | gondolas, mixed lifts | both ways |
| aerial_tram | cable cars (incl. 3S), funiculars | both ways |

Railways are excluded. Automatic extension generates chairlifts, gondolas and aerial trams only.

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

The mid-span sag of a level catenary is $a(\cosh\frac{L}{2a} - 1) \approx \frac{L^2}{8a}$, so choosing

```math
a = \frac{L}{8\,\text{sag}}
```

reproduces the design mid-span sag $f = \text{sag}\cdot L$ in the small-sag limit; with $\chi = L/2a = 4\,\text{sag}$, the relative error is $\frac{\cosh \chi - 1}{\chi^2/2} - 1 \approx \frac{\chi^2}{12} = \frac{4}{3}\,\text{sag}^2$, below 0.5 % for $\text{sag} \le 0.06$.

### Pylon placement: tower spotting by dynamic programming

This is transmission-line *tower spotting* (W Medeiros et al. 2021, Viera & Toledo 2006, Lin Zheng 1993).

- **Candidates:** positions $x_i$ every $L/140$ along the line, each with 8 height levels $H \in [0.5, 1.5]\cdot H_p$ (CHOICE).
- **Feasible span** $(i, H) \to (j, H')$: $s_{\min} \le x_j - x_i \le s_{\max}$, and the catenary between the pylon tops clears the terrain by at least the required clearance everywhere.
- **Station ramp:** near an anchor, at distance $d$, the required clearance ramps linearly from $0.8\,H_s$ to $h_{\min}$ over $s_{\min}$, because anchor-near points are exempt from the line clearance (ENG; linear ramp CHOICE):

```math
h_{\text{req}}(d) = 0.8\,H_s + \left(h_{\min} - 0.8\,H_s\right)\min\!\left(1, \frac{d}{s_{\min}}\right)
```

The recurrence over the cheapest cost $C$ to reach pylon $(j, H')$ is

```math
C(j, H') = \min_{(i,H)\ \text{feasible}} \Big[ C(i, H) + 1 + 0.03\,H' + 0.05\,O_{ij} \Big]
```

where $O_{ij}$ is the span's clearance in excess of the soft cap $2.5\,h_{\min}$ (CHOICE weights).
The soft cap has a legal rationale for open vehicles: the maximum vehicle-to-ground distance must take account of the risk of fall and of rescue, and passengers must be brought to safety within a set time (W EU Regulation 2016/424, Annex II 3.1.3 and 7.2); for chairlifts and surface lifts it is a safety preference, for cabins only an aesthetic one. The numeric limits sit in the paywalled harmonised standards, so the clearances stay the ENG values.
The objective is therefore mainly the pylon count, with a light preference for short pylons and for cables that do not float far above the ground.

**Feasibility ladder:** strict → 50 % clearance → 2× span; a solution found on a relaxed rung is a relaxed solution. Automatic extension admits strict solutions only. A real lift with no solution on any rung keeps its mapped stations and a pylon-free cable and is marked infeasible; a placed lift with no solution does not exist.
The ladder mirrors the classic three-phase placer (clearance violations → max spacing → re-check).

On all 491 real validation lifts: 432 feasible and 431 strict; the median pylons per km are 5.6 for chairlifts, 3.8 for gondolas and 1.5 for aerial trams (MEAS).

### Ride time and capacity

The ride time is $T = L_{\text{incl}} / v$, with the inclined length $L_{\text{incl}} = \sqrt{L^2 + \Delta z^2}$.
Capacity is sized so that the lift's skiers can ski down.

**Circulating lifts** (surface, chair, gondola): with $Q_{\text{req}}$ the maximum flow from the lift's top alone into the network, with every run edge at its capacity $k\,W_{\max,\kappa}$ (*Capacity as maximum flow*),

```math
Q = \operatorname{clip}\!\left(Q_{\text{req}},\ Q_{p1},\ Q_{p99}\right)
```

So $Q$ is typical ($Q_{p10} \le Q \le Q_{p90}$) whenever $Q_{\text{req}}$ is, and leaves the typical range only as far as $Q_{\text{req}}$ requires, never beyond the extremes.
Since run capacities are the constants $k\,W_{\max,\kappa}$, $Q_{\text{req}}$ depends neither on other lifts nor on widths; the joint flow with all sized lifts then gives each run's flow $F_r$ and its width, in that order, with no iteration.

**Aerial tram** (reversible jig-back, two cabins of $n$ persons). One cabin departs uphill every ride plus dwell, so

```math
Q = \frac{3600\,n}{T + t_{\text{dwell}}}, \qquad T = \frac{L_{\text{incl}}}{10\ \text{m/s}}, \qquad t_{\text{dwell}} = 60\ \text{s}
```

The 60 s dwell is fitted against 129 real trams with known occupancy, duration and capacity: median relative error 17 %, against 19 % for 30 s and 22 % for 120 s (MEAS).
The cabin size $n$ is the smallest integer in the learned range $[n_{p10}, n_{p90}] = [20, 125]$ persons with $Q \ge Q_{\text{req}}$, and $n_{p90}$ if none suffices, because capacity never blocks a lift (LRN); a long tram is therefore not automatically high-capacity.

### Typical and extreme ranges

A lift value is **typical** inside p10–p90 of real lifts of its type, so 20 % of real lifts are atypical by construction, and **extreme** outside p1–p99 (chairlift: length 252–2362 m, inclination 9–46 %, vertical 32–713 m) (percentile choice CHOICE, values LRN).
Automatic extension requires typical values.

---

## Resort graph and connectivity

### Directed graph

The nodes are endpoint clusters; the edges are directed:

- a run $r$: start → end;
- a lift $\ell$: bottom → top, and additionally top → bottom for gondolas and aerial trams (ENG);
- a hub link (*Hubs and walk connections*): downhill or level only.

### Hubs and walk connections

Real maps model walks between stations and pistes as connection ways, "ways that connect ski lifts with each other", with a one-way restriction where the incline demands it, but many are unmapped, which leaves gaps that do not exist in reality (W OpenStreetMap *piste:type=connection*).
A blind merge closes those gaps, but it also makes steep gaps walkable *uphill*, which no skier can do. The graph therefore uses three learned rules:

1. **Merge** endpoints within the learned p75 gap of 35.5 m (LRN; close to the 30 m snap distance).
2. **Hub links** join a node $a$ to a node $b$ at most $d_{\text{link}}$ apart, where $d_{\text{link}}$ is the p95 of the distance from real lift stations to their nearest run endpoint (LRN). A hub link never leads uphill: $a \to b$ exists if and only if $z_b \le z_a + \varepsilon_z$, where $\varepsilon_z$ is the learned elevation noise of the terrain, the p95 of $\lvert z_a - z_b\rvert$ over endpoint pairs merged into one node (LRN). Level pairs ($\lvert z_a - z_b\rvert \le \varepsilon_z$) are therefore linked both ways, downhill pairs one way, and uphill pairs never.
3. An endpoint within $d_{\text{link}}$ of a run's **interior** links to a new node on that run under the same direction rule, so lifts can start beside a run.

New and generated entities snap to existing nodes within 30 m (ENG).

### Core resort

Strongly connected components follow from Tarjan's algorithm (W Tarjan 1972); the 5-lift threshold below only decides when the object warnings start (CHOICE):

```math
\mathcal{C} = \arg\max_{\text{SCC } K} \lvert K \rvert, \qquad \text{core exists} \iff \#\{\ell : \ell \subset \mathcal{C}\} \ge 5
```

For an entity $e = (u \to v)$ with SCC label function $\text{scc}(\cdot)$:

| Property | Definition |
|---|---|
| In core | $u \in \mathcal{C}$ and $v \in \mathcal{C}$ |
| Disconnected | not in core |
| One-way trip | $\text{scc}(u) \ne \text{scc}(v)$ |

A bidirectional lift is never one-way, because its reverse edge keeps both ends in one SCC.
Both properties are undefined while no core exists.
The **strict gate** of automatic extension is that every generated entity is in $\mathcal{C}$, whatever its size.

### Connectivity of real data

A blind merge (endpoints within 100 m merged, run ends within 200 m pulled onto lifts, all two-way) reaches a mean core share of 0.947 on the validation resorts, partly through false steep two-way merges, so a high share alone is no proof of a correct graph (MEAS).
The data also has real gaps: at Grimentz–Zinal two lift bottom stations lie 359 m from any mapped piste at $\Delta z = -3$ m, a walk that exists in reality but is unmapped (MEAS).
Under the learned hub rules, the core share of the validation resorts is measured as a regression value (*Regression thresholds*).
The remaining outside-core ends are gaps in the data, not in reality, and the model does not invent edges to close them.

---

## Capacity as maximum flow

Skier flow is a maximum-flow problem (W Dinic 1970; max-flow = min-cut) on the graph of *Resort graph and connectivity* with a super-source $s$ and a super-sink $t$:

```math
\begin{aligned}
s \to \text{top}(\ell) &: \quad Q_\ell && \text{for every lift } \ell \\
\text{start}(r) \to \text{end}(r) &: \quad k\,W_{\max,\kappa(r)} && \text{for every run } r \\
\text{hub links} &: \quad \infty \\
\text{bottom}(\ell) \to t &: \quad \infty && \text{for every lift } \ell
\end{aligned}
```

The lift edges of *Resort graph and connectivity* carry no flow here: skiers enter at lift tops from $s$ and leave at lift bottoms to $t$, so a reverse gondola or tram edge cannot bypass the runs.

It yields:

- the flow $F_r$ per run, which feeds the capacity width $W_{\text{cap}}$ (*Slope width*);
- the **served share** $\phi = \text{maxflow} / \sum_\ell Q_\ell$;
- the **bottlenecks**, the saturated run edges of a minimum cut.

Run capacity uses the class's maximum width $W_{\max}$, which is what makes a bottleneck mean "even the widest allowed piste is too narrow".
Capacity is a best-effort estimate: it sizes lifts and widths and breaks ties between otherwise equal alternatives, and it never makes a slope, lift or proposal infeasible.
Example: the real Schmittenhöhe network serves 72 % with 9 bottleneck runs (MEAS).

---

## Automatic extension

Inside a given polygon $A$, the planner searches for **slopes first** and then the lifts that serve them (W Douglas 1994).
One round runs on a 20 m grid.

### Run fields

1. **Sources.** The core $\mathcal{C}$ of *Resort graph and connectivity*; field sources are core run cells and core lift stations only.
2. **Fields.** For each class $\kappa \in \{\text{easy}, \text{intermediate}, \text{advanced}\}$ (blue, red, black), two multi-source least-cost fields with the cost of *Edge cost*:
   - on the **reversed** graph, $\Phi^{\downarrow}_\kappa(\mathbf{x})$ is the cost to ski from $\mathbf{x}$ *into* the network: the *new-top* pattern, where a new lift brings skiers up to $\mathbf{x}$;
   - on the **forward** graph, $\Phi^{\uparrow}_\kappa(\mathbf{x})$ is the cost to ski *from* the network down to $\mathbf{x}$: the *new-valley* pattern, where a new lift brings skiers back up from $\mathbf{x}$.

   This is Douglas's accumulated cost surface, and its predecessor pointers are the slopelines (W Douglas 1994).
   Adding the new-valley pattern raises top recall from 0.12 to 0.26 (MEAS).

### Candidate stations

With $\Delta z$ the drop to the network, $v_{\text{cap}}$ the chairlift vertical p90, $\alpha$ the aspect weight (*Aspect weights*), $\nu$ the Euclidean distance to existing infrastructure capped at 800 m, and realism $\rho = \Phi_{\text{ideal}} / \Phi$ (the cost at the learned target grade divided by the actual field cost):

```math
\text{typicality}(\mathbf{x}) = \min(\Delta z,\ v_{\text{cap}}) \cdot \alpha \cdot \left(0.4 + 0.6\,\frac{\nu}{800}\right) \cdot \min(\rho, 1)
```

The weights 0.4 / 0.6 are CHOICE.

Candidates are the local maxima of typicality within 400 m (non-maximum suppression, 14 peaks), inside $A$ and within a 250–3000 m ring of the network.
They must also satisfy all of:

- $\Delta z \ge 130$ m (about the chairlift vertical p10);
- $\rho \ge 0.35$;
- top-station slope ≤ the learned p75 and top elevation ≤ the learned p95 (*Learned lift rules*).

### Run gates

The slopeline is traced and **re-routed with the router of *Sketch → slope routing*** on the 10 m grid. A run is admitted only if:

| Gate | Threshold |
|---|---|
| steep300 | ≤ class cap300 |
| Uphill | ≤ 30 m |
| Length | ≥ learned p25 |
| Sinuosity | ≤ learned p90 (no zig-zag reds on black terrain) |
| On learned terrain band | ≥ 60 % of length |
| Inside $A$ | the whole run |

### Lift and system

1. **Type.** The lift runs from the run's network end to its fresh end, typed as the first of chairlift → gondola → aerial tram whose learned length, inclination, vertical and top-elevation ranges all fit.
2. **Lift constraints.** Both stations and the whole line lie inside $A$. It must not cross existing lifts, must keep at least 400 m to every other station, and must have a strict pylon solution (*Pylon placement: tower spotting by dynamic programming*).
3. **More runs.** Further runs of other classes from or to the same new station are added when distinct (mean gap > 80 m) and admitted by the gates.
4. **Capacity.** The lift is sized exactly as in *Ride time and capacity*, with $Q_{\text{req}}$ the flow its runs can carry; capacity never rejects a system.
5. **Score**, with $n_r$ the number of runs and $n_p$ the pylon count:

```math
\text{score} = \min(\Delta z, v_{\text{cap}}) \cdot \text{skiable share} \cdot \alpha \cdot (\text{novelty term}) \cdot \pi_{\text{type}} \cdot \beta_{\text{blue}} \cdot \frac{1 + 0.1\,(n_r - 1)}{1 + 0.01\,n_p}
```

Here $\pi_{\text{type}}$ is the learned type prior and $\beta_{\text{blue}} = 1.15$ for systems that include a blue run; 1.15, 0.1 and 0.01 are CHOICE.

### Build loop

- Each round admits at most 2 systems, at least 500 m apart and non-crossing.
- Generated type counts are capped by the learned type mix $\pi_\tau$ (chairlift 0.65, gondola 0.29, aerial tram 0.06 of real serious lifts, LRN): of $n$ generated lifts, at most $\lceil \pi_\tau\,n \rceil$ are of type $\tau$. Since $\sum_\tau \lceil \pi_\tau n \rceil \ge n$, some type is always admissible; for $n \le 8$ at most one aerial tram is generated.
- Every admitted system must pass the **SCC gate** (*Core resort*). Systems are ranked by score; capacity only breaks ties between systems of equal score, in favour of one that adds no bottleneck, $\text{maxflow}_{\text{after}} - \text{maxflow}_{\text{before}} \ge Q_{\text{new}}$, and never excludes one.
- Each round re-plans on the grown network, so lifts chain, until no further system passes, so every valid system in $A$ is proposed.
- A system built on an earlier one passes the gates only together with it.

### Connecting resorts

If $A$ contains nodes of $m \ge 2$ loaded resorts whose networks are not yet strongly connected, the extension **must** end with all of them in one strongly connected component.
After the build loop, while the largest components $K_1 \ne K_2$ of two such resorts both meet $A$:

1. **Slopes first.** Add the best admitted run from $K_1$ into $K_2$ and the best admitted run from $K_2$ into $K_1$, each with the lift that returns its skiers, exactly as in *Lift and system*.
2. **Bidirectional lift otherwise.** If no admitted run exists in one direction, join a station of $K_1$ to a station of $K_2$ by a gondola or an aerial tram: station pairs inside $A$ are taken in order of increasing distance, and the first pair whose lift fits the learned ranges, has a strict pylon solution, crosses no lift and lies inside $A$ is used. Its endpoints are existing stations, so the station-separation rule of *Lift and system* does not apply to them. Both types run both ways, so one such lift merges $K_1$ and $K_2$ into one component; chairlifts and surface lifts run uphill only and cannot do this alone.

Each successful step merges two components, so after at most $m - 1$ steps the loaded resorts in $A$ form one network.
A step fails only when neither an admitted run nor a bidirectional lift with typical values and a strict pylon solution fits inside $A$, for example when no station pair yields such a lift; then that pair stays unconnected, and *Regression thresholds* bounds how often this happens.

---

## Graph edits

All derived quantities (route, class, width, capacity, pylons, core membership) are functions of the geometry alone, so every edit determines them anew.

**Node move.** A node is an endpoint cluster, and every endpoint in it moves with it:

- each lift ending there is rebuilt by *Lifts: types, catenary, pylons, capacity*;
- each run ending there or linked by a connection is re-routed by *Sketch → slope routing*, with its previous line resampled to 6 points as the sketch and only the moved end replaced.

A moved run is therefore exactly as realistic as a drawn one. A run for which no descending route to the new position exists keeps its previous geometry exactly and detaches: its end stays at its old position as a node of its own, ready to be reconnected, for example by a lift. Nothing is interpolated.

**Chain operations.** A path is a chain $[n_0, \dots, n_N]$, and every operation keeps the invariant that each segment joins two distinct existing nodes and the chain stays connected:

- **Merge:** the merged nodes become one node at the component-wise median of their positions, and every segment incident to them becomes incident to it; infeasible above a 500 m span (CHOICE); zero-length segments collapse.
- **Delete:** an interior node fuses its two segments; a clean endpoint of a multi-segment path trims that end; lift stations, shared junctions and sole segments are infeasible.
- **Cut:** removes the segment joining two adjacent nodes, splitting the path into before and after chains.
- **Insert:** projects a point onto the centreline and splits there; infeasible within 30 m of an endpoint (the snap distance, ENG).

---

## Route planning

For a difficulty cap $\kappa_{\max}$, slopes harder than the cap are **removed from the graph before searching**, so "shortest, max red" is a true optimum over green/blue/red slopes, not a filtered result.
Two additive weightings are minimised (W Dijkstra 1959), with $\varepsilon = 10^{-6}$ keeping weights positive and preferring fewer edges on ties:

```math
w_{\text{fewest lifts}}(e) = \begin{cases} 1 & e \text{ is a lift} \\ \varepsilon & \text{otherwise} \end{cases}
\qquad
w_{\text{shortest slope}}(e) = \begin{cases} \varepsilon & e \text{ is a lift} \\ L_e + \mu\,\lvert\Delta z_e\rvert + \varepsilon & e \text{ is a slope} \end{cases}
```

$\mu = 0.1$ is a light drop weight (ENG), which breaks near-ties in favour of gentler descents.

---

## Validation

### Protocol

- **Validation set:** continuing in the same order as the learning set, the first 20 areas in AT/CH/FR/IT/DE with 15–120 km of piste, ≥ 8 lifts and a bounding box in 4.7–16.9° E and 42.9–48.4° N, sharing no feature id with the learning set or an earlier validation area (CHOICE). On source data build 202612170004 they are Zinal / Grimentz, Monterosa Ski, 3 Zinnen Dolomites, Dévoluy, Arabba, Bad Kleinkirchheim, Wildkogel, Obergurgl-Hochgurgl, Villars/Gryon/Les Diablerets, Ski Juwel Alpbachtal Wildschönau, Seiser Alm – Mont de Sëuc – Alpe di Siusi, Auron, Villard de Lans – Corrençon, Corviglia, Les 7 Laux, Schönried – Saanenmöser – Zweisimmen – St. Stephan, Flumserberg, Schmittenhöhe Zell am See, Le Grand-Bornand and Belvedere – Col Rodella – Passo Pordoi.
- **Isolation:** no learned value is tuned on the validation set.
- **Router:** the sketch protocol of *Router accuracy with a forced class*.
- **Pylons:** every real validation lift (*Pylon placement: tower spotting by dynamic programming*).
- **Half rebuild:** keep the half of each resort on one side of the median lift midpoint along its long axis, and use the hidden half's bounding box as $A$. The metrics are:
  - *recall*: hidden serious lift tops with a generated top within 400 m;
  - *coverage*: hidden run length within 150 m of a generated run;
  - *precision*: generated run length within 150 m of a hidden run;
  - an ablation that admits the same gated pool in random order.

### Half-rebuild results

| Configuration | SCC gate | Systems per resort (median) | Recall @ 400 m | Coverage @ 150 m | Precision @ 150 m |
|---|---|---|---|---|---|
| A. Gates without capacity (score / random) | 20/20 | 6 | 0.29 / 0.25 | 0.31 / 0.26 | 0.43 / 0.40 |
| B. A + capacity gate and sizing (score / random) | 20/20 | 6 | 0.20 / 0.21 | 0.26 / 0.22 | 0.38 / 0.38 |
| C. B + learned type quota (score / random) | 20/20 | 4 | 0.18 / 0.23 | 0.21 / 0.19 | 0.34 / 0.35 |

In B, aerial trams pass the capacity gate cheaply (p10 is only 500 pph), so their share rises sharply.
C caps the mix: 48 chairlifts, 25 gondolas and 13 trams generated, against a real mix of 65 / 29 / 6 %.
The extension of *Automatic extension* is A plus the learned type quota, with capacity reduced to sizing and tie-breaking; B and C measure the effect of a capacity gate, which the model does not have.

**Interpretation.** One real layout is one plausible answer among many, so exact reproduction is not the goal.
What matters is:

1. The connectivity gate is never violated.
2. Every generated lift has a strict pylon solution, typical values and a capacity sized to its runs.
3. Generated runs fall where real runs exist (precision 0.34–0.43).
4. Scoring beats random order without the capacity gate; with it, the gates dominate the ranking and the score adds little beyond them.

**Failure modes:** very high-alpine resorts drift toward trams (the quota limits this); two resorts with low-lying hidden halves produce nothing (below the 130 m drop or outside the terrain band); hairpin reds on steep flanks are rejected by the sinuosity gate.

### Regression thresholds

The measured results above are the minimum bar every re-learning and model change must keep (MEAS):

| Model | Threshold |
|---|---|
| Learning | class boundaries 19.7 / 26.8 / 36.4 / 44.6 % within ±1 point; $k = 50.9$ pph/m within ±10 %; all other learned values within ±5 % on the same source data |
| Router | ≥ 99 % routed; median distance to the real run ≤ 30 m; 100 % of returned runs within their class cap300; automatic difficulty within one class of the mapped label ≥ 85 % |
| Lifts | ≥ 85 % of real validation lifts strictly feasible; clearance and span per type; catenary mid-span sag within 1 % of $f = \text{sag}\cdot L$; the reversible-tram capacity formula |
| Connectivity | SCC gate cases; no hub link ever points uphill; mean core share of the validation resorts under the learned hub rules ≥ 0.94; Grimentz–Zinal ≥ 0.95 |
| Automatic extension | SCC gate 20/20, never violated; every generated element strictly inside $A$; every generated lift strict, typical and capacity-sized, with capacity never a gate; generated type mix within the learned shares ± one lift |
| Connecting resorts | for pairs of neighbouring validation resorts that are not already strongly connected in the data, with a lasso covering both, one strongly connected network results in more than 90 % of cases, by slopes wherever an admitted run exists, otherwise by a gondola or aerial tram |

---

## Free-parameter register

| Area | Parameters (CHOICE) |
|---|---|
| Grids | 10 m routing, 20 m planning, 20 m learning resample, 15 m learning gradient step |
| Router | weights 1 / 1.5 / 2.5 / 3 / 0.35; grade-term constants −6 % / 30 / 4 / 0.6 / 2.5 / 3; 16 headings; max turn 70°; corridor $0.3L$ in [160, 450] m; flat 4 %; uphill ≤ 30 m; escalation ×2 up to 3 times |
| Pylon DP | positions $L/140$; heights 0.5–1.5×, 8 levels; costs 0.03 / 0.05; soft cap 2.5×; station ramp 0.8× |
| Capacity | tram dwell 60 s (fitted) |
| Lift ranges | typical = p10–p90, extreme = outside p1–p99 |
| Graph | core-warning threshold 5 lifts; node-merge span 500 m |
| Extension | ring 250–3000 m; NMS 400 m; 14 peaks; drop ≥ 130 m; realism ≥ 0.35; novelty 800 m; ≥ 60 % on band; run gap 80 m; station separation 400 m; 2 per round; 500 m between systems; blue bonus 1.15; typicality weights 0.4 / 0.6; score weights 0.1 / 0.01 |
| Mapping and protocol | rope tows, moving carpets → surface lift; funiculars → aerial tram; learning set: AT/CH/FR/IT/DE/SI, centre 5.5–16.5° E and 44–48.2° N, ≥ 25 km of piste, ≥ 60 % untaken features, 60 domains; validation set: 20 areas in AT/CH/FR/IT/DE, 15–120 km of piste, ≥ 8 lifts; half split at the median |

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
- EU Regulation 2016/424 on cableway installations, Annex II: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0424
- OpenStreetMap, *piste:type=connection*: https://wiki.openstreetmap.org/wiki/Tag:piste:type%3Dconnection

**Mathematics**

- Catenary: https://en.wikipedia.org/wiki/Catenary
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. doi:10.1007/BF01386390
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. doi:10.1137/0201010
- Dinic, E. A. (1970). Algorithm for solution of a problem of maximum flow in a network with power estimation. *Soviet Math. Doklady* 11, 1277–1280.
- Penalty method: https://en.wikipedia.org/wiki/Penalty_method
- Chaikin, G. M. (1974). An algorithm for high-speed curve generation. doi:10.1016/0146-664X(74)90028-8
- Douglas, D. H. (1994). Least-cost path in GIS using an accumulated cost surface and slopelines. *Cartographica* 31(3). doi:10.3138/D327-0323-2JUT-016M
- Tobler's hiking function: https://en.wikipedia.org/wiki/Tobler%27s_hiking_function
- Alberti, G. (2019). *movecost*. doi:10.1016/j.softx.2019.100331
- Medeiros et al. (2021), tower spotting. doi:10.1002/2050-7038.13000
- Viera & Toledo (2006). doi:10.1109/tdcla.2006.311568
- Lin Zheng (1993). doi:10.1109/tencon.1993.320683
- Zevenbergen, L. W. & Thorne, C. R. (1987). Quantitative analysis of land surface topography. doi:10.1002/esp.3290120107
- Horn, B. K. P. (1981). Hill shading and the reflectance map. doi:10.1109/PROC.1981.11918
- Mitterwallner et al. (2024). doi:10.1371/journal.pone.0299735
