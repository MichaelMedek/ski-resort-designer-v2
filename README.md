# Ski Resort Designer v2

Design your dream ski resort on real Alpine terrain, right in your browser.
Pick a real resort, sketch a slope with a few clicks, drop in a lift, or let the planner extend the resort into new terrain for you.

![Full resort in 3D](documentation/images/00-hero.png)

## Open the app

No install, no account: open **https://michaelmedek.github.io/ski-resort-designer-v2/** in a desktop browser (Chrome, Edge, Firefox or Safari).

The first visit takes about 10 seconds behind a loading screen while the planner (about 30 MB) downloads, and each resort you choose then loads its data and terrain. Later visits are faster because the planner is cached.

## What you can do

| | |
|---|---|
| 🏔️ **Start from a real resort** | Search any resort in the Alps and load as many as you like. Their real lifts and slopes load onto a 3D terrain map. |
| ⛷️ **Sketch a slope** | Click two or more points along the line you like. The planner routes a realistic run near your sketch, then works out its difficulty and width from the terrain. You set a different difficulty afterwards with ✏️ Edit if you like. |
| 🚡 **Build a lift** | Choose a lift type and click the two stations. Pylons, the hanging cable (a straight track for a funicular) and the capacity are computed for you. |
| 🤝 **Connect resorts** | Draw a lasso over two or more resorts. The planner proposes a chain of as few lifts as it finds inside the lasso, each with its own slope back down, that joins them so you ski between them both ways. |
| 🪄 **Extend the resort** | Draw a lasso around new terrain. The planner proposes slopes and the lifts that serve them, strictly inside your lasso, and every proposal keeps the resort fully connected. |
| 🔗 **Edit everything** | Drag a station and every lift and slope attached to it follows and re-routes. Merge or delete nodes, cut a connection or add a node on a slope. Undo anything. |
| 🧭 **Plan a route** | Pick two nodes and see the route between them with the fewest lifts or the shortest skiing, for each difficulty level. |
| 💾 **Keep your work** | Save your design as a file on your computer and load it again any time; nothing is stored online and there is no autosave. |

## Get started in one minute

1. Type a resort name, for example *Serfaus*, into 🔍 and press **Enter**.
2. Click **⛷️ Slope**, then click two or more points along the line you want. Double-click the last point.
3. Click **💺 Chairlift**, click near the bottom of your new slope, then near its top.
4. Click any slope or lift to see its statistics, profile and warnings in the right panel.

The full walkthrough with screenshots is in the **[User Guide](documentation/DETAILS_UI.md)**.

## Documentation

| Document | For | Contents |
|---|---|---|
| [User Guide](documentation/DETAILS_UI.md) | Everyone | Every screen, button and workflow, with screenshots |
| [Algorithms](documentation/ALGORITHM.md) | The curious, contributors | The mathematics: terrain, slope routing, difficulty, lifts and pylons, connectivity, capacity, auto-extension, and how it was validated |

## Where the data comes from

- **Lifts and slopes:** [alpinfans](https://explorer.alpinfans.com) is the one and only source. Its lift and slope geometry, names and lift attributes (type, capacity, occupancy) are extracted per ski area and republished on Hugging Face as [`MichaelMedek/alpinfans_ski_areas`](https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas) under the ODbL licence of the original data, rebuilt by hand whenever the owner refreshes the data. No other lift or slope source is used.
- **Terrain:** [EuroDEM](https://www.mapsforeurope.org/datasets/euro-dem) © EuroGeographics (about 60 m resolution), cropped to the Alps and hosted on Hugging Face as [`MichaelMedek/alps_eurodem`](https://huggingface.co/datasets/MichaelMedek/alps_eurodem). It is the one and only terrain source.
- **Base map:** [OpenTopoMap](https://opentopomap.org/about) (CC-BY-SA), as the background picture only.

**Attribution:** the alpinfans data is built from [OpenSkiMap](https://openskimap.org), which in turn is built from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, and it is licensed under the [ODbL](https://opendatacommons.org/licenses/odbl/).

The 3D terrain you see is exactly the terrain the planner computes on.

## Predecessor

[ski-resort-designer](https://github.com/MichaelMedek/ski-resort-designer) (*Alpin Architect*) is the original Streamlit and desktop app. Version 2 keeps its workflow and engineering rules, and adds:

- a faster static 3D map;
- real resorts as the starting point instead of a blank map;
- sketch-to-slope routing with automatic difficulty;
- lift capacity;
- automatic resort extension.

---

## For developers

The app is plain static files with no build step: MapLibre GL and deck.gl draw the map, and the Python planner `skicore` (numpy + scipy) runs in the browser through Pyodide in a Web Worker.

```text
src/skicore/    planner package (same code in CPython and in the browser)
docs/           static app, served by GitHub Pages from main /docs
documentation/  user guide and algorithm theory
scripts/        laptop-only data build, learning and backtest tools
tests/          pytest + node --test + Playwright
rules.json      learned and theory-derived parameters
```

Set up, test and run locally (Python 3.14, the version the vendored Pyodide ships, and Node 22+):

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]" && (cd tests/web && npm ci) && pre-commit install
pre-commit run --all-files               # the single lint gate: ruff (all rules), strict mypy, eslint, strict tsc --checkJs, prettier, file checks
pytest                                   # planner, contracts, the worker protocol and the three must-join connections; needs the cached DEM and data/hf, and names their download if missing
pytest -m slow                           # the backtest regression, every learning and validation domain loading, and the named real-resort network cases
cd tests/web && npx playwright install chrome
npm test                                 # web modules, the TIFF-LZW decoder against geotiff.js, and the route-pool scheduling
npm run e2e                              # Playwright with real mouse input; HF, DEM and tiles served from local files
LIVE=1 npm run e2e                       # plus the live-network smoke test against Hugging Face
npm run preview                          # opens the app in Chrome with the local data build before it is published
cd ../.. && python3 -m http.server 8000 --directory docs  # the static app as GitHub Pages serves it
```

Rebuild the data on your own machine (nothing runs on a schedule):

```bash
python scripts/build_data.py             # alpinfans PMTiles → data/hf, with the quality figures
python scripts/build_data.py --upload    # publish data/hf to the Hugging Face dataset (needs `hf auth login`)
cd scripts && python learn.py --calibrate  # learn rules.json from the 60 learning resorts
python backtest.py                       # held-out validation report and regression thresholds
python make_fixtures.py                  # the small committed test fixtures
cd .. && python scripts/vendor_runtime.py  # pinned runtime and skicore wheel into docs/vendor, rules.json into docs
```

Read [CLAUDE.md](CLAUDE.md) before contributing.

## License

[MIT](LICENSE) for the code. Data keeps its own licences (ODbL for the lift and slope data, EuroDEM terms for terrain, CC-BY-SA for OpenTopoMap).
