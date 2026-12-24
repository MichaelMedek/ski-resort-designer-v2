# Ski Resort Designer v2

Design your dream ski resort on real Alpine terrain, right in your browser: load real resorts, sketch slopes, place lifts, and let the planner join resorts or extend them into new terrain.

![Ischgl extended into the Fimbatal by 🪄 Extend](documentation/images/extend-fimbatal.jpg)

*Ischgl extended over the Fimbatal by 🪄 Extend, each lift with its own slope back down.*

**Open the app:** **https://michaelmedek.github.io/ski-resort-designer-v2/** in a desktop browser, with no install and no account.

## What it can do

Each example is one lasso drawn in the app on real resorts and terrain, with every proposal accepted.

| | |
|---|---|
| ![Flumserberg extended onto the Spitzmeilen plateau](documentation/images/extend-flumserberg.jpg) | ![Ischgl and Scuol joined](documentation/images/connect-ischgl-scuol.jpg) |
| **🪄 Flumserberg** extended over the Spitzmeilen plateau. | **🤝 Ischgl and Scuol** joined by gondolas with their own runs. |
| ![Ski Arlberg and Kappl joined](documentation/images/connect-arlberg-kappl.jpg) | ![See and Serfaus Fiss Ladis joined](documentation/images/connect-see-serfaus.jpg) |
| **🤝 Ski Arlberg and Kappl** joined over the Rossfallscharte saddle. | **🤝 See and Serfaus Fiss Ladis** joined below the Furgler. |
| ![The Zugspitze and Ehrwald joined](documentation/images/connect-zugspitze-ehrwald.jpg) | |
| **🤝 The Zugspitze and Ehrwald**, where rock walls leave no slope, joined by lifts skiers also ride down. | |

- 🏔️ **Start from real resorts:** load as many Alpine resorts as you like onto a 3D terrain map, and click an edge of the terrain to load more.
- ⛷️ **Sketch a slope:** the planner routes a realistic run near your clicks and works out its difficulty and width from the terrain.
- 🚡 **Build a lift:** pick a type and click two stations; pylons, cable and capacity are computed.
- 🤝 **Connect resorts** and 🪄 **extend a resort** inside a lasso, every lift with its own slope back down.
- 🔗 **Edit everything**, 🧭 **plan routes** by difficulty, and 💾 **save** your design as a file; nothing is stored online.

The [User Guide](documentation/DETAILS_UI.md) explains every screen and tool, and [Algorithms](documentation/ALGORITHM.md) the mathematics behind them.

## Data

- **Lifts and slopes:** [alpinfans](https://explorer.alpinfans.com) only, republished per ski area as the Hugging Face dataset [`MichaelMedek/alpinfans_ski_areas`](https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas) together with each area's [OpenStreetMap](https://www.openstreetmap.org/copyright) place names, extracted from the [Geofabrik](https://download.geofabrik.de) extracts, which name generated slopes and lifts.
- **Terrain:** [EuroDEM](https://www.mapsforeurope.org/datasets/euro-dem) © EuroGeographics, hosted as [`MichaelMedek/alps_eurodem`](https://huggingface.co/datasets/MichaelMedek/alps_eurodem), the only terrain source.
- **Base map:** [OpenTopoMap](https://opentopomap.org/about) (CC-BY-SA) tiles, draped over the loaded terrain only.

**Attribution:** the alpinfans data is built from [OpenSkiMap](https://openskimap.org), which is built from OpenStreetMap contributors, and the place layer comes from OpenStreetMap directly; both are licensed under the [ODbL](https://opendatacommons.org/licenses/odbl/).

The predecessor is [ski-resort-designer](https://github.com/MichaelMedek/ski-resort-designer) (*Alpin Architect*), whose workflow and engineering rules version 2 keeps.

## For developers

The app is static files with no build step: MapLibre GL and deck.gl draw the map, and the Python planner `skicore` (numpy + scipy) runs in the browser through Pyodide in a Web Worker.
Read [CLAUDE.md](CLAUDE.md) before contributing.

```text
src/skicore/    planner package (same code in CPython and in the browser)
docs/           static app, served by GitHub Pages from main /docs
documentation/  user guide and algorithm theory
scripts/        laptop-only data build, learning and backtest tools
tests/          pytest + node --test + Playwright
rules.json      learned and theory-derived parameters
```

Set up and test with uv and Node; the GitHub test workflow runs pre-commit, the JS unit tests and pytest, and Playwright runs on the laptop, where a GPU renders the map:

```bash
uv sync --extra dev --extra data && source .venv/bin/activate
(cd tests/web && npm ci) && pre-commit install
pre-commit run --all-files               # the single lint gate
pytest                                   # needs the cached DEM and data/hf, and names their download if missing
pytest -m slow                           # backtest regression and real-resort network cases
cd tests/web && npx playwright install chrome
npm test                                 # web unit tests
npm run e2e                              # Playwright on local fixtures; LIVE=1 adds the live-network smoke test
npm run preview                          # the app on the local data build
node screenshots.mjs                     # retakes the documentation images
cd ../.. && python3 -m http.server 8000 --directory docs  # the static app as GitHub Pages serves it
```

Data is rebuilt by hand on your own machine; the data build prints the `curl` command of every OpenStreetMap extract it misses in `data/src/osm`.

```bash
python scripts/build_data.py             # alpinfans PMTiles + OSM extracts → data/hf
python scripts/build_data.py --upload    # publish data/hf to Hugging Face (needs `hf auth login`)
cd scripts && python learn.py            # learn rules.json
python backtest.py                       # held-out validation and regression thresholds
python make_fixtures.py                  # the committed test fixtures
cd .. && python scripts/vendor_runtime.py  # runtime, skicore wheel and rules.json into docs
```

## License

[MIT](LICENSE) for the code; data keeps its own licences (ODbL for lift, slope and place data, EuroDEM terms for terrain, CC-BY-SA for OpenTopoMap).
