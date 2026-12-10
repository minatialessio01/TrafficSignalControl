# CityFlow viewer patch

`CityFlow/` is a git submodule pointing at the unmodified upstream
[cityflow-project/CityFlow](https://github.com/cityflow-project/CityFlow). The
simulation engine was never changed for this project. Only its browser-based
replay viewer (`CityFlow/frontend/`) is patched, to make demoing replays
less tedious:

- `index.html`, `script.js`: on load, the viewer fetches `roadnet.log` and
  `replay.log` from its own folder instead of asking for a manual upload.
- `script.js`: playback keys remapped to Space (pause), Up/Down (speed),
  Left/Right (step).

You don't need to apply anything by hand: `./run.sh demo <model>` (or
`.\run.ps1 demo <model>`) builds a viewer folder in `outputs/demo/viewer/`
from the upstream frontend plus these two files, copies the replay next to
them and serves it on http://localhost:8080.
