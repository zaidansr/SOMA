# Launching SOMA Studio

Run from the repository root. Studio serves the browser UI and simulation from one Python process. Keep the server on loopback and use the simulated SO-101 for demo requests.

## Setup

Reuse the existing virtual environment. If it is missing, create it with `py -3.12 -m venv .venv` on Windows or `python3 -m venv .venv` on macOS and Linux. Python 3.10 or newer is required.

For a new environment or changed dependencies, run `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"`. On macOS and Linux use `.venv/bin/python` in place of the Windows interpreter.

## Start and verify

1. Check `http://127.0.0.1:8000/api/state` first. Reuse a matching running instance to preserve the user's scene. If another app or scene occupies the port, choose a free port and use it throughout.
2. For a background launch in Windows PowerShell, run this from the repository root.

```powershell
$port = 8000
$studio = Start-Process -FilePath ".\.venv\Scripts\python.exe" -WindowStyle Hidden -PassThru -ArgumentList @(
    "-m", "soma", "studio", "--host", "127.0.0.1", "--port", "$port",
    "--robot", "so101_arm", "--env", "marble_sort"
)
$studio.Id
```

On macOS and Linux, run this in a persistent terminal.

```sh
.venv/bin/python -m soma studio --host 127.0.0.1 --port 8000 --robot so101_arm --env marble_sort
```

3. Allow time for MuJoCo to load. Retry the readiness check during startup.

```powershell
$state = Invoke-RestMethod "http://127.0.0.1:$port/api/state"
$state.robot.id
$state.physics_backend
$state.env_id
```

Expect `so101_arm`, `mujoco`, and `marble_sort` respectively. If startup fails, rerun in the foreground using the [README](README.md) command to see errors.

4. Confirm the root URL returns HTTP 200. For a launch request, leave Studio running and share the actual URL. For a temporary smoke test, stop only the process you started with `Stop-Process -Id $studio.Id` or Ctrl+C in its terminal.

Use the running server's `/mcp` endpoint for actions that should appear in Studio. The stdio command starts an independent simulation.
