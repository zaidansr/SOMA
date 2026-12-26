# SOMA Robotics

SOMA lets AI agents discover what a robot can do, check proposed actions against its limits, and execute them in simulation. Studio shows the robot, its available tools, and the outcome of each action in a browser.

The marble sorting demo uses a simulated SO-101 arm in MuJoCo. You can run it locally without hardware, an API key, or a model subscription.

## Launch Studio

Use Python 3.10 or newer. Run the commands from the repository root so Studio can find the robot models and scene assets.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m soma studio --host 127.0.0.1 --port 8000 --robot so101_arm --env marble_sort
```

If you have a different supported Python version, replace `-3.12` with that version.

### macOS and Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m soma studio --host 127.0.0.1 --port 8000 --robot so101_arm --env marble_sort
```

Open [Studio](http://127.0.0.1:8000/) and keep the terminal running. Stop the server with Ctrl+C. On subsequent launches, run just the last command for your platform.

## Try the demo

1. Select **Sort all** to have the arm pick up the marbles and drop them into matching bins. This control uses positions from the simulator.
2. Open **Inspector** to examine the robot state. Use **Replay** to review the run.
3. For a language-driven run, reset the scene and open **Agent**. Choose the local planner and try "Pick up one green marble and put it in the green bin."

To use Codex instead, sign in with `codex login`, check `codex login status` in the terminal you use to launch Studio, and select Codex in **Agent**.

For a different scene, restart Studio with `--env tabletop_blocks` or `--env block_transfer`.

## Connect an agent

Use [the state endpoint](http://127.0.0.1:8000/api/state) to inspect the current scene, capabilities, and available MCP tools. Connect an MCP client to `http://127.0.0.1:8000/mcp` to control the simulation visible in Studio.

For a separate simulation over stdio, activate the virtual environment and run `python -m soma mcp --robot so101_arm --env marble_sort`.

## Development

The editable installation includes pytest. Run `python -m pytest` with the virtual environment active. See [AGENTS.md](AGENTS.md) for background startup and readiness checks.
