/* SOMA Studio Frontend Controller (MuJoCo Cameras, 3D Twin, Jobs, Traces & MCP) */
(function () {
  const viewer = new SomaViewer3D(document.getElementById("scene3d"));
  let currentState = null;
  let mcpTools = [];
  let ws = null;
  let sliderBusy = false;
  let viewMode = "mujoco"; // "mujoco" | "twin"
  let camWs = null;
  let camTimer = null;
  let camEpoch = 0;
  let cameraChangesPending = 0;
  let camFps = 0;
  const camTimes = [];
  const frameTimes = [];
  const camWaiters = new Set();
  const camSlots = {
    overview: { img: document.getElementById("cam-overview"), url: "/api/camera/sim_overview.jpg?w=960&h=720&q=93" },
    wrist: { img: document.getElementById("cam-wrist"), url: "/api/camera/sim_wrist.jpg?w=448&h=252&q=90" },
  };
  const frameFields = ["angles", "fk", "workspace_objects", "game_state", "preview_fk", "state_revision", "sim_frame_seq"];
  let fastFrame = null;
  let lastAffKey, lastNonCapKey, lastSensorFaultKey, lastFaultKey, lastPoseKey, lastJointStructKey;
  let lastPktKey, lastMcpKey, lastRobotListKey, lastTraceKey;
  let jointControls = [];
  let loadedTrace = null;
  let traceFrame = null;
  let traceRequest = 0;
  let showingTrace = false;

  const SAMPLE_URDF = `<?xml version="1.0"?>
<robot name="demo_3dof_arm">
  <link name="base_link"><inertial><mass value="1.0"/></inertial><visual><geometry><cylinder length="0.06" radius="0.07"/></geometry></visual></link>
  <link name="link_1"><inertial><mass value="0.25"/></inertial><visual><geometry><cylinder length="0.16" radius="0.025"/></geometry></visual></link>
  <link name="link_2"><inertial><mass value="0.18"/></inertial><visual><geometry><cylinder length="0.14" radius="0.02"/></geometry></visual></link>
  <link name="ee_tip"><inertial><mass value="0.05"/></inertial><visual><geometry><sphere radius="0.02"/></geometry></visual></link>
  <joint name="base_yaw" type="revolute"><parent link="base_link"/><child link="link_1"/><origin xyz="0 0 0.06"/><axis xyz="0 0 1"/><limit lower="-1.57" upper="1.57"/></joint>
  <joint name="shoulder_pitch" type="revolute"><parent link="link_1"/><child link="link_2"/><origin xyz="0 0 0.16"/><axis xyz="0 1 0"/><limit lower="-1.2" upper="1.2"/></joint>
  <joint name="elbow_pitch" type="revolute"><parent link="link_2"/><child link="ee_tip"/><origin xyz="0 0 0.14"/><axis xyz="0 1 0"/><limit lower="-1.4" upper="1.4"/></joint>
</robot>`;

  const MARBLE_SCENARIOS = [
    { text: "Put a green ball from the box into the green box", label: "1 Green Ball → Green Box", cls: "" },
    { text: "Put a blue ball from the box into the blue box", label: "1 Blue Ball → Blue Box", cls: "" },
    { text: "Use vision to sort all six marbles into matching boxes and verify each placement.", label: "Vision sort & verify", cls: "" },
    { text: "Sort all the blue and green balls into their matching boxes", label: "Sort ALL 6 Marbles", cls: "" },
    { text: "Inspect the marble box with the wrist camera", label: "Wrist cam inspect", cls: "" },
    { text: "Test table collision safety gate", label: "Table collision gate", cls: "danger" },
    { text: "Drive across the room", label: "Drive (Fixed-base refusal)", cls: "warn" },
  ];

  const SCENARIOS = {
    so101_arm: [
      { text: "Compile and run fenced pick job for red cube into green bin", label: "Fenced Pick: red cube → bin", cls: "" },
      { text: "Pick up the cyan block and put it in the green bin", label: "Pick cyan block → bin", cls: "" },
      { text: "Inspect the tabletop with the wrist camera", label: "Wrist camera snapshot", cls: "" },
      { text: "Pick up the purple mug", label: "Purple mug (Reach refusal)", cls: "warn" },
      { text: "Test table collision safety gate", label: "Table collision gate demo", cls: "danger" },
      { text: "Drive across the room", label: "Drive room (Fixed-base refusal)", cls: "warn" },
      { text: "Wave hello", label: "Wave hello", cls: "" },
    ],
    rover_2wd: [
      { text: "Push the red cube into the green goal zone", label: "Push red cube → goal", cls: "" },
      { text: "Scan surroundings with lidar", label: "Scan LiDAR", cls: "" },
      { text: "Look around by panning the camera mast", label: "Pan camera mast", cls: "" },
      { text: "Drive forward", label: "Drive forward", cls: "" },
      { text: "Turn left", label: "Turn left", cls: "" },
      { text: "Pick up the red cube", label: "Pick cube (No gripper refusal)", cls: "warn" },
    ],
  };
  const BLOCK_TRANSFER_SCENARIOS = [
    { text: "Pick up the red cube and put it in the green bin. Verify the placement.", label: "Transfer red cube", cls: "" },
    { text: "Pick up the cyan block and put it in the green bin. Verify the placement.", label: "Transfer cyan block", cls: "" },
    { text: "Transfer the tabletop blocks to the green bin one at a time and verify each placement.", label: "Transfer both blocks", cls: "" },
  ];

  const byId = (id) => document.getElementById(id);
  let visionVersion = 0;
  let visionBusy = false;
  let codexBusy = false;

  async function updateCodex(login = false) {
    if (codexBusy) return;
    codexBusy = true;
    const status = byId("codex-status");
    const signIn = byId("codex-login");
    const refresh = byId("codex-refresh");
    const link = byId("codex-login-link");
    signIn.disabled = refresh.disabled = true;
    let canSignIn = false;
    status.textContent = login ? "Starting sign-in…" : "Checking Codex…";
    try {
      if (login) {
        link.classList.add("hidden");
        link.removeAttribute("href");
        const result = await api("/api/codex/login", "POST");
        if (result.url) {
          const url = new URL(result.url, location.href);
          if (["http:", "https:"].includes(url.protocol)) {
            link.href = url.href;
            link.classList.remove("hidden");
          }
        }
        status.textContent = result.message || "Complete sign-in, then refresh status.";
        canSignIn = true;
      } else {
        const result = await api("/api/codex/status");
        const label = !result.available ? "Unavailable" : result.authenticated ? "Signed in" : "Sign-in required";
        status.textContent = [label, result.message].filter(Boolean).join(" · ");
        canSignIn = result.available && !result.authenticated;
        if (result.authenticated || !result.available) link.classList.add("hidden");
      }
    } catch (err) {
      status.textContent = err.message;
      canSignIn = login;
    } finally {
      signIn.disabled = !canSignIn;
      refresh.disabled = false;
      codexBusy = false;
    }
  }

  function validPoint(point) {
    return Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
  }

  function drawVisionPath(trajectory) {
    const canvas = byId("vision-trajectory");
    const ctx = canvas.getContext("2d");
    const points = (Array.isArray(trajectory) ? trajectory : []).filter(validPoint);
    byId("vision-path-status").textContent = points.length ? `${points.length} waypoints` : "No trajectory yet.";
    canvas.hidden = !points.length;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!points.length) return;
    const projected = points.map(([x, y, z]) => [x - y, (x + y) / 2 - z]);
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const [x, y] of projected) {
      minX = Math.min(minX, x); maxX = Math.max(maxX, x);
      minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    }
    const scale = Math.min((canvas.width - 24) / (maxX - minX), (canvas.height - 24) / (maxY - minY), 4000);
    const pixels = projected.map(([x, y]) => [
      canvas.width / 2 + (x - (minX + maxX) / 2) * scale,
      canvas.height / 2 + (y - (minY + maxY) / 2) * scale,
    ]);
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 3;
    ctx.beginPath();
    pixels.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.stroke();
    for (const [[x, y], color] of [[pixels[0], "#94a3b8"], [pixels.at(-1), "#4ade80"]]) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  function renderVisionList(id, entries, empty, format) {
    const rows = entries.length ? entries : [empty];
    byId(id).replaceChildren(...rows.map((entry) => {
      const li = document.createElement("li");
      li.textContent = entry === empty ? empty : format(entry);
      return li;
    }));
  }

  function visionEntry(entry) {
    if (entry == null || typeof entry !== "object") return String(entry ?? "");
    return Object.entries(entry).map(([key, value]) =>
      `${key.replaceAll("_", " ")} ${typeof value === "object" ? JSON.stringify(value) : value}`).join(" · ");
  }

  function renderVision(vision) {
    if (!vision) return;
    const phase = (vision.phase || "Idle").replaceAll("_", " ");
    const status = byId("vision-status");
    const label = [phase, vision.message].filter(Boolean).join(" · ");
    if (status.textContent !== label) status.textContent = label;
    renderVisionList("vision-detections", vision.detections || [], "No detections yet.", (item) => {
      const xyz = validPoint(item.xyz) ? `(${item.xyz.map((n) => n.toFixed(3)).join(", ")}) m` : "";
      const confidence = Number.isFinite(item.confidence) ? `${Math.round(item.confidence * 100)}%` : "";
      return [item.color, xyz, confidence, item.zone].filter(Boolean).join(" · ");
    });
    const attempts = Array.isArray(vision.attempts) ? vision.attempts : [];
    const count = Number.isFinite(vision.attempts) ? vision.attempts : attempts.length;
    byId("vision-attempts").textContent = `${count} ${count === 1 ? "attempt" : "attempts"}`;
    const outcomes = (vision.history || []).slice(-Math.min(count || 1, 4)).reverse()
      .map(entry => [entry.marble_id, entry.outcome, entry.error].filter(Boolean).join(" / "));
    if (vision.measured_reach_m) outcomes.push(`Longest verified reach: ${Math.round(vision.measured_reach_m * 1000)} mm`);
    renderVisionList("vision-verification", outcomes, "No outcomes reported yet.", visionEntry);
    renderVisionList("vision-history", (vision.history || []).slice(-8).reverse(), "No learning history yet.", visionEntry);
    drawVisionPath(vision.planned_path?.length ? vision.planned_path : vision.trajectory);
  }

  async function refreshVision() {
    const version = visionVersion;
    try {
      const result = await api("/api/vision/status");
      if (version === visionVersion) renderVision(result.vision || result);
    } catch (err) {
      if (version === visionVersion) byId("vision-status").textContent = err.message;
    }
  }

  async function runVision(action) {
    if (visionBusy) return;
    visionBusy = true;
    visionVersion += 1;
    byId("vision-observe").disabled = byId("vision-sort").disabled = true;
    byId("vision-details").open = true;
    byId("vision-status").textContent = action === "observe" ? "Observing…" : "Sorting…";
    try {
      const result = await api(`/api/vision/${action}`, "POST", action === "sort" ? { color: "any", limit: 6 } : {});
      if (result.error || ["busy", "blocked"].includes(result.status)) {
        byId("vision-status").textContent = result.error || result.message;
      } else {
        await refreshVision();
      }
    } catch (err) {
      byId("vision-status").textContent = err.message;
    } finally {
      byId("vision-observe").disabled = byId("vision-sort").disabled = false;
      visionBusy = false;
    }
  }

  async function api(url, method = "GET", body = null) {
    const opts = { method, headers: { "Content-Type": "application/json" } };
    if (body !== null) opts.body = JSON.stringify(body);
    const r = await fetch(url, opts);
    if (!r.ok) {
      const raw = await r.text();
      let msg = raw || r.statusText;
      if (raw) {
        try {
          const parsed = JSON.parse(raw);
          if (typeof parsed?.detail === "string") {
            msg = parsed.detail;
          } else if (Array.isArray(parsed?.detail)) {
            msg = parsed.detail.map((d) => d?.msg || String(d)).join("; ");
          }
        } catch {
          // Non-JSON error body; keep raw text
        }
      }
      throw new Error(msg);
    }
    return r.json();
  }

  function showToast(msg, isErr = true) {
    const el = document.getElementById("safety-toast");
    el.textContent = msg;
    el.style.borderColor = isErr ? "#ef4444" : "#22c55e";
    el.style.color = isErr ? "#fecaca" : "#bbf7d0";
    el.style.boxShadow = !isErr && msg.startsWith("VICTORY!")
      ? "0 0 24px rgba(52, 211, 153, 0.55), 0 4px 18px rgba(0,0,0,0.45)"
      : "0 4px 18px rgba(0,0,0,0.45)";
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 4200);
  }

  function setGameButtonsDisabled(disabled) {
    ["btn-sort-green", "btn-sort-blue", "btn-sort-all", "btn-shuffle-game"].forEach((id) => {
      const btn = document.getElementById(id);
      if (btn) btn.disabled = disabled;
    });
  }

  async function runSortOne(color) {
    setGameButtonsDisabled(true);
    try {
      const res = await api("/api/game/sort-one", "POST", { color });
      const snap = await api("/api/state");
      renderAll(snap);
      if (res.trace_id) {
        document.getElementById("trace-select").value = res.trace_id;
        await loadTrace(res.trace_id);
      }
      if (res.executed && res.marble_id) {
        const dest = res.destination || (color === "blue" ? "blue_box" : "green_box");
        showToast(`Sorted ${res.marble_id} -> ${dest}!`, false);
      } else {
        showToast(res.status || `Could not sort ${color} marble`, true);
      }
    } catch (err) {
      showToast(`Sort error: ${err.message}`, true);
    } finally {
      setGameButtonsDisabled(false);
    }
  }

  function setViewMode(mode, forceCameraEpoch = false) {
    const changed = viewMode !== mode;
    viewMode = mode;
    document.getElementById("mode-mujoco").classList.toggle("active", mode === "mujoco");
    document.getElementById("mode-twin").classList.toggle("active", mode === "twin");
    document.getElementById("mujoco-view").classList.toggle("hidden", mode !== "mujoco");
    document.getElementById("scene3d").classList.toggle("hidden", mode !== "twin");
    document.querySelectorAll(".twin-only").forEach((el) => el.classList.toggle("hidden", mode !== "twin"));
    if (mode === "twin") {
      resolveCameraWaiters();
      viewer.resize();
      scheduleFastRender();
    }
    refreshCameras(forceCameraEpoch || (changed && mode === "mujoco"));
  }

  function isWristOffline(state = currentState) {
    if (!state) return true;
    const disabled = state.faults?.disabled_sensors || [];
    if (state.robot.id === "so101_arm") return disabled.includes("wrist_camera");
    if (state.robot.id === "rover_2wd") return disabled.includes("rgb_camera");
    return true;
  }

  function resolveCameraWaiters() {
    camWaiters.forEach((finish) => finish());
  }

  function setCamerasUpdating(updating) {
    camSlots.overview.img.classList.toggle("cam-updating", updating);
    camSlots.wrist.img.classList.toggle("cam-updating", updating && !isWristOffline());
  }

  function camerasActive() {
    return viewMode === "mujoco" && Boolean(currentState);
  }

  function cameraSlotActive(slot, epoch) {
    return epoch === camEpoch && cameraChangesPending === 0 && camerasActive() &&
      (slot === camSlots.overview || !isWristOffline());
  }

  function beginCameraEpoch() {
    camEpoch = (camEpoch + 1) >>> 0;
    camSlots.overview.queued = null;
    camSlots.wrist.queued = null;
    camTimes.length = 0;
    camFps = 0;
    setCamerasUpdating(true);
    resolveCameraWaiters();
  }

  async function updateCameraState(url, body) {
    cameraChangesPending += 1;
    beginCameraEpoch();
    try {
      return await api(url, "POST", body);
    } finally {
      cameraChangesPending -= 1;
    }
  }

  function camerasReady() {
    return camSlots.overview.loadedEpoch === camEpoch &&
      (isWristOffline() || camSlots.wrist.loadedEpoch === camEpoch);
  }

  function waitForCameras() {
    if (camerasReady()) return Promise.resolve();
    return new Promise((resolve) => {
      const finish = () => {
        clearTimeout(timer);
        camWaiters.delete(finish);
        resolve();
      };
      const timer = setTimeout(finish, 2500);
      camWaiters.add(finish);
    });
  }

  function showCameraFrame(slot, blob, epoch) {
    if (!cameraSlotActive(slot, epoch)) return;
    if (slot.loading) {
      // Keep the decoder busy and retain only the newest frame awaiting display.
      slot.queued = { blob, epoch };
      return;
    }
    const img = slot.img;
    const url = URL.createObjectURL(blob);
    slot.loading = true;
    const finish = (loaded) => {
      img.onload = img.onerror = null;
      slot.loading = false;
      if (loaded && cameraSlotActive(slot, epoch)) {
        if (slot.objUrl) URL.revokeObjectURL(slot.objUrl);
        slot.objUrl = url;
        slot.loadedEpoch = epoch;
        img.classList.remove("cam-updating");
        if (slot === camSlots.overview) {
          camFps = recordFrameTime(camTimes);
          updateContactsTag();
        }
        if (camerasReady()) resolveCameraWaiters();
      } else {
        URL.revokeObjectURL(url);
        if (slot.objUrl) img.src = slot.objUrl;
        else img.removeAttribute("src");
      }
      const next = slot.queued;
      slot.queued = null;
      if (next) showCameraFrame(slot, next.blob, next.epoch);
    };
    img.onload = () => finish(true);
    img.onerror = () => finish(false);
    img.src = url;
  }

  async function fetchCameraSlot(slot, epoch) {
    if (slot.inFlight || !cameraSlotActive(slot, epoch)) return;
    slot.inFlight = true;
    try {
      const res = await fetch(slot.url, { cache: "no-store", signal: AbortSignal.timeout(2500) });
      if (res.ok && camWs?.readyState !== WebSocket.OPEN) {
        const blob = await res.blob();
        if (camWs?.readyState !== WebSocket.OPEN) showCameraFrame(slot, blob, epoch);
      }
    } catch {
      // A later fallback refresh can retry after a transient network failure.
    } finally {
      slot.inFlight = false;
      if (epoch !== camEpoch && camWs?.readyState !== WebSocket.OPEN) scheduleCameraRefresh();
    }
  }

  function sendCamConfig() {
    if (camWs?.readyState !== WebSocket.OPEN) return;
    const stage = document.querySelector(".canvas-wrap");
    const ratio = Math.min(3.6, Math.max(0.4, stage.clientWidth / Math.max(1, stage.clientHeight)));
    const size = (width, height) => {
      const h = Math.min(height, Math.floor(width / ratio));
      return [Math.round(h * ratio), h];
    };
    camWs.send(JSON.stringify({
      type: "config", active: camerasActive(), epoch: camEpoch,
      overview: size(960, 576), settled_overview: size(1600, 900), wrist: [448, 252], wrist_divider: 2, quality: 90,
    }));
  }

  let resizeTimer;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => refreshCameras(true), 130);
  }).observe(document.querySelector(".canvas-wrap"));

  function connectCamWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${proto}://${location.host}/ws/camera`);
    camWs = socket;
    socket.binaryType = "arraybuffer";
    socket.onopen = sendCamConfig;
    socket.onmessage = ({ data: buf }) => {
      if (!(buf instanceof ArrayBuffer) || buf.byteLength < 9) return;
      const dv = new DataView(buf);
      const camId = dv.getUint8(0);
      const epoch = dv.getUint32(1, false);
      const seq = dv.getUint32(5, false);
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "ack", epoch, seq }));
      const slot = camId === 0 ? camSlots.overview : camId === 1 ? camSlots.wrist : null;
      if (slot && buf.byteLength > 9 && cameraSlotActive(slot, epoch)) {
        showCameraFrame(slot, new Blob([new Uint8Array(buf, 9)], { type: "image/jpeg" }), epoch);
      }
    };
    socket.onclose = () => {
      scheduleCameraRefresh();
      setTimeout(connectCamWS, 1000);
    };
  }

  function refreshCameras(forceNewEpoch = false) {
    clearTimeout(camTimer);
    camTimer = null;
    if (forceNewEpoch) beginCameraEpoch();
    const wristOffline = isWristOffline();
    camSlots.wrist.img.classList.toggle("hidden", wristOffline);
    document.getElementById("cam-wrist-offline").classList.toggle("hidden", !wristOffline);
    if (wristOffline) camSlots.wrist.img.classList.remove("cam-updating");
    if (cameraChangesPending) return Promise.resolve();

    if (camWs?.readyState === WebSocket.OPEN) {
      sendCamConfig();
      return camerasActive() ? waitForCameras() : Promise.resolve();
    }
    if (!camerasActive()) return Promise.resolve();
    const tasks = [fetchCameraSlot(camSlots.overview, camEpoch)];
    if (!wristOffline) tasks.push(fetchCameraSlot(camSlots.wrist, camEpoch));
    return forceNewEpoch ? waitForCameras() : Promise.all(tasks);
  }

  function scheduleCameraRefresh() {
    if (!camerasActive() || cameraChangesPending || camWs?.readyState === WebSocket.OPEN || camTimer !== null) return;
    camTimer = setTimeout(() => {
      camTimer = null;
      if (camWs?.readyState !== WebSocket.OPEN) refreshCameras();
    }, 90);
  }

  function stopTracePlayback() {
    if (traceFrame !== null) {
      cancelAnimationFrame(traceFrame);
      traceFrame = null;
    }
    document.getElementById("btn-trace-play").textContent = "Play";
  }

  function resetTracePlayback() {
    stopTracePlayback();
    traceRequest += 1;
    showingTrace = false;
    loadedTrace = null;
    const sc = document.getElementById("trace-scrubber");
    if (sc) {
      sc.min = 0;
      sc.max = 0;
      sc.value = 0;
    }
    const lbl = document.getElementById("trace-label");
    if (lbl) lbl.textContent = "0/0";
  }

  function renderTraces(summaries) {
    const activeRobotId = currentState?.robot?.id;
    const filtered = (summaries || []).filter((t) => !activeRobotId || !t.robot_id || t.robot_id === activeRobotId);
    const key = JSON.stringify([activeRobotId, filtered.map((t) => [t.trace_id, t.purpose.slice(0, 32), t.frame_count])]);
    if (key === lastTraceKey) return;
    lastTraceKey = key;
    const sel = document.getElementById("trace-select");
    const prev = sel.value;
    if (!filtered.length) {
      resetTracePlayback();
      sel.innerHTML = `<option value="">No traces for this robot</option>`;
      document.getElementById("btn-trace-play").disabled = true;
      document.getElementById("btn-trace-export").disabled = true;
      document.getElementById("trace-scrubber").disabled = true;
      return;
    }
    sel.innerHTML = filtered.map((t) => `<option value="${t.trace_id}">${t.purpose.slice(0, 32)} (${t.frame_count}f)</option>`).join("");
    if (prev && filtered.some((t) => t.trace_id === prev)) sel.value = prev;
    else if (loadedTrace && loadedTrace.trace_id !== sel.value) resetTracePlayback();
    document.getElementById("btn-trace-play").disabled = false;
    document.getElementById("btn-trace-export").disabled = false;
    document.getElementById("trace-scrubber").disabled = false;
  }

  async function loadTrace(traceId) {
    resetTracePlayback();
    if (!traceId) {
      scheduleFastRender();
      return null;
    }
    const request = traceRequest;
    const tr = await api(`/api/traces/${traceId}`);
    if (request !== traceRequest) return null;
    if (currentState?.robot?.id && tr.robot_id && tr.robot_id !== currentState.robot.id) {
      scheduleFastRender();
      return null;
    }
    loadedTrace = tr;
    const sc = document.getElementById("trace-scrubber");
    sc.max = Math.max(0, loadedTrace.frames.length - 1);
    sc.value = 0;
    document.getElementById("trace-label").textContent = `0/${loadedTrace.frames.length}`;
    return loadedTrace;
  }

  function applyTraceFrame(idx) {
    if (!loadedTrace || !loadedTrace.frames[idx] || !currentState) return;
    if (loadedTrace.robot_id && loadedTrace.robot_id !== currentState.robot.id) {
      resetTracePlayback();
      return;
    }
    showingTrace = true;
    if (viewMode !== "twin") setViewMode("twin");
    const f = loadedTrace.frames[idx];
    const replaySnap = {
      ...currentState,
      angles: f.angles,
      workspace_objects: f.workspace_objects,
      fk: { ...currentState.fk, segments: f.segments.length ? f.segments : currentState.fk.segments, tcp_xyz: f.tcp_xyz || currentState.fk.tcp_xyz },
      preview_fk: null,
    };
    viewer.setState(replaySnap);
    document.getElementById("trace-label").textContent = `${idx + 1}/${loadedTrace.frames.length}`;
  }

  function setText(id, text) {
    const el = document.getElementById(id);
    if (el.textContent !== text) el.textContent = text;
  }

  function recordFrameTime(times) {
    const now = performance.now();
    times.push(now);
    while (times[0] < now - 1000) times.shift();
    return times.length;
  }

  function updateContactsTag() {
    if (!currentState) return;
    const now = performance.now();
    const camLive = camerasActive() && now - camTimes[camTimes.length - 1] < 1200;
    const stateLive = now - frameTimes[frameTimes.length - 1] < 1200;
    let activity = "IDLE";
    if (camLive) activity = `${camFps} FPS`;
    else if (stateLive) activity = `${frameTimes.filter((t) => t >= now - 1000).length || 1} FPS`;
    const ex = currentState.telemetry?.extra || {};
    setText("mj-contacts-tag", `${activity} · CONTACTS: ${ex.contacts ?? 0} · t=${(ex.sim_time_s ?? 0).toFixed(2)}s`);
  }

  function scheduleFastRender() {
    if (fastFrame === null) fastFrame = requestAnimationFrame(renderFastFrame);
  }

  function mergeFrame(frame) {
    if (!currentState || (frame.robot_id && frame.robot_id !== currentState.robot.id)) return;
    if (frame.env_id && currentState.env_id && frame.env_id !== currentState.env_id) return;
    for (const key of frameFields) {
      if (key in frame) currentState[key] = frame[key];
    }
    const extra = currentState.telemetry.extra ||= {};
    if ("contacts" in frame) extra.contacts = frame.contacts;
    if ("sim_time_s" in frame) extra.sim_time_s = frame.sim_time_s;
    recordFrameTime(frameTimes);
    scheduleFastRender();
    scheduleCameraRefresh();
  }

  function renderFastFrame() {
    fastFrame = null;
    const snap = currentState;
    if (!snap) return;
    const gs = snap.game_state;
    document.getElementById("game-hud").classList.toggle("hidden", !gs?.active);
    if (gs?.active) {
      setText("g-green", `${gs.green_sorted ?? 0}/${gs.green_total ?? 3}`);
      setText("g-blue", `${gs.blue_sorted ?? 0}/${gs.blue_total ?? 3}`);
      setText("g-tray", `${gs.remaining_in_tray ?? 0}`);
      setText("g-score", `${gs.score ?? 0}`);
      const width = `${Math.max(0, Math.min(100, Number(gs.progress_pct ?? 0)))}%`;
      const progress = document.getElementById("g-progress-bar");
      if (progress.style.width !== width) progress.style.width = width;
      document.getElementById("g-victory").classList.toggle("hidden", gs.status !== "victory");
    }

    setText("rev-text", `rev #${snap.state_revision || 1}`);
    updateContactsTag();

    const fk = snap.fk;
    const robot = snap.robot;
    const { require_balance_check, max_reach_m, table_min_z_m } = robot.safety;
    setText("hud-tcp", fk.tcp_xyz
      ? `(${fk.tcp_xyz[0].toFixed(2)}, ${fk.tcp_xyz[1].toFixed(2)}, ${fk.tcp_xyz[2].toFixed(2)})m`
      : `h=${fk.height_m.toFixed(2)}m`);

    let safe = true;
    if (require_balance_check) {
      setText("hud-metric-k", "COM MARGIN");
      setText("hud-metric-v", `${fk.com_margin_mm >= 0 ? "+" : ""}${fk.com_margin_mm.toFixed(1)} mm`);
      safe = fk.is_balanced;
      setText("hud-safety-v", safe ? "BALANCED" : "TIPPING RISK");
    } else if (max_reach_m) {
      setText("hud-metric-k", "REACH");
      setText("hud-metric-v", `${Math.round(fk.tcp_reach_m * 1000)} / ${Math.round(max_reach_m * 1000)} mm`);
      const clearance = Math.round((fk.min_link_z_m - table_min_z_m) * 1000);
      safe = clearance >= 0;
      setText("hud-safety-v", safe ? `CLEAR (+${clearance}mm)` : `COLLISION (${clearance}mm)`);
    } else {
      setText("hud-metric-k", "MORPHOLOGY");
      setText("hud-metric-v", robot.morphology);
      setText("hud-safety-v", "READY");
    }
    const safetyEl = document.getElementById("hud-safety-v");
    safetyEl.classList.toggle("ok", safe);
    safetyEl.classList.toggle("err", !safe);
    const held = (snap.workspace_objects || []).find((o) => o.held);
    setText("hud-hold-v", held ? `HOLDING ${held.id}` : "Empty");

    if (!sliderBusy && document.getElementById("tab-controls").classList.contains("active")) {
      for (const control of jointControls) {
        const { joint, input } = control;
        const angle = snap.angles[joint.name] ?? joint.home_deg;
        if (control.angle !== angle || control.value !== input.value) {
          input.value = angle;
          control.angle = angle;
          control.value = input.value;
        }
        setText(`jv-${joint.name}`, `${Number(angle).toFixed(1)}${joint.unit}`);
      }
    }
    if (viewMode === "twin" && !showingTrace) viewer.setState(currentState);
  }

  function renderAll(snap, opts = {}) {
    const prev = currentState;
    const robotChanged = prev && snap.robot.id !== prev.robot.id;
    const cameraContextChanged = prev && (robotChanged || snap.env_id !== prev.env_id ||
      snap.physics_backend !== prev.physics_backend || isWristOffline(snap) !== isWristOffline(prev));
    if (robotChanged) resetTracePlayback();
    if (cameraContextChanged) frameTimes.length = 0;
    currentState = snap;
    if (snap.mcp_tools) mcpTools = snap.mcp_tools;

    const fmtRobotLabel = (r) => ({so101_arm:"SO-101", rover_2wd:"Rover"})[r.id] || r.name;
    if (snap.robots) {
      const robotSel = document.getElementById("robot-select");
      const options = snap.robots.map((r) => [r.id, fmtRobotLabel(r)]);
      const key = JSON.stringify(options);
      if (key !== lastRobotListKey) {
        lastRobotListKey = key;
        robotSel.innerHTML = options.map(([id, label]) => `<option value="${id}">${label}</option>`).join("");
      }
      robotSel.value = snap.robot.id;
      robotSel.title = options.find(([id]) => id === snap.robot.id)?.[1] || snap.robot.name;
    }
    const envId = snap.env_id || "tabletop_blocks";
    const isSo101 = snap.robot.id === "so101_arm";
    document.getElementById("env-ctrl").classList.toggle("hidden", !isSo101);
    byId("vision-demo").classList.toggle("hidden", !isSo101 || envId !== "marble_sort");
    if (robotChanged || (prev && prev.env_id !== snap.env_id)) {
      visionVersion += 1;
      renderVision({ message: "Waiting for vision status…" });
      if (isSo101) refreshVision();
    }
    document.getElementById("btn-shuffle-game").classList.toggle("hidden", !isSo101 || envId !== "marble_sort");
    document.getElementById("env-select").value = envId;

    document.getElementById("profile-select").value = snap.tool_profile || "direct";
    const backendBtn = document.getElementById("btn-backend");
    const canMujoco = (snap.robot.id === "so101_arm" || snap.robot.id === "rover_2wd") && Boolean(snap.mujoco_available);
    backendBtn.textContent = snap.physics_backend === "mujoco" ? "MuJoCo 3D" : "Kinematic";
    backendBtn.disabled = !canMujoco;
    backendBtn.title = canMujoco
      ? "Toggle real MuJoCo 3D physics vs kinematic twin"
      : "MuJoCo 3D physics is only available for LeRobot SO-101 Arm";
    document.getElementById("viewer-robot-name").textContent = snap.robot.name;
    document.getElementById("viewer-mode-badge").textContent =
      snap.physics_backend === "mujoco" ? "MUJOCO PHYSICS" : "SIMULATED TWIN";

    document.getElementById("dof-text").textContent = `${snap.capabilities.active_dof}/${snap.capabilities.total_dof} DOF`;
    document.querySelector("#status-dof .pill-dot").className =
      "pill-dot " + (snap.capabilities.active_dof < snap.capabilities.total_dof ? "warn" : "ok");

    const vStr = snap.telemetry.battery_mv ? `${(snap.telemetry.battery_mv / 1000).toFixed(1)}V · ` : "";
    document.getElementById("power-text").textContent = `${vStr}${Math.round(snap.capabilities.battery_pct)}%`;
    document.getElementById("bat-slider").value = Math.round(snap.capabilities.battery_pct);
    document.getElementById("bat-slider-val").textContent = `${Math.round(snap.capabilities.battery_pct)}%`;

    const protoMap = { feetech_sts3215: "STS3215 BUS", alpha1s_v2: "ALPHA 1S FB/BF" };
    document.getElementById("proto-badge").textContent = protoMap[snap.robot.hardware.protocol] || "SIM BUS";

    const affs = (snap.capabilities.affordances || []).map((a) => [a.name, a.status, a.description, a.reason]);
    const affKey = JSON.stringify(affs);
    if (affKey !== lastAffKey) {
      lastAffKey = affKey;
      setText("aff-count", String(affs.length));
      document.getElementById("affordance-list").innerHTML = affs.map(([name, status, description, reason]) => `
        <details class="info-card ${status}">
          <summary class="card-top"><span class="card-title">${name.replaceAll("_"," ")}</span><span class="badge ${status}">${status}</span></summary>
          <div class="card-desc">${description}</div>
          ${reason && reason !== "Ready" ? `<div class="card-reason">${reason}</div>` : ""}
        </details>`).join("");
    }

    const nonCaps = (snap.capabilities.non_capabilities || []).map((n) => [n.capability, n.reason, n.suggested_alternative]);
    const nonCapKey = JSON.stringify(nonCaps);
    if (nonCapKey !== lastNonCapKey) {
      lastNonCapKey = nonCapKey;
      document.getElementById("noncap-list").innerHTML = nonCaps.map(([capability, reason, alternative]) => `
        <details class="info-card blind">
          <summary class="card-top"><span class="card-title">${capability.replaceAll("_"," ")}</span><span class="badge unavailable">Blocked</span></summary>
          <div class="card-desc">${reason}</div>
          ${alternative ? `<div class="card-reason">Alt: ${alternative}</div>` : ""}
        </details>`).join("");
    }

    const joints = snap.robot.joints || [];
    const dSensors = new Set(snap.faults.disabled_sensors || []);
    const dJoints = new Set(snap.faults.disabled_joints || []);
    const sensors = (snap.robot.sensors || []).map((s) => [s.name, dSensors.has(s.name)]);
    const sensorFaultKey = JSON.stringify(sensors);
    if (sensorFaultKey !== lastSensorFaultKey) {
      lastSensorFaultKey = sensorFaultKey;
      document.getElementById("fault-sensors").innerHTML = sensors.map(([name, faulted]) =>
        `<button class="fault-chip sensor ${faulted ? "active-fault" : ""}" data-sensor="${name}">📡 ${name}</button>`).join("");
    }
    const jointFaults = joints.map((j) => [j.name, j.hardware_id, dJoints.has(j.name)]);
    const faultKey = JSON.stringify(jointFaults);
    if (faultKey !== lastFaultKey) {
      lastFaultKey = faultKey;
      document.getElementById("fault-joints").innerHTML = jointFaults.map(([name, hwId, faulted]) =>
        `<button class="fault-chip ${faulted ? "active-fault" : ""}" data-joint="${name}">#${hwId} ${name}</button>`).join("");
    }

    const poses = (snap.robot.named_poses || []).map((p) => [p.name, p.description]);
    const poseKey = JSON.stringify(poses);
    if (poseKey !== lastPoseKey) {
      lastPoseKey = poseKey;
      document.getElementById("named-poses").innerHTML = poses.map(([name, description]) =>
        `<button class="pose-btn" data-pose="${name}" title="${description}">${name}</button>`).join("");
    }

    document.getElementById("cartesian-box").classList.toggle("hidden", snap.robot.morphology !== "manipulator_arm");
    renderJointControls(snap);

    const pkts = (snap.packet_log || []).map((p) => [p.direction.toUpperCase(), p.cmd_name, p.summary, p.hex_str]);
    const pktKey = JSON.stringify(pkts);
    if (pktKey !== lastPktKey) {
      lastPktKey = pktKey;
      document.getElementById("packet-log").innerHTML = pkts.length
        ? pkts.reverse().map(([direction, command, summary, hex]) => `<div class="pkt-row"><div class="pkt-meta">${direction} · ${command} — ${summary}</div><div class="pkt-hex">${hex}</div></div>`).join("")
        : `<div style="color:#64748b">Move a joint or run an agent job to inspect live bus frames.</div>`;
    }

    renderMcpTools();

    const scKey = `${snap.robot.id}:${envId}`;
    let list = (snap.robot.id === "so101_arm" && envId === "marble_sort")
      ? MARBLE_SCENARIOS
      : (SCENARIOS[snap.robot.id] || SCENARIOS.so101_arm);
    if (isSo101 && envId === "block_transfer") list = BLOCK_TRANSFER_SCENARIOS;
    const scEl = document.getElementById("scenario-chips");
    if (scEl.dataset.scenarioKey !== scKey) {
      scEl.dataset.scenarioKey = scKey;
      scEl.innerHTML = list.map((s) => `<button class="scenario-chip ${s.cls}" data-prompt="${s.text.replace(/"/g, "&quot;")}">${s.label}</button>`).join("");
    }

    renderTraces(snap.recent_traces || []);
    scheduleFastRender();
    if (!opts.skipCamera) {
      if (cameraContextChanged) refreshCameras(true);
      else scheduleCameraRefresh();
    }
  }

  function renderJointControls(snap) {
    if (sliderBusy) return;
    const joints = snap.robot.joints || [];
    const disabled = new Set(snap.faults.disabled_joints || []);
    const key = JSON.stringify(joints.map((j) => [
      j.name, j.hardware_id, j.unit, j.safe_min_deg, j.safe_max_deg, j.home_deg, disabled.has(j.name),
    ]));
    if (key === lastJointStructKey) return;
    lastJointStructKey = key;
    const stack = document.getElementById("joint-sliders");
    stack.innerHTML = joints.map((j) => {
      const val = snap.angles[j.name] ?? j.home_deg;
      const isFault = disabled.has(j.name);
      return `
        <div class="joint-item ${isFault ? "faulted" : ""}">
          <div class="joint-top"><span>#${j.hardware_id} ${j.name}</span><span id="jv-${j.name}">${Number(val).toFixed(1)}${j.unit}</span></div>
          <input type="range" class="joint-slider" data-jname="${j.name}" min="${j.safe_min_deg}" max="${j.safe_max_deg}" step="1" value="${val}" ${isFault ? "disabled" : ""} />
          <div class="joint-bounds">[${j.safe_min_deg} .. ${j.safe_max_deg}${j.unit}] home=${j.home_deg}</div>
        </div>`;
    }).join("");
    jointControls = Array.from(stack.querySelectorAll(".joint-slider"), (input, index) => ({ input, joint: joints[index] }));
  }

  function renderMcpTools() {
    const tools = mcpTools.map((t) => [t.name, t.description]);
    const key = JSON.stringify(tools);
    if (key === lastMcpKey) return;
    lastMcpKey = key;
    setText("mcp-count", String(tools.length));
    document.getElementById("mcp-tools-list").innerHTML = tools.map(([name, description]) => `
      <div class="info-card tool"><div class="card-top"><span class="card-title">${name}</span><span class="badge info">MCP</span></div><div class="card-desc">${description}</div></div>`).join("");
  }

  async function refreshMcpConfig() {
    const cfg = await api("/api/mcp/config");
    mcpTools = cfg.tools || [];
    document.getElementById("mcp-config-pre").textContent = JSON.stringify(cfg.client_config, null, 2);
    document.getElementById("brief-pre").textContent = cfg.embodied_brief || "";
    renderMcpTools();
  }

  function appendAgentResult(res) {
    const feed = document.getElementById("agent-feed");
    const empty = feed.querySelector(".empty-state");
    if (empty) empty.remove();

    const userDiv = document.createElement("div");
    userDiv.className = "msg-user";
    userDiv.textContent = res.prompt;
    feed.appendChild(userDiv);

    const card = document.createElement("div");
    card.className = "msg-agent";
    const reply = document.createElement("div");
    reply.className = "msg-reply";
    reply.textContent = res.final_response.replace(/\*\*/g, "");
    card.appendChild(reply);

    const trace = document.createElement("div");
    trace.className = "trace-list";
    for (const s of res.steps || []) {
      const det = document.createElement("details");
      det.className = "trace-step";
      if (s.image_data_url) det.open = true;
      const badgeCls = s.verdict === "ok" ? "ok" : (s.verdict === "degraded" ? "degraded" : (s.verdict === "info" ? "info" : "blocked"));
      const imgHtml = s.image_data_url ? `<img class="step-thumb" src="${s.image_data_url}" alt="${s.tool_name}" />` : "";
      det.innerHTML = `
        <summary><span>${s.step}. ${s.tool_name}()</span><span class="badge ${badgeCls}">${s.verdict}</span></summary>
        <div class="trace-summary"></div>
        ${imgHtml}
        <pre class="trace-json"></pre>`;
      det.querySelector(".trace-summary").textContent = `${s.thought} → ${s.result_summary}`;
      det.querySelector(".trace-json").textContent = JSON.stringify({ args: s.arguments, result: s.raw_result }, null, 2);
      trace.appendChild(det);
    }
    card.appendChild(trace);
    feed.appendChild(card);
    feed.scrollTop = feed.scrollHeight;
  }

  async function runAgent(promptText) {
    const p = promptText.trim();
    if (!p) return;
    const btn = document.getElementById("btn-agent-send");
    if (btn.disabled) return;
    btn.disabled = true; btn.textContent = "...";
    byId("agent-tool-status").classList.add("hidden");
    try {
      const provider = document.getElementById("provider-select").value;
      const body = { prompt: p, provider };
      if (provider === "codex") {
        body.model = byId("codex-model").value.trim() || null;
      } else {
        body.api_key = byId("api-key-input").value.trim() || null;
      }
      const res = await api("/api/agent/run", "POST", body);
      appendAgentResult(res);
      if (res.trace_id) {
        const snap = await api("/api/state");
        renderAll(snap);
        document.getElementById("trace-select").value = res.trace_id;
        await loadTrace(res.trace_id);
      }
    } catch (err) {
      showToast(`Agent error: ${err.message}`);
    } finally {
      btn.disabled = false; btn.textContent = "Run";
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      if (currentState?.robot.id === "so101_arm") refreshVision();
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "frame_update") {
        if (msg.frame) mergeFrame(msg.frame);
      } else if (msg.type === "vision_update") {
        visionVersion += 1;
        if (currentState?.robot.id === "so101_arm") renderVision(msg.vision);
      } else if (msg.type === "agent_tool") {
        const status = byId("agent-tool-status");
        status.textContent = ["Agent tool", msg.name, msg.status].filter(Boolean).join(" · ");
        status.classList.remove("hidden");
      } else if (["init", "state_update", "capability_changed", "robot_switched", "estop"].includes(msg.type)) {
        if (msg.mcp_tools) msg.snapshot.mcp_tools = msg.mcp_tools;
        renderAll(msg.snapshot);
        if (msg.type === "capability_changed" || msg.type === "robot_switched") refreshMcpConfig().catch(() => {});
        if (msg.type === "estop") showToast("E-STOP ENGAGED — Torque cut & fencing rev bumped", true);
      }
    };
    ws.onclose = () => setTimeout(connectWS, 1500);
  }

  // Events
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-body").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "mcp") refreshMcpConfig().catch(() => {});
      if (btn.dataset.tab === "controls") scheduleFastRender();
    });
  });

  document.getElementById("mode-mujoco").addEventListener("click", () => {
    stopTracePlayback();
    showingTrace = false;
    setViewMode("mujoco");
  });
  document.getElementById("mode-twin").addEventListener("click", () => {
    stopTracePlayback();
    showingTrace = false;
    setViewMode("twin");
  });
  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => viewer.setView(btn.dataset.view));
  });

  document.getElementById("robot-select").addEventListener("change", async (e) => {
    try {
      const snap = await updateCameraState("/api/robots/select", { robot_id: e.target.value });
      renderAll(snap, { skipCamera: true });
      setViewMode(snap.physics_backend === "mujoco" ? "mujoco" : "twin", true);
      refreshMcpConfig().catch(() => {});
    } catch (err) {
      refreshCameras();
      if (currentState) e.target.value = currentState.robot.id;
      showToast(`Robot switch error: ${err.message}`);
    }
  });

  document.getElementById("env-select").addEventListener("change", async (e) => {
    try {
      const snap = await updateCameraState("/api/env/select", { env_id: e.target.value });
      renderAll(snap, { skipCamera: true });
      refreshMcpConfig().catch(() => {});
      await refreshCameras(true);
    } catch (err) {
      refreshCameras();
      showToast(`Scene switch error: ${err.message}`, true);
      if (currentState) e.target.value = currentState.env_id || "tabletop_blocks";
    }
  });

  document.getElementById("profile-select").addEventListener("change", async (e) => {
    const snap = await api("/api/mcp/profile", "POST", { profile: e.target.value });
    renderAll(snap);
    refreshMcpConfig().catch(() => {});
    showToast(`MCP tool profile -> ${e.target.value} (${mcpTools.length} tools)`, false);
  });

  document.getElementById("btn-backend").addEventListener("click", async () => {
    if (!currentState || (currentState.robot.id !== "so101_arm" && currentState.robot.id !== "rover_2wd") || !currentState.mujoco_available) return;
    const next = currentState.physics_backend === "mujoco" ? "kinematic" : "mujoco";
    try {
      const snap = await updateCameraState("/api/sim/backend", { backend: next });
      renderAll(snap, { skipCamera: true });
      await refreshCameras(true);
      showToast(`Physics backend -> ${snap.physics_backend}`, false);
    } catch (err) {
      refreshCameras();
      showToast(`Physics backend error: ${err.message}`);
    }
  });

  document.getElementById("btn-reset-ws").addEventListener("click", async () => {
    try {
      if (currentState?.game_state?.active) {
        renderAll(await api("/api/game/reset", "POST", { randomize: false }));
        showToast("Marble sort game reset", false);
      } else {
        renderAll(await api("/api/workspace/reset", "POST"));
        showToast("Workspace reset", false);
      }
    } catch (err) {
      showToast(`Reset error: ${err.message}`, true);
    }
  });

  document.getElementById("btn-shuffle-game").addEventListener("click", async () => {
    try {
      const snap = await api("/api/game/reset", "POST", { randomize: true });
      renderAll(snap);
      showToast("Marbles shuffled!", false);
    } catch (err) {
      showToast(`Shuffle error: ${err.message}`, true);
    }
  });

  document.getElementById("btn-sort-green").addEventListener("click", () => runSortOne("green"));
  document.getElementById("btn-sort-blue").addEventListener("click", () => runSortOne("blue"));
  document.getElementById("btn-sort-all").addEventListener("click", async () => {
    setGameButtonsDisabled(true);
    try {
      const res = await api("/api/game/sort-all", "POST", { order: "green_first" });
      const snap = await api("/api/state");
      renderAll(snap);
      if (res.trace_id) {
        document.getElementById("trace-select").value = res.trace_id;
        await loadTrace(res.trace_id);
      }
      const gs = res.game_state || snap.game_state || {};
      if (gs.status === "victory") {
        const total = (gs.green_total ?? 3) + (gs.blue_total ?? 3);
        showToast(`VICTORY! All ${total} marbles sorted — Score ${gs.score ?? 0}!`, false);
      } else if (res.executed) {
        const count = Array.isArray(res.sorted_log) ? res.sorted_log.length : 0;
        showToast(`Sorted ${count} marble(s) — Score ${gs.score ?? 0}`, false);
      } else {
        showToast(res.status || "Sort all did not complete", true);
      }
    } catch (err) {
      showToast(`Sort all error: ${err.message}`, true);
    } finally {
      setGameButtonsDisabled(false);
    }
  });

  document.getElementById("btn-estop").addEventListener("click", async () => {
    await api("/api/robot/estop", "POST");
    showToast("E-STOP ENGAGED — Torque cut", true);
  });

  async function changeFaults(body, wristChanged = false) {
    try {
      const snap = wristChanged ? await updateCameraState("/api/faults", body) : await api("/api/faults", "POST", body);
      renderAll(snap, { skipCamera: wristChanged });
      if (wristChanged) refreshCameras(true);
      refreshMcpConfig().catch(() => {});
    } catch (err) {
      if (wristChanged) refreshCameras();
      showToast(`Fault update error: ${err.message}`);
    }
  }

  document.getElementById("btn-clear-faults").addEventListener("click", () => {
    const wristChanged = currentState?.faults.disabled_sensors?.includes("wrist_camera");
    return changeFaults({ disabled_joints: [], disabled_sensors: [], clear_battery_override: true }, wristChanged);
  });

  document.getElementById("bat-slider").addEventListener("change", async (e) => {
    renderAll(await api("/api/faults", "POST", { simulated_battery_pct: Number(e.target.value) }));
    refreshMcpConfig().catch(() => {});
  });

  // Trace replay controls
  document.getElementById("trace-bar").addEventListener("replayopen", () => {
    const id = byId("trace-select").value;
    if (id && (!loadedTrace?.frames.length || loadedTrace.trace_id !== id)) loadTrace(id);
  });
  document.getElementById("trace-bar").addEventListener("replayclose", () => {
    stopTracePlayback();
    showingTrace = false;
    scheduleFastRender();
  });
  document.getElementById("trace-select").addEventListener("change", (e) => loadTrace(e.target.value));
  document.getElementById("trace-scrubber").addEventListener("input", (e) => applyTraceFrame(Number(e.target.value)));
  document.getElementById("btn-trace-play").addEventListener("click", async () => {
    if (traceFrame !== null) {
      stopTracePlayback();
      return;
    }
    const sel = document.getElementById("trace-select").value;
    if (!sel) return;
    const trace = loadedTrace?.trace_id === sel ? loadedTrace : await loadTrace(sel);
    if (!trace?.frames?.length) return;
    if (trace.robot_id && trace.robot_id !== currentState?.robot?.id) {
      resetTracePlayback();
      return;
    }
    const scrubber = document.getElementById("trace-scrubber");
    const lastFrame = trace.frames.length - 1;
    let startTime;
    let lastIndex = -1;
    document.getElementById("btn-trace-play").textContent = "Stop";
    const playFrame = (now) => {
      startTime ??= now;
      const idx = Math.min(lastFrame, Math.floor((now - startTime) / (1000 / 30)));
      if (idx !== lastIndex) {
        scrubber.value = idx;
        applyTraceFrame(idx);
        lastIndex = idx;
      }
      if (loadedTrace !== trace || idx === lastFrame) stopTracePlayback();
      else traceFrame = requestAnimationFrame(playFrame);
    };
    traceFrame = requestAnimationFrame(playFrame);
  });
  document.getElementById("btn-trace-export").addEventListener("click", async () => {
    const sel = document.getElementById("trace-select").value;
    if (!sel) return;
    const tr = await api(`/api/traces/${sel}`);
    const blob = new Blob([JSON.stringify(tr, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `${sel}.json`; a.click();
  });

  document.body.addEventListener("click", async (e) => {
    const sChip = e.target.closest("[data-sensor]");
    if (sChip && currentState) {
      const set = new Set(currentState.faults.disabled_sensors || []);
      const nm = sChip.dataset.sensor;
      if (set.has(nm)) set.delete(nm); else set.add(nm);
      await changeFaults({ disabled_sensors: Array.from(set) }, nm === "wrist_camera");
      return;
    }
    const jChip = e.target.closest("[data-joint]");
    if (jChip && currentState) {
      const set = new Set(currentState.faults.disabled_joints || []);
      const nm = jChip.dataset.joint;
      if (set.has(nm)) set.delete(nm); else set.add(nm);
      renderAll(await api("/api/faults", "POST", { disabled_joints: Array.from(set) }));
      refreshMcpConfig().catch(() => {});
      return;
    }
    const pBtn = e.target.closest("[data-pose]");
    if (pBtn) {
      const res = await api("/api/robot/named-pose", "POST", { name: pBtn.dataset.pose });
      if (!res.executed) showToast(res.message || "Pose blocked");
      return;
    }
    const sc = e.target.closest(".scenario-chip");
    if (sc) { document.getElementById("agent-input").value = sc.dataset.prompt; runAgent(sc.dataset.prompt); }
  });

  document.getElementById("joint-sliders").addEventListener("pointerdown", (e) => {
    if (e.target.classList.contains("joint-slider")) sliderBusy = true;
  });
  const releaseSlider = () => {
    if (!sliderBusy) return;
    sliderBusy = false;
    setTimeout(() => {
      if (currentState) renderJointControls(currentState);
    }, 0);
  };
  document.addEventListener("pointerup", releaseSlider);
  document.addEventListener("pointercancel", releaseSlider);
  document.getElementById("joint-sliders").addEventListener("input", (e) => {
    if (!e.target.classList.contains("joint-slider")) return;
    const lbl = document.getElementById(`jv-${e.target.dataset.jname}`);
    if (lbl) lbl.textContent = `${Number(e.target.value).toFixed(1)}`;
  });
  document.getElementById("joint-sliders").addEventListener("change", async (e) => {
    if (!e.target.classList.contains("joint-slider")) return;
    sliderBusy = false;
    const res = await api("/api/robot/pose", "POST", { angles: { [e.target.dataset.jname]: Number(e.target.value) }, duration_ms: 350 });
    if (!res.executed && res.violations) showToast(res.violations[0].message, true);
  });

  document.getElementById("btn-ik-preview").addEventListener("click", async () => {
    const xyz = [Number(document.getElementById("ik-x").value), Number(document.getElementById("ik-y").value), Number(document.getElementById("ik-z").value)];
    const res = await api("/api/robot/move-xyz", "POST", { target_xyz: xyz, dry_run: true });
    const el = document.getElementById("ik-status");
    el.className = "mini-status " + (res.ik.reachable ? "ok" : "err");
    el.textContent = res.ik.reason;
    if (res.ik.reachable) {
      stopTracePlayback();
      showingTrace = false;
      setViewMode("twin");
    }
  });
  document.getElementById("btn-ik-move").addEventListener("click", async () => {
    const xyz = [Number(document.getElementById("ik-x").value), Number(document.getElementById("ik-y").value), Number(document.getElementById("ik-z").value)];
    const res = await api("/api/robot/move-xyz", "POST", { target_xyz: xyz, duration_ms: 650 });
    const el = document.getElementById("ik-status");
    el.className = "mini-status " + (res.executed ? "ok" : "err");
    el.textContent = res.ik?.reason || res.status;
    if (!res.executed) showToast(res.ik?.reason || "Target unreachable", true);
  });

  function updateProvider(e) {
    document.getElementById("api-key-input").classList.toggle("hidden", !["gemini", "openai", "anthropic"].includes(e.target.value));
    const isCodex = e.target.value === "codex";
    byId("codex-settings").classList.toggle("hidden", !isCodex);
    if (isCodex) updateCodex();
  }
  const providerSelect = byId("provider-select");
  providerSelect.addEventListener("change", updateProvider);
  updateProvider({ target: providerSelect });
  byId("codex-login").addEventListener("click", () => updateCodex(true));
  byId("codex-refresh").addEventListener("click", () => updateCodex());
  byId("vision-observe").addEventListener("click", () => runVision("observe"));
  byId("vision-sort").addEventListener("click", () => runVision("sort"));
  document.getElementById("agent-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("agent-input");
    const txt = inp.value; inp.value = ""; runAgent(txt);
  });
  document.getElementById("btn-copy-mcp").addEventListener("click", () => {
    navigator.clipboard.writeText(document.getElementById("mcp-config-pre").textContent);
    showToast("Copied MCP JSON config", false);
  });

  const modal = document.getElementById("import-modal");
  document.getElementById("btn-import").addEventListener("click", () => modal.classList.remove("hidden"));
  document.getElementById("btn-close-import").addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("btn-load-sample-urdf").addEventListener("click", () => {
    document.getElementById("import-filename").value = "demo_3dof_arm.urdf";
    document.getElementById("import-textarea").value = SAMPLE_URDF;
  });
  document.getElementById("btn-submit-import").addEventListener("click", async () => {
    const errEl = document.getElementById("import-error"); errEl.textContent = "";
    try {
      const snap = await api("/api/robots/import", "POST", {
        content: document.getElementById("import-textarea").value,
        filename: document.getElementById("import-filename").value,
      });
      renderAll(snap); setViewMode("twin"); refreshMcpConfig().catch(() => {}); modal.classList.add("hidden");
      showToast(`Compiled & activated ${snap.robot.name}`, false);
    } catch (err) { errEl.textContent = err.message; }
  });

  (async () => {
    const snap = await api("/api/state");
    renderAll(snap, { skipCamera: true });
    connectCamWS();
    setViewMode(snap.physics_backend === "mujoco" ? "mujoco" : "twin");
    connectWS();
    setInterval(updateContactsTag, 1500);
    await refreshMcpConfig();
  })();
})();
