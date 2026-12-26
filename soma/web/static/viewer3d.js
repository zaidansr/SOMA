/* Zero-dependency 3D Canvas renderer for SOMA Studio (SO-101, Rover, Alpha 1S, URDFs) */
(function () {
  const FRAME_INTERVAL = 1000 / 60;
  const FPS_WINDOW = 1000;
  const FPS_BADGE = { left: 8, top: 8, width: 60, height: 18 };
  const GRID_EXTENT = 0.6;
  const GRID_LINES = [];
  for (let i = -6; i <= 6; i++) {
    if (i === 0) continue;
    const pos = i / 10;
    GRID_LINES.push(
      [[pos, -GRID_EXTENT, 0], [pos, GRID_EXTENT, 0]],
      [[-GRID_EXTENT, pos, 0], [GRID_EXTENT, pos, 0]],
    );
  }
  const GRID_AXES = [
    [[0, -GRID_EXTENT, 0], [0, GRID_EXTENT, 0], "rgba(56,189,248,0.22)"],
    [[-GRID_EXTENT, 0, 0], [GRID_EXTENT, 0, 0], "rgba(250,204,21,0.22)"],
    [[0, 0, 0.002], [0.08, 0, 0.002], "#ef4444"],
    [[0, 0, 0.002], [0, 0.08, 0.002], "#22c55e"],
    [[0, 0, 0.002], [0, 0, 0.08], "#3b82f6"],
  ];

  function circlePoints(segments, radius, z) {
    return Array.from({ length: segments }, (_, i) => {
      const angle = i / segments * Math.PI * 2;
      return [Math.cos(angle) * radius, Math.sin(angle) * radius, z];
    });
  }

  const REACH_CIRCLE = circlePoints(56, 1, 0.002);
  const LIDAR_RING = circlePoints(36, 0.28, 0.02);

  class SomaViewer3D {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.yaw = -0.68;
      this.pitch = 0.44;
      this.dist = 0.92;
      this.target = [0.14, 0.0, 0.14];
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this.state = null;
      this.width = 0;
      this.height = 0;
      this._dpr = 1;
      this._appliedDpr = 0;
      this._camera = null;
      this._rafId = null;
      this._nextFrameAt = -Infinity;
      this.fps = 0;
      this._frameTimes = [];
      this._fpsIdleTimer = null;
      this._fpsBadge = this._createFpsBadge();

      this._bindEvents();
      this.resize();
      window.addEventListener("resize", () => this.resize());
    }

    _bindEvents() {
      this.canvas.addEventListener("mousedown", (e) => {
        this.dragging = true;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
      });
      window.addEventListener("mouseup", () => { this.dragging = false; });
      window.addEventListener("mousemove", (e) => {
        if (!this.dragging) return;
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(0.08, Math.min(1.48, this.pitch + dy * 0.008));
        this.scheduleRender();
      });
      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.dist = Math.max(0.35, Math.min(2.4, this.dist * (1 + e.deltaY * 0.001)));
        this.scheduleRender();
      }, { passive: false });
    }

    setView(mode) {
      const morph = this.state?.robot?.morphology || "manipulator_arm";
      if (morph === "bipedal_humanoid") {
        this.target = [0.0, 0.0, 0.20];
        this.dist = 0.78;
      } else if (morph === "differential_rover") {
        this.target = [0.0, 0.0, 0.08];
        this.dist = 0.72;
      } else {
        this.target = [0.16, -0.02, 0.14];
        this.dist = 0.96;
      }
      if (mode === "front") { this.yaw = 0.0; this.pitch = 0.16; }
      else if (mode === "side") { this.yaw = -Math.PI / 2; this.pitch = 0.16; }
      else if (mode === "top") { this.yaw = 0.0; this.pitch = 1.46; }
      else { this.yaw = -0.68; this.pitch = 0.44; }
      this.scheduleRender();
    }

    resize() {
      if (this.canvas.classList.contains("hidden") || this.canvas.offsetParent === null) return;
      const rect = this.canvas.parentElement.getBoundingClientRect();
      this.width = rect.width;
      this.height = rect.height;
      this._dpr = window.devicePixelRatio || 1;
      this._fpsBadge.hidden = this.width < FPS_BADGE.left + FPS_BADGE.width + 4 ||
        this.height < FPS_BADGE.top + FPS_BADGE.height + 21;
      this.scheduleRender();
    }

    setState(snapshot) {
      const prevMorph = this.state?.robot?.morphology;
      this.state = snapshot;
      if (!prevMorph || prevMorph !== snapshot.robot?.morphology) {
        this.setView("iso");
      } else {
        this.scheduleRender();
      }
    }

    _canRender() {
      return !this.canvas.classList.contains("hidden") && this.width >= 10 && this.height >= 10 &&
        this.canvas.offsetParent !== null;
    }

    scheduleRender() {
      if (this._rafId !== null || !this._canRender()) return;
      this._rafId = window.requestAnimationFrame((timestamp) => {
        this._rafId = null;
        // Keep a 60 Hz cadence on high-refresh displays and allow for timestamp rounding.
        if (timestamp + 0.5 < this._nextFrameAt) {
          this.scheduleRender();
          return;
        }
        if (this.render()) {
          const next = this._nextFrameAt + FRAME_INTERVAL;
          this._nextFrameAt = timestamp >= next ? timestamp + FRAME_INTERVAL : next;
        }
      });
    }

    _createFpsBadge() {
      const style = document.createElement("style");
      style.textContent = `
        #scene3d + .scene3d-fps {
          position: absolute;
          left: ${FPS_BADGE.left}px;
          top: ${FPS_BADGE.top}px;
          width: ${FPS_BADGE.width}px;
          height: ${FPS_BADGE.height}px;
          box-sizing: border-box;
          border: 1px solid rgba(148,163,184,0.25);
          border-radius: 999px;
          background: rgba(8,12,20,0.82);
          color: #cbd5e1;
          font: 700 10px/${FPS_BADGE.height - 2}px Consolas, monospace;
          font-variant-numeric: tabular-nums;
          text-align: center;
          pointer-events: none;
        }
        #scene3d.hidden + .scene3d-fps { display: none; }
      `;
      document.head.append(style);
      const badge = document.createElement("span");
      badge.className = "scene3d-fps";
      badge.textContent = "IDLE";
      badge.hidden = true;
      this.canvas.after(badge);
      return badge;
    }

    _setFps(fps) {
      if (fps === this.fps) return;
      this.fps = fps;
      this._fpsBadge.textContent = fps ? `${fps} FPS` : "IDLE";
    }

    _recordFrame() {
      const now = performance.now();
      const times = this._frameTimes;
      times.push(now);
      while (times[0] <= now - FPS_WINDOW) times.shift();
      const elapsed = now - times[0];
      this._setFps(elapsed > 0 ? Math.round((times.length - 1) * FPS_WINDOW / elapsed) : 1);

      if (this._fpsIdleTimer !== null) return;
      const markIdle = () => {
        const remaining = FPS_WINDOW - (performance.now() - times[times.length - 1]);
        if (remaining > 0) {
          this._fpsIdleTimer = window.setTimeout(markIdle, remaining);
          return;
        }
        this._fpsIdleTimer = null;
        times.length = 0;
        this._setFps(0);
      };
      this._fpsIdleTimer = window.setTimeout(markIdle, FPS_WINDOW);
    }

    _prepareCamera() {
      const [tx, ty, tz] = this.target;
      const cosPitch = Math.cos(this.pitch), sinPitch = Math.sin(this.pitch);
      const cosYaw = Math.cos(this.yaw), sinYaw = Math.sin(this.yaw);
      const fx = -cosPitch * cosYaw, fy = -cosPitch * sinYaw, fz = -sinPitch;
      const cx = tx - this.dist * fx, cy = ty - this.dist * fy, cz = tz - this.dist * fz;
      // Pitch stays between 0 and pi/2, so normalized right is independent of pitch.
      const rx = -sinYaw, ry = cosYaw;
      const ux = ry * fz, uy = -rx * fz;
      const uz = rx * fy - ry * fx;
      const fov = Math.min(this.width, this.height) * 1.15;
      const halfW = this.width * 0.5, halfH = this.height * 0.5;
      return { cx, cy, cz, fx, fy, fz, rx, ry, ux, uy, uz, fov, halfW, halfH };
    }

    project(pt) {
      const { cx, cy, cz, fx, fy, fz, rx, ry, ux, uy, uz, fov, halfW, halfH } =
        this._camera ?? this._prepareCamera();
      const dx = pt[0] - cx, dy = pt[1] - cy, dz = pt[2] - cz;
      const camZ = dx * fx + dy * fy + dz * fz;
      if (camZ <= 0.03) return null;

      const camX = dx * rx + dy * ry;
      const camY = dx * ux + dy * uy + dz * uz;
      const scale = fov / camZ;
      return { x: halfW + camX * scale, y: halfH - camY * scale, z: camZ, scale };
    }

    drawLine(a, b, color, width = 1, dash = []) {
      const pa = this.project(a), pb = this.project(b);
      if (!pa || !pb) return;
      const ctx = this.ctx;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
      ctx.restore();
    }

    drawPolygon(pts3d, fill, stroke, width = 1.2) {
      const proj = pts3d.map((p) => this.project(p));
      if (proj.some((p) => !p)) return;
      const ctx = this.ctx;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(proj[0].x, proj[0].y);
      for (let i = 1; i < proj.length; i++) ctx.lineTo(proj[i].x, proj[i].y);
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
      ctx.restore();
    }

    drawGrid() {
      const ctx = this.ctx;
      const traceLine = (a, b) => {
        const pa = this.project(a), pb = this.project(b);
        if (!pa || !pb) return false;
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        return true;
      };
      ctx.save();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(148,163,184,0.11)";
      ctx.beginPath();
      for (const [a, b] of GRID_LINES) traceLine(a, b);
      ctx.stroke();

      // Colored ground axes and small XYZ origin triad.
      for (let i = 0; i < GRID_AXES.length; i++) {
        const [a, b, color] = GRID_AXES[i];
        ctx.strokeStyle = color;
        ctx.lineWidth = i < 2 ? 1 : 2;
        ctx.beginPath();
        if (traceLine(a, b)) ctx.stroke();
      }
      ctx.restore();
    }

    drawReachRing(maxReach, centerX = 0.069, centerY = 0.0) {
      const ctx = this.ctx;
      ctx.save();
      ctx.beginPath();
      let visible = 0;
      for (const [x, y, z] of REACH_CIRCLE) {
        const pp = this.project([centerX + x * maxReach, centerY + y * maxReach, z]);
        if (!pp) continue;
        if (visible === 0) ctx.moveTo(pp.x, pp.y);
        else ctx.lineTo(pp.x, pp.y);
        visible++;
      }
      if (visible > 0) {
        ctx.closePath();
        if (visible === REACH_CIRCLE.length) {
          ctx.fillStyle = "rgba(34,211,238,0.03)";
          ctx.fill();
        }
        ctx.strokeStyle = "rgba(34,211,238,0.52)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([6, 5]);
        ctx.stroke();
      }

      const lblPt = this.project([centerX + maxReach + 0.015, 0, 0.005]);
      if (lblPt) {
        ctx.fillStyle = "rgba(34,211,238,0.85)";
        ctx.font = "600 10px Consolas, monospace";
        ctx.fillText(`${Math.round(maxReach * 1000)}mm MAX REACH`, lblPt.x - 42, lblPt.y - 4);
      }
      ctx.restore();
    }

    _hexToRgb(hex) {
      const raw = String(hex || "#22d3ee").replace("#", "").trim();
      const full = raw.length === 3 ? raw.split("").map((c) => c + c).join("") : raw;
      if (full.length !== 6) return [34, 211, 238];
      const r = parseInt(full.slice(0, 2), 16);
      const g = parseInt(full.slice(2, 4), 16);
      const b = parseInt(full.slice(4, 6), 16);
      if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) return [34, 211, 238];
      return [r, g, b];
    }

    _hexToRgba(hex, alpha = 1) {
      const [r, g, b] = this._hexToRgb(hex);
      return `rgba(${r},${g},${b},${alpha})`;
    }

    _mixHex(hex, targetHex, t) {
      const [r1, g1, b1] = this._hexToRgb(hex);
      const [r2, g2, b2] = this._hexToRgb(targetHex);
      const r = Math.round(r1 + (r2 - r1) * t);
      const g = Math.round(g1 + (g2 - g1) * t);
      const b = Math.round(b1 + (b2 - b1) * t);
      return `rgb(${r},${g},${b})`;
    }

    drawSphere(center, radius, color, label = "", held = false, borderColor = null) {
      const [cx, cy, cz] = center;
      const p = this.project(center);
      if (!p) return;
      const ctx = this.ctx;
      const rPx = Math.max(4, radius * p.scale);

      // Soft ground contact shadow directly below marble
      const shadowPt = this.project([cx, cy, 0.001]);
      if (shadowPt) {
        const sRx = Math.max(3, radius * shadowPt.scale * 1.12);
        const sinPitch = this._camera ? -this._camera.fz : Math.sin(this.pitch);
        const sRy = Math.max(2, sRx * Math.max(0.32, sinPitch));
        ctx.save();
        ctx.translate(shadowPt.x, shadowPt.y);
        ctx.scale(1, sRy / sRx);
        const sGrad = ctx.createRadialGradient(0, 0, sRx * 0.1, 0, 0, sRx);
        sGrad.addColorStop(0, "rgba(0,0,0,0.44)");
        sGrad.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = sGrad;
        ctx.beginPath();
        ctx.arc(0, 0, sRx, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Glowing cyan halo when held
      if (held) {
        const haloR = rPx + 8;
        ctx.save();
        const hGrad = ctx.createRadialGradient(p.x, p.y, rPx * 0.75, p.x, p.y, haloR);
        hGrad.addColorStop(0, "rgba(34,211,238,0.52)");
        hGrad.addColorStop(1, "rgba(34,211,238,0)");
        ctx.fillStyle = hGrad;
        ctx.beginPath();
        ctx.arc(p.x, p.y, haloR, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#22d3ee";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(p.x, p.y, rPx + 4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // Glossy 3D shaded marble body
      ctx.save();
      const gx = p.x - rPx * 0.32;
      const gy = p.y - rPx * 0.34;
      const grad = ctx.createRadialGradient(gx, gy, rPx * 0.05, p.x, p.y, rPx);
      grad.addColorStop(0.0, "rgba(255,255,255,0.95)");
      grad.addColorStop(0.24, this._mixHex(color, "#ffffff", 0.34));
      grad.addColorStop(0.66, color || "#22d3ee");
      grad.addColorStop(1.0, this._mixHex(color, "#020617", 0.62));
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(p.x, p.y, rPx, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(2,6,23,0.48)";
      ctx.lineWidth = 1;
      ctx.stroke();

      // Crisp specular pinpoint highlight
      ctx.fillStyle = "rgba(255,255,255,0.88)";
      ctx.beginPath();
      ctx.arc(p.x - rPx * 0.34, p.y - rPx * 0.36, Math.max(1.2, rPx * 0.19), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      if (label) {
        const top = this.project([cx, cy, cz + radius + 0.012]);
        if (top && Array.isArray(this._pendingLabels)) {
          this._pendingLabels.push({
            text: label,
            ax: p.x,
            ay: p.y - rPx,
            x: top.x,
            y: top.y,
            fg: "#f8fafc",
            border: borderColor || color || "#475569",
            compact: true,
          });
        }
      }
    }

    drawBox(center, size, color, label = "", isBin = false, held = false, outOfReach = false) {
      const [cx, cy, cz] = center;
      const hx = size[0] * 0.5, hy = size[1] * 0.5, hz = size[2] * 0.5;
      const z0 = isBin ? 0.002 : cz - hz;
      const z1 = isBin ? size[2] : cz + hz;
      const v = [
        [cx - hx, cy - hy, z0], [cx + hx, cy - hy, z0], [cx + hx, cy + hy, z0], [cx - hx, cy + hy, z0],
        [cx - hx, cy - hy, z1], [cx + hx, cy - hy, z1], [cx + hx, cy + hy, z1], [cx - hx, cy + hy, z1],
      ];
      // Ground shadow
      this.drawPolygon(v.slice(0, 4).map((p) => [p[0], p[1], 0.001]), "rgba(0,0,0,0.34)", null, 0);

      if (isBin) {
        this.drawPolygon([v[0], v[1], v[2], v[3]], this._hexToRgba(color, 0.28), color, 1.5);
        const faces = [[0,1,5,4], [1,2,6,5], [2,3,7,6], [3,0,4,7]];
        for (const f of faces) {
          this.drawPolygon(f.map((idx) => v[idx]), this._hexToRgba(color, 0.18), color, 1.4);
        }
      } else {
        const faces = [
          { idx: [0,1,5,4], shade: 0.72 },
          { idx: [1,2,6,5], shade: 0.85 },
          { idx: [2,3,7,6], shade: 0.68 },
          { idx: [3,0,4,7], shade: 0.78 },
          { idx: [4,5,6,7], shade: 1.05 },
        ];
        faces.sort((a, b) => {
          const za = a.idx.reduce((s, i) => s + (this.project(v[i])?.z || 0), 0);
          const zb = b.idx.reduce((s, i) => s + (this.project(v[i])?.z || 0), 0);
          return zb - za;
        });
        for (const f of faces) {
          this.drawPolygon(f.idx.map((i) => v[i]), color + "d8", "#0f172a", 1.1);
        }
      }

      if (held) {
        const p = this.project(center);
        if (p) {
          this.ctx.save();
          this.ctx.strokeStyle = "#22d3ee";
          this.ctx.lineWidth = 2;
          this.ctx.beginPath();
          this.ctx.arc(p.x, p.y, 16, 0, Math.PI * 2);
          this.ctx.stroke();
          this.ctx.restore();
        }
      }
      if (label) {
        const top = this.project([cx, cy, z1 + 0.016]);
        if (top && Array.isArray(this._pendingLabels)) {
          this._pendingLabels.push({
            text: label,
            ax: top.x,
            ay: top.y + 4,
            x: top.x,
            y: top.y,
            fg: outOfReach ? "#e879f9" : "#e2e8f0",
            border: outOfReach ? "rgba(232,121,249,0.55)" : (isBin ? color : "rgba(148,163,184,0.38)"),
            compact: false,
          });
        }
      }
    }

    drawSkeleton(fk, ghost = false, ghostColor = "rgba(34,211,238,0.55)") {
      const ctx = this.ctx;
      const segs = [...(fk.segments || [])];
      // Depth sort back-to-front
      segs.sort((a, b) => {
        const ma = [(a.start_xyz[0]+a.end_xyz[0])*0.5, (a.start_xyz[1]+a.end_xyz[1])*0.5, (a.start_xyz[2]+a.end_xyz[2])*0.5];
        const mb = [(b.start_xyz[0]+b.end_xyz[0])*0.5, (b.start_xyz[1]+b.end_xyz[1])*0.5, (b.start_xyz[2]+b.end_xyz[2])*0.5];
        return (this.project(mb)?.z || 0) - (this.project(ma)?.z || 0);
      });

      for (const s of segs) {
        const pa = this.project(s.start_xyz);
        const pb = this.project(s.end_xyz);
        if (!pa || !pb) continue;
        const pxW = Math.max(4, s.radius_m * 1.9 * ((pa.scale + pb.scale) * 0.5));
        ctx.save();
        ctx.lineCap = "round";
        if (ghost) {
          ctx.strokeStyle = ghostColor;
          ctx.lineWidth = Math.max(2, pxW * 0.45);
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(pa.x, pa.y);
          ctx.lineTo(pb.x, pb.y);
          ctx.stroke();
        } else {
          // Dark outline
          ctx.strokeStyle = "#0a0f1c";
          ctx.lineWidth = pxW + 3;
          ctx.beginPath();
          ctx.moveTo(pa.x, pa.y);
          ctx.lineTo(pb.x, pb.y);
          ctx.stroke();
          // Metallic fill
          ctx.strokeStyle = s.color_hint || (s.role === "end_effector" ? "#22d3ee" : "#cbd5e1");
          ctx.lineWidth = pxW;
          ctx.beginPath();
          ctx.moveTo(pa.x, pa.y);
          ctx.lineTo(pb.x, pb.y);
          ctx.stroke();
          // Specular highlight
          ctx.strokeStyle = "rgba(255,255,255,0.25)";
          ctx.lineWidth = Math.max(1.5, pxW * 0.24);
          ctx.beginPath();
          ctx.moveTo(pa.x, pa.y - 1);
          ctx.lineTo(pb.x, pb.y - 1);
          ctx.stroke();
        }
        ctx.restore();
      }

      if (!ghost) {
        // Draw dark smart-servo joint pucks
        for (const [jname, pos] of Object.entries(fk.joint_positions || {})) {
          const p = this.project(pos);
          if (!p) continue;
          const r = Math.max(4, Math.min(11, p.scale * 0.015));
          ctx.save();
          ctx.fillStyle = "#111827";
          ctx.strokeStyle = this.state?.faults?.disabled_joints?.includes(jname) ? "#ef4444" : "#475569";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }
        // Foot / base plates
        for (const poly of (fk.foot_polygons_world || [])) {
          this.drawPolygon(poly, "rgba(71,85,105,0.72)", "#94a3b8", 1.3);
        }
        // TCP glow marker for manipulator arms
        if (fk.tcp_xyz && this.state?.robot?.morphology === "manipulator_arm") {
          const pt = this.project(fk.tcp_xyz);
          this.drawLine([fk.tcp_xyz[0], fk.tcp_xyz[1], 0.002], fk.tcp_xyz, "rgba(34,211,238,0.42)", 1, [3, 3]);
          if (pt) {
            ctx.save();
            ctx.strokeStyle = "#22d3ee";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = "#22d3ee";
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
        // Head glowing eyes for Alpha 1S
        if (this.state?.robot?.morphology === "bipedal_humanoid" && fk.link_positions?.head) {
          const hp = this.project(fk.link_positions.head);
          if (hp) {
            const ledOn = this.state?.telemetry?.leds_on !== false;
            const r = Math.max(9, hp.scale * 0.036);
            ctx.save();
            ctx.fillStyle = "#e2e8f0";
            ctx.strokeStyle = "#1e293b";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(hp.x, hp.y - r * 0.25, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = ledOn ? "#22d3ee" : "#334155";
            ctx.beginPath();
            ctx.arc(hp.x - r * 0.35, hp.y - r * 0.25, Math.max(2, r * 0.16), 0, Math.PI * 2);
            ctx.arc(hp.x + r * 0.35, hp.y - r * 0.25, Math.max(2, r * 0.16), 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
      }
    }

    drawBalanceOverlay(fk) {
      if (!this.state?.robot?.safety?.require_balance_check) return;
      const poly = (fk.support_polygon_xy || []).map((p) => [p[0], p[1], 0.002]);
      const ok = fk.is_balanced;
      if (poly.length >= 3) {
        this.drawPolygon(poly, ok ? "rgba(34,197,94,0.22)" : "rgba(239,68,68,0.28)", ok ? "#22c55e" : "#ef4444", 1.8);
      }
      if (fk.com_xyz) {
        const ground = [fk.com_xyz[0], fk.com_xyz[1], 0.002];
        this.drawLine(fk.com_xyz, ground, ok ? "#22c55e" : "#ef4444", 1.6, [4, 3]);
        const pg = this.project(ground);
        const pc = this.project(fk.com_xyz);
        if (pg) {
          this.ctx.fillStyle = ok ? "#22c55e" : "#ef4444";
          this.ctx.beginPath();
          this.ctx.arc(pg.x, pg.y, 4.5, 0, Math.PI * 2);
          this.ctx.fill();
        }
        if (pc) {
          this.ctx.fillStyle = ok ? "#4ade80" : "#f87171";
          this.ctx.strokeStyle = "#0f172a";
          this.ctx.lineWidth = 1.5;
          this.ctx.beginPath();
          this.ctx.arc(pc.x, pc.y, 6, 0, Math.PI * 2);
          this.ctx.fill();
          this.ctx.stroke();
        }
      }
    }

    _shortObjLabel(obj) {
      if (obj.shape === "sphere") {
        const m = String(obj.id || "").match(/^(green|blue|red|yellow)_ball_(\d+)$/i);
        if (m) return `${m[1][0].toUpperCase()}${m[2]}`;
        const raw = String(obj.label || obj.id || "").trim();
        return raw.length > 8 ? raw.slice(0, 8) : raw;
      }
      return obj.label || obj.id || "";
    }

    drawLabels() {
      const ctx = this.ctx;
      const items = this._pendingLabels || [];
      if (!items.length) return;
      ctx.save();
      ctx.font = "700 9.5px Consolas, monospace";
      const padX = 4;
      const h = 15;
      const badge = {
        cx: FPS_BADGE.left + FPS_BADGE.width * 0.5,
        cy: FPS_BADGE.top + FPS_BADGE.height * 0.5,
        w: FPS_BADGE.width,
        h: FPS_BADGE.height,
      };
      const badgeVisible = !this._fpsBadge.hidden;
      const boxes = items.map((it) => {
        const tw = ctx.measureText(it.text).width;
        const w = Math.ceil(tw + padX * 2 + (it.compact ? 2 : 4));
        return { ...it, w, h, cx: it.x, cy: it.y };
      });
      const overlaps = (a, b, gapX = 3, gapY = 2) => (
        Math.abs(a.cx - b.cx) < (a.w + b.w) * 0.5 + gapX &&
        Math.abs(a.cy - b.cy) < (a.h + b.h) * 0.5 + gapY
      );
      boxes.sort((a, b) => a.cy - b.cy || a.cx - b.cx);
      for (let iter = 0; iter < 14; iter++) {
        let moved = false;
        for (let i = 0; i < boxes.length; i++) {
          for (let j = i + 1; j < boxes.length; j++) {
            const a = boxes[i];
            const b = boxes[j];
            if (!overlaps(a, b)) continue;
            moved = true;
            const dx = b.cx - a.cx;
            const dy = b.cy - a.cy;
            const ox = (a.w + b.w) * 0.5 + 3 - Math.abs(dx);
            const oy = (a.h + b.h) * 0.5 + 2 - Math.abs(dy);
            if (oy <= ox) {
              const s = dy >= 0 ? 1 : -1;
              a.cy -= s * (oy * 0.52);
              b.cy += s * (oy * 0.52);
            } else {
              const s = dx >= 0 ? 1 : -1;
              a.cx -= s * (ox * 0.52);
              b.cx += s * (ox * 0.52);
            }
          }
        }
        for (const b of boxes) {
          const maxX = this.width - b.w * 0.5 - 4;
          const { cx, cy } = b;
          b.cx = Math.max(b.w * 0.5 + 4, Math.min(maxX, cx));
          b.cy = Math.max(b.h * 0.5 + 4, Math.min(this.height - b.h * 0.5 - 4, cy));
          if (badgeVisible && overlaps(b, badge)) {
            const right = FPS_BADGE.left + FPS_BADGE.width + b.w * 0.5 + 3;
            const below = FPS_BADGE.top + FPS_BADGE.height + b.h * 0.5 + 2;
            if (right <= maxX && right - b.cx < below - b.cy) b.cx = right;
            else b.cy = below;
          }
          if (cx !== b.cx || cy !== b.cy) moved = true;
        }
        if (!moved) break;
      }

      // Crowding against the canvas edge or FPS badge can stall pairwise relaxation.
      const placed = badgeVisible ? [badge] : [];
      for (const b of boxes) {
        if (placed.some((other) => overlaps(b, other, 0, 0))) {
          const xs = [b.cx], ys = [b.cy];
          for (const other of placed) {
            const dx = (b.w + other.w) * 0.5 + 3;
            const dy = (b.h + other.h) * 0.5 + 2;
            xs.push(other.cx - dx, other.cx + dx);
            ys.push(other.cy - dy, other.cy + dy);
          }

          const minX = b.w * 0.5 + 4, minY = b.h * 0.5 + 4;
          const candidate = { ...b };
          let best = Infinity;
          const { cx, cy } = b;
          for (const x of xs) {
            if (x < minX || x > this.width - minX) continue;
            for (const y of ys) {
              if (y < minY || y > this.height - minY) continue;
              const dx = x - cx, dy = y - cy;
              const distance = dx * dx + dy * dy;
              if (distance >= best) continue;
              candidate.cx = x;
              candidate.cy = y;
              if (placed.some((other) => overlaps(candidate, other, 0, 0))) continue;
              best = distance;
              b.cx = x;
              b.cy = y;
            }
          }
        }
        placed.push(b);
      }

      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(148,163,184,0.45)";
      ctx.beginPath();
      let hasLeaders = false;
      for (const b of boxes) {
        const dx = b.cx - b.x, dy = b.cy - b.y;
        if (dx * dx + dy * dy > 36) {
          ctx.moveTo(b.ax, b.ay);
          ctx.lineTo(b.cx, b.cy);
          hasLeaders = true;
        }
      }
      if (hasLeaders) ctx.stroke();

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const b of boxes) {
        const rx = b.cx - b.w * 0.5;
        const ry = b.cy - b.h * 0.5;
        ctx.fillStyle = "rgba(8,12,20,0.86)";
        ctx.strokeStyle = b.border || "rgba(148,163,184,0.4)";
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(rx, ry, b.w, b.h, 4) : ctx.rect(rx, ry, b.w, b.h);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = b.fg;
        ctx.fillText(b.text, b.cx, b.cy + 0.5);
      }
      ctx.restore();
    }

    render() {
      if (!this._canRender()) return false;
      this._camera = this._prepareCamera();
      const ctx = this.ctx;
      const dpr = this._dpr;
      const pixelWidth = Math.round(this.width * dpr);
      const pixelHeight = Math.round(this.height * dpr);
      if (this.canvas.width !== pixelWidth || this.canvas.height !== pixelHeight || this._appliedDpr !== dpr) {
        if (this.canvas.width !== pixelWidth) this.canvas.width = pixelWidth;
        if (this.canvas.height !== pixelHeight) this.canvas.height = pixelHeight;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        this._appliedDpr = dpr;
      }
      try {
        this._drawScene();
      } finally {
        this._camera = null;
      }
      this._recordFrame();
      return true;
    }

    _drawScene() {
      const ctx = this.ctx;
      ctx.clearRect(0, 0, this.width, this.height);
      this.drawGrid();
      this._pendingLabels = [];

      if (!this.state) return;
      const fk = this.state.fk;
      const morph = this.state.robot?.morphology;

      // Reachability ring for manipulator arms
      const maxReach = this.state.robot?.safety?.max_reach_m;
      if (morph === "manipulator_arm" && maxReach) {
        this.drawReachRing(maxReach, 0.069, 0.0);
      }

      // Rover LiDAR sweep ring
      if (morph === "differential_rover") {
        this.drawPolygon(LIDAR_RING, "rgba(34,211,238,0.06)", "rgba(34,211,238,0.45)", 1.2);
      }

      // Humanoid balance support polygon
      this.drawBalanceOverlay(fk);

      // Workspace tabletop objects (bins first, then solids sorted back-to-front)
      const objs = [...(this.state.workspace_objects || [])];
      objs.sort((a, b) => {
        const ba = a.shape === "bin" ? 0 : 1;
        const bb = b.shape === "bin" ? 0 : 1;
        if (ba !== bb) return ba - bb;
        return (this.project(b.position_xyz)?.z || 0) - (this.project(a.position_xyz)?.z || 0);
      });
      for (const obj of objs) {
        const lbl = this._shortObjLabel(obj);
        if (obj.shape === "sphere") {
          this.drawSphere(obj.position_xyz, (obj.size_m?.[0] || 0.03) * 0.5, obj.color, lbl, obj.held, obj.color);
        } else {
          const dist = Math.hypot(obj.position_xyz[0] - 0.069, obj.position_xyz[1], obj.position_xyz[2] - 0.116);
          const out = maxReach ? dist > maxReach : false;
          this.drawBox(obj.position_xyz, obj.size_m, obj.color, lbl, obj.shape === "bin", obj.held, out);
        }
      }

      // Ghost preview skeleton if active
      if (this.state.preview_fk) {
        const valid = this.state.last_validation?.valid !== false;
        this.drawSkeleton(this.state.preview_fk, true, valid ? "rgba(34,211,238,0.75)" : "rgba(239,68,68,0.85)");
      }

      // Active robot skeleton
      this.drawSkeleton(fk, false);

      // Final non-overlapping label pass
      this.drawLabels();
    }
  }

  window.SomaViewer3D = SomaViewer3D;
})();
