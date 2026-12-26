(() => {
  const buttons = [...document.querySelectorAll("[data-drawer]")];
  let active;
  function select(next) {
    const previous = active;
    active = next === active ? null : next;
    if (previous?.dataset.drawer === "replay") {
      document.getElementById("trace-bar").dispatchEvent(new Event("replayclose"));
    }
    for (const button of buttons) {
      const open = button === active;
      button.setAttribute("aria-expanded", String(open));
      document.getElementById(button.getAttribute("aria-controls")).hidden = !open;
    }
    if (active) {
      const panel = document.getElementById(active.getAttribute("aria-controls"));
      if (active.dataset.drawer === "replay") panel.dispatchEvent(new Event("replayopen"));
      panel.querySelector(active.dataset.drawer === "agent" ? "#agent-input" : ".close-drawer").focus();
    } else previous?.focus();
  }
  const stage = document.querySelector(".canvas-wrap");
  new ResizeObserver(() => {
    document.querySelector(".workspace").style.setProperty("--view-height", stage.clientHeight + "px");
  }).observe(stage);
  buttons.forEach(button => button.addEventListener("click", () => select(button)));
  document.querySelectorAll(".close-drawer").forEach(button => button.addEventListener("click", () => select(null)));
  window.addEventListener("keydown", e => {
    if (e.key !== "Escape") return;
    if (!document.getElementById("import-modal").classList.contains("hidden")) {
      document.getElementById("btn-close-import").click();
    } else if (active) select(null);
  });
  const wrist = document.querySelector(".mj-pip");
  const show = document.getElementById("show-wrist");
  function toggleWrist() {
    wrist.hidden = !wrist.hidden;
    show.hidden = !wrist.hidden;
    (wrist.hidden ? show : wrist.querySelector("button")).focus();
  }
  show.addEventListener("click", toggleWrist);
  wrist.querySelector("button").addEventListener("click", toggleWrist);
})();
