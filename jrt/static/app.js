const $ = (id) => document.getElementById(id);

const state = {
  env: null,
  datasets: [],
  policies: [],
  runs: [],
  active: null,
  viewed: null,
  selectedDataset: "",
  selectedPolicy: "",
  busy: false,
};

function esc(text) {
  return String(text ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

async function api(path, options) {
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function post(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

function fmtTime(seconds) {
  const s = Math.max(0, Math.round(seconds || 0));
  const m = Math.floor(s / 60);
  return m > 0 ? `${m}m ${s % 60}s` : `${s}s`;
}

function fmtNum(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "-";
  if (Math.abs(value) >= 1000) return value.toLocaleString();
  return Number(value).toFixed(4);
}

// ---------------------------------------------------------------- header
function renderChips() {
  const env = state.env;
  if (!env) return;
  const pkg = env.packages || {};
  const chips = [
    { text: `engine ${pkg.engine || "missing"}`, cls: pkg.engine ? "ok" : "bad" },
    { text: `torch ${pkg.torch || "missing"}`, cls: pkg.torch ? "ok" : "bad" },
    { text: `accelerate ${pkg.accelerate || "missing"}`, cls: pkg.accelerate ? "ok" : "bad" },
    {
      text: env.cuda ? `GPU: ${env.gpu}` : "CPU only",
      cls: env.cuda ? "ok" : "warn",
    },
  ];
  $("chips").innerHTML = chips
    .map((chip) => `<span class="chip ${chip.cls}">${esc(chip.text)}</span>`)
    .join("");

  $("device-pill").textContent = `device: ${env.device}`;
  $("device-select").value = env.cuda ? env.device : "cpu";
  const cudaOption = $("device-select").querySelector('option[value="cuda"]');
  if (cudaOption) cudaOption.disabled = !env.cuda;
}

// -------------------------------------------------------------- datasets
function datasetValue(ds) {
  return ds.root;
}

function renderDatasets() {
  const box = $("dataset-list");
  const select = $("dataset-select");
  const datasets = state.datasets || [];
  $("datasets-hint").textContent = datasets.length
    ? `${datasets.length} local dataset${datasets.length === 1 ? "" : "s"}. Dataset files live in the datasets folder.`
    : "No local dataset yet.";

  if (!datasets.length) {
    box.innerHTML = `<p class="hint">No local dataset found. Make a demo dataset below, or download one from Hugging Face.</p>`;
  } else {
    box.innerHTML = datasets
      .map(
        (ds) => `
      <div class="item">
        <div>
          <div class="name">${esc(ds.repo_id)}</div>
          <div class="sub">${ds.episodes} episodes · ${ds.frames} frames · ${ds.fps} fps · ${ds.size_mb} MB</div>
          <div class="sub">${esc((ds.features || []).slice(0, 5).join(", "))}</div>
        </div>
        <span class="tag">${ds.robot_type ? esc(ds.robot_type) : "local"}</span>
      </div>`
      )
      .join("");
  }

  const previous = state.selectedDataset || select.value;
  select.innerHTML = datasets
    .map((ds) => `<option value="${esc(datasetValue(ds))}">${esc(ds.repo_id)} (${ds.episodes} ep)</option>`)
    .join("");

  if (previous && datasets.some((ds) => datasetValue(ds) === previous)) {
    select.value = previous;
  }
  state.selectedDataset = select.value;
}

// -------------------------------------------------------------- policies
function renderPolicies() {
  const select = $("policy-select");
  if (!state.policies.length || select.options.length) {
    updatePolicyNote();
    return;
  }
  select.innerHTML = state.policies
    .map((p) => {
      const badge = p.cpu === "good" ? " · CPU friendly" : p.cpu === "slow" ? " · needs GPU" : "";
      return `<option value="${esc(p.type)}">${esc(p.label)} — ${esc(p.family)}${badge}</option>`;
    })
    .join("");
  updatePolicyNote();
}

function updatePolicyNote() {
  const select = $("policy-select");
  const found = state.policies.find((p) => p.type === select.value);
  $("policy-note").textContent = found ? `${found.family}. ${found.note}` : "";
}

// ------------------------------------------------------------------ runs
function renderRuns() {
  const box = $("run-list");
  const runs = state.runs || [];
  $("runs-count").textContent = `${runs.length} run${runs.length === 1 ? "" : "s"}`;
  if (!runs.length) {
    box.innerHTML = `<p class="hint">No runs yet.</p>`;
    return;
  }
  box.innerHTML = runs
    .map((run) => {
      const statusClass = ["failed", "stopped"].includes(run.status) ? "warn" : run.status === "done" ? "" : "active";
      return `
      <div class="item ${statusClass}">
        <div>
          <div class="name">${esc(run.title)}</div>
          <div class="sub">${esc(run.status)} · step ${run.step}${run.total_steps ? " / " + run.total_steps : ""} · ${fmtTime(run.duration)} · loss ${fmtNum(run.loss)}</div>
          <div class="sub">${esc(run.output_dir || "")}</div>
        </div>
        <span class="tag">${esc(run.kind)}</span>
      </div>`;
    })
    .join("");
}

// -------------------------------------------------------------- live run
function renderLive(run) {
  if (!run) {
    $("live-empty").hidden = false;
    $("live-content").hidden = true;
    $("stop").hidden = true;
    return;
  }
  $("live-empty").hidden = true;
  $("live-content").hidden = false;
  const running = run.status === "running" || run.status === "starting";
  $("stop").hidden = !running;
  $("stop").disabled = !running;

  $("live-status").textContent = run.status;
  $("live-status").style.color = run.status === "failed" ? "var(--bad)" : run.status === "done" ? "var(--good)" : "var(--text)";
  $("live-step").textContent = run.total_steps ? `${run.step} / ${run.total_steps}` : String(run.step);
  $("live-loss").textContent = fmtNum(run.loss);
  $("live-time").textContent = fmtTime(run.duration);

  const log = $("live-log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
  log.textContent = run.log || "";
  if (atBottom) log.scrollTop = log.scrollHeight;

  drawChart(run.metrics || []);
}

function drawChart(points) {
  const canvas = $("chart");
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 600;
  const height = 130;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  ctx.strokeStyle = "#1c2437";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (height / 4) * i;
    ctx.beginPath();
    ctx.moveTo(10, y);
    ctx.lineTo(width - 10, y);
    ctx.stroke();
  }

  if (points.length < 2) return;
  const losses = points.map((p) => p.loss);
  let min = Math.min(...losses);
  let max = Math.max(...losses);
  if (max - min < 1e-6) {
    max = min + 1e-6;
  }
  const pad = (max - min) * 0.1;
  min -= pad;
  max += pad;

  const x = (i) => 10 + (i / (points.length - 1)) * (width - 20);
  const y = (v) => height - 12 - ((v - min) / (max - min)) * (height - 24);

  ctx.beginPath();
  ctx.moveTo(x(0), height - 10);
  points.forEach((p, i) => ctx.lineTo(x(i), y(p.loss)));
  ctx.lineTo(x(points.length - 1), height - 10);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0, "rgba(91,140,255,0.35)");
  grad.addColorStop(1, "rgba(91,140,255,0.02)");
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  points.forEach((p, i) => (i === 0 ? ctx.moveTo(x(i), y(p.loss)) : ctx.lineTo(x(i), y(p.loss))));
  ctx.strokeStyle = "#6f9bff";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#8b98b1";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(max.toFixed(3), 12, 14);
  ctx.fillText(min.toFixed(3), 12, height - 4);
}

// ------------------------------------------------------------------ poll
async function refresh() {
  try {
    const data = await api("/api/state");
    state.env = data.env;
    state.datasets = data.datasets;
    state.runs = data.runs;
    state.active = data.active;

    renderChips();
    renderDatasets();
    renderRuns();

    if (!data.active && !state.viewed && data.runs.length) {
      state.viewed = data.runs[0].id;
    }
    let run = data.active;
    if (!run && state.viewed) {
      try {
        run = (await api(`/api/runs/${encodeURIComponent(state.viewed)}`)).run;
      } catch {
        run = null;
      }
    }
    if (run) state.viewed = run.id;
    renderLive(run);

    const demoRunning = (data.runs || []).some((r) => r.kind === "dataset" && r.status === "running");
    state.busy = Boolean(data.active);
    $("start").disabled = state.busy;
    $("start").textContent = state.busy ? "Run in progress..." : "Start training";
    $("demo-create").disabled = demoRunning;
  } catch (error) {
    $("train-hint").textContent = `Server error: ${error.message}`;
  }
}

async function loadPolicies() {
  try {
    const data = await api("/api/policies");
    state.policies = data.policies;
    renderPolicies();
  } catch (error) {
    $("policy-note").textContent = `Could not read policy list: ${error.message}`;
  }
}

// --------------------------------------------------------------- actions
$("start").addEventListener("click", async () => {
  const select = $("dataset-select");
  const root = select.value;
  const ds = state.datasets.find((item) => item.root === root);
  if (!ds) {
    $("train-hint").textContent = "Pick a dataset first.";
    return;
  }
  const steps = Number($("steps").value) || 200;
  const save = Math.min(Number($("save").value) || steps, steps);
  $("start").disabled = true;
  $("train-hint").textContent = "Starting training...";
  try {
    const data = await post("/api/train", {
      dataset: { repo_id: ds.repo_id, root: ds.root },
      policy: $("policy-select").value,
      device: $("device-select").value,
      steps,
      batch_size: Number($("batch").value) || 4,
      save_freq: save,
      name: $("run-name").value || undefined,
    });
    state.viewed = data.run.id;
    $("train-hint").textContent = `Started ${data.run.id}. Loss shows up after the first step.`;
    refresh();
  } catch (error) {
    $("train-hint").textContent = error.message;
  } finally {
    $("start").disabled = false;
  }
});

$("stop").addEventListener("click", async () => {
  if (!state.active) return;
  try {
    await post(`/api/runs/${encodeURIComponent(state.active.id)}/stop`, {});
    refresh();
  } catch (error) {
    $("train-hint").textContent = error.message;
  }
});

$("demo-create").addEventListener("click", async () => {
  const name = $("demo-name").value.trim() || "demo_reach";
  $("demo-create").disabled = true;
  $("datasets-hint").textContent = "Creating demo dataset...";
  try {
    const data = await post("/api/datasets/demo", {
      name,
      episodes: Number($("demo-episodes").value) || 8,
      frames: Number($("demo-frames").value) || 40,
    });
    state.viewed = data.run.id;
    $("datasets-hint").textContent = "Demo dataset job started. Watch the live log.";
  } catch (error) {
    $("datasets-hint").textContent = error.message;
  } finally {
    $("demo-create").disabled = false;
  }
});

$("hf-download").addEventListener("click", async () => {
  const repoId = $("hf-id").value.trim();
  if (!repoId) {
    $("datasets-hint").textContent = "Type a dataset id such as your-name/my-task.";
    return;
  }
  try {
    const data = await post("/api/datasets/inspect", { repo_id: repoId });
    state.viewed = data.run.id;
    $("datasets-hint").textContent = `Downloading ${repoId}...`;
  } catch (error) {
    $("datasets-hint").textContent = error.message;
  }
});

$("refresh").addEventListener("click", refresh);
$("dataset-select").addEventListener("change", (event) => {
  state.selectedDataset = event.target.value;
});
$("policy-select").addEventListener("change", updatePolicyNote);
window.addEventListener("resize", () => renderLive(state.active || null));

// ------------------------------------------------------------------ boot
loadPolicies();
refresh();
setInterval(refresh, 1500);
