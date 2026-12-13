const $ = (id) => document.getElementById(id);

const state = {
  env: null,
  datasets: [],
  policies: [],
  runs: [],
  skills: [],
  scripts: [],
  robots: null,
  envs: [],
  active: null,
  viewed: null,
  selectedSkill: "",
  skillsSignature: "",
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
    state.skills = data.skills || [];
    state.scripts = data.scripts || [];
    renderScripts();
    state.active = data.active;

    renderChips();
    renderDatasets();
    renderRuns();
    renderSkills();
    updateSetupCommands();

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

// ------------------------------------------------------------------ robot
function robotPayload() {
  const skill = state.skills.find((item) => item.id === state.selectedSkill);
  return {
    robot_type: $("robot-type").value,
    port: $("robot-port").value.trim(),
    robot_id: $("robot-id").value.trim(),
    cameras: $("robot-cameras").value.trim() || null,
    teleop_type: $("teleop-type").value,
    teleop_port: $("teleop-port").value.trim(),
    repo_id: $("record-name").value.trim(),
    task: $("record-task").value.trim(),
    record_episodes: Number($("record-episodes").value) || 5,
    episode_time_s: Number($("record-time").value) || 30,
    reset_time_s: Number($("record-reset").value) || 15,
    fps: Number($("cam-fps").value) || 30,
    policy_path: skill ? skill.path : "",
    duration: Number($("run-duration").value) || 60,
    device: $("device-select").value,
    env_type: $("env-type").value,
    eval_episodes: Number($("env-episodes").value) || 1,
  };
}

function setRobotHint(message) {
  $("robot-hint").textContent = message;
}

async function robotAction(path, label) {
  $("robot-hint").textContent = `${label}...`;
  $("run-hint").textContent = "The robot moves on its own. Keep the power switch within reach.";
  try {
    const data = await post(path, robotPayload());
    state.viewed = data.run.id;
  } catch (error) {
    setRobotHint(error.message);
    $("run-hint").textContent = error.message;
  }
}

async function loadRobots() {
  try {
    const data = await api("/api/robots");
    state.robots = data;
    const robotSelect = $("robot-type");
    const teleopSelect = $("teleop-type");
    robotSelect.innerHTML = data.robots
      .map((r) => `<option value="${esc(r.type)}">${esc(r.label)} — ${esc(r.type)}</option>`)
      .join("");

    const teleops = data.teleoperators.length ? data.teleoperators : ["so101_leader", "so100_leader", "koch_leader"];
    teleopSelect.innerHTML = teleops.map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join("");

    const preferred = data.robots.find((r) => r.type === "so101_follower") || data.robots[0];
    if (preferred && !robotSelect.dataset.touched) robotSelect.value = preferred.type;
    const applyTeleop = () => {
      const found = data.robots.find((r) => r.type === robotSelect.value);
      if (found && found.teleop && [...teleopSelect.options].some((o) => o.value === found.teleop)) {
        teleopSelect.value = found.teleop;
      }
    };
    if (!robotSelect.dataset.wired) {
      robotSelect.dataset.wired = "1";
      robotSelect.addEventListener("change", () => {
        robotSelect.dataset.touched = "1";
        applyTeleop();
      });
    }
    applyTeleop();

    const datalist = $("port-list");
    datalist.innerHTML = data.ports
      .map((p) => `<option value="${esc(p.device)}">${esc(p.description)}</option>`)
      .join("");
    $("port-pill").textContent = data.ports.length ? `${data.ports.length} port${data.ports.length === 1 ? "" : "s"}` : "no port found";
    if (data.ports.length && !$("robot-port").value) $("robot-port").value = data.ports[0].device;
    if (data.errors && data.errors.length) {
      setRobotHint(`Robot driver problem on this computer: ${data.errors[0]}`);
    }
  } catch (error) {
    setRobotHint(`Could not read the robot list: ${error.message}`);
  }
}

// ----------------------------------------------------------------- skills
function renderSkills() {
  const box = $("skill-list");
  const select = $("skill-run-select");
  const skills = state.skills || [];
  $("skills-count").textContent = `${skills.length} skill${skills.length === 1 ? "" : "s"}`;
  const signature = skills.map((skill) => `${skill.id}:${skill.name}:${skill.exists}`).join("|");
  if (signature === state.skillsSignature) {
    if (state.selectedSkill) select.value = state.selectedSkill;
    return;
  }
  state.skillsSignature = signature;

  if (!skills.length) {
    box.innerHTML = `<p class="hint">No skill yet. Train a policy and its checkpoint lands here.</p>`;
  } else {
    box.innerHTML = skills
      .map(
        (skill) => `
      <div class="item ${skill.id === state.selectedSkill ? "active" : ""}">
        <div>
          <div class="name">${esc(skill.name)}</div>
          <div class="sub">${esc(skill.policy || "")} · ${skill.steps || 0} steps · loss ${fmtNum(skill.loss)}</div>
          <div class="sub">${esc(skill.path)}${skill.exists ? "" : " (missing)"}</div>
        </div>
        <div class="skill-actions">
          <button data-skill-use="${esc(skill.id)}">Use</button>
          <button data-skill-rename="${esc(skill.id)}">Rename</button>
          <button data-skill-delete="${esc(skill.id)}">Delete</button>
        </div>
      </div>`
      )
      .join("");
  }

  const previous = state.selectedSkill;
  select.innerHTML = skills
    .map((skill) => `<option value="${esc(skill.id)}">${esc(skill.name)}</option>`)
    .join("");
  if (previous && skills.some((skill) => skill.id === previous)) select.value = previous;
  else if (skills.length) select.value = skills[0].id;

  if (!state.selectedSkill && skills.length) loadCode(skills[0].id);
}

async function loadCode(skillId) {
  const skill = state.skills.find((item) => item.id === skillId);
  state.selectedSkill = skillId;
  const dataset = (state.datasets || []).find((ds) => ds.repo_id === (skill && skill.repo_id));
  try {
    const data = await api(
      `/api/code?skill=${encodeURIComponent(skillId)}${dataset ? `&root=${encodeURIComponent(dataset.root)}` : ""}`
    );
    $("code-deploy").textContent = data.code.deploy;
    $("code-load").textContent = data.code.load;
    $("code-data").textContent = data.code.data;
    $("code-hint").textContent = skill ? `Skill: ${skill.name}` : "Select a skill.";
  } catch (error) {
    $("code-hint").textContent = `Could not build the code: ${error.message}`;
  }
}

$("skill-list").addEventListener("click", async (event) => {
  const use = event.target.dataset.skillUse;
  const rename = event.target.dataset.skillRename;
  const del = event.target.dataset.skillDelete;
  if (use) {
    $("skill-run-select").value = use;
    await loadCode(use);
    renderSkills();
    $("run-hint").textContent = "Skill selected. Fill the robot port, then run it.";
    return;
  }
  if (rename) {
    const skill = state.skills.find((item) => item.id === rename);
    const name = prompt("Skill name", skill ? skill.name : "");
    if (!name) return;
    try {
      await post("/api/skills/rename", { id: rename, name });
      await refresh();
    } catch (error) {
      $("run-hint").textContent = error.message;
    }
    return;
  }
  if (del) {
    if (!confirm("Remove this skill from the list? The files stay on disk.")) return;
    try {
      await post("/api/skills/delete", { id: del });
      state.selectedSkill = "";
      await refresh();
    } catch (error) {
      $("run-hint").textContent = error.message;
    }
  }
});

$("skill-run-select").addEventListener("change", (event) => loadCode(event.target.value));

$("calibrate").addEventListener("click", () => robotAction("/api/robot/calibrate", "Starting calibration"));
$("record").addEventListener("click", () => robotAction("/api/robot/record", "Starting recording"));
$("run-skill").addEventListener("click", () => robotAction("/api/robot/run", "Starting the skill"));

$("refresh").addEventListener("click", refresh);
$("dataset-select").addEventListener("change", (event) => {
  state.selectedDataset = event.target.value;
});
$("policy-select").addEventListener("change", updatePolicyNote);
window.addEventListener("resize", () => renderLive(state.active || null));

// ------------------------------------------------------------- environment
async function loadEnvs() {
  try {
    const data = await api("/api/envs");
    state.envs = data.environments || [];
    $("env-type").innerHTML = state.envs
      .map((env) => `<option value="${esc(env.type)}">${esc(env.label)} — ${esc(env.type)}</option>`)
      .join("");
    updateEnvNote();
    $("env-type").addEventListener("change", updateEnvNote);
  } catch (error) {
    $("env-note").textContent = `Could not read environments: ${error.message}`;
  }
}

function updateEnvNote() {
  const found = state.envs.find((env) => env.type === $("env-type").value);
  $("env-note").textContent = found ? found.note : "";
}

$("evaluate").addEventListener("click", () => robotAction("/api/eval", "Starting the test"));

// ------------------------------------------------------------------- setup
function updateSetupCommands() {
  const robot = $("robot-type").value || "so101_follower";
  const port = $("robot-port").value.trim() || "COM5";
  $("cmd-setup-motors").value = `lerobot-setup-motors --robot.type=${robot} --robot.port=${port}`;
  $("cmd-find-port").value = "lerobot-find-port";
}

$("ports-refresh").addEventListener("click", loadRobots);
$("robot-port").addEventListener("input", updateSetupCommands);
$("robot-type").addEventListener("change", updateSetupCommands);

$("teleoperate").addEventListener("click", () => robotAction("/api/robot/teleoperate", "Starting movement"));

document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    const input = $(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(input.value);
      button.textContent = "Copied";
      setTimeout(() => {
        button.textContent = "Copy";
      }, 1200);
    } catch {
      input.select();
    }
  });
});

// ----------------------------------------------------------------- scripts
function renderScripts() {
  const box = $("script-list");
  const scripts = state.scripts || [];
  $("scripts-count").textContent = `${scripts.length} script${scripts.length === 1 ? "" : "s"}`;
  box.innerHTML = scripts.length
    ? scripts
        .map(
          (script) => `
      <div class="item">
        <div>
          <div class="name">${esc(script.name)}.py</div>
          <div class="sub">${esc(script.path)}</div>
        </div>
        <span class="tag">${Math.max(1, Math.round(script.size / 1024))} KB</span>
      </div>`
        )
        .join("")
    : `<p class="hint">No saved script yet.</p>`;
}

$("script-run").addEventListener("click", async () => {
  const name = $("script-name").value.trim() || "script";
  const code = $("script-code").value;
  if (!code.trim()) {
    $("script-hint").textContent = "Write some Python code first.";
    return;
  }
  $("script-hint").textContent = "Running...";
  try {
    const data = await post("/api/scripts/run", { name, code });
    state.viewed = data.run.id;
    $("script-hint").textContent = `Saved scripts/${name}.py and started it.`;
  } catch (error) {
    $("script-hint").textContent = error.message;
  }
});

$("script-clear").addEventListener("click", () => {
  $("script-code").value = "";
});

// -------------------------------------------------------------------- i18n
const I18N = {
  en: {},
  hi: {
    subtitle: "Browser se robot policy train karo. Record, train, run.",
    sec_dataset: "1. Dataset",
    sec_train: "2. Training",
    sec_robot: "3. Robot",
    sec_setup: "4. USB connect",
    sec_env: "5. Environment",
    sec_script: "6. Code",
    sec_live: "Live run",
    sec_skills: "Skills (JRT memory)",
    sec_history: "History",
    refresh: "Refresh",
    copy: "Copy",
    stop: "Stop",
    demo_title: "Demo dataset banao (robot ki zaroorat nahi)",
    demo_hint: "Asli dataset likhta hai: 2D arm red dot ko target tak le jata hai.",
    demo_btn: "Demo dataset banao",
    hf_title: "Hugging Face se dataset download karo",
    hf_hint: "Dataset id daalo, jaise your-name/my-task.",
    hf_btn: "Download karo",
    train_btn: "Training shuru karo",
    train_hint: "Training ka log, config aur checkpoint run folder me jata hai.",
    calibrate_btn: "Robot calibrate karo",
    calibrate_hint: "Calibration arm ko middle position par le jata hai, phir haath se ghumana hota hai.",
    record_title: "Leader arm se demonstration record karo",
    record_btn: "Recording shuru karo",
    robot_hint: "Recording video aur joint data save karti hai. Naya run shuru karne se pehle purana roko.",
    run_title: "Train ki hui skill robot par chalao",
    run_btn: "Robot par chalao",
    run_hint: "Robot khud chalega. Power switch paas rakho.",
    setup_hint: "Arm ko USB me lagao. JRT port upar dikhata hai. Do setup step terminal me chalte hain, kyunki wo ek-ek motor plug karwate hain.",
    move_title: "Robot ko haath se chalao",
    move_hint: "Teleoperation: aap leader arm ghumao, follower copy karta hai. Rokne ke liye Stop dabao.",
    teleop_btn: "Movement shuru karo (teleoperate)",
    env_hint: "Asli arm par chalane se pehle skill ko simulation me test karo. Har environment ka apna package chahiye.",
    eval_btn: "Environment me skill test karo",
    script_hint: "Python likho, project me save karo, project environment se chalao. Output live log me aata hai.",
    script_btn: "Code chalao",
    script_safe: "Ye aapke computer par asli Python chalata hai. Sirf wahi code chalao jo aap samajhte ho.",
    no_run: "Abhi koi run nahi. Dataset record karo ya training shuru karo.",
    skills_hint: "Har finished training skill ban jati hai, policy folder ke saath. Dobara training ki zaroorat nahi.",
    code_title: "Chuni hui skill ka code",
  },
};

function currentLang() {
  return localStorage.getItem("jrt-lang") || "en";
}

const EN_TEXT = {};

function applyLang(lang) {
  localStorage.setItem("jrt-lang", lang);
  $("lang").value = lang;
  document.documentElement.lang = lang === "hi" ? "hi" : "en";
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.dataset.i18n;
    if (!(key in EN_TEXT)) EN_TEXT[key] = node.textContent;
    node.textContent = lang === "hi" && I18N.hi[key] ? I18N.hi[key] : EN_TEXT[key];
  });
  document.querySelectorAll("[data-copy]").forEach((button) => {
    button.textContent = "Copy";
  });
}

$("lang").addEventListener("change", (event) => applyLang(event.target.value));

// ------------------------------------------------------------------ boot
loadPolicies();
loadRobots();
loadEnvs();
refresh();
setTimeout(() => applyLang(currentLang()), 300);
setInterval(refresh, 1500);
