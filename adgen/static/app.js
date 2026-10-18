const $ = (s, el = document) => el.querySelector(s);

const state = {
  meta: null,
  campaign: null,     // the campaign shown on the board
  selected: 0,        // concept index in the editor
  format: "square",
  poll: null,
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `${res.status}`;
    try { msg = (await res.json()).detail || msg; } catch {}
    if (Array.isArray(msg)) msg = msg.map(m => m.msg).join("; ");
    throw new Error(String(msg));
  }
  return res.status === 204 ? null : res.json();
}
const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function flash(el, text, isError = false) {
  el.textContent = text;
  el.classList.toggle("err", isError);
  if (!isError) setTimeout(() => { if (el.textContent === text) el.textContent = ""; }, 2500);
}

// ── brand kit ──

async function loadBrand() {
  const b = await api("/api/brand");
  const f = $("#brand-form").elements;
  f.name.value = b.name;
  f.primary.value = b.primary;
  $("#primary-hex").textContent = b.primary.toUpperCase();
  const r = $(`#brand-form input[name=style][value=${b.style}]`);
  if (r) r.checked = true;
  showLogo(b.has_logo);
}

function showLogo(has) {
  const box = $("#logo-box");
  box.innerHTML = has ? `<img src="/api/brand/logo.png?t=${Date.now()}" alt="Brand logo">` : "<span>No logo</span>";
  $("#logo-remove").hidden = !has;
}

$("#brand-form").elements.primary.addEventListener("input", e => {
  $("#primary-hex").textContent = e.target.value.toUpperCase();
});

$("#brand-form").addEventListener("submit", async e => {
  e.preventDefault();
  // form.name and form.style are the form's own properties, so go through elements.
  const f = e.target.elements;
  try {
    await api("/api/brand", json("PUT", { name: f.name.value, primary: f.primary.value, style: f.style.value }));
    flash($("#brand-flash"), "Brand kit saved");
    refreshPreviews();
  } catch (err) { flash($("#brand-flash"), err.message, true); }
});

$("#logo-input").addEventListener("change", async e => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const b = await api("/api/brand/logo", { method: "PUT", body: fd });
    showLogo(b.has_logo);
    refreshPreviews();
  } catch (err) { flash($("#brand-flash"), err.message, true); }
  e.target.value = "";
});

$("#logo-remove").addEventListener("click", async () => {
  const b = await api("/api/brand/logo", { method: "DELETE" });
  showLogo(b.has_logo);
  refreshPreviews();
});

// ── new ad set ──

const drop = $("#drop");
const photoInput = drop.querySelector("input");
function previewPhoto(file) {
  const img = $("#drop-preview");
  img.src = URL.createObjectURL(file);
  img.hidden = false;
  $("#drop-text").textContent = file.name;
}
photoInput.addEventListener("change", () => photoInput.files[0] && previewPhoto(photoInput.files[0]));
["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(t => drop.addEventListener(t, () => drop.classList.remove("over")));
drop.addEventListener("drop", e => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) {
    photoInput.files = e.dataTransfer.files;
    previewPhoto(e.dataTransfer.files[0]);
  }
});

$("#new-form").addEventListener("submit", async e => {
  e.preventDefault();
  const btn = $("#make-btn");
  btn.disabled = true;
  try {
    const c = await api("/api/campaigns", { method: "POST", body: new FormData(e.target) });
    state.selected = 0;
    state.format = "square";
    showCampaign(c);
    loadHistory();
  } catch (err) {
    flash($("#new-flash"), err.message, true);
  } finally { btn.disabled = false; }
});

// ── history ──

async function loadHistory() {
  const list = await api("/api/campaigns");
  const ul = $("#history");
  if (!list.length) { ul.innerHTML = `<li class="none">None yet.</li>`; return; }
  ul.innerHTML = "";
  for (const c of list.slice(0, 12)) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    const when = new Date(c.created * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
    b.innerHTML = `<span></span><small>${when}</small>`;
    b.firstChild.textContent = c.product;
    b.setAttribute("aria-current", String(state.campaign?.id === c.id));
    b.addEventListener("click", async () => {
      state.selected = 0;
      showCampaign(await api(`/api/campaigns/${c.id}`));
      loadHistory();
    });
    li.append(b);
    ul.append(li);
  }
}

// ── board ──

function showCampaign(c) {
  state.campaign = c;
  $("#empty").hidden = true;
  renderStatus();
  renderConcepts();
  renderEditor();
  clearInterval(state.poll);
  const busy = c.status === "working" || c.status === "queued" ||
    c.concepts.some(k => !["none", "ready"].includes(k.export));
  if (busy) state.poll = setInterval(pollCampaign, 1500);
}

async function pollCampaign() {
  const prev = state.campaign;
  const c = await api(`/api/campaigns/${prev.id}`);
  const changed = JSON.stringify(c) !== JSON.stringify(prev);
  if (changed) {
    const previewsChanged = c.concepts.map(k => `${k.preview}${k.seed}`).join() !==
      prev.concepts.map(k => `${k.preview}${k.seed}`).join();
    state.campaign = c;
    renderStatus();
    if (previewsChanged || c.concepts.length !== prev.concepts.length) { renderConcepts(); renderEditor(); }
    else renderExport();
  }
  const busy = c.status === "working" || c.status === "queued" ||
    c.concepts.some(k => !["none", "ready"].includes(k.export));
  if (!busy) clearInterval(state.poll);
}

function renderStatus() {
  const c = state.campaign;
  const el = $("#status");
  el.className = "status";
  if (c.status === "error") { el.textContent = `Stopped: ${c.message}`; return; }
  if (c.status === "queued" || c.status === "working") {
    el.classList.add("busy");
    el.innerHTML = `<span class="dot"></span>`;
    el.append(c.message || "Waiting for the models");
    return;
  }
  el.textContent = `${c.product}${c.is_cutout ? "" : " (no clean cutout found, using the whole photo)"}`;
}

const pngUrl = (i, fmt) => `/api/campaigns/${state.campaign.id}/concepts/${i}/${fmt}.png?v=${Date.now()}`;

function renderConcepts() {
  const wrap = $("#concepts");
  wrap.innerHTML = "";
  state.campaign.concepts.forEach((k, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "concept";
    b.setAttribute("aria-pressed", String(i === state.selected));
    b.innerHTML = `<div class="thumb">${k.preview ? `<img alt="">` : `<span class="wait">Painting the scene…</span>`}</div>
      <div class="meta"><b></b><small></small></div>`;
    if (k.preview) $("img", b).src = pngUrl(i, "square");
    $("b", b).textContent = k.headline;
    $("small", b).textContent = k.angle;
    b.addEventListener("click", () => {
      state.selected = i;
      document.querySelectorAll(".concept").forEach((el, j) => el.setAttribute("aria-pressed", String(j === i)));
      renderEditor();
    });
    wrap.append(b);
  });
}

function renderEditor() {
  const c = state.campaign;
  const k = c.concepts[state.selected];
  const ed = $("#editor");
  if (!k) { ed.hidden = true; return; }
  ed.hidden = false;

  const tabs = $("#formats");
  tabs.innerHTML = "";
  for (const f of state.meta.formats) {
    const t = document.createElement("button");
    t.type = "button";
    t.setAttribute("role", "tab");
    t.setAttribute("aria-selected", String(f.key === state.format));
    t.innerHTML = `<span></span><small>${f.size[0]}×${f.size[1]}</small>`;
    t.firstChild.textContent = f.label;
    t.addEventListener("click", () => { state.format = f.key; renderEditor(); });
    tabs.append(t);
  }

  const f = $("#copy-form");
  f.headline.value = k.headline;
  f.subline.value = k.subline;
  f.cta.value = k.cta;
  $("#angle").textContent = k.angle || "concept";
  $("#scene-text").textContent = k.scene;
  renderProof();
  renderExport();
}

function renderProof() {
  const k = state.campaign.concepts[state.selected];
  const img = $("#proof-img");
  const frame = $("#proof-frame");
  const fmt = state.meta.formats.find(f => f.key === state.format);
  $("#proof-cap").textContent = `${fmt.label}, ${fmt.size[0]}×${fmt.size[1]} px`;
  if (!k.preview) { img.removeAttribute("src"); img.alt = "Scene still painting"; return; }
  frame.classList.add("loading");
  img.onload = () => frame.classList.remove("loading");
  img.alt = `Ad preview: ${k.headline}`;
  img.src = pngUrl(state.selected, state.format);
}

function renderExport() {
  const k = state.campaign.concepts[state.selected];
  if (!k) return;
  const btn = $("#export"), dl = $("#download"), note = $("#export-note");
  dl.hidden = k.export !== "ready";
  dl.href = `/api/campaigns/${state.campaign.id}/concepts/${state.selected}/ads.zip`;
  btn.disabled = !k.preview || !["none", "ready"].includes(k.export) || state.campaign.status === "working";
  const busy = !["none", "ready"].includes(k.export);
  btn.textContent = busy ? "Exporting…" : k.export === "ready" ? "Export again" : "Export all 6 sizes";
  note.textContent = busy ? `Now ${k.export}.` :
    k.export === "ready" ? "Six PNGs, one per format." :
    "Paints a tall and a wide version of the scene, then renders every format.";
  $("#reroll").disabled = !k.preview || state.campaign.status === "working";
}

function refreshPreviews() {
  if (!state.campaign) return;
  renderConcepts();
  renderEditor();
}

$("#copy-form").addEventListener("submit", async e => {
  e.preventDefault();
  const f = e.target;
  const c = await api(`/api/campaigns/${state.campaign.id}/concepts/${state.selected}`,
    json("PATCH", { headline: f.headline.value, subline: f.subline.value, cta: f.cta.value }));
  state.campaign = c;
  refreshPreviews();
});

$("#reroll").addEventListener("click", async () => {
  showCampaign(await api(`/api/campaigns/${state.campaign.id}/concepts/${state.selected}/reroll`, { method: "POST" }));
});

$("#export").addEventListener("click", async () => {
  showCampaign(await api(`/api/campaigns/${state.campaign.id}/concepts/${state.selected}/export`, { method: "POST" }));
});

// ── start ──

(async function init() {
  state.meta = await api("/api/meta");
  const engines = { mflux: "FLUX.2 [klein] 4B", diffusers: "FLUX.2 [klein] 4B", ollama: "Ollama image model", fake: "placeholder gradients" };
  $("#engine").innerHTML = `Copy by <b></b>, scenes by <b></b>, all on this computer.`;
  const [a, b] = $("#engine").querySelectorAll("b");
  a.textContent = state.meta.copy_model;
  b.textContent = engines[state.meta.image_backend] || state.meta.image_backend;
  $("#styles").innerHTML = state.meta.styles.map(s =>
    `<label><input type="radio" name="style" value="${s}"><span class="s-${s}">${s[0].toUpperCase() + s.slice(1)}</span></label>`).join("");
  await loadBrand();
  await loadHistory();
})();
