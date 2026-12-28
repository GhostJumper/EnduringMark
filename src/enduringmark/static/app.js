const $ = (id) => document.getElementById(id);
const sliders = ["opacity", "size", "angle", "spacing", "trustmark", "pixelseal"];
const units = {
  opacity: (v) => `${Math.round(v * 100)}%`, size: (v) => `${(v * 100).toFixed(1)}%`, angle: (v) => `${v}°`,
  spacing: (v) => `${v}×`, trustmark: (v) => (+v ? `${v}×` : "off"), pixelseal: (v) => (+v ? `${v}×` : "off"),
};
let token = null, previewTimer = null, previewRun = 0;

async function api(path, fields, method = fields ? "POST" : "GET") {
  const options = { method };
  if (method !== "GET") options.headers = { "X-Watermark": "1" };
  if (fields) {
    options.body = new FormData();
    for (const [name, value] of Object.entries(fields)) options.body.append(name, value);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response;
}

function settings() {
  const mode = $("colorMode").value;
  return JSON.stringify({
    visible: {
      enabled: $("enabled").checked, text: $("text").value, opacity: +$("opacity").value, size: +$("size").value,
      angle: +$("angle").value, spacing: +$("spacing").value, color: mode === "custom" ? $("customColor").value : mode,
    },
    trustmark: +$("trustmark").value, pixelseal: +$("pixelseal").value, format: $("format").value,
  });
}

function cell(row, content, className) {
  const td = row.insertCell();
  if (className) td.className = className;
  td.append(content);
}

function line(parent, text, className) {
  const p = document.createElement("p");
  p.textContent = text;
  if (className) p.className = className;
  parent.append(p);
}

function showValues() {
  for (const id of sliders) document.querySelector(`label[for=${id}] output`).textContent = units[id]($(id).value);
  $("customColor").hidden = $("colorMode").value !== "custom";
}

async function updatePreview() {
  if (!token) return;
  const run = ++previewRun;
  try {
    const blob = await (await api("/api/preview", { token, settings: settings() })).blob();
    if (run !== previewRun) return;
    URL.revokeObjectURL($("preview").src);
    $("preview").src = URL.createObjectURL(blob);
    $("preview").hidden = false;
    $("previewHint").textContent = "Live preview of the visible text. Invisible marks are added when you save.";
  } catch (error) {
    if (run === previewRun) $("previewHint").textContent = error.message;
  }
}

$("settings").addEventListener("input", () => {
  showValues();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(updatePreview, 120);
});

$("files").addEventListener("change", async () => {
  const file = $("files").files[0];
  $("run").disabled = !file;
  token = null;
  $("preview").hidden = true;
  if (!file) return;
  $("previewHint").textContent = "Loading preview…";
  try {
    token = (await (await api("/api/preview-image", { file })).json()).token;
    updatePreview();
  } catch (error) {
    $("previewHint").textContent = error.message;
  }
});

$("settings").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = [...$("files").files];
  const names = $("recipient").value.split(";").map((n) => n.trim()).filter(Boolean);
  const recipients = names.length ? names : [""];
  const chosen = settings(), note = $("note").value, total = files.length * recipients.length;
  let done = 0, failed = 0;
  $("run").disabled = true;
  $("results").replaceChildren();
  $("resultsCard").hidden = false;
  $("progress").textContent = `Working on 1 of ${total}. The first run also loads the models.`;
  for (const file of files) {
    for (const recipient of recipients) {
      const row = $("results").insertRow();
      try {
        const result = await (await api("/api/protect", { file, settings: chosen, recipient, note })).json();
        const link = document.createElement("a");
        link.href = `/api/output/${encodeURIComponent(result.file)}`;
        link.textContent = result.file;
        link.title = `Saved in ${result.folder}`;
        cell(row, link);
        cell(row, recipient || "–");
        cell(row, result.id);
        cell(row, result.warnings.join(" ") || "Read back successfully", result.warnings.length ? "warn" : "ok");
      } catch (error) {
        failed++;
        cell(row, file.name); cell(row, recipient || "–"); cell(row, "–"); cell(row, error.message, "bad");
      }
      done++;
      $("progress").textContent = done < total ? `${done} of ${total} done` : `Finished: ${done - failed} saved, ${failed} failed.`;
    }
  }
  $("run").disabled = false;
});

$("suspect").addEventListener("change", async () => {
  const file = $("suspect").files[0], box = $("verdict");
  if (!file) return;
  box.hidden = false;
  box.textContent = "Checking…";
  try {
    const report = await (await api("/api/verify", { file })).json();
    box.replaceChildren();
    if (!report.found) {
      line(box, "No watermark found.", "warn");
      line(box, "This does not prove the image is not yours. Heavy edits can destroy the marks.", "hint");
      return;
    }
    line(box, `Watermark found: ${report.image_id}`, "ok");
    if (report.conflict) line(box, "The two invisible marks disagree. The image may combine several copies.", "warn");
    const r = report.record;
    line(box, r ? `Source: ${r.source_name}. Recipient: ${r.recipient || "none"}. Created: ${new Date(r.created_at).toLocaleString()}.`
      : "Signed with your key, but not in this database.");
    const how = (l) => (l.found ? (l.aligned ? "found using the stored reference" : "found") : "not found");
    line(box, `TrustMark: ${how(report.trustmark)}`);
    line(box, `PixelSeal: ${how(report.pixelseal)}${report.pixelseal.found ? ` (${Math.round(report.pixelseal.bit_accuracy * 100)}% of bits)` : ""}`);
    if (report.comparison.found) line(box, "Copy comparison: matches this copy");
    const v = report.visible;
    line(box, `Visible text: ${v.confirmed ? `confirmed, about ${Math.round(v.text_px)} px tall` : "not confirmed"}`);
    if (r) {
      const pair = document.createElement("div");
      pair.className = "pair";
      for (const [caption, src] of [["Checked image", URL.createObjectURL(file)], ["Your original", `/api/reference/${report.image_id}`]]) {
        const figure = document.createElement("div"), image = document.createElement("img");
        image.src = src;
        image.alt = caption;
        line(figure, caption, "hint");
        figure.append(image);
        pair.append(figure);
      }
      box.append(pair);
      line(box, "Compare both pictures: someone could copy a mark onto a different image.", "hint");
    }
  } catch (error) {
    box.replaceChildren();
    line(box, error.message, "bad");
  }
});

$("testFile").addEventListener("change", () => { $("runTest").disabled = !$("testFile").files.length; });
$("runTest").addEventListener("click", async () => {
  $("runTest").disabled = true;
  $("testCard").hidden = true;
  $("testStatus").textContent = "Testing edits…";
  try {
    const rows = await (await api("/api/test", { file: $("testFile").files[0], settings: settings() })).json();
    $("testRows").replaceChildren();
    const mark = (row, ok, text = "yes") => cell(row, ok ? text : "no", ok ? "ok" : "bad");
    for (const r of rows) {
      const row = $("testRows").insertRow();
      cell(row, r.attack);
      mark(row, r.confirmed);
      mark(row, r.trustmark, r.trustmark_direct ? "yes" : "with reference");
      mark(row, r.pixelseal, r.pixelseal_direct ? "yes" : "with reference");
      cell(row, r.comparison ? "matched" : "–");
      mark(row, r.visible, r.readable ? "yes" : "yes, but small");
    }
    $("testCard").hidden = false;
    $("testStatus").textContent = `ID confirmed after ${rows.filter((r) => r.confirmed).length} of ${rows.length} edits.`;
  } catch (error) {
    $("testStatus").textContent = error.message;
  }
  $("runTest").disabled = false;
});

async function deleteRecord(record, button) {
  const id = record.image_id;
  const copy = record.recipient ? `${record.source_name} for ${record.recipient}` : record.source_name;
  if (!window.confirm(`Permanently delete history entry ${id} (${copy})?\n\n` +
    "This removes the record and its reference image. PixelSeal will no longer match this copy. Your image files are kept.")) return;

  button.disabled = true;
  try {
    await api(`/api/records/${id}`, null, "DELETE");
  } catch (error) {
    button.disabled = false;
    $("recordStatus").className = "bad";
    $("recordStatus").textContent = `Could not delete ${id}: ${error.message}`;
    return;
  }
  await loadRecords(`Deleted entry ${id}.`);
}

let recordsRun = 0;
async function loadRecords(message = "") {
  const run = ++recordsRun;
  const body = $("recordRows"), status = $("recordStatus");
  body.replaceChildren();
  status.className = "hint";
  status.textContent = message || "Loading history…";
  let records;
  try {
    records = await (await api("/api/records")).json();
  } catch (error) {
    if (run !== recordsRun) return;
    status.className = "bad";
    status.textContent = `${message} Could not load history: ${error.message}`.trim();
    return;
  }
  if (run !== recordsRun) return;
  status.textContent = records.length ? message : `${message} No history entries.`.trim();
  for (const r of records) {
    const row = body.insertRow();
    for (const value of [r.image_id, new Date(r.created_at).toLocaleString(), r.source_name, r.recipient || "–", r.note || "–"]) cell(row, value);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "delete";
    button.textContent = "Delete";
    button.setAttribute("aria-label", `Delete entry ${r.image_id}`);
    button.addEventListener("click", () => deleteRecord(r, button));
    cell(row, button);
  }
}

const tabs = [...document.querySelectorAll("nav button")];
for (const tab of tabs) {
  tab.addEventListener("click", () => {
    for (const other of tabs) {
      other.setAttribute("aria-selected", other === tab);
      $(other.dataset.tab).hidden = other !== tab;
    }
    if (tab.dataset.tab === "records") loadRecords();
  });
}

(async () => {
  const d = await (await api("/api/defaults")).json();
  $("enabled").checked = d.visible.enabled;
  $("text").value = d.visible.text;
  $("colorMode").value = d.visible.color;
  for (const id of sliders) $(id).value = id in d ? d[id] : d.visible[id];
  $("format").value = d.format;
  showValues();
})();
