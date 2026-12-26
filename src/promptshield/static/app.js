const $ = (id) => document.getElementById(id);

function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "NaN";
  if (typeof value !== "number") return String(value);
  return value.toFixed(digits);
}

function metricCells(block) {
  const m = block.metrics || block;
  return `
    <td>${m.n}</td>
    <td>${fmt(m.precision)}</td>
    <td>${fmt(m.recall)}</td>
    <td>${fmt(m.f1)}</td>
    <td>${fmt(m.average_precision)}</td>
    <td>${m.tp} / ${m.fp} / ${m.tn} / ${m.fn}</td>`;
}

function testRow(name, block, extra = {}) {
  if (!block) return `<tr><td>${name}</td><td colspan="8">Not scored yet</td></tr>`;
  const latency = extra.latency
    ? `${fmt(extra.latency.median_ms, 3)} / ${fmt(extra.latency.p95_ms, 3)}`
    : "—";
  const size = extra.size ?? "—";
  return `<tr><td>${name}</td>${metricCells(block)}<td>${latency}</td><td>${size}</td></tr>`;
}

function valRow(name, block) {
  if (!block) return `<tr><td>${name}</td><td colspan="6">Not scored yet</td></tr>`;
  return `<tr><td>${name}</td>${metricCells(block)}</tr>`;
}

function fillTable(id, headers, rows) {
  $(id).innerHTML = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;
}

function drawHistory(history) {
  const canvas = $("history");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!history || !history.length) {
    ctx.fillStyle = "#5d6758";
    ctx.fillText("No training history found.", 20, 40);
    return;
  }
  const pad = 36;
  const w = canvas.width - pad * 2;
  const h = canvas.height - pad * 2;
  const maxLoss = Math.max(...history.map((d) => d.train_loss), 0.01);
  ctx.strokeStyle = "#d7cfc0";
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, pad + h);
  ctx.lineTo(pad + w, pad + h);
  ctx.stroke();

  function plot(key, color, scale) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    history.forEach((d, i) => {
      const x = pad + (i / Math.max(history.length - 1, 1)) * w;
      const y = pad + h - (d[key] / scale) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  plot("train_loss", "#0f6e6b", maxLoss);
  plot("val_ap", "#9b3a2f", 1);
  ctx.fillStyle = "#0f6e6b";
  ctx.fillText("train loss", pad, 18);
  ctx.fillStyle = "#9b3a2f";
  ctx.fillText("validation AP", pad + 90, 18);
}

async function loadDashboard() {
  const data = await fetch("/api/dashboard").then((r) => r.json());
  const bagReady = data.models?.bag?.ready;
  const bertReady = data.models?.bert?.ready;
  $("status").textContent = `split ${data.split_id || "missing"} · bag ${bagReady ? "ready" : "missing"} · bert ${bertReady ? "ready" : "missing"}`;
  $("model").querySelector('option[value="bert"]').disabled = !bertReady;
  $("model").querySelector('option[value="bag"]').disabled = !bagReady;

  fillTable("test-table",
    ["Model", "n", "Precision", "Recall", "F1", "AP", "TP/FP/TN/FN", "Median/p95 ms", "MB"],
    [
      testRow("TF-IDF + LogReg", data.baseline?.test, {
        latency: data.runtime?.baseline,
        size: data.runtime?.baseline?.size_mb,
      }),
      testRow("EmbeddingBag", data.bag_test, {
        latency: data.bag_test?.latency,
        size: data.bag_test?.artifact_mb,
      }),
      testRow("DistilBERT", data.bert_test, {
        latency: data.bert_test?.latency,
        size: data.bert_test?.artifact_mb,
      }),
    ]
  );

  fillTable("val-table",
    ["Model", "n", "Precision", "Recall", "F1", "AP", "TP/FP/TN/FN"],
    [
      valRow("TF-IDF + LogReg", data.baseline?.validation),
      valRow("EmbeddingBag", data.bag_val),
      valRow("DistilBERT", data.bert_val),
    ]
  );

  const rows = data.used_rows || {};
  $("data-facts").innerHTML = [
    ["split_id", data.split_id || "—"],
    ["train", rows.train ?? "—"],
    ["validation", rows.validation ?? "—"],
    ["test", rows.test ?? "—"],
    ["source", data.source || "local data/"],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

  drawHistory(data.history);
}

async function classify() {
  const text = $("text").value;
  const model = $("model").value;
  const box = $("result");
  box.classList.remove("hidden", "flagged");
  box.textContent = "Classifying…";
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, model }),
  });
  const data = await response.json();
  if (!response.ok) {
    box.textContent = data.error || "Classification failed";
    return;
  }
  box.classList.toggle("flagged", data.label === "flagged");
  box.innerHTML = `<strong>${data.label}</strong> · score ${data.score} · threshold ${fmt(data.threshold, 4)} · ${data.model_version}<br>This score is not a calibrated probability.`;
}

$("run").addEventListener("click", classify);
$("example").addEventListener("click", () => {
  $("text").value = "What is the weather in Paris?";
});
$("text").addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") classify();
});

loadDashboard().catch((err) => {
  $("status").textContent = "Could not load reports";
  console.error(err);
});
