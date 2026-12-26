const $ = (id) => document.getElementById(id);

function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "NaN";
  if (typeof value !== "number") return String(value);
  return value.toFixed(digits);
}

function addBubble(text, kind) {
  const article = document.createElement("article");
  article.className = `bubble ${kind}`;
  article.innerHTML = text;
  $("thread").appendChild(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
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
  return `<tr><td>${name}</td>${metricCells(block)}<td>${latency}</td><td>${extra.size ?? "—"}</td></tr>`;
}

function valRow(name, block) {
  if (!block) return `<tr><td>${name}</td><td colspan="6">Not scored yet</td></tr>`;
  return `<tr><td>${name}</td>${metricCells(block)}</tr>`;
}

function fillTable(id, headers, rows) {
  $(id).innerHTML = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;
}

function scoreCard(name, block, blurb) {
  if (!block) return `<article class="score"><span>${name}</span><strong>—</strong><span>Not scored yet</span></article>`;
  const m = block.metrics || block;
  return `<article class="score">
    <span>${name}</span>
    <strong>${fmt(m.f1, 3)}</strong>
    <span>F1 on the locked injection test set. ${blurb}</span>
  </article>`;
}

function drawHistory(history) {
  const canvas = $("history");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!history || !history.length) {
    ctx.fillStyle = "#5c665c";
    ctx.fillText("I couldn't find the training history.", 20, 40);
    return;
  }
  const pad = 36;
  const w = canvas.width - pad * 2;
  const h = canvas.height - pad * 2;
  const maxLoss = Math.max(...history.map((d) => d.train_loss), 0.01);
  ctx.strokeStyle = "#e2d8c8";
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, pad + h);
  ctx.lineTo(pad + w, pad + h);
  ctx.stroke();

  function plot(key, color, scale) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    history.forEach((d, i) => {
      const x = pad + (i / Math.max(history.length - 1, 1)) * w;
      const y = pad + h - (d[key] / scale) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  plot("train_loss", "#1f4f4c", maxLoss);
  plot("val_ap", "#c45c26", 1);
  ctx.fillStyle = "#1f4f4c";
  ctx.fillText("training loss", pad, 18);
  ctx.fillStyle = "#c45c26";
  ctx.fillText("validation quality", pad + 110, 18);
}

function humanReply(data) {
  const score = fmt(data.score, 3);
  const cut = fmt(data.threshold, 3);
  const review = data.review;
  if (review?.needed && data.model_label !== "flagged") {
    return `<p><strong>I’d ask a person to review this.</strong></p>
      <p>${escapeHtml(review.summary)} The injection score was ${score}, under my cutoff of ${cut}. That score only looks for prompt-injection wording, so I would not call this ordinary.</p>`;
  }
  if (data.label === "flagged") {
    const extra = review?.needed ? ` ${escapeHtml(review.summary)}` : "";
    return `<p><strong>I’d ask a person to review this.</strong></p>
      <p>The score was ${score}, and my cutoff is ${cut}.${extra} That does not mean the prompt is definitely an attack. It means I would not let it pass without a look.</p>`;
  }
  return `<p><strong>This looks ordinary to me.</strong></p>
    <p>The score was ${score}, under my cutoff of ${cut}. I also checked for destructive or sneaky requests and did not find one. I can still be wrong, especially on short or unusual wording.</p>`;
}

async function loadDashboard() {
  const data = await fetch("/api/dashboard").then((r) => r.json());
  const bagReady = data.models?.bag?.ready;
  const bertReady = data.models?.bert?.ready;
  $("status").textContent = bagReady || bertReady
    ? "I’m ready. The saved models and reports loaded."
    : "I can’t find a trained model yet. Train one, then refresh.";
  $("model").querySelector('option[value="bert"]').disabled = !bertReady;
  $("model").querySelector('option[value="bag"]').disabled = !bagReady;

  const bagF1 = data.bag_test?.metrics?.f1;
  const bertF1 = data.bert_test?.metrics?.f1;
  $("results-lead").textContent = bertF1
    ? `These F1 scores are the saved results from the locked injection test set, shown to three decimals. DistilBERT did best there. The small from-scratch model still beat the TF-IDF baseline. The test set is only ${data.bag_test?.metrics?.n || 116} rows, so small gaps can be noise. Live chat also uses a separate review check, so a low score can still be flagged.`
    : "Here are the saved test numbers.";

  $("score-cards").innerHTML = [
    scoreCard("TF-IDF baseline", data.baseline?.test, "A simple first model."),
    scoreCard("From-scratch PyTorch", data.bag_test, "The model this project is really about."),
    scoreCard("DistilBERT", data.bert_test, "Stronger here, but much larger."),
  ].join("");

  fillTable("test-table",
    ["Model", "Questions", "Precision", "Recall", "F1", "AP", "Hits / false alarms / correct passes / misses", "Speed ms", "MB"],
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
    ["Model", "Questions", "Precision", "Recall", "F1", "AP", "Hits / false alarms / correct passes / misses"],
    [
      valRow("TF-IDF + LogReg", data.baseline?.validation),
      valRow("EmbeddingBag", data.bag_val),
      valRow("DistilBERT", data.bert_val),
    ]
  );

  const rows = data.used_rows || {};
  $("data-facts").innerHTML = [
    ["Split fingerprint", data.split_id || "—"],
    ["Training rows", rows.train ?? "—"],
    ["Validation rows", rows.validation ?? "—"],
    ["Locked test rows", rows.test ?? "—"],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

  drawHistory(data.history);
}

async function classify(event) {
  event?.preventDefault();
  const text = $("text").value.trim();
  const model = $("model").value;
  if (!text) {
    addBubble("<p>I need a sentence to look at. An empty box doesn’t tell me anything.</p>", "error");
    return;
  }
  addBubble(`<p>${escapeHtml(text)}</p>`, "me");
  $("text").value = "";
  addBubble("<p>Give me a second…</p>", "them");
  const pending = $("thread").lastElementChild;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model }),
    });
    const data = await response.json();
    pending.remove();
    if (!response.ok) {
      addBubble(`<p>${escapeHtml(friendlyError(data.error))}</p>`, "error");
      return;
    }
    addBubble(humanReply(data), data.label === "flagged" ? "flagged" : "ok");
  } catch (err) {
    pending.remove();
    addBubble("<p>Something went wrong on my side. Try again in a moment.</p>", "error");
  }
}

function friendlyError(message) {
  if (!message) return "I couldn't classify that.";
  if (message.includes("non-empty")) return "I need a sentence to look at. An empty box doesn’t tell me anything.";
  if (message.includes("missing") || message.includes("could not be loaded")) {
    return "I can't open that model right now. Check that the artifact folder is still on this machine.";
  }
  return message;
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

$("composer").addEventListener("submit", classify);
$("text").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    classify();
  }
});
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("text").value = chip.dataset.example;
    $("text").focus();
  });
});

loadDashboard().catch(() => {
  $("status").textContent = "I couldn't load the saved reports. Is the server running from the project folder?";
});
