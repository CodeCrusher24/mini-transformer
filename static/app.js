/* ── Config ─────────────────────────────────────── */
const API = "http://localhost:5000/api";

/* ── Utility ────────────────────────────────────── */
const $  = id => document.getElementById(id);
const qs = sel => document.querySelector(sel);

/* ── Status Check ───────────────────────────────── */
async function checkStatus() {
  try {
    const res = await fetch(`${API}/status`);
    const data = await res.json();
    $("status-dot").className  = "dot dot--ready";
    $("status-text").textContent = "ready";
    $("vocab-count").textContent = `vocab: ${data.vocab_size}`;
  } catch {
    $("status-dot").className   = "dot dot--error";
    $("status-text").textContent = "offline — start the server";
  }
}

/* ── Tab Switching ──────────────────────────────── */
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("tab--active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("tab-content--active"));
    btn.classList.add("tab--active");
    $(`tab-${btn.dataset.tab}`).classList.add("tab-content--active");
  });
});

/* ── Temperature Sliders ────────────────────────── */
function bindSlider(sliderId, displayId) {
  const slider  = $(sliderId);
  const display = $(displayId);
  display.textContent = slider.value;
  slider.addEventListener("input", () => { display.textContent = slider.value; });
}
bindSlider("temp-slider",  "temp-val");
bindSlider("gen-temp",     "gen-temp-val");
bindSlider("steps-slider", "steps-val");
bindSlider("nwords-slider","nwords-val");

/* ── Predict ────────────────────────────────────── */
async function predict(textOverride) {
  const text = (textOverride ?? $("predict-input").value).trim();
  const temp = parseFloat($("temp-slider").value);
  if (!text) return;

  // Sync input box if called from word click
  if (textOverride !== undefined) $("predict-input").value = text;

  $("predict-results").hidden = true;
  $("predict-loader").hidden  = false;

  const nWords = parseInt($("nwords-slider")?.value ?? 1);
  try {
    const res  = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, top_k: 8, temperature: temp, n_words: nWords })
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderBars(data.predictions, data.input_tokens, text);
    renderSequence(data.predicted_sequence, text);
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    $("predict-loader").hidden = true;
  }
}

function renderBars(predictions, inputTokens, currentText) {
  const container = $("predict-bars");
  container.innerHTML = "";

  const maxP = predictions[0]?.probability || 1;

  predictions.forEach(({ word, probability }, i) => {
    const pct    = ((probability / maxP) * 100).toFixed(1);
    const probPct = (probability * 100).toFixed(1);
    const item = document.createElement("div");
    item.className = "bar-item bar-item--clickable";
    item.title = `Click to append "${word}" and predict again`;
    item.style.animationDelay = `${i * 40}ms`;
    item.innerHTML = `
      <span class="bar-word">${word}</span>
      <div class="bar-track">
        <div class="bar-fill" style="width:0%" data-target="${pct}%"></div>
      </div>
      <span class="bar-prob">${probPct}%</span>
      <span class="bar-append-hint">+ append</span>
    `;
    // Click: append word to input and re-predict
    item.addEventListener("click", () => {
      const newText = currentText.trimEnd() + " " + word;
      predict(newText);
    });
    container.appendChild(item);
  });

  // Show current sentence being built
  $("predict-context").textContent = `${inputTokens} token${inputTokens !== 1 ? "s" : ""} in`;

  // Update the "built sentence" display
  const builtEl = $("predict-built");
  if (builtEl) {
    builtEl.textContent = currentText;
    builtEl.parentElement.hidden = false;
  }

  $("predict-results").hidden = false;

  // Animate bars in
  requestAnimationFrame(() => {
    container.querySelectorAll(".bar-fill").forEach(el => {
      el.style.width = el.dataset.target;
    });
  });
}

function renderSequence(words, originalText) {
  const wrap = $("predict-sequence-wrap");
  if (!wrap) return;
  if (!words || words.length === 0) { wrap.hidden = true; return; }

  const container = $("predict-sequence-output");
  container.innerHTML = "";

  const origSpan = document.createElement("span");
  origSpan.className = "original";
  origSpan.textContent = originalText;
  container.appendChild(origSpan);

  words.forEach((word, i) => {
    container.appendChild(document.createTextNode(" "));
    const span = document.createElement("span");
    span.className = "generated-word";
    span.textContent = word;
    span.style.animationDelay = `${i * 80}ms`;
    span.style.opacity = "0";
    container.appendChild(span);
    setTimeout(() => { span.style.opacity = "1"; }, i * 80 + 50);
  });

  wrap.hidden = false;
}


async function generate() {
  const text  = $("gen-input").value.trim();
  const temp  = parseFloat($("gen-temp").value);
  const steps = parseInt($("steps-slider").value);
  if (!text) return;

  $("gen-results").hidden = true;
  $("gen-loader").hidden  = false;

  try {
    const res  = await fetch(`${API}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, steps, temperature: temp })
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderGenerated(text, data.generated_words);
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    $("gen-loader").hidden = true;
  }
}

function renderGenerated(original, words) {
  const container = $("gen-output");
  container.innerHTML = "";

  const origSpan = document.createElement("span");
  origSpan.className = "original";
  origSpan.textContent = original;
  container.appendChild(origSpan);

  words.forEach((word, i) => {
    container.appendChild(document.createTextNode(" "));
    const span = document.createElement("span");
    span.className = "generated-word";
    span.textContent = word;
    span.style.animationDelay = `${i * 80}ms`;
    span.style.opacity = "0";
    container.appendChild(span);
    setTimeout(() => { span.style.opacity = "1"; }, i * 80);
  });

  $("gen-results").hidden = false;
}

/* ── Quick Phrase Chips ─────────────────────────── */
document.querySelectorAll(".chip[data-text]").forEach(chip => {
  chip.addEventListener("click", () => {
    $("predict-input").value = chip.dataset.text;
    predict();
  });
});

document.querySelectorAll(".chip[data-gen]").forEach(chip => {
  chip.addEventListener("click", () => {
    $("gen-input").value = chip.dataset.gen;
    generate();
  });
});

/* ── Clear button ───────────────────────────────── */
const clearBtn = $("predict-clear");
if (clearBtn) {
  clearBtn.addEventListener("click", () => {
    $("predict-input").value = "";
    $("predict-results").hidden = true;
    const builtWrap = $("predict-built")?.parentElement;
    if (builtWrap) builtWrap.hidden = true;
    $("predict-input").focus();
  });
}

/* ── Button & Enter Key ─────────────────────────── */
$("predict-btn").addEventListener("click", () => predict());
$("predict-input").addEventListener("keydown", e => { if (e.key === "Enter") predict(); });

$("gen-btn").addEventListener("click", generate);
$("gen-input").addEventListener("keydown", e => { if (e.key === "Enter") generate(); });

/* ── Init ───────────────────────────────────────── */
checkStatus();
setInterval(checkStatus, 10000);