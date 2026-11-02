/**
 * Hybrid RAG Explorer - Client Interactivity
 */

document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements
  const tabPlaygroundBtn = document.getElementById("tab-playground-btn");
  const tabBenchmarksBtn = document.getElementById("tab-benchmarks-btn");
  const tabPlayground = document.getElementById("tab-playground");
  const tabBenchmarks = document.getElementById("tab-benchmarks");

  const queryInput = document.getElementById("query-input");
  const clearBtn = document.getElementById("clear-btn");
  const modeSelect = document.getElementById("mode-select");
  const weightSlider = document.getElementById("bm25-weight-slider");
  const weightDisplay = document.getElementById("weight-display");
  const weightSliderWrapper = document.getElementById("weight-slider-wrapper");
  const topKSelect = document.getElementById("top-k-select");
  const generateBtn = document.getElementById("generate-btn");
  const btnIcon = document.getElementById("btn-icon");
  const btnText = document.getElementById("btn-text");

  const answerContainer = document.getElementById("answer-container");
  const citationsIndexContainer = document.getElementById("citations-index-container");
  const citationChips = document.getElementById("citation-chips");
  const latencyPills = document.getElementById("latency-pills");

  const verdictBadge = document.getElementById("verdict-badge");
  const faithfulnessStat = document.getElementById("faithfulness-stat");
  const hallucinationStat = document.getElementById("hallucination-stat");
  const utilizationStat = document.getElementById("utilization-stat");
  const claimsList = document.getElementById("claims-list");

  const passagesContainer = document.getElementById("passages-container");
  const retrievedCount = document.getElementById("retrieved-count");

  // Tab Switching
  tabPlaygroundBtn.addEventListener("click", () => {
    tabPlayground.classList.remove("hidden");
    tabBenchmarks.classList.add("hidden");
    tabPlaygroundBtn.classList.add("bg-brand-600", "text-white");
    tabPlaygroundBtn.classList.remove("text-slate-400");
    tabBenchmarksBtn.classList.remove("bg-brand-600", "text-white");
    tabBenchmarksBtn.classList.add("text-slate-400");
  });

  tabBenchmarksBtn.addEventListener("click", () => {
    tabPlayground.classList.add("hidden");
    tabBenchmarks.classList.remove("hidden");
    tabBenchmarksBtn.classList.add("bg-brand-600", "text-white");
    tabBenchmarksBtn.classList.remove("text-slate-400");
    tabPlaygroundBtn.classList.remove("bg-brand-600", "text-white");
    tabPlaygroundBtn.classList.add("text-slate-400");
  });

  // Clear Button
  clearBtn.addEventListener("click", () => {
    queryInput.value = "";
    queryInput.focus();
  });

  // Slider change
  weightSlider.addEventListener("input", (e) => {
    const bm25W = parseFloat(e.target.value);
    const denseW = (1.0 - bm25W).toFixed(2);
    weightDisplay.textContent = `${bm25W.toFixed(2)} (BM25) / ${denseW} (Dense)`;
  });

  // Mode change
  modeSelect.addEventListener("change", (e) => {
    const isWeighted = e.target.value === "hybrid_weighted";
    weightSliderWrapper.style.opacity = isWeighted ? "1.0" : "0.35";
    weightSlider.disabled = !isWeighted;
  });

  // Sample Query Pills
  document.querySelectorAll(".sample-q-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      queryInput.value = btn.getAttribute("data-query");
      const mode = btn.getAttribute("data-mode");
      if (mode) modeSelect.value = mode;
      modeSelect.dispatchEvent(new Event("change"));
    });
  });

  // Helper: Format Answer with clickable citation pills
  function formatAnswerWithCitations(text) {
    if (!text) return "";
    return text.replace(/\[(\d+(?:,\s*\d+)*)\]/g, (match, group) => {
      const parts = group.split(",").map((s) => s.trim());
      return parts
        .map(
          (num) =>
            `<span class="citation-pill" data-index="${num}" title="Click to view Source [${num}]">[${num}]</span>`
        )
        .join(" ");
    });
  }

  // Handle Citation click -> scroll to card
  function attachCitationHandlers() {
    document.querySelectorAll(".citation-pill").forEach((pill) => {
      pill.addEventListener("click", (e) => {
        const idx = e.target.getAttribute("data-index");
        const targetCard = document.getElementById(`source-card-${idx}`);
        if (targetCard) {
          targetCard.scrollIntoView({ behavior: "smooth", block: "center" });
          targetCard.classList.add("highlighted");
          setTimeout(() => {
            targetCard.classList.remove("highlighted");
          }, 2000);
        }
      });
    });
  }

  // Submit Generation Request
  generateBtn.addEventListener("click", async () => {
    const query = queryInput.value.trim();
    if (!query) {
      alert("Please enter a query or select a preset diagnostic query.");
      return;
    }

    // Set Loading State
    generateBtn.disabled = true;
    btnIcon.className = "fa-solid fa-spinner fa-spin text-sm";
    btnText.textContent = "Synthesizing...";
    answerContainer.innerHTML = `
      <div class="flex items-center space-x-3 text-brand-400 py-6 animate-pulse">
        <i class="fa-solid fa-circle-notch fa-spin text-lg"></i>
        <span>Retrieving passages, generating cited answer, and evaluating groundedness...</span>
      </div>
    `;

    const bm25W = parseFloat(weightSlider.value);
    const denseW = parseFloat((1.0 - bm25W).toFixed(2));
    const topK = parseInt(topKSelect.value, 10);
    const mode = modeSelect.value;

    const payload = {
      query: query,
      mode: mode,
      top_k: topK,
      bm25_weight: bm25W,
      dense_weight: denseW,
      evaluate_faithfulness: true,
      temperature: 0.0,
    };

    try {
      const resp = await fetch("/api/v1/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: "Unknown error" }));
        throw new Error(err.detail || `Server returned ${resp.status}`);
      }

      const data = await resp.json();
      renderResults(data);
    } catch (err) {
      console.error(err);
      answerContainer.innerHTML = `
        <div class="p-4 bg-rose-950/60 border border-rose-800 rounded-xl text-rose-300 text-sm">
          <strong>Request failed:</strong> ${err.message}
        </div>
      `;
    } finally {
      generateBtn.disabled = false;
      btnIcon.className = "fa-solid fa-wand-magic-sparkles text-sm";
      btnText.textContent = "Retrieve & Answer";
    }
  });

  // Render All Results
  function renderResults(data) {
    // 1. Render Latency Pills
    if (data.latency_ms) {
      const lat = data.latency_ms;
      latencyPills.innerHTML = `
        <span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800" title="Retrieval">Ret: ${lat.retrieval_ms || 0}ms</span>
        <span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800" title="Generation">Gen: ${lat.generation_ms || 0}ms</span>
        <span class="px-2 py-0.5 rounded bg-slate-900 border border-brand-500/50 text-brand-300 font-bold" title="Total Roundtrip">Total: ${lat.total_ms || 0}ms</span>
      `;
    }

    // 2. Render Answer
    answerContainer.innerHTML = `
      <div class="text-slate-100 text-sm leading-relaxed whitespace-pre-line font-medium">
        ${formatAnswerWithCitations(data.answer)}
      </div>
    `;

    // 3. Render Citations Chips
    if (data.citations && data.citations.length > 0) {
      citationsIndexContainer.classList.remove("hidden");
      citationChips.innerHTML = data.citations
        .map(
          (c) => `
        <button class="citation-pill text-xs px-2.5 py-1" data-index="${c.index}">
          [${c.index}] Doc ${c.doc_id} ${c.title ? "— " + c.title.substring(0, 30) + "..." : ""}
        </button>
      `
        )
        .join("");
    } else {
      citationsIndexContainer.classList.add("hidden");
    }

    attachCitationHandlers();

    // 4. Render Faithfulness Radar
    if (data.evaluation) {
      const ev = data.evaluation;
      const faithPct = Math.round(ev.faithfulness_score * 100);
      const hallPct = Math.round(ev.hallucination_rate * 100);
      const utilPct = Math.round(ev.context_utilization * 100);

      faithfulnessStat.textContent = `${faithPct}%`;
      hallucinationStat.textContent = `${hallPct}%`;
      utilizationStat.textContent = `${utilPct}%`;

      if (ev.verdict === "FAITHFUL") {
        verdictBadge.className =
          "px-2.5 py-1 rounded-full text-xs font-bold uppercase tracking-wider bg-emerald-950 text-emerald-400 border border-emerald-800";
        verdictBadge.textContent = "Faithful (Grounded)";
        faithfulnessStat.className = "text-xl font-bold font-mono text-emerald-400 mt-1";
      } else if (ev.verdict === "PARTIALLY_FAITHFUL") {
        verdictBadge.className =
          "px-2.5 py-1 rounded-full text-xs font-bold uppercase tracking-wider bg-amber-950 text-amber-400 border border-amber-800";
        verdictBadge.textContent = "Partially Faithful";
        faithfulnessStat.className = "text-xl font-bold font-mono text-amber-400 mt-1";
      } else {
        verdictBadge.className =
          "px-2.5 py-1 rounded-full text-xs font-bold uppercase tracking-wider bg-rose-950 text-rose-400 border border-rose-800";
        verdictBadge.textContent = "Hallucinated";
        faithfulnessStat.className = "text-xl font-bold font-mono text-rose-400 mt-1";
      }

      // Render decomposed claims
      if (ev.claims && ev.claims.length > 0) {
        claimsList.innerHTML = ev.claims
          .map(
            (c) => `
          <div class="p-2.5 rounded-lg border ${
            c.supported
              ? "bg-emerald-950/30 border-emerald-900/60 text-slate-200"
              : "bg-rose-950/30 border-rose-900/60 text-slate-200"
          } text-xs">
            <div class="flex items-start justify-between gap-2">
              <span class="font-medium">${c.claim}</span>
              <span class="px-1.5 py-0.5 rounded text-[10px] font-bold shrink-0 ${
                c.supported ? "bg-emerald-800 text-emerald-100" : "bg-rose-800 text-rose-100"
              }">
                ${c.supported ? "SUPPORTED" : "UNSUPPORTED"}
              </span>
            </div>
            <div class="text-[11px] text-slate-400 mt-1 font-sans">${c.reasoning || ""}</div>
          </div>
        `
          )
          .join("");
      } else {
        claimsList.innerHTML = `<p class="text-xs text-slate-500">${ev.summary || "No discrete claims detected."}</p>`;
      }
    }

    // 5. Render Retrieved Passages
    if (data.sources && data.sources.length > 0) {
      retrievedCount.textContent = `${data.sources.length} passages retrieved`;
      passagesContainer.innerHTML = data.sources
        .map(
          (doc, i) => `
        <div id="source-card-${i + 1}" class="passage-card bg-slate-950 border border-slate-800 hover:border-slate-700 rounded-xl p-4 shadow-sm text-xs space-y-2">
          <div class="flex items-center justify-between border-b border-slate-900 pb-2">
            <div class="flex items-center space-x-2">
              <span class="w-5 h-5 rounded-full bg-brand-600/30 border border-brand-500 text-brand-300 flex items-center justify-center font-bold font-mono text-[11px]">
                ${i + 1}
              </span>
              <span class="font-mono text-slate-400">ID: ${doc.id}</span>
            </div>
            <div class="font-mono text-brand-400 font-semibold">
              Score: ${typeof doc.score === "number" ? doc.score.toFixed(4) : doc.score}
            </div>
          </div>
          ${doc.title ? `<div class="font-semibold text-slate-200">${doc.title}</div>` : ""}
          <p class="text-slate-400 leading-relaxed font-sans line-clamp-4 hover:line-clamp-none transition-all">
            ${doc.text}
          </p>
        </div>
      `
        )
        .join("");
    } else {
      retrievedCount.textContent = "0 retrieved";
      passagesContainer.innerHTML = `
        <div class="text-center py-8 text-slate-600 text-xs">No documents returned by retriever.</div>
      `;
    }
  }
});
