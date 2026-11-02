/**
 * Hybrid RAG Explorer - Client Interactivity
 */

document.addEventListener("DOMContentLoaded", () => {
  // Navigation Tabs
  const tabPlaygroundBtn = document.getElementById("tab-playground-btn");
  const tabUploadBtn = document.getElementById("tab-upload-btn");
  const tabBenchmarksBtn = document.getElementById("tab-benchmarks-btn");
  const tabPlayground = document.getElementById("tab-playground");
  const tabUpload = document.getElementById("tab-upload");
  const tabBenchmarks = document.getElementById("tab-benchmarks");
  const customDocsBadge = document.getElementById("custom-docs-badge");

  // Query & Controls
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

  // Scope Buttons
  let currentScope = "all";
  const scopeButtons = document.querySelectorAll(".scope-btn");

  // Answer & Evaluation Elements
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

  // Upload Tab Elements
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const docTitleInput = document.getElementById("doc-title-input");
  const docContentInput = document.getElementById("doc-content-input");
  const submitUploadBtn = document.getElementById("submit-upload-btn");
  const uploadBtnIcon = document.getElementById("upload-btn-icon");
  const uploadBtnText = document.getElementById("upload-btn-text");
  const uploadStatus = document.getElementById("upload-status");
  const customDocsList = document.getElementById("custom-docs-list");
  const clearCustomDocsBtn = document.getElementById("clear-custom-docs-btn");

  // --- Tab Navigation ---
  function setActiveTab(activeBtn, activeTab) {
    [tabPlayground, tabUpload, tabBenchmarks].forEach((t) => t.classList.add("hidden"));
    [tabPlaygroundBtn, tabUploadBtn, tabBenchmarksBtn].forEach((b) => {
      b.classList.remove("bg-brand-600", "text-white");
      b.classList.add("text-slate-400");
    });
    activeTab.classList.remove("hidden");
    activeBtn.classList.add("bg-brand-600", "text-white");
    activeBtn.classList.remove("text-slate-400");
  }

  tabPlaygroundBtn.addEventListener("click", () => setActiveTab(tabPlaygroundBtn, tabPlayground));
  tabUploadBtn.addEventListener("click", () => {
    setActiveTab(tabUploadBtn, tabUpload);
    fetchCustomDocuments();
  });
  tabBenchmarksBtn.addEventListener("click", () => setActiveTab(tabBenchmarksBtn, tabBenchmarks));

  // --- Search Scope Toggle ---
  scopeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      scopeButtons.forEach((b) => {
        b.className =
          "scope-btn px-2.5 py-1 rounded-md bg-slate-900 border border-slate-800 text-slate-400 hover:text-slate-200 font-medium transition-all";
      });
      btn.className =
        "scope-btn px-2.5 py-1 rounded-md bg-brand-600 text-white font-medium shadow-sm transition-all";
      currentScope = btn.getAttribute("data-scope");
    });
  });

  // --- Query Controls ---
  clearBtn.addEventListener("click", () => {
    queryInput.value = "";
    queryInput.focus();
  });

  weightSlider.addEventListener("input", (e) => {
    const bm25W = parseFloat(e.target.value);
    const denseW = (1.0 - bm25W).toFixed(2);
    weightDisplay.textContent = `${bm25W.toFixed(2)} (BM25) / ${denseW} (Dense)`;
  });

  modeSelect.addEventListener("change", (e) => {
    const isWeighted = e.target.value === "hybrid_weighted";
    weightSliderWrapper.style.opacity = isWeighted ? "1.0" : "0.35";
    weightSlider.disabled = !isWeighted;
  });

  document.querySelectorAll(".sample-q-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      queryInput.value = btn.getAttribute("data-query");
      const mode = btn.getAttribute("data-mode");
      if (mode) modeSelect.value = mode;
      modeSelect.dispatchEvent(new Event("change"));
    });
  });

  // --- Citation Helpers ---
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

  // --- Generate Answer Flow ---
  generateBtn.addEventListener("click", async () => {
    const query = queryInput.value.trim();
    if (!query) {
      alert("Please enter a query or select a preset diagnostic query.");
      return;
    }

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
      scope: currentScope,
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

  function renderResults(data) {
    if (data.latency_ms) {
      const lat = data.latency_ms;
      latencyPills.innerHTML = `
        <span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800">Ret: ${lat.retrieval_ms || 0}ms</span>
        <span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-800">Gen: ${lat.generation_ms || 0}ms</span>
        <span class="px-2 py-0.5 rounded bg-slate-900 border border-brand-500/50 text-brand-300 font-bold">Total: ${lat.total_ms || 0}ms</span>
      `;
    }

    answerContainer.innerHTML = `
      <div class="text-slate-100 text-sm leading-relaxed whitespace-pre-line font-medium">
        ${formatAnswerWithCitations(data.answer)}
      </div>
    `;

    if (data.citations && data.citations.length > 0) {
      citationsIndexContainer.classList.remove("hidden");
      citationChips.innerHTML = data.citations
        .map(
          (c) => `
        <button class="citation-pill text-xs px-2.5 py-1" data-index="${c.index}">
          [${c.index}] ${c.title ? c.title.substring(0, 35) + "..." : "Doc " + c.doc_id}
        </button>
      `
        )
        .join("");
    } else {
      citationsIndexContainer.classList.add("hidden");
    }

    attachCitationHandlers();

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

    if (data.sources && data.sources.length > 0) {
      retrievedCount.textContent = `${data.sources.length} passages retrieved`;
      passagesContainer.innerHTML = data.sources
        .map(
          (doc, i) => `
        <div id="source-card-${i + 1}" class="passage-card bg-slate-950 border ${
            doc.metadata && doc.metadata.is_custom ? "border-brand-500/60" : "border-slate-800"
          } hover:border-slate-700 rounded-xl p-4 shadow-sm text-xs space-y-2">
          <div class="flex items-center justify-between border-b border-slate-900 pb-2">
            <div class="flex items-center space-x-2">
              <span class="w-5 h-5 rounded-full bg-brand-600/30 border border-brand-500 text-brand-300 flex items-center justify-center font-bold font-mono text-[11px]">
                ${i + 1}
              </span>
              <span class="font-mono text-slate-400">ID: ${doc.id}</span>
              ${
                doc.metadata && doc.metadata.is_custom
                  ? '<span class="px-1.5 py-0.2 rounded text-[10px] bg-brand-500/20 text-brand-300 border border-brand-500/40 font-bold uppercase">Custom Doc</span>'
                  : ""
              }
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
        <div class="text-center py-8 text-slate-600 text-xs">No documents found matching this query in the selected scope.</div>
      `;
    }
  }

  // --- Document Upload Flow ---
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("border-brand-500", "bg-slate-900");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("border-brand-500", "bg-slate-900");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("border-brand-500", "bg-slate-900");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  });

  function handleFile(file) {
    if (!docTitleInput.value) {
      docTitleInput.value = file.name.replace(/\.[^/.]+$/, "");
    }
    const reader = new FileReader();
    reader.onload = (event) => {
      docContentInput.value = event.target.result;
      uploadStatus.textContent = `Loaded file: ${file.name} (${Math.round(file.size / 1024)} KB)`;
    };
    reader.readAsText(file);
  }

  submitUploadBtn.addEventListener("click", async () => {
    const title = docTitleInput.value.trim();
    const content = docContentInput.value.trim();

    if (!title || !content) {
      alert("Please provide both a document title and content.");
      return;
    }

    submitUploadBtn.disabled = true;
    uploadBtnIcon.className = "fa-solid fa-spinner fa-spin text-xs";
    uploadBtnText.textContent = "Chunking & Indexing...";

    try {
      const resp = await fetch("/api/v1/documents/custom", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, content }),
      });

      if (!resp.ok) {
        throw new Error(`Upload failed: ${resp.status}`);
      }

      const resData = await resp.json();
      uploadStatus.innerHTML = `<span class="text-emerald-400">✅ Successfully indexed "${resData.title}" into ${resData.chunks_count} passages!</span>`;
      docTitleInput.value = "";
      docContentInput.value = "";
      fetchCustomDocuments();
    } catch (err) {
      console.error(err);
      uploadStatus.innerHTML = `<span class="text-rose-400">❌ Error: ${err.message}</span>`;
    } finally {
      submitUploadBtn.disabled = false;
      uploadBtnIcon.className = "fa-solid fa-plus text-xs";
      uploadBtnText.textContent = "Ingest & Index Document";
    }
  });

  async function fetchCustomDocuments() {
    try {
      const resp = await fetch("/api/v1/documents/custom");
      if (!resp.ok) return;
      const docs = await resp.json();

      if (docs.length > 0) {
        customDocsBadge.classList.remove("hidden");
        customDocsBadge.textContent = docs.length;
        customDocsList.innerHTML = docs
          .map(
            (d) => `
          <div class="bg-slate-900/80 border border-slate-800 rounded-xl p-3.5 text-xs space-y-2">
            <div class="flex items-start justify-between gap-2">
              <div class="font-semibold text-slate-200 text-sm">${d.title}</div>
              <span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-brand-500/20 text-brand-300 border border-brand-500/40">
                ${d.chunks_count} chunks
              </span>
            </div>
            <div class="text-slate-400 line-clamp-2 font-mono text-[11px]">${d.preview}</div>
            <div class="flex items-center justify-between pt-1 border-t border-slate-800/60">
              <span class="text-[10px] text-slate-500">${d.created_at}</span>
              <button class="query-doc-btn text-brand-400 hover:text-brand-300 font-semibold text-[11px] flex items-center space-x-1" data-title="${d.title}">
                <span>Query this doc</span>
                <i class="fa-solid fa-arrow-right text-[9px]"></i>
              </button>
            </div>
          </div>
        `
          )
          .join("");

        document.querySelectorAll(".query-doc-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const title = btn.getAttribute("data-title");
            // Set scope to custom_only
            document.getElementById("scope-custom").click();
            // Switch to playground tab
            setActiveTab(tabPlaygroundBtn, tabPlayground);
            queryInput.placeholder = `Ask a question about "${title}"...`;
            queryInput.focus();
          });
        });
      } else {
        customDocsBadge.classList.add("hidden");
        customDocsList.innerHTML = `
          <div class="text-center py-12 text-slate-600 text-xs border border-dashed border-slate-800 rounded-xl">
            No custom documents ingested yet. Upload or paste one on the left to query against it.
          </div>
        `;
      }
    } catch (e) {
      console.warn("Could not fetch custom documents", e);
    }
  }

  clearCustomDocsBtn.addEventListener("click", async () => {
    if (!confirm("Are you sure you want to clear all custom uploaded documents?")) return;
    try {
      await fetch("/api/v1/documents/custom", { method: "DELETE" });
      fetchCustomDocuments();
    } catch (e) {
      console.error(e);
    }
  });

  // Initial fetch
  fetchCustomDocuments();
});
