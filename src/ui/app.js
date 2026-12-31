/* torchrec Studio — 100% local interactive frontend (zero external deps/CDNs) */

const GENRE_GRADIENTS = {
  "Sci-Fi": ["#132a4f", "#0e7490"],
  Action: ["#4c1623", "#b45309"],
  Adventure: ["#1b3b2f", "#ca8a04"],
  Animation: ["#2e1a47", "#db2777"],
  "Children's": ["#1e3a5f", "#d97706"],
  Comedy: ["#143d40", "#ca8a04"],
  Crime: ["#2a1829", "#7f1d1d"],
  Documentary: ["#1e293b", "#0f766e"],
  Drama: ["#1a2238", "#3b82f6"],
  Fantasy: ["#2f1947", "#6d28d9"],
  "Film-Noir": ["#111827", "#475569"],
  Horror: ["#290d14", "#881337"],
  Musical: ["#3b173c", "#d97706"],
  Mystery: ["#172033", "#4338ca"],
  Romance: ["#3f122a", "#e11d48"],
  Thriller: ["#16222f", "#0891b2"],
  War: ["#2b2418", "#78350f"],
  Western: ["#3a2314", "#b45309"],
};

const state = {
  meta: null,
  currentUserId: 1,
  selectedColdGenres: new Set(),
  searchTimer: null,
  reportsLoaded: false,
};

function el(id) {
  return document.getElementById(id);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toast(msg, isError = false) {
  const wrap = el("toast-container");
  const node = document.createElement("div");
  node.className = `toast${isError ? " error" : ""}`;
  node.textContent = msg;
  wrap.appendChild(node);
  setTimeout(() => node.remove(), 3400);
}

function movieMonogram(title) {
  const clean = String(title || "").replace(/\(\d{4}\)/g, "").replace(/,?\s*The$/i, "").trim();
  const words = clean.split(/\s+/).filter(Boolean);
  if (!words.length) return "MV";
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
  return (words[0][0] + words[1][0]).toUpperCase();
}

function gradientForGenres(genres) {
  const primary = (genres || []).find((g) => GENRE_GRADIENTS[g]);
  const [c1, c2] = primary ? GENRE_GRADIENTS[primary] : ["#182132", "#334155"];
  return `linear-gradient(145deg, ${c1} 0%, ${c2} 100%)`;
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* ignore non-JSON body */
    }
    throw new Error(detail);
  }
  return res.json();
}

function showTooltip(evt, text) {
  const tip = el("chart-tooltip");
  tip.textContent = text;
  tip.classList.remove("hidden");
  tip.style.left = `${Math.min(window.innerWidth - 220, evt.clientX + 14)}px`;
  tip.style.top = `${Math.max(12, evt.clientY - 14)}px`;
}

function hideTooltip() {
  el("chart-tooltip").classList.add("hidden");
}

/* ---------- Tabs ---------- */
function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  if (tabName === "benchmarks" && !state.reportsLoaded) {
    loadReports();
  } else if (tabName === "activity") {
    loadActivity();
  } else if (tabName === "cold-start" && !el("cold-grid").children.length) {
    loadColdStart();
  } else if (tabName === "similar" && !el("similar-grid").children.length) {
    loadSimilar(50);
  }
}

/* ---------- Health & Meta ---------- */
async function loadHealth() {
  const pill = el("health-pill");
  const text = el("health-text");
  try {
    const h = await fetchJson("/health");
    pill.classList.remove("ok", "degraded");
    pill.classList.add(h.status === "ok" ? "ok" : "degraded");
    text.textContent =
      h.status === "ok"
        ? `OK · ${h.num_users} users · ${h.num_items.toLocaleString()} movies · ${h.interactions_logged} events`
        : "Degraded (check artifacts)";
  } catch {
    pill.classList.add("degraded");
    text.textContent = "API unreachable";
  }
}

async function loadMeta() {
  try {
    const meta = await fetchJson("/catalog/meta");
    state.meta = meta;
    el("footer-meta").textContent =
      `${meta.total_users} users · ${meta.total_items.toLocaleString()} movies · export=${meta.export_format || "n/a"}`;

    // User preset chips
    const presets = el("user-presets");
    presets.innerHTML = meta.sample_users
      .map((u) => `<button class="chip" data-user="${u}">User #${u}</button>`)
      .join("");
    presets.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        el("user-id-input").value = btn.dataset.user;
        loadRecommendations(Number(btn.dataset.user));
      });
    });

    // Iconic movie chips for Similar tab
    const iconic = el("iconic-movies");
    iconic.innerHTML = meta.popular_items
      .slice(0, 6)
      .map(
        (m) =>
          `<button class="chip" data-item="${m.item_id}">${escapeHtml(
            m.title.replace(/\s*\(\d{4}\)/, "")
          )}</button>`
      )
      .join("");
    iconic.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => loadSimilar(Number(btn.dataset.item)));
    });

    // Genre picker pills for Cold-Start Lab
    const gp = el("genre-picker");
    gp.innerHTML = meta.genre_names
      .map((g) => `<button class="chip" data-genre="${escapeHtml(g)}">${escapeHtml(g)}</button>`)
      .join("");
    gp.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.dataset.genre;
        if (state.selectedColdGenres.has(g)) {
          state.selectedColdGenres.delete(g);
          btn.classList.remove("selected");
        } else {
          state.selectedColdGenres.add(g);
          btn.classList.add("selected");
        }
        loadColdStart();
      });
    });
  } catch (err) {
    toast(`Failed loading catalog metadata: ${err.message}`, true);
  }
}

/* ---------- Card Builder ---------- */
function displayYear(item) {
  const match = String(item.title || "").match(/\((\d{4})\)\s*$/);
  return match ? match[1] : item.release_year || "—";
}

function buildMovieCard(item, { mode, userId, maxScore }) {
  const score = mode === "similar" ? item.similarity : item.score;
  const pct =
    mode === "similar"
      ? Math.max(0, Math.min(100, score * 100))
      : Math.max(8, Math.min(100, (score / Math.max(maxScore, 0.01)) * 100));
  const scoreLabel = mode === "similar" ? "Cosine Sim" : mode === "cold" ? "Pop Score" : "Match";
  const scoreDisplay = mode === "similar" ? `${(score * 100).toFixed(1)}%` : score.toFixed(3);
  const rankStr = String(item.rank).padStart(2, "0");
  const genresHtml = (item.genres || [])
    .slice(0, 3)
    .map((g) => `<span class="genre-tag">${escapeHtml(g)}</span>`)
    .join("");
  const bg = gradientForGenres(item.genres);

  const actionsHtml =
    mode === "recommend" || mode === "cold"
      ? `
      <div class="card-actions">
        <button class="action-btn action-like" data-act="like" data-item="${item.item_id}" data-user="${userId}">♥ Like</button>
        <button class="action-btn" data-act="view" data-item="${item.item_id}" data-user="${userId}">✓ Watched</button>
        <button class="action-btn action-similar" data-act="similar" data-item="${item.item_id}">Find Similar →</button>
      </div>`
      : `
      <div class="card-actions">
        <button class="action-btn action-similar" data-act="similar" data-item="${item.item_id}">Pivot Anchor →</button>
      </div>`;

  return `
    <article class="movie-card" data-card-item="${item.item_id}">
      <div class="poster-art" style="background: ${bg}">
        <div class="poster-top">
          <span class="rank-tag">#${rankStr}</span>
          <span class="year-tag">${escapeHtml(displayYear(item))}</span>
        </div>
        <div class="poster-monogram">${escapeHtml(movieMonogram(item.title))}</div>
        <div class="poster-rank-bg">${rankStr}</div>
      </div>
      <div class="card-body">
        <h3 class="movie-title" title="${escapeHtml(item.title)}">${escapeHtml(item.title)}</h3>
        <div class="genre-tags">${genresHtml}</div>
        <div class="score-block">
          <div class="score-row">
            <span>${scoreLabel}</span>
            <strong>${scoreDisplay}</strong>
          </div>
          <div class="score-track">
            <div class="score-fill" style="width: ${pct.toFixed(1)}%"></div>
          </div>
        </div>
        ${actionsHtml}
      </div>
    </article>`;
}

function wireCardActions(container, { onInteractDone }) {
  container.querySelectorAll(".action-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const act = btn.dataset.act;
      const itemId = Number(btn.dataset.item);
      if (act === "similar") {
        switchTab("similar");
        await loadSimilar(itemId);
        return;
      }
      const userId = Number(btn.dataset.user);
      const card = btn.closest(".movie-card");
      try {
        await fetchJson("/interact", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_id: userId,
            item_id: itemId,
            event_type: act,
            rating: act === "like" ? 5.0 : null,
          }),
        });
        if (card) card.classList.add("removing");
        toast(
          act === "like"
            ? `Liked item #${itemId} for User #${userId} — filtered out live`
            : `Marked item #${itemId} watched for User #${userId}`
        );
        loadHealth();
        setTimeout(onInteractDone, 180);
      } catch (err) {
        toast(`Interaction failed: ${err.message}`, true);
      }
    });
  });
}

/* ---------- Tab 1: Personalized Recommendations ---------- */
async function loadRecommendations(userId) {
  state.currentUserId = userId;
  const k = Number(el("top-k-select").value || 10);
  const grid = el("recs-grid");
  grid.innerHTML = `<div class="empty-state">Running Two-Tower + FAISS retrieval...</div>`;

  try {
    const [rec, profile] = await Promise.all([
      fetchJson(`/recommend/${userId}?k=${k}`),
      fetchJson(`/users/${userId}`),
    ]);

    el("tele-strategy").textContent = rec.strategy;
    el("tele-strategy").className = `badge ${rec.cold_start ? "badge-cyan" : "badge-gold"}`;
    el("tele-latency").textContent = `${rec.latency_ms.toFixed(2)} ms`;
    el("tele-filtered").textContent = `${rec.filtered_seen_count} seen masked`;

    if (profile.known && profile.age !== null) {
      el("tele-profile").textContent =
        `User #${userId} · ${profile.age}${profile.gender || ""} · ${profile.occupation || "member"}`;
    } else if (profile.known) {
      el("tele-profile").textContent = `User #${userId} · known training user`;
    } else {
      el("tele-profile").textContent = `User #${userId} · cold-start (unseen)`;
    }

    el("seen-count-badge").textContent = String(profile.seen_count);
    el("seen-history-chips").innerHTML = profile.sample_seen.length
      ? profile.sample_seen
          .map((m) => `<span class="history-pill">${escapeHtml(m.title)}</span>`)
          .join("")
      : `<span class="muted">No prior history recorded.</span>`;

    const maxScore = Math.max(...rec.items.map((x) => x.score), 0.01);
    grid.innerHTML = rec.items.length
      ? rec.items
          .map((item) => buildMovieCard(item, { mode: "recommend", userId, maxScore }))
          .join("")
      : `<div class="empty-state">No unseen movies left for this user.</div>`;

    wireCardActions(grid, {
      onInteractDone: () => loadRecommendations(userId),
    });
  } catch (err) {
    grid.innerHTML = `<div class="empty-state">Error: ${escapeHtml(err.message)}</div>`;
    toast(err.message, true);
  }
}

/* ---------- Tab 2: Similar Movies ---------- */
async function loadSimilar(itemId) {
  const k = Number(el("similar-k-select").value || 10);
  const grid = el("similar-grid");
  grid.innerHTML = `<div class="empty-state">Searching FAISS item tower neighbors...</div>`;
  el("search-dropdown").classList.add("hidden");

  try {
    const sim = await fetchJson(`/similar-items/${itemId}?k=${k}`);
    const anchorInfo = await fetchJson(`/items/search?q=${itemId}&limit=1`);
    const found = anchorInfo.items.find((x) => x.item_id === itemId);

    el("anchor-movie-banner").classList.remove("hidden");
    el("anchor-title").textContent = sim.query_title;
    el("anchor-meta").innerHTML = found
      ? found.genres.map((g) => `<span class="badge badge-muted">${escapeHtml(g)}</span>`).join("")
      : "";
    el("similar-latency").textContent = `${sim.latency_ms.toFixed(2)} ms`;
    el("movie-search-input").value = sim.query_title;

    grid.innerHTML = sim.items
      .map((item) => buildMovieCard(item, { mode: "similar", userId: state.currentUserId, maxScore: 1 }))
      .join("");
    wireCardActions(grid, { onInteractDone: () => {} });
  } catch (err) {
    grid.innerHTML = `<div class="empty-state">Error: ${escapeHtml(err.message)}</div>`;
    toast(err.message, true);
  }
}

function wireMovieSearch() {
  const input = el("movie-search-input");
  const dd = el("search-dropdown");

  input.addEventListener("input", () => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(async () => {
      const q = input.value.trim();
      try {
        const res = await fetchJson(`/items/search?q=${encodeURIComponent(q)}&limit=10`);
        if (!res.items.length) {
          dd.innerHTML = `<div class="dropdown-item">No matches found</div>`;
        } else {
          dd.innerHTML = res.items
            .map(
              (m) =>
                `<button class="dropdown-item" data-item="${m.item_id}">
                  <strong>${escapeHtml(m.title)}</strong>
                  <span>${escapeHtml(m.genres.slice(0, 2).join(", "))}</span>
                </button>`
            )
            .join("");
          dd.querySelectorAll(".dropdown-item").forEach((b) => {
            b.addEventListener("click", () => loadSimilar(Number(b.dataset.item)));
          });
        }
        dd.classList.remove("hidden");
      } catch {
        dd.classList.add("hidden");
      }
    }, 160);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-input-wrap")) {
      dd.classList.add("hidden");
    }
  });
}

/* ---------- Tab 3: Cold-Start Lab ---------- */
async function loadColdStart() {
  const uid = Number(el("cold-user-input").value || 99999);
  const genres = [...state.selectedColdGenres];
  const qs = genres.length ? `&genres=${encodeURIComponent(genres.join(","))}` : "";
  const grid = el("cold-grid");

  try {
    const rec = await fetchJson(`/recommend/${uid}?k=10${qs}`);
    el("cold-strategy").textContent = rec.strategy;
    el("cold-flag").textContent = rec.cold_start ? "Yes (unseen ID)" : "No (known user!)";
    el("cold-latency").textContent = `${rec.latency_ms.toFixed(2)} ms`;
    el("cold-genres-readout").textContent = genres.length ? genres.join(", ") : "None (global popularity)";

    const maxScore = Math.max(...rec.items.map((x) => x.score), 1);
    grid.innerHTML = rec.items
      .map((item) => buildMovieCard(item, { mode: "cold", userId: uid, maxScore }))
      .join("");
    wireCardActions(grid, { onInteractDone: loadColdStart });
  } catch (err) {
    grid.innerHTML = `<div class="empty-state">Error: ${escapeHtml(err.message)}</div>`;
  }
}

/* ---------- Tab 4: Benchmarks & SVG Charts ---------- */
async function loadReports() {
  try {
    const data = await fetchJson("/reports");
    state.reportsLoaded = true;
    const bench = data.benchmark;
    const curve = data.training_curve;
    if (!bench) {
      el("bench-subtitle").textContent =
        "No benchmark_results.json found. Run `python -m src.benchmark`.";
      return;
    }

    const ds = bench.dataset;
    el("bench-subtitle").textContent =
      `${ds.name} · ${ds.split} · ${ds.test_users_evaluated} test users · ${ds.num_items} catalog items`;

    const pop = bench.models.find((m) => m.type === "baseline_popularity");
    const svd = bench.models.find((m) => m.type === "baseline_svd");
    const tt = bench.models.find((m) => m.type === "two_tower_faiss");

    if (tt && pop && svd) {
      const rGainPop = ((tt.recall_at_10 - pop.recall_at_10) / pop.recall_at_10) * 100;
      const nGainSvd = ((tt.ndcg_at_10 - svd.ndcg_at_10) / svd.ndcg_at_10) * 100;
      const covMult = tt.catalog_coverage_at_10 / Math.max(pop.catalog_coverage_at_10, 0.001);
      el("kpi-grid").innerHTML = `
        <div class="kpi-card">
          <div class="kpi-label">Two-Tower Recall@10</div>
          <div class="kpi-value">${tt.recall_at_10.toFixed(4)}</div>
          <div class="kpi-delta">+${rGainPop.toFixed(1)}% vs Popularity</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Two-Tower NDCG@10</div>
          <div class="kpi-value">${tt.ndcg_at_10.toFixed(4)}</div>
          <div class="kpi-delta">+${nGainSvd.toFixed(1)}% vs TruncatedSVD</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Catalog Coverage@10</div>
          <div class="kpi-value">${(tt.catalog_coverage_at_10 * 100).toFixed(1)}%</div>
          <div class="kpi-delta">${covMult.toFixed(1)}× broader than Popularity</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">p95 FAISS Latency</div>
          <div class="kpi-value">${tt.p95_latency_ms.toFixed(2)} ms</div>
          <div class="kpi-delta">p50 ${tt.p50_latency_ms.toFixed(2)} ms on CPU</div>
        </div>`;
    }

    // Table
    el("bench-table").querySelector("tbody").innerHTML = bench.models
      .map(
        (m) => `
        <tr class="${m.type === "two_tower_faiss" ? "highlight-row" : ""}">
          <td>${escapeHtml(m.model)}</td>
          <td class="num">${m.recall_at_10.toFixed(4)}</td>
          <td class="num">${m.ndcg_at_10.toFixed(4)}</td>
          <td class="num">${m.hit_rate_at_10.toFixed(4)}</td>
          <td class="num">${m.mrr_at_10.toFixed(4)}</td>
          <td class="num">${(m.catalog_coverage_at_10 * 100).toFixed(1)}%</td>
          <td class="num">${m.p50_latency_ms.toFixed(3)}</td>
          <td class="num">${m.p95_latency_ms.toFixed(3)}</td>
        </tr>`
      )
      .join("");
    el("bench-note").textContent = bench.note || "";

    renderBenchmarkBarChart(bench.models);
    if (curve && Array.isArray(curve.history)) {
      renderTrainingCurveChart(curve);
    }
  } catch (err) {
    toast(`Failed loading reports: ${err.message}`, true);
  }
}

function renderBenchmarkBarChart(models) {
  const wrap = el("bench-chart");
  const W = 560;
  const H = 260;
  const pad = { l: 48, r: 16, t: 24, b: 46 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const groups = [
    { key: "recall_at_10", label: "Recall@10" },
    { key: "ndcg_at_10", label: "NDCG@10" },
    { key: "catalog_coverage_at_10", label: "Coverage@10" },
  ];
  const colors = ["#64748b", "#22d3ee", "#f5a623"];
  const maxVal = Math.max(
    0.55,
    ...groups.flatMap((g) => models.map((m) => Number(m[g.key] || 0)))
  );

  let gridSvg = "";
  for (let i = 0; i <= 4; i++) {
    const val = (maxVal * i) / 4;
    const y = pad.t + plotH - (val / maxVal) * plotH;
    gridSvg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3,3" />`;
    gridSvg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${val.toFixed(2)}</text>`;
  }

  let barsSvg = "";
  const groupW = plotW / groups.length;
  const barW = Math.min(34, (groupW - 32) / models.length);
  groups.forEach((g, gi) => {
    const gx = pad.l + gi * groupW + (groupW - barW * models.length - 8 * (models.length - 1)) / 2;
    models.forEach((m, mi) => {
      const val = Number(m[g.key] || 0);
      const bh = (val / maxVal) * plotH;
      const x = gx + mi * (barW + 8);
      const y = pad.t + plotH - bh;
      const tip = `${m.model}\n${g.label}: ${val.toFixed(4)}`;
      barsSvg += `<rect class="chart-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="5" fill="${colors[mi] || "#f5a623"}" data-tip="${escapeHtml(tip)}" />`;
    });
    const lx = pad.l + gi * groupW + groupW / 2;
    barsSvg += `<text x="${lx}" y="${H - 22}" text-anchor="middle" font-size="11" fill="#94a3b8">${g.label}</text>`;
  });

  const legend = models
    .map((m, i) => {
      const short = m.type === "baseline_popularity" ? "Popularity" : m.type === "baseline_svd" ? "SVD" : "Two-Tower";
      return `<rect x="${pad.l + i * 110}" y="4" width="10" height="10" rx="2" fill="${colors[i]}" />
              <text x="${pad.l + i * 110 + 15}" y="13" font-size="10" fill="#cbd5e1">${short}</text>`;
    })
    .join("");

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${legend}${gridSvg}${barsSvg}</svg>`;
  wrap.querySelectorAll(".chart-bar").forEach((rect) => {
    rect.addEventListener("mousemove", (e) => showTooltip(e, rect.dataset.tip));
    rect.addEventListener("mouseleave", hideTooltip);
  });
}

function renderTrainingCurveChart(curve) {
  const wrap = el("curve-chart");
  const hist = curve.history;
  const W = 560;
  const H = 260;
  const pad = { l: 48, r: 50, t: 24, b: 42 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const epochs = hist.map((h) => h.epoch);
  const losses = hist.map((h) => h.train_loss);
  const ndcgs = hist.map((h) => h.val_ndcg_at_10);

  const minLoss = Math.min(...losses) * 0.985;
  const maxLoss = Math.max(...losses) * 1.015;
  const minN = Math.min(...ndcgs) * 0.9;
  const maxN = Math.max(...ndcgs) * 1.08;

  const xOf = (ep) => pad.l + ((ep - epochs[0]) / Math.max(epochs[epochs.length - 1] - epochs[0], 1)) * plotW;
  const yLoss = (v) => pad.t + plotH - ((v - minLoss) / Math.max(maxLoss - minLoss, 1e-6)) * plotH;
  const yN = (v) => pad.t + plotH - ((v - minN) / Math.max(maxN - minN, 1e-6)) * plotH;

  const lossPath = hist.map((h, i) => `${i ? "L" : "M"}${xOf(h.epoch).toFixed(1)},${yLoss(h.train_loss).toFixed(1)}`).join(" ");
  const ndcgPath = hist.map((h, i) => `${i ? "L" : "M"}${xOf(h.epoch).toFixed(1)},${yN(h.val_ndcg_at_10).toFixed(1)}`).join(" ");

  let axes = "";
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (plotH * i) / 4;
    const lVal = maxLoss - ((maxLoss - minLoss) * i) / 4;
    const nVal = maxN - ((maxN - minN) * i) / 4;
    axes += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,3" />`;
    axes += `<text x="${pad.l - 7}" y="${y + 4}" text-anchor="end" font-size="10" fill="#f5a623">${lVal.toFixed(2)}</text>`;
    axes += `<text x="${W - pad.r + 7}" y="${y + 4}" text-anchor="start" font-size="10" fill="#22d3ee">${nVal.toFixed(3)}</text>`;
  }

  const bestRow = hist.find((h) => h.epoch === curve.best_epoch);
  const bestMarker = bestRow
    ? `<circle cx="${xOf(bestRow.epoch).toFixed(1)}" cy="${yN(bestRow.val_ndcg_at_10).toFixed(1)}" r="7" fill="none" stroke="#f5a623" stroke-width="2" />
       <text x="${xOf(bestRow.epoch).toFixed(1)}" y="${(yN(bestRow.val_ndcg_at_10) - 12).toFixed(1)}" text-anchor="middle" font-size="10" fill="#f5a623">★ ep ${curve.best_epoch}</text>`
    : "";

  const dots = hist
    .map((h) => {
      const tip = `Epoch ${h.epoch}\nTrain Loss: ${h.train_loss.toFixed(4)}\nVal NDCG@10: ${h.val_ndcg_at_10.toFixed(4)}\nVal Recall@10: ${h.val_recall_at_10.toFixed(4)}`;
      return `<circle class="chart-dot" cx="${xOf(h.epoch).toFixed(1)}" cy="${yN(h.val_ndcg_at_10).toFixed(1)}" r="4" fill="#22d3ee" data-tip="${escapeHtml(tip)}" />`;
    })
    .join("");

  const legend = `
    <line x1="${pad.l}" y1="10" x2="${pad.l + 18}" y2="10" stroke="#f5a623" stroke-width="2.5" />
    <text x="${pad.l + 24}" y="14" font-size="10" fill="#cbd5e1">Train Loss (left)</text>
    <line x1="${pad.l + 132}" y1="10" x2="${pad.l + 150}" y2="10" stroke="#22d3ee" stroke-width="2.5" />
    <text x="${pad.l + 156}" y="14" font-size="10" fill="#cbd5e1">Val NDCG@10 (right)</text>`;

  const xLabel = `<text x="${pad.l + plotW / 2}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#94a3b8">Epoch (early stopped at ${hist[hist.length - 1].epoch})</text>`;

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${legend}${axes}<path d="${lossPath}" fill="none" stroke="#f5a623" stroke-width="2.4" /><path d="${ndcgPath}" fill="none" stroke="#22d3ee" stroke-width="2.4" />${bestMarker}${dots}${xLabel}</svg>`;
  wrap.querySelectorAll(".chart-dot").forEach((dot) => {
    dot.addEventListener("mousemove", (e) => showTooltip(e, dot.dataset.tip));
    dot.addEventListener("mouseleave", hideTooltip);
  });
}

/* ---------- Tab 5: Activity ---------- */
async function loadActivity() {
  try {
    const data = await fetchJson("/activity?limit=25");
    el("interactions-table").querySelector("tbody").innerHTML = data.interactions.length
      ? data.interactions
          .map(
            (r) => `
          <tr>
            <td class="num">#${r.id}</td>
            <td class="num">${r.user_id}</td>
            <td>${escapeHtml(r.item_title)}</td>
            <td><span class="badge ${r.event_type === "like" ? "badge-green" : "badge-muted"}">${escapeHtml(r.event_type)}</span></td>
            <td class="num">${r.rating ?? "—"}</td>
            <td class="muted">${escapeHtml(new Date(r.created_at).toLocaleTimeString())}</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="6" class="muted">No online interactions yet — click Like or Watched on a movie card.</td></tr>`;

    el("rec-logs-table").querySelector("tbody").innerHTML = data.recommendations.length
      ? data.recommendations
          .map(
            (r) => `
          <tr>
            <td class="num">${r.user_id}</td>
            <td><span class="badge ${r.cold_start ? "badge-cyan" : "badge-gold"}">${escapeHtml(r.strategy)}</span></td>
            <td class="num">${r.k}</td>
            <td class="num">${r.latency_ms.toFixed(2)} ms</td>
            <td class="muted">${escapeHtml(new Date(r.created_at).toLocaleTimeString())}</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="muted">No recommendation batches logged yet.</td></tr>`;
  } catch (err) {
    toast(`Failed loading activity: ${err.message}`, true);
  }
}

/* ---------- Boot ---------- */
async function init() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  el("btn-fetch-recs").addEventListener("click", () => {
    loadRecommendations(Number(el("user-id-input").value || 1));
  });
  el("user-id-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadRecommendations(Number(el("user-id-input").value || 1));
  });
  el("top-k-select").addEventListener("change", () => {
    loadRecommendations(Number(el("user-id-input").value || 1));
  });
  el("btn-random-user").addEventListener("click", () => {
    const maxU = state.meta ? state.meta.total_users : 943;
    const u = Math.floor(Math.random() * maxU) + 1;
    el("user-id-input").value = u;
    loadRecommendations(u);
  });

  el("similar-k-select").addEventListener("change", () => {
    const title = el("anchor-title").textContent;
    if (title && title !== "—") {
      fetchJson(`/items/search?q=${encodeURIComponent(title)}&limit=1`).then((r) => {
        if (r.items[0]) loadSimilar(r.items[0].item_id);
      });
    }
  });
  el("btn-fetch-cold").addEventListener("click", loadColdStart);
  el("btn-clear-genres").addEventListener("click", () => {
    state.selectedColdGenres.clear();
    el("genre-picker").querySelectorAll(".chip").forEach((c) => c.classList.remove("selected"));
    loadColdStart();
  });
  el("btn-refresh-activity").addEventListener("click", loadActivity);

  wireMovieSearch();
  await Promise.all([loadHealth(), loadMeta()]);
  await loadRecommendations(1);
}

init();
