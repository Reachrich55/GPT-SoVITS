"use strict";

// Count only focused, visible editing time. No background telemetry.
let clockRow = null,
  activeMs = 0,
  lastEvent = 0,
  lastTick = 0;
function tickReview() {
  const now = performance.now();
  if (
    clockRow &&
    selected === clockRow &&
    project &&
    !$("editor").hidden &&
    document.hasFocus() &&
    !document.hidden &&
    !document.querySelector("dialog[open]:not(#reviewDesk)") &&
    (now - lastEvent < 30000 || (playback && !playback.paused) || !$("deskAudio").paused)
  )
    activeMs += Math.min(now - lastTick, 1000);
  lastTick = now;
}
function activity() {
  tickReview();
  lastEvent = performance.now();
}
for (const event of ["pointerdown", "keydown", "wheel", "input", "focus"])
  window.addEventListener(event, activity, { passive: true });
setInterval(tickReview, 500);

function resetReview() {
  clockRow = null;
  $("riskFilter").value = "";
  $("sortRisk").setAttribute("aria-pressed", "false");
  $("sortRisk").textContent = "风险 ↕";
}
async function timedDecision(action, fields) {
  tickReview();
  const ms = Math.round(activeMs);
  await mutate(action, ms > 0 ? { ...fields, active_ms: ms } : fields);
  activeMs = 0;
  lastTick = performance.now();
}
$("feedback").onchange = () => {
  const label = $("feedback").value || null;
  run(async () => {
    try {
      await flush();
      await timedDecision("feedback", { label });
    } finally {
      $("feedback").value = row().feedback?.label || "";
    }
  });
};

function factorText(s) {
  return (
    s.risk.factors.map((f) => (labels[f.type] || f.type) + " +" + f.points).join(" · ") || "当前检查未触发计分项"
  );
}
function matchesRisk(s) {
  const f = s.feedback;
  switch ($("riskFilter").value) {
    case "high":
      return s.risk.alert;
    case "low":
      return !s.risk.alert;
    case "unrated":
      return !f;
    case "fp":
      return f?.alert && f.label === "clear";
    case "fn":
      return f && !f.alert && f.label === "issue";
    default:
      return true;
  }
}
$("riskFilter").oninput = () => listRows();
$("sortRisk").onclick = () => {
  const sort = $("sortRisk").getAttribute("aria-pressed") !== "true";
  $("sortRisk").setAttribute("aria-pressed", String(sort));
  $("sortRisk").textContent = sort ? "风险 ↓" : "风险 ↕";
  listRows();
  $("rows").closest(".table-wrap").scrollTop = 0;
};

function trackReview(id) {
  if (clockRow !== id) {
    clockRow = id;
    activeMs = 0;
    lastEvent = lastTick = performance.now();
  }
}
function renderReview(s) {
  trackReview(s.id);
  const risk = s.risk;
  if (s.ocr_confidence != null) $("original").textContent += " · OCR " + (100 * s.ocr_confidence).toFixed(1) + "%";
  $("riskTitle").textContent = `综合风险 ${risk.score} / 100 · ${risk.alert ? "优先复核" : "常规复核"}`;
  $("riskTitle").classList.toggle("urgent", risk.alert);
  const engines = { asr: "识别", forced: "对齐", speaker: "声纹", overlap: "串音", intermittent: "间歇噪声" };
  const missing = Object.keys(engines)
    .filter((k) => !risk.available.includes(k))
    .map((k) => engines[k]);
  $("factors").textContent =
    factorText(s) +
    "。同类取最高分，合计上限 100。" +
    (missing.length ? "缺少有效结果的项目有" + missing.join("、") + "。" : "") +
    "分数只决定复核优先级。";
  $("feedback").value = s.feedback?.label || "";
  $("feedbackNote").textContent = s.feedback
    ? `反馈时风险 ${s.feedback.score} 分，修改台词或切点需重新反馈。`
    : "反馈用于统计，与保留或排除分开记录。";
}
function percent(value) {
  return value == null ? "—" : (value * 100).toFixed(1) + "%";
}
function duration(ms) {
  if (ms == null) return "—";
  if (ms > 0 && ms < 100) return "< 0.1 秒";
  return ms >= 60000
    ? Math.floor(ms / 60000) + " 分 " + ((ms % 60000) / 1000).toFixed(1) + " 秒"
    : (ms / 1000).toFixed(1) + " 秒";
}
click("statistics", async () => {
  await flush();
  stop();
  const r = project.review_stats,
    m = r.matrix,
    d = r.decisions;
  const card = (name, value, description) =>
    `<div class="stat"><span>${name}</span><b>${value}</b><small>${description}</small></div>`;
  const causes = Object.entries(r.false_positive_factors)
    .map(([k, v]) => esc(labels[k] || k) + " × " + v)
    .join("　");
  details(
    "复核统计",
    `<div id="reviewStats">
    <p>全工程 ${r.count} 句 · 当前优先复核 ${r.priority} 句 · 阈值 ≥ ${r.threshold} 分</p>
    <div class="decision-bar">${["keep", "pending", "exclude"].map((k) => `<span class="${k}" style="width:${(100 * d[k]) / r.count}%"></span>`).join("")}</div>
    <p>保留 ${d.keep}　待复核 ${d.pending}　排除 ${d.exclude}</p>
    <div class="stats-grid">
      ${card("有效复核用时", duration(r.active_ms), "当前有计时记录 " + r.timed_current_segments + " 句")}
      ${card("平均每句", duration(r.mean_active_ms), "累计计时 " + r.timed_segments + " 句，含合并前")}
      ${card("误报率", percent(r.false_positive_rate), m.fp + " / " + (m.fp + m.tn) + " 条无问题")}
      ${card("漏报率", percent(r.miss_rate), m.fn + " / " + (m.tp + m.fn) + " 条有问题")}
    </div>
    <h3>独立反馈 · ${r.labels} / ${r.count} 句</h3>
    ${Object.keys(r.labels_by_version).some((v) => Number(v) !== r.version) ? '<p class="muted">包含旧版评分下的反馈，仍按记录时的阈值和分数计算。</p>' : ""}
    <table><thead><tr><th>反馈时分组</th><th>确有问题</th><th>无问题</th></tr></thead>
    <tbody><tr><td>优先复核</td><td>${m.tp}</td><td>${m.fp}</td></tr>
    <tr><td>常规复核</td><td>${m.fn}</td><td>${m.tn}</td></tr></tbody></table>
    <p>已反馈的优先项中，误报占 ${percent(r.false_discovery_rate)}。</p>
    ${causes ? "<p>误报的计分项可重合　" + causes + "</p>" : ""}
    <p class="muted">按每句最后一次有效反馈统计。未反馈的句子不进入分母，样本不足显示 —。请同时抽查常规句。</p>
    <p class="muted">用时按当前句停留估算，提交审核或反馈时保存。合并前的记录仍计入总用时和均值。后台、对话框、闲置超过 30 秒及未提交的停留不计。撤销会移除对应计时。</p>
    </div>`,
  );
});
