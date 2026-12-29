"use strict";

Object.assign(taskNames, {
  transcribe: "多语种识别",
  forced: "同语强制对齐",
  speaker: "目标声纹筛选",
  overlap: "重叠语音检测",
});
const analysisTitles = { forced: "强制对齐", speaker: "声纹", overlap: "串音" };
let analysisKind, capabilities;

function syncRecheck() {
  $("adaptiveVoice").disabled = !$("robustVoice").checked;
  $("enhancedVoice").disabled = $("adaptiveVoice").disabled || !$("adaptiveVoice").checked;
  $("slowVoice").disabled = $("enhancedVoice").disabled || !$("enhancedVoice").checked;
}
$("robustVoice").onchange = syncRecheck;
$("adaptiveVoice").onchange = syncRecheck;
$("enhancedVoice").onchange = syncRecheck;

function chooseAnalysis(kind) {
  analysisKind = kind;
  for (const button of document.querySelectorAll("[data-kind]")) {
    const id = button.dataset.kind;
    button.setAttribute("aria-pressed", String(id === kind));
    $(id + "Options").hidden = $(id + "Options").disabled = id !== kind;
  }
  const cap = capabilities[kind === "transcribe" ? "multilingual" : kind];
  $("runAnalysis").disabled = !cap.available;
  $("analysisStatus").textContent = cap.available
    ? "本机 CPU · 预览确认后写入工程，可撤销。"
    : "未运行 · " + cap.reason;
}

for (const button of document.querySelectorAll("[data-kind]"))
  button.onclick = () => chooseAnalysis(button.dataset.kind);
click("analyze", async () => {
  await flush();
  stop();
  capabilities = await api("capabilities");
  $("analysisForm").reset();
  // Keep the previous choice for reanalysis, including pre-T6 projects.
  const prior = project.segments.find((s) => s.speaker_info)?.speaker_info;
  if (prior) $("robustVoice").checked = prior.robust_enabled === true;
  if (prior) $("adaptiveVoice").checked = prior.adaptive_enabled === true;
  if (prior) $("enhancedVoice").checked = prior.enhanced_enabled === true;
  if (prior) $("slowVoice").checked = prior.slow_enabled === true;
  syncRecheck();
  $("mandarinVoice").textContent = "普通话合成校准 " + capabilities.speaker.mandarin_threshold.toFixed(2);
  $("defaultVoice").onclick = () => ($("similarity").value = capabilities.speaker.default_threshold);
  $("mandarinVoice").onclick = () => ($("similarity").value = capabilities.speaker.mandarin_threshold);
  $("analysisCount").textContent = "全工程 · " + project.segments.length + " 句";
  chooseAnalysis("transcribe");
  $("analysisDialog").showModal();
});
let enrollment;
window.addEventListener("pagehide", () => enrollment?.abort());
$("analysisDialog").onclose = () => {
  enrollment?.abort();
  $("references").value = "";
};
$("analysisForm").onsubmit = (event) => {
  event.preventDefault();
  run(async () => {
    const args = { kind: analysisKind };
    let handle;
    try {
      if (analysisKind === "forced") {
        args.original_language = $("originalLanguage").checked;
        args.trim = $("trimSilence").checked;
      }
      if (analysisKind === "speaker") {
        const files = Array.from($("references").files);
        if (files.length < 2 || files.length > 16) throw Error("请选择 2 至 16 条不同的参考音。");
        args.threshold = $("similarity").valueAsNumber;
        enrollment = new AbortController();
        const settings = {
          project: project.id,
          revision: project.revision,
          threshold: args.threshold,
          robust: $("robustVoice").checked,
          adaptive: $("robustVoice").checked && $("adaptiveVoice").checked,
          enhanced: !$("enhancedVoice").disabled && $("enhancedVoice").checked,
          slow: !$("slowVoice").disabled && $("slowVoice").checked,
          lengths: files.map((f) => f.size),
        };
        handle = await api("enroll", settings, new Blob(files), enrollment.signal);
        if (!$("analysisDialog").open) {
          await api("process_cancel", handle);
          return;
        }
      }
      await startProcessing(args, handle);
    } catch (error) {
      if (error.name !== "AbortError") throw error;
    } finally {
      enrollment = null;
    }
  });
};

function analysisChecks(checks) {
  const names = { done: "已运行", partial: "部分运行", failed: "有失败", not_run: "未运行" };
  return Object.entries(analysisTitles).map(([key, title]) => title + (names[checks[key]] || "未运行"));
}
function voiceClass(info) {
  return info?.status !== "ok" ? "unknown" : info.match ? "match" : "low";
}
function matchesVoice(info, filter) {
  if (!filter) return true;
  if (filter === "adjusted")
    return info?.status === "ok" && info.match && info.raw_match === false && info.robust_status === "adjusted";
  if (filter === "guarded")
    return info?.status === "ok" && !info.match && info.raw_match === true && info.robust_status === "guarded";
  if (filter === "slow") return info?.adaptive_profile === "slow" && matchesVoice(info, "adjusted");
  if (filter === "hint") return info?.status === "ok" && info.review_hint === true;
  // Older analyses lack the reference consistency checks.
  if (filter === "steady") return voiceClass(info) === "match" && info.review_hint === false;
  return voiceClass(info) === filter;
}
function metric(kind, info) {
  if (info?.status !== "ok") return info?.status === "failed" ? "失败" : "未运行";
  if (kind === "speaker") {
    const changed = matchesVoice(info, "adjusted");
    const guarded = matchesVoice(info, "guarded");
    const title = guarded ? "临界复核未通过" : changed ? "复算后达标" : info.match ? "达到阈值" : "低于阈值";
    const original = changed || guarded ? info.raw_score.toFixed(3) + " → " : "";
    return `${title} · ${original}${info.score.toFixed(3)} / ${info.threshold.toFixed(2)}${info.review_hint ? " · 需复听" : ""}`;
  }
  if (kind === "overlap")
    return `${(info.duration_samples / rate).toFixed(3)} 秒 · ${(info.ratio * 100).toFixed(2)}%${info.turn_hint ? " · 可能换人" : ""}`;
  return info.anchors.length + " 个原文锚点";
}
function intervals(info) {
  return info.intervals.map(([a, b]) => `<div>${clock(a)} – ${clock(b)}　[${esc(a)}, ${esc(b)})</div>`).join("");
}
function anchorList(points) {
  return (
    '<div class="anchors">' +
    points
      .map(
        ([text, frame]) => `<span title="采样点 ${esc(frame)}">${esc(text)} <small>${clock(frame)}</small></span>`,
      )
      .join("") +
    "</div>"
  );
}
function detail(kind, info) {
  if (!info) return "";
  let body = esc(info.reason);
  if (info.status === "ok") {
    if (kind === "forced") body += anchorList(info.anchors.map((a) => [a.piece, a.sample]));
    if (kind === "overlap") body += intervals(info);
    if (kind === "speaker") {
      body += " · " + info.reference_count + " 条参考音";
      if (info.robust_reason) {
        const mode = info.enhanced_enabled
          ? "自适应复算 · 噪声与临界复核"
          : info.adaptive_enabled
            ? "自适应复算"
            : "常规复算";
        body +=
          "<div>" +
          mode +
          (info.slow_enabled ? " · 减速补偿追加 " + info.slow_attempts + " 次" : "") +
          " · " +
          (info.robust_attempts || 0) +
          " 次额外推理 · " +
          esc(info.robust_reason) +
          "</div>";
      } else if (info.robust_enabled === false) body += "<div>未启用短句声纹复算</div>";
    }
  }
  return '<div class="muted">' + body + "</div>";
}
function analysisResult(kind, result) {
  const done = result.rows.filter((s) => s.status === "ok");
  $("applyProcess").textContent = kind === "forced" ? "应用对齐" : "记录检测";
  const note =
    kind === "forced"
      ? "将调整 " + result.rows.filter((s) => s.changed).length + " 句切点。"
      : "仅供复核，不改变角色或审核决定。";
  $("processMessage").textContent =
    `已完成 ${done.length} / ${result.rows.length} 句。${done.length ? note : "未更新工程，请核对下方原因。"}`;
  if (kind === "speaker" && done.length) {
    const stable = done.filter((s) => matchesVoice(s, "steady")).length;
    const hints = done.filter((s) => matchesVoice(s, "hint")).length;
    $("processMessage").textContent += ` 达标且无声纹提示 ${stable} 句，需复听 ${hints} 句。`;
    const adjusted = done.filter((s) => matchesVoice(s, "adjusted")).length;
    if (adjusted) $("processMessage").textContent += `其中 ${adjusted} 句复算后达标。`;
    const slow = done.filter((s) => matchesVoice(s, "slow")).length;
    if (slow) $("processMessage").textContent += ` 含减速补偿后达标 ${slow} 句。`;
    const guarded = done.filter((s) => matchesVoice(s, "guarded")).length;
    if (guarded) $("processMessage").textContent += ` ${guarded} 句临界复核未通过。`;
    if (done.some((s) => s.robust_enabled)) {
      const extra = done.reduce((n, s) => n + (s.robust_attempts || 0), 0);
      $("processMessage").textContent += ` 本次额外推理 ${extra} 次。`;
    }
  }
  $("previewRows").innerHTML = result.rows
    .map((s, i) => {
      const warn = s.status !== "ok" || s.match === false || s.review_hint || s.duration_samples > 0;
      const before = s.changed ? clock(s.before[0]) + " – " + clock(s.before[1]) + " → " : "";
      return `<article><div class="flex"><b>${two(i + 1)} · ${before}${clock(s.start)} – ${clock(s.end)}</b>
    <span class="badge ${warn ? "pending" : "keep"}">${esc(metric(kind, s))}</span></div>
    <div>${esc(s.text)}</div>${detail(kind, s)}</article>`;
    })
    .join("");
}
function renderAnalysis(s) {
  const holder = $("assessmentSummary");
  const kinds = Object.keys(analysisTitles).filter((k) => s[k + "_info"]);
  const asr = s.asr_info;
  const timings =
    asr?.token_starts?.length &&
    asr.tokens?.length === asr.token_starts.length &&
    asr.start === s.start &&
    asr.end === s.end &&
    (asr.language || "ZH") === s.language;
  holder.hidden = !kinds.length && !timings;
  holder.innerHTML = kinds
    .map((k) => {
      const info = s[k + "_info"];
      return `<details><summary>${analysisTitles[k]} · ${esc(metric(k, info))}</summary>${detail(k, info)}</details>`;
    })
    .join("");
  if (timings) {
    holder.innerHTML += `<details><summary>识别时间点 · ${asr.token_starts.length} 个${asr.chunk_count ? " · " + asr.chunk_count + " 块" : ""}</summary>${anchorList(asr.tokens.map((t, i) => [t, asr.token_starts[i]]))}</details>`;
  }
  $("wave").title =
    (s.overlap_info?.duration_samples ? "橙色区域表示疑似多人同时发声。" : "") +
    (s.forced_info?.anchors.length ? "浅色短线表示原文锚点。" : "");
}
