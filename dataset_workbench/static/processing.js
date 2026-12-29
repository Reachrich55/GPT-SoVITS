"use strict";

const taskNames = { clean: "人声净化", align: "字幕对齐", draft: "分段与识别", retry: "单句识别" };
const inferenceLabels = { done: "已识别", not_run: "未运行", failed: "失败", empty: "识别为空" };
let job = null,
  comparisonURL;

let ocrCapability;
function cleanButton() {
  const cleaning = $("separation").checked || $("dereverb").checked || $("denoise").checked;
  $("create").textContent = $("subtitleIndex").value.includes(":")
    ? cleaning
      ? "预览 OCR 与净化"
      : "预览 OCR 字幕"
    : cleaning
      ? "预览净化效果"
      : "创建工程";
}
function configureOCR() {
  const mode = $("subtitleIndex").value;
  const bitmap = mode.startsWith("bitmap:");
  $("ocrSettings").disabled = $("ocrSettings").hidden = !mode.includes(":");
  $("sampleInterval").hidden = $("intervalMs").disabled = bitmap;
  $("ocrHint").textContent = ocrCapability?.available
    ? (bitmap ? "PGS 按图形事件识别，不抽帧。" : "默认识别底部 30%。短字幕可缩短抽帧间隔。") +
      " 坐标从左上角计算。"
    : ocrCapability?.reason || "正在检查 OCR 依赖…";
  cleanButton();
}
function ocrOptions() {
  if (!ocrCapability?.available) throw Error(ocrCapability?.reason || "OCR 未就绪，可改用文本字幕或无字幕路径。");
  const [kind, index] = $("subtitleIndex").value.split(":");
  return {
    kind,
    index: Number(index),
    interval_ms: kind === "bitmap" ? 200 : $("intervalMs").valueAsNumber,
    region: ["roiLeft", "roiTop", "roiRight", "roiBottom"].map((k) => $(k).valueAsNumber),
  };
}
$("separation").onchange = $("dereverb").onchange = $("denoise").onchange = cleanButton;
async function setupCleaning() {
  cleanButton();
  const keys = ["separation", "dereverb", "denoise"];
  ocrCapability = null;
  for (const key of keys) $(key).disabled = true;
  try {
    const caps = await api("capabilities");
    ocrCapability = caps.ocr;
    configureOCR();
    $("denoiseHint").textContent = caps.denoise.available
      ? "仅在有底噪时选用。降噪可能削弱尾音，请试听前后效果。"
      : caps.denoise.reason;
    for (const key of keys) $(key).disabled = !caps[key].available;
    $("cleanHint").textContent = ["不勾选即保留原声。", ...keys.slice(0, 2).map((k) => caps[k].reason)]
      .filter(Boolean)
      .join(" ");
  } catch {
    ocrCapability = { available: false, reason: "无法查询 OCR，仍可选择文本字幕。" };
    configureOCR();
    $("cleanHint").textContent = "无法查询可选依赖，仍可直接导入。";
  }
}

function renderProcessing(s) {
  $("align").hidden = !project.has_cues;
  $("draft").hidden = !project.can_draft;
  $("restore").hidden = s.source !== "subtitle" || !!s.split_from || !s.original_samples;
  const info = s.asr_info;
  $("candidate").hidden = !info && !s.alignment && !s.boundary_locked;
  $("candidate").textContent = [
    s.boundary_locked ? "已保护手工切点" : s.alignment?.reason,
    info ? "识别文 · " + (s.asr || info.reason || inferenceLabels[info.status]) : "",
  ]
    .filter(Boolean)
    .join("　");
  $("retry").textContent = info ? "重试本句" : "识别本句";
  $("retry").disabled = !lang[s.language];
  $("retry").title =
    s.language === "ZH" && s.end - s.start <= 60 * rate && !info?.model?.includes("sense-voice")
      ? "当前切点内的普通话 · Paraformer"
      : "按当前语种识别 · SenseVoiceSmall";
  $("adopt").hidden =
    !s.asr ||
    s.asr === s.text ||
    s.language !== (info?.language || "ZH") ||
    info?.start !== s.start ||
    info?.end !== s.end;
  const c = project.checks;
  const { audio, subtitle, offset_ms } = project.source;
  const origin = subtitle
    ? (subtitle.kind === "embedded" ? "内封 #" + subtitle.index : subtitle.name) +
      " · 导入偏移 " +
      offset_ms +
      " ms"
    : c.silence_split === "done"
      ? "静音分段"
      : "无字幕";
  $("info").textContent =
    clock(total()) + " · 32 kHz 单声道 · " + total() + " 帧 · 音轨 #" + audio.index + " · " + origin;
  const warnings = project.warnings.filter(
    (w) => project.can_draft || (!w.startsWith("未导入字幕。") && !w.startsWith("无可用字幕，未运行 ASR")),
  );
  $("warnings").hidden = !warnings.length;
  $("warnings").textContent = warnings.join("　");
  const ran = project.segments.filter(
    (x) => x.asr_info?.inferred && !x.flags.some((f) => f.type === "asr_stale"),
  ).length;
  const details = [
    "规则质检已运行",
    c.intermittent === "done"
      ? "已查间歇噪声"
      : c.intermittent === "partial"
        ? "部分句子已查间歇噪声"
        : "间歇噪声未检查",
    c.separation === "done" ? "已分离人声" : "未分离人声",
    c.dereverb === "done" ? "已去混响" : "未去混响",
    c.denoise === "done" ? "已深度降噪" : "未深度降噪",
    c.ocr === "done" ? "已识别画面字幕" : "",
    c.silence_split === "done" ? "已按静音分段" : "",
    ran ? "识别已运行 " + ran + " 句" : c.asr === "failed" ? "识别失败或为空" : "当前切点识别未运行",
    ...analysisChecks(c),
  ];
  $("checks").textContent = details.filter(Boolean).join(" · ");
}

async function configure(kind) {
  await flush();
  stop();
  const align = kind === "align";
  $("optionsForm").reset();
  $("optionsTitle").textContent = taskNames[kind];
  $("alignSettings").hidden = $("alignSettings").disabled = !align;
  $("draftSettings").hidden = $("draftSettings").disabled = align;
  if (align) {
    const last = project.segments.find((s) => s.alignment)?.alignment;
    if (last) {
      $("shift").value = last.offset_ms;
      $("windowMs").value = last.window_ms;
      $("threshold").value = last.threshold_db;
    }
  } else {
    const caps = await api("capabilities");
    const zh = row().language === "ZH";
    const asr = zh ? caps.asr : caps.multilingual;
    $("engineLabel").textContent =
      "同时识别" + lang[row().language] + " · " + (zh ? "Paraformer" : "SenseVoiceSmall");
    $("recognize").checked = asr.available;
    $("recognize").disabled = !$("recognize").checked;
    $("asrHint").textContent = asr.available
      ? "本机 CPU 离线推理。取消勾选可仅做静音分段。"
      : asr.reason + "。可仅分段并手工录入。";
  }
  $("optionsForm").onsubmit = (e) => {
    e.preventDefault();
    run(async () => {
      const params = align
        ? { offset_ms: +$("shift").value, window_ms: +$("windowMs").value }
        : {
            min_silence_ms: +$("silenceMs").value,
            max_seconds: +$("maxSeconds").value,
            recognize: $("recognize").checked,
          };
      await startProcessing({ kind, ...params, threshold_db: +$("threshold").value });
    });
  };
  $("optionsDialog").showModal();
}
click("align", () => configure("align"));
click("draft", () => configure("draft"));
click("retry", async () => {
  await flush();
  stop();
  await startProcessing({ kind: "retry", id: selected });
});
click("adopt", async () => {
  await flush();
  if (confirm("用识别候选替换当前训练文本？旧内容保留在修订记录中。")) await mutate("adopt");
});
click("restore", async () => {
  await flush();
  if (confirm("将本句切点还原到导入时的位置？当前文本将保留。")) {
    await mutate("restore");
    await fit();
  }
});

function clearComparison() {
  $("comparison").pause();
  $("comparison").removeAttribute("src");
  if (comparisonURL) URL.revokeObjectURL(comparisonURL);
  comparisonURL = null;
}
for (const [id, which] of [
  ["playRaw", "original"],
  ["playClean", "clean"],
]) {
  click(id, async () => {
    clearComparison();
    const start = Math.round($("listenFrom").valueAsNumber * rate);
    const blob = await api("process_audio", { job: job.job, which, start });
    comparisonURL = URL.createObjectURL(blob);
    $("comparison").src = comparisonURL;
    await $("comparison").play();
  });
}

function showResult(kind, result) {
  const clean = kind === "clean",
    align = kind === "align";
  $("progress").hidden = true;
  $("cancelProcess").textContent = "放弃预览";
  $("applyProcess").hidden = result.count === 0;
  if (["forced", "speaker", "overlap"].includes(kind)) return analysisResult(kind, result);
  $("applyProcess").textContent = clean
    ? "用净化版创建工程"
    : align
      ? "应用切点"
      : kind === "draft"
        ? "采用初稿"
        : "记录候选";
  if (clean) {
    const stats = result.stats;
    const names = { separation: "人声分离", dereverb: "去混响", denoise: "深度降噪" };
    if (result.ocr) $("applyProcess").textContent = "确认并创建工程";
    $("processMessage").textContent =
      "音轨 #" + stats.audio_index + " · 处理前后均为 " + result.frames + " 帧 · " + clock(result.frames);
    $("previewRows").innerHTML =
      Object.keys(names)
        .filter(() => result.compare)
        .map((k) => {
          const step = stats[k];
          return (
            "<article>" +
            names[k] +
            " · " +
            (step.status === "done" ? esc(step.model) + " · " + step.seconds.toFixed(2) + " 秒" : "已跳过") +
            "</article>"
          );
        })
        .join("") + result.warnings.map((w) => '<p class="warning">' + esc(w) + "</p>").join("");
    if (result.ocr) {
      const title = result.ocr.mode === "hard" ? "硬字幕" : "图形字幕";
      const use = result.reference_only ? "仅供参考，训练文本留空" : "同语字幕，将填入训练文本";
      $("previewRows").innerHTML +=
        "<h3>" +
        title +
        " OCR · " +
        result.events.length +
        " 条 · " +
        result.ocr.seconds.toFixed(2) +
        " 秒</h3><div class='muted'>" +
        use +
        "</div>" +
        result.events
          .map(
            (s) =>
              "<article><div class='flex'><b>" +
              clock(Math.max(0, Math.min(result.frames, s.start))) +
              " – " +
              clock(Math.max(0, Math.min(result.frames, s.end))) +
              (s.start < 0 || s.end > result.frames ? " · 越界" : "") +
              "</b><span class='badge " +
              (s.confidence < 0.85 ? "pending" : "keep") +
              "'>置信度 " +
              (s.confidence * 100).toFixed(1) +
              "%</span></div>" +
              esc(s.text) +
              "</article>",
          )
          .join("");
    }
    $("listenFrom").value = 0;
    $("listenFrom").max = (result.frames - 1) / rate;
    $("compare").hidden = !result.compare;
    return;
  }
  $("processMessage").textContent =
    kind === "transcribe"
      ? "按原语识别 " + result.count + " 句，只填入未编辑的空白句。已有校订文保留。"
      : align
        ? "将更新 " + result.count + " 句。改变切点后需重新复核。"
        : kind === "draft"
          ? "共 " + result.count + " 个候选区间，采用后逐句复核。"
          : result.rows[0].preserved
            ? "保留现有校订文。记录候选后可单独选择采用。"
            : "成功识别后可填入空白句，失败项保留待审。";
  $("previewRows").innerHTML = result.rows
    .map((s, i) => {
      const bounds = clock(s.start) + " – " + clock(s.end);
      const note = align ? (s.changed ? "调整" : "保持") : inferenceLabels[s.status];
      const previous = align ? clock(s.before[0]) + " – " + clock(s.before[1]) + " → " : "";
      return (
        '<article><div class="flex"><b>' +
        two(i + 1) +
        " · " +
        previous +
        bounds +
        '</b><span class="badge ' +
        ((align ? s.changed : s.status === "done") ? "keep" : "pending") +
        '">' +
        esc(note) +
        "</span></div>" +
        "<div>" +
        esc(s.text) +
        '</div><div class="muted">' +
        esc(
          s.reason ||
            (s.language ? lang[s.language] + " · " : "") +
              s.model +
              (s.chunks > 1 ? " · " + s.chunks + " 块" : "") +
              (s.preserved ? " · 保留校订文" : ""),
        ) +
        "</div></article>"
      );
    })
    .join("");
}

async function checkProgress(current) {
  if (job !== current) return;
  try {
    const state = await api("process_status", { job: current.job });
    if (job !== current) return;
    $("elapsed").textContent = (state.elapsed_ms / 1000).toFixed(1) + " 秒";
    if (state.state === "running") {
      $("progress").value = state.progress;
      $("processMessage").textContent = current.stopping ? "正在取消…" : state.message;
      setTimeout(() => checkProgress(current), 300);
      return;
    }
    if (state.state === "cancelled" || current.stopping) {
      closeProcessing();
      return;
    }
    if (state.state === "failed") throw Error(state.error);
    showResult(current.kind, state.result);
  } catch (error) {
    if (job !== current) return;
    $("progress").hidden = true;
    $("processMessage").textContent = error.message;
    $("cancelProcess").textContent = "返回修改";
    $("cancelProcess").disabled = false;
  }
}
async function startProcessing(args, pendingHandle) {
  const clean = args.kind === "clean";
  const handle = pendingHandle || (await (clean ? api("process", args) : call("process", args)));
  job = { ...handle, kind: args.kind, subtitle: args.subtitle };
  $("processTitle").textContent = args.ocr ? "字幕识别与导入" : taskNames[args.kind];
  $("cancelProcess").textContent = "取消处理";
  $("cancelProcess").disabled = false;
  $("processMessage").textContent = "正在准备…";
  $("elapsed").textContent = "";
  $("previewRows").replaceChildren();
  $("applyProcess").hidden = $("compare").hidden = true;
  $("progress").hidden = false;
  $("progress").value = 0;
  $("processing").showModal();
  checkProgress(job);
}
function closeProcessing() {
  clearComparison();
  discard(job?.subtitle);
  job = null;
  $("processing").close();
}
click("cancelProcess", async () => {
  clearComparison();
  const current = job;
  current.stopping = true;
  $("cancelProcess").disabled = true;
  try {
    const state = await api("process_cancel", { job: current.job });
    if (job === current && state.state !== "running") closeProcessing();
  } catch (error) {
    if (job === current) {
      closeProcessing();
      throw error;
    }
  }
});
$("processing").oncancel = (e) => {
  e.preventDefault();
  $("cancelProcess").click();
};
window.addEventListener("pagehide", () => {
  if (job)
    fetch("/api/process_cancel", {
      method: "POST",
      headers: { "X-Workbench": "1" },
      body: JSON.stringify({ job: job.job }),
      keepalive: true,
    }).catch(() => {});
});
click("applyProcess", async () => {
  const result = await api("process_apply", { job: job.job });
  const kind = job.kind;
  job.subtitle = null;
  closeProcessing();
  $("optionsDialog").close();
  $("analysisDialog").close();
  if (kind === "clean") {
    token = null;
    $("importDialog").close();
    await enter(result.project);
  } else {
    project = result.project;
    selected = result.selected;
    cursor = Math.floor((row().start + row().end) / 2);
    render();
    await fit();
    toast("已保存本次处理，可通过撤销恢复。");
  }
});
