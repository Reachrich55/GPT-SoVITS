"use strict";
const $ = (id) => document.getElementById(id);
const rate = 32000;
const lang = { ZH: "普通话", JA: "日语", EN: "英语", KO: "韩语", YUE: "粤语" };
const states = { pending: "待复核", keep: "保留", exclude: "排除" };
const labels = {
  silence: "静音",
  low_level: "低电平",
  clipping: "削波",
  empty_text: "空文本",
  invalid_duration: "非法时长",
  overlap: "区间重叠",
  clamped: "越界",
  invalid_field: "字段异常",
  short: "过短",
  long: "过长",
  edge_silence: "首尾静音",
  asr_failed: "识别失败",
  asr_empty: "识别为空",
  asr_not_run: "识别未运行",
  asr_stale: "识别待更新",
  asr_diff: "文字有差异",
  simultaneous: "疑似串音",
  turn: "可能换人",
  speaker_low: "声纹偏低",
  speaker_unavailable: "声纹无结果",
  forced_unavailable: "对齐无结果",
  overlap_unavailable: "串音无结果",
  residual_music: "残余音乐",
  ocr_low: "字幕低置信",
  broadband: "强宽带噪声",
  weak_noise: "持续底噪",
  intermittent: "间歇噪声",
  narrowband: "窄带噪声",
  speaker_hint: "声纹需复听",
};
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const two = (n) => String(n).padStart(2, "0");
function clock(sample) {
  const ms = Math.round(sample / 32);
  return (
    two(Math.floor(ms / 60000)) + ":" + two(Math.floor(ms / 1000) % 60) + "." + String(ms % 1000).padStart(3, "0")
  );
}
let project,
  selected,
  cursor,
  start = 0,
  end = 0,
  peaks = [],
  drag,
  playback,
  playingAt;
let dirty = false,
  busy = false,
  waveVersion = 0,
  timer,
  trackURL;
const row = () => project.segments.find((s) => s.id === selected);
const position = () => project.segments.findIndex((s) => s.id === selected);
const total = () => project.master.frames;
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

function toast(message) {
  const el = $("toast");
  (document.querySelector("dialog[open]") || document.body).append(el);
  el.textContent = message;
  el.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (el.hidden = true), 4800);
}
async function run(fn) {
  if (busy) return;
  busy = true;
  document.body.setAttribute("aria-busy", "true");
  try {
    await fn();
  } catch (error) {
    toast(error.message);
  } finally {
    busy = false;
    document.body.setAttribute("aria-busy", "false");
  }
}
const click = (id, fn) => ($(id).onclick = () => run(fn));
async function api(action, body = {}, file = null, signal) {
  const headers = { "X-Workbench": "1" };
  if (action === "enroll") headers["X-Settings"] = JSON.stringify(body);
  else if (file) headers["X-Name"] = encodeURIComponent(file.name);
  else headers["Content-Type"] = "application/json";
  const response = await fetch("/api/" + action, {
    method: "POST",
    headers,
    body: file || JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw Error(err.error || "本地请求失败，请检查工作台终端");
  }
  return response.headers.get("Content-Type") === "audio/wav" ? response.blob() : response.json();
}
function call(action, fields = {}) {
  return api(action, { project: project.id, revision: project.revision, ...fields });
}
function options(id, entries, keep = false) {
  const el = $(id),
    value = el.value;
  el.replaceChildren(...entries.map(([v, t]) => new Option(t, v)));
  if (keep && entries.some(([v]) => v === value)) el.value = value;
}
for (const key of ["language", "defaultLanguage"])
  options(
    key,
    Object.entries(lang).map(([v, t]) => [v, t + " · " + v]),
  );
for (const el of document.querySelectorAll(".close")) el.onclick = () => el.closest("dialog").close();
function details(title, body) {
  $("heading").textContent = title;
  $("body").innerHTML = body;
  $("confirm").hidden = true;
  if (!$("details").open) $("details").showModal();
  $("body").scrollTop = 0;
}

async function library() {
  await flush();
  stop();
  const recent = await api("list");
  project = null;
  waveVersion++;
  dirty = false;
  $("editor").hidden = $("publish").hidden = true;
  $("library").hidden = false;
  $("status").textContent = "本地模式";
  $("projects").innerHTML =
    recent
      .map(
        (p) => `<button data-id="${esc(p.id)}">
  <b>${esc(p.name)} <small class="muted"> · ${esc(p.id.slice(0, 8))}</small></b>
  <span>${p.count} 句</span><time>${esc(p.updated ? new Date(p.updated).toLocaleString("zh-CN") : "")}</time>
  <span>打开</span></button>`,
      )
      .join("") || "<p>暂无工程。导入素材或打开合成样例后，会在这里自动保存。</p>";
}
$("projects").onclick = (e) => {
  const btn = e.target.closest("button[data-id]");
  if (btn) run(async () => enter(await api("open", { project: btn.dataset.id })));
};
click("home", library);
click("recent", library);
click("demo", async () => enter(await api("demo")));

let token = null,
  trackRequest = 0,
  uploadNumber = 0;
function discard(id) {
  if (id) api("discard", { token: id }).catch(() => toast("临时副本将在关闭工作台后清理。"));
}
function subtitleMode() {
  configureOCR();
  const external = $("subtitleIndex").value === "file",
    manual = $("subtitleIndex").value === "none";
  $("subInput").hidden = !external;
  $("subtitle").required = external;
  $("alignment").hidden = manual;
  $("offset").disabled = manual;
  $("refHint").textContent = manual
    ? "创建工程后，点击「分段与识别」可生成带时间的初稿，也可直接手工标注。"
    : $("ref").value === "ref"
      ? "参考字幕只提供时间和提示，请手工录入原语台词。"
      : "请确认字幕与音频语言一致。正偏移会让字幕向后移动。";
}
function resetTracks() {
  discard(token);
  token = null;
  $("audition").disabled = $("create").disabled = true;
  options("audioIndex", []);
  options("subtitleIndex", [
    ["none", "无字幕 · 手工标注"],
    ["file", "外挂 SRT / ASS / VTT"],
  ]);
  subtitleMode();
}
function clearTrack() {
  trackRequest++;
  $("player").pause();
  $("player").hidden = true;
  if (trackURL) URL.revokeObjectURL(trackURL);
  trackURL = null;
}
function showImport() {
  stop();
  $("importForm").reset();
  setupCleaning();
  resetTracks();
  $("probeHint").textContent = "素材只在本机处理，原文件保持不变。";
  $("importDialog").showModal();
}
click("new", async () => {
  await flush();
  showImport();
});
click("begin", showImport);
$("importDialog").onclose = () => {
  uploadNumber++;
  clearTrack();
  discard(token);
  token = null;
};
$("subtitleIndex").onchange = $("ref").onchange = subtitleMode;
$("audioIndex").onchange = clearTrack;
function trackName(t) {
  return [
    `#${t.index}`,
    t.title,
    t.language,
    t.codec,
    t.channels ? t.channels + " 声道" : "",
    t.default ? "默认" : "",
    t.supported === false ? "不支持的字幕" : "",
  ]
    .filter(Boolean)
    .join(" · ");
}
$("source").onchange = async () => {
  const file = $("source").files[0],
    n = ++uploadNumber;
  clearTrack();
  resetTracks();
  if (!file) return;
  $("probeHint").textContent = "正在读取本地轨道…";
  let uploaded;
  try {
    uploaded = await api("upload", {}, file);
    const info = await api("probe", uploaded);
    if (n !== uploadNumber) {
      discard(uploaded.token);
      return;
    }
    token = uploaded.token;
    options(
      "audioIndex",
      info.audio.map((t) => [String(t.index), trackName(t)]),
    );
    $("audioIndex").value = (info.audio.find((t) => t.default) || info.audio[0]).index;
    for (const sub of info.subtitles) {
      if (sub.bitmap) continue;
      const opt = new Option(trackName(sub), sub.index);
      opt.disabled = !sub.supported;
      $("subtitleIndex").add(opt);
    }
    for (const vid of info.video || [])
      $("subtitleIndex").add(
        new Option("硬字幕 OCR · 视频 #" + vid.index + " · " + vid.width + "×" + vid.height, "hard:" + vid.index),
      );
    for (const sub of info.subtitles.filter((s) => s.bitmap))
      $("subtitleIndex").add(
        new Option(
          "图形字幕 OCR · PGS #" + sub.index + " " + sub.language + " " + sub.title,
          "bitmap:" + sub.index,
        ),
      );
    $("probeHint").textContent = `找到 ${info.audio.length} 条音轨、${info.subtitles.length} 条内封字幕轨。`;
    $("create").disabled = $("audition").disabled = false;
  } catch (error) {
    discard(uploaded?.token);
    if (n === uploadNumber) $("probeHint").textContent = error.message;
  }
};
click("audition", async () => {
  clearTrack();
  const request = trackRequest,
    source = token,
    audio = $("audioIndex").value;
  const blob = await api("track", { token: source, audio_index: +audio });
  if (request !== trackRequest || source !== token || audio !== $("audioIndex").value || !$("importDialog").open)
    return;
  trackURL = URL.createObjectURL(blob);
  $("player").src = trackURL;
  $("player").hidden = false;
  await $("player").play();
});
$("importForm").onsubmit = (e) => {
  e.preventDefault();
  run(async () => {
    if (!token) throw Error("请先选择有效素材");
    const mode = $("subtitleIndex").value;
    const fields = {
      token,
      audio_index: +$("audioIndex").value,
      speaker: $("defaultSpeaker").value,
      language: $("defaultLanguage").value,
      offset_ms: mode === "none" ? 0 : +$("offset").value,
      reference_only: $("ref").value === "ref" && mode !== "none",
    };
    $("create").disabled = true;
    $("create").textContent = "正在制作母带…";
    try {
      if (mode === "file") fields.subtitle = (await api("upload", {}, $("subtitle").files[0])).token;
      else if (mode.includes(":")) fields.ocr = ocrOptions();
      else if (mode !== "none") fields.subtitle_index = +mode;
      if ($("separation").checked || $("dereverb").checked || $("denoise").checked || fields.ocr) {
        clearTrack();
        await startProcessing({
          ...fields,
          kind: "clean",
          separation: $("separation").checked,
          dereverb: $("dereverb").checked,
          denoise: $("denoise").checked,
        });
        return;
      }
      const p = await api("create", fields);
      token = null;
      $("importDialog").close();
      await enter(p);
    } catch (error) {
      discard(fields.subtitle);
      throw error;
    } finally {
      $("create").disabled = false;
      cleanButton();
    }
  });
};

function filters() {
  $("voiceFilter").hidden = !project.segments.some((s) => s.speaker_info);
  if ($("voiceFilter").hidden) $("voiceFilter").value = "";
  const roles = [...new Set(project.segments.map((s) => s.speaker))].filter(Boolean);
  options("role", [["", "全部角色"], ...roles.map((r) => [r, r])], true);
  const issues = new Set(project.segments.flatMap((s) => s.flags.map((f) => f.type)));
  if (issues.has("narrowband")) issues.add("intermittent");
  options(
    "flag",
    [
      ["", "全部异常类型"],
      ["any", "仅看有异常"],
      ...Array.from(issues, (t) => [t, labels[t] || t]),
      ...(project.segments.some((s) => s.intermittent_info?.breath_like)
        ? [["breath_like", "气声候选（不计分）"]]
        : []),
      ["music_absent", "未听出残余音乐"],
      ["music_not_run", "音乐尚未检查"],
    ],
    true,
  );
}
function visible() {
  const state = $("state").value,
    role = $("role").value,
    flag = $("flag").value,
    voice = $("voiceFilter").value,
    q = $("search").value.trim().toLowerCase();
  return project.segments.filter(
    (s) =>
      matchesRisk(s) &&
      (!state || s.review === state) &&
      (!role || s.speaker === role) &&
      matchesVoice(s.speaker_info, voice) &&
      (!flag ||
        flag === "music_" + (s.music_info?.status || "not_run") ||
        (flag === "breath_like" && s.intermittent_info?.breath_like) ||
        (flag === "intermittent" && s.intermittent_info?.intervals?.length) ||
        s.flags.some((f) => flag === "any" || f.type === flag)) &&
      (!q || (s.text + " " + s.subtitle).toLowerCase().includes(q)),
  );
}
function displayedRows() {
  const shown = new Set(visible().map((s) => s.id));
  const ordered = project.segments.map((s, i) => ({ s, i })).filter(({ s }) => shown.has(s.id));
  if ($("sortRisk").getAttribute("aria-pressed") === "true")
    ordered.sort((a, b) => b.s.risk.score - a.s.risk.score);
  return ordered;
}
function listRows(scroll = false) {
  const ordered = displayedRows();
  const index = ordered.findIndex(({ s }) => s.id === selected);
  $("prev").disabled = index <= 0;
  $("next").disabled = index >= ordered.length - 1;
  const counts = project.segments.filter((s) => s.review === "keep").length;
  $("totals").textContent = `${ordered.length} / ${project.segments.length} 句 · 保留 ${counts}`;
  $("rows").innerHTML =
    ordered
      .map(({ s, i }) => {
        const badge = s.flags.length
          ? `<span class="badge risk" title="${esc(s.flags.map((f) => f.reason).join(" · "))}">${esc(labels[s.flags[0].type] || "异常")}${s.flags.length > 1 ? " +" + (s.flags.length - 1) : ""}</span>`
          : "—";
        return `<tr tabindex="0" class="${s.id === selected ? "active" : ""}" data-id="${esc(s.id)}">
    <td>${two(i + 1)}</td><td>${clock(s.start)}<br>${clock(s.end)}</td>
    <td><small>${esc(s.speaker)} · ${esc(s.language)}</small>${esc(s.text) || '<span class="muted">待录入</span>'}</td>
    <td><span class="score ${s.risk.alert ? "urgent" : ""}" title="${esc(factorText(s))}">${esc(s.risk.score)}</span></td>
    <td>${badge}</td><td><span class="badge ${esc(s.review)}">${states[s.review]}</span></td></tr>`;
      })
      .join("") || '<tr><td colspan="6">无匹配句子，请调整筛选条件。</td></tr>';
  const tr = $("rows").querySelector(".active");
  if (scroll && tr) {
    const wrap = tr.closest(".table-wrap");
    const diff = tr.getBoundingClientRect().top - wrap.getBoundingClientRect().top;
    if (diff < 40 || diff + tr.offsetHeight > wrap.clientHeight) wrap.scrollTop += diff - 52;
  }
}
for (const id of ["flag", "role", "state", "search", "voiceFilter"]) $(id).oninput = () => listRows();
$("rows").onclick = (e) => {
  const tr = e.target.closest("tr[data-id]");
  if (tr) run(() => select(tr.dataset.id));
};
$("rows").onkeydown = (e) => {
  if (e.key === "Enter") e.target.click();
};

function fields() {
  return {
    text: $("text").value,
    start: $("start").valueAsNumber,
    end: $("end").valueAsNumber,
    speaker: $("speaker").value,
    language: $("language").value,
  };
}
function pending(value) {
  dirty = value;
  $("save").disabled = !value;
  $("undo").disabled = !value && !project.can_undo;
  $("status").textContent = value ? "尚未保存" : "已保存 · 版本 " + project.revision;
}
function render() {
  const s = row(),
    i = position();
  $("number").textContent = "第 " + (i + 1) + " 句";
  $("musicReview").value = s.music_info?.status || "not_run";
  $("duration").textContent = ((s.end - s.start) / rate).toFixed(3) + " 秒";
  for (const k of ["start", "end", "speaker", "language", "text"]) $(k).value = s[k];
  $("original").textContent = s.source_ids.length
    ? (s.reference_only ? "参考字幕" : "原字幕") +
      (s.original_ms ? " · " + s.original_ms.join(" – ") + " ms" : "") +
      "　" +
      s.subtitle
    : s.source === "silence_split"
      ? "静音分段"
      : "手工标注";
  $("undo").disabled = !project.can_undo;
  $("merge").disabled = i === project.segments.length - 1;
  $("issues").innerHTML =
    s.flags.map((f) => `<div>${esc(f.reason)}</div>`).join("") ||
    '<span class="muted">规则未发现异常，请试听后决定。</span>';
  for (const k in states) $(k).classList.toggle("active", s.review === k);
  renderProcessing(s);
  renderAnalysis(s);
  renderNoise(s);
  renderReview(s);
  pending(false);
  filters();
  listRows(true);
  draw();
}
async function enter(p) {
  resetReview();
  project = p;
  selected = p.segments[0].id;
  $("library").hidden = true;
  $("editor").hidden = $("publish").hidden = false;
  $("title").textContent = p.name;
  $("info").title = p.directory;
  for (const id of ["flag", "state", "role", "search", "voiceFilter"]) $(id).value = "";
  cursor = Math.floor((row().start + row().end) / 2);
  peaks = [];
  start = 0;
  end = total();
  render();
  await fit();
}
async function mutate(action, args = {}) {
  stop();
  const result = await call("edit", { action, id: selected, ...args });
  project = result.project;
  selected = result.selected;
  if (cursor < row().start || cursor > row().end) cursor = Math.floor((row().start + row().end) / 2);
  // The modal has its own view. Refresh the full table once on exit.
  if (!$("reviewDesk").open) render();
}
async function flush() {
  if (!dirty) return;
  if (!$("form").reportValidity()) throw Error("请填写有效的整数切点");
  await mutate("edit", { fields: fields() });
}
async function select(id) {
  await flush();
  stop();
  selected = id;
  cursor = Math.floor((row().start + row().end) / 2);
  render();
  if (row().start < start || row().end > end) await fit();
}
$("form").oninput = () => {
  pending(true);
  draw();
};
$("form").onsubmit = (e) => {
  e.preventDefault();
  run(flush);
};
window.onbeforeunload = (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
};
$("musicReview").onchange = () =>
  run(async () => {
    const status = $("musicReview").value;
    try {
      await flush();
      await mutate("music_review", { status });
    } finally {
      $("musicReview").value = row().music_info?.status || "not_run";
    }
  });
for (const decision in states)
  click(decision, async () => {
    await flush();
    await timedDecision("review", { review: decision });
  });
async function navigate(delta) {
  const ordered = displayedRows();
  const next = ordered[ordered.findIndex(({ s }) => s.id === selected) + delta];
  if (next) await select(next.s.id);
}
click("prev", () => navigate(-1));
click("next", () => navigate(1));
click("split", async () => {
  const text = $("text"),
    pos = Array.from(text.value.slice(0, text.selectionStart)).length;
  const at = cursor;
  await flush();
  await mutate("split", { at, position: pos });
  toast("已按时间和文字光标拆分，请核对两句台词。");
});
click("merge", async () => {
  await flush();
  if (confirm("合并时间顺序中的下一句？合并后需要重新审核。")) {
    await mutate("merge");
    await fit();
  }
});
click("add", async () => {
  await flush();
  const a = cursor >= total() ? row().end : cursor,
    b = project.segments.find((s) => s.start > a)?.start || total();
  if (a >= b) throw Error("请单击波形选择新句的起点");
  await mutate("add", { start: a, end: Math.min(a + rate, b) });
  $("text").focus();
});
click("undo", async () => {
  if (dirty) {
    render();
    return;
  }
  await mutate("undo");
  await fit();
});

// The envelope is only for display. The cursor and drag handles never round-trip through clock strings.
const canvas = $("wave");
function draw() {
  if (!project || end <= start) return;
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    ratio = devicePixelRatio;
  if (!w || !h) return;
  const g = canvas.getContext("2d");
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  const x = (s) => ((s - start) / (end - start)) * w;
  const a = +$("start").value,
    b = +$("end").value,
    middle = (h + 18) / 2;
  const playhead = playingAt ?? cursor;
  g.fillStyle = "#1b434e";
  g.fillRect(x(a), 19, x(b) - x(a), h - 19);
  const current = row();
  if (current?.start === a && current.end === b) {
    for (const [lo, hi] of current.intermittent_info?.intervals || []) {
      const span = Math.max(1, x(hi) - x(lo));
      g.fillStyle = "#d7a1ff4d";
      g.fillRect(x(lo), 19, span, h - 19);
      g.fillStyle = "#e1b7ff";
      g.fillRect(x(lo), h - 13, span, 5);
    }
    for (const [lo, hi] of current.intermittent_info?.sources?.narrowband?.intervals || []) {
      g.fillStyle = "#ff99c8";
      g.fillRect(x(lo), h - 13, Math.max(1, x(hi) - x(lo)), 5);
    }
    for (const [lo, hi] of current.overlap_info?.intervals || []) {
      g.fillStyle = "#f69f453e";
      g.fillRect(x(lo), 19, x(hi) - x(lo), h - 19);
      g.fillStyle = "#ffad64";
      g.fillRect(x(lo), h - 6, x(hi) - x(lo), 5);
    }
    g.fillStyle = "#b9fff4";
    for (const anchor of current.forced_info?.anchors || []) g.fillRect(x(anchor.sample), 22, 1, 9);
  }
  g.font = "11px Consolas,monospace";
  const ticks = Math.max(2, Math.floor(w / 115));
  for (let i = 0; i < ticks; i++) {
    const pos = (i * w) / ticks;
    g.fillStyle = "#8ca5be";
    g.fillText(clock(start + ((end - start) * i) / ticks), pos + 4, 12);
    g.fillStyle = "#a2c8dd22";
    g.fillRect(pos, 20, 1, h - 20);
  }
  g.fillStyle = "#b4cce43b";
  g.fillRect(0, middle, w, 1);
  const scale = (h - 27) / 65536;
  peaks.forEach(([lo, hi], i) => {
    const pos = (i * w) / peaks.length;
    g.fillStyle = pos >= x(a) && pos < x(b) ? "#63e9c1" : "#7194bc";
    g.fillRect(pos, middle - hi * scale, Math.max(1, w / peaks.length), Math.max(1, (hi - lo) * scale));
  });
  for (const [sample, edge] of [
    [a, 1],
    [b, -1],
  ]) {
    if (sample < start || sample > end) continue;
    const pos = clamp(x(sample), 1, w - 1);
    g.fillStyle = "#60e4bc";
    g.fillRect(pos - 1, 20, 2, h - 20);
    g.fillRect(pos, 20, edge * 11, 21);
    g.fillRect(pos, h - 21, edge * 11, 21);
    g.fillStyle = "#14605b";
    g.fillRect(pos + edge * 5, 25, edge, 10);
    g.fillRect(pos + edge * 5, h - 16, edge, 10);
  }
  const pos = x(playhead);
  g.fillStyle = "#ffcc77";
  g.fillRect(pos, 19, 1.5, h - 19);
  g.beginPath();
  g.moveTo(pos - 5, 18);
  g.lineTo(pos + 5, 18);
  g.lineTo(pos, 26);
  g.fill();
  $("playtime").textContent = clock(playhead) + "  /  " + clock(total());
  $("range").textContent = `[${a}, ${b}) · 光标 ${playhead}`;
}
async function setWindow(left, frames) {
  const size = clamp(Math.round(frames), Math.min(total(), 32), total());
  const a = clamp(Math.round(left), 0, total() - size),
    b = a + size,
    version = ++waveVersion;
  const data = await call("peaks", { start: a, end: b });
  if (version !== waveVersion) return;
  start = a;
  end = b;
  peaks = data;
  draw();
}
function fit() {
  const s = row(),
    span = Math.max(0, s.end - s.start),
    pad = Math.max(8000, span * 0.25);
  return setWindow(s.start - pad, span + 2 * pad);
}
function zoom(factor) {
  const anchor = cursor >= start && cursor <= end ? cursor : (start + end) / 2;
  return setWindow(anchor - (anchor - start) * factor, (end - start) * factor);
}
click("fit", fit);
click("all", () => setWindow(0, total()));
click("plus", () => zoom(0.5));
click("minus", () => zoom(2));
click("left", () => setWindow(start - (end - start) * 0.5, end - start));
click("right", () => setWindow(start + (end - start) * 0.5, end - start));
function sampleAt(e) {
  const bounds = canvas.getBoundingClientRect();
  return clamp(Math.round(start + ((e.clientX - bounds.left) / bounds.width) * (end - start)), start, end);
}
function hit(s) {
  const d1 = Math.abs(+$("start").value - s),
    d2 = Math.abs(+$("end").value - s);
  if ((Math.min(d1, d2) * canvas.clientWidth) / (end - start) <= 10) return d1 < d2 ? "start" : "end";
}
canvas.onpointerdown = (e) => {
  if (busy || e.button !== 0) return;
  stop();
  cursor = sampleAt(e);
  const edge = hit(cursor);
  if (edge) {
    drag = { edge, from: cursor, prior: $(edge).value, dirty };
    canvas.setPointerCapture(e.pointerId);
  }
  draw();
};
canvas.onpointermove = (e) => {
  const t = sampleAt(e);
  canvas.style.cursor = drag || hit(t) ? "ew-resize" : "crosshair";
  if (!drag || (drag.from === t && !drag.changed)) return;
  const key = drag.edge;
  drag.changed = true;
  cursor =
    key === "start"
      ? clamp(t, 0, Math.max(0, +$("end").value - 1))
      : clamp(t, Math.min(total(), +$("start").value + 1), total());
  $(key).value = cursor;
  pending(true);
  draw();
};
canvas.onpointerup = () => {
  const moved = drag?.changed;
  drag = null;
  if (moved) run(flush);
};
canvas.onpointercancel = () => {
  if (drag) {
    $(drag.edge).value = drag.prior;
    pending(drag.dirty);
    drag = null;
    draw();
  }
};
new ResizeObserver(draw).observe(canvas);

function stop() {
  if (playback) {
    playback.pause();
    URL.revokeObjectURL(playback.src);
  }
  playback = null;
  playingAt = null;
  $("listen").setAttribute("aria-pressed", "false");
  draw();
}
async function listen(context) {
  await flush();
  const a = Math.max(row().start - context, 0),
    b = Math.min(row().end + context, total());
  return playRange(a, b);
}
async function playRange(a, b) {
  stop();
  if (b <= a) throw Error("请先修正本句的起止点");
  const limit = Math.min(a + 180 * rate, b);
  const blob = await call("audio", { start: a, end: limit });
  if (limit < b) toast("本句较长，试听前 180 秒。");
  const audio = new Audio(URL.createObjectURL(blob));
  playback = audio;
  audio.onended = () => {
    if (playback === audio) stop();
  };
  await audio.play();
  if (playback === audio) $("listen").setAttribute("aria-pressed", "true");
  function step() {
    if (playback !== audio) return;
    playingAt = Math.min(limit, a + Math.round(audio.currentTime * rate));
    draw();
    requestAnimationFrame(step);
  }
  step();
}
click("listen", () => listen(0));
click("context", () => listen(rate));
click("stop", stop);

function renderNoise(s) {
  const info = s.intermittent_info;
  const spans = info?.intervals || [];
  if (info?.breath_like) {
    const note = document.createElement("span");
    note.className = "muted";
    note.textContent = info.breath_like.reason;
    $("issues").append(note);
  }
  $("noiseReview").hidden = !spans.length;
  if (!spans.length) {
    if (info?.status === "not_run" && info.reason) {
      const note = document.createElement("span");
      note.className = "muted";
      note.textContent = info.reason;
      $("issues").append(note);
    }
    return;
  }
  $("wave").title += "紫色区域表示疑似间歇噪声。";
  const narrow = info.sources?.narrowband?.intervals || [];
  if (narrow.length) $("wave").title += "粉色线段表示疑似 900–1500 Hz 窄带噪声。";
  $("noiseTitle").textContent = narrow.length
    ? info.sources.intermittent
      ? "间歇与窄带噪声"
      : "窄带噪声 · 900–1500 Hz"
    : "间歇噪声";
  $("noiseTotal").textContent = `${spans.length} 处 · 共 ${(info.duration_samples / rate).toFixed(3)} 秒`;
  options(
    "noiseSpan",
    spans.map(([a, b], i) => [
      String(i),
      clock(a) + " – " + clock(b) + (narrow.some(([x, y]) => a < y && b > x) ? " 窄带" : ""),
    ]),
  );
}
click("playNoise", async () => {
  const span = row().intermittent_info?.intervals[+$("noiseSpan").value];
  await flush();
  const s = row();
  const index = s.intermittent_info?.intervals.findIndex(([a, b]) => a === span?.[0] && b === span?.[1]) ?? -1;
  if (index < 0) throw Error("切点已改变，请重新选择噪声区间。");
  $("noiseSpan").value = String(index);
  const [a, b] = span;
  const low = Math.max(s.start, a - rate / 4),
    high = Math.min(s.end, b + rate / 4);
  if (low < start || high > end) await setWindow(low, high - low);
  await playRange(low, high);
});
document.addEventListener("keydown", (e) => {
  if (project && !document.querySelector("dialog[open]") && (e.ctrlKey || e.metaKey) && e.key === "s") {
    e.preventDefault();
    run(flush);
    return;
  }
  if (!project || document.querySelector("dialog[open]") || /INPUT|TEXTAREA|SELECT|BUTTON/.test(e.target.tagName))
    return;
  if (e.code === "Space") {
    e.preventDefault();
    run(() => (playback ? stop() : listen(0)));
  }
  if ((e.ctrlKey || e.metaKey) && e.key === "z") {
    e.preventDefault();
    $("undo").click();
  }
});

click("history", async () => {
  await flush();
  const actions = {
    edit: "修改",
    review: "审核",
    undo: "撤销",
    split: "拆分",
    merge: "合并",
    add: "新增",
    align: "字幕对齐",
    restore: "还原切点",
    draft: "生成初稿",
    retry: "单句识别",
    transcribe: "多语种识别",
    speaker: "目标声纹比对",
    overlap: "重叠语音检测",
    forced: "同语强制对齐",
    adopt: "采用识别文",
    music_review: "残余音乐听审",
    feedback: "质检反馈",
  };
  const versions = await call("history");
  const describe = (rows) =>
    rows
      .map(
        (s) =>
          `[${s.start}, ${s.end}) ${esc(s.speaker)} · ${esc(s.language)} · ${states[s.review]}<br>${esc(s.text)}`,
      )
      .join("<br>") || "无";
  details(
    "修订记录",
    `<p>工程目录</p><code>${esc(project.directory)}</code>` +
      versions
        .map(
          (v, i) => `<article><b>${i + 1} · ${actions[v.action]}</b>　${new Date(v.at).toLocaleString("zh-CN")}
 <div class="muted">${describe(v.before)}</div><div>→ ${describe(v.after)}</div></article>`,
        )
        .reverse()
        .join("") +
      (versions.length ? "" : "<p>还没有修改记录。</p>"),
  );
});
click("publish", async () => {
  await flush();
  stop();
  const plan = await call("preview");
  const stats = Object.entries(plan.speakers)
    .map(([speaker, x]) => `<p>${esc(speaker)} · ${x.count} 句 · ${(x.frames / rate).toFixed(3)} 秒</p>`)
    .join("");
  const names = new Map(project.segments.map((s, i) => [s.id, i + 1]));
  details(
    "核对导出批次",
    `<p><strong>${plan.count} 句</strong>　${(plan.frames / rate).toFixed(3)} 秒 · ${plan.frames} 帧</p>
  ${stats}<p>新批次目录</p><code>${esc(plan.path)}</code>
  <p>${plan.conflicts.length ? esc(plan.conflicts.join("，")) : "未发现文件名冲突。每个文件将回读校验。"}</p>
  ${plan.skipped.length ? "<h3>跳过 " + plan.skipped.length + " 句</h3>" : ""}
  ${plan.skipped.map((s) => `<article>第 ${names.get(s.id)} 句 · ${esc(s.reason)}</article>`).join("")}
  ${plan.count ? "<h3>已确认保留</h3>" : "<p>请先保留至少一句有效台词。</p>"}
  ${plan.files.map((f) => `<article>第 ${names.get(f.id)} 句 · ${f.frames} 帧 · ${esc(f.text)}</article>`).join("")}`,
  );
  $("confirm").hidden = !plan.count || !!plan.conflicts.length;
  click("confirm", async () => {
    $("confirm").disabled = true;
    try {
      const result = await call("export", { token: plan.token });
      details(
        "导出完成",
        `<p><strong>${result.count} 个 WAV</strong>　共 ${result.frames} 帧，已逐条校验。</p>
    <p>在 GPT-SoVITS 中选择此目录下的 train.list，并将音频目录指向同一位置。</p>
    <code>${esc(result.path)}</code><p>manifest.json 保存切点，review.csv 保留全部审核记录。</p>`,
      );
    } finally {
      $("confirm").disabled = false;
    }
  });
});

function illustration() {
  const g = $("illustration").getContext("2d");
  g.fillStyle = "#224656";
  g.fillRect(260, 30, 490, 320);
  for (let i = 0; i < 1000; i += 50) {
    g.fillStyle = "#a2c8dd25";
    g.fillRect(i, 30, 1, 320);
  }
  for (let i = 0; i < 1000; i += 7) {
    const h =
      6 + 118 * Math.abs(Math.sin(i * 0.013) * Math.cos(i * 0.005)) * (0.45 + 0.68 * Math.abs(Math.sin(i * 2.12)));
    g.fillStyle = i > 260 && i < 750 ? "#60e4bc" : "#7194bc";
    g.fillRect(i, 190 - h, 4, h * 2);
  }
  for (const x of [260, 750]) {
    g.fillStyle = "#60e4bc";
    g.fillRect(x, 30, 4, 320);
    g.fillRect(x - 8, 26, 20, 32);
    g.fillRect(x - 8, 320, 20, 32);
  }
  g.fillStyle = "#ffc370";
  g.fillRect(530, 30, 3, 320);
}
illustration();
run(library);
