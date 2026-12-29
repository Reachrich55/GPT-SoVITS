"use strict";

// One explicit, reversible decision per sentence. Freeze the visible pending
// order at entry so a saved label cannot remove or reorder the next sentence.
let queue = null;
const desk = $("reviewDesk");
const deskAudio = $("deskAudio");

function releaseDeskAudio() {
  deskAudio.pause();
  if (deskAudio.hasAttribute("src")) {
    URL.revokeObjectURL(deskAudio.src);
    deskAudio.removeAttribute("src");
    deskAudio.load();
  }
  delete deskAudio.dataset.ended;
}
deskAudio.onended = () => (deskAudio.dataset.ended = "true");
deskAudio.onplay = () => delete deskAudio.dataset.ended;

function chooseLabel(value, explicit = true) {
  if (!queue) return;
  queue.voted = explicit;
  queue.label = value;
  $("deskClear").setAttribute("aria-pressed", String(value === "clear"));
  $("deskIssue").setAttribute("aria-pressed", String(value === "issue"));
  $("deskReset").setAttribute("aria-pressed", String(value === null));
}
click("deskClear", () => chooseLabel("clear"));
click("deskIssue", () => chooseLabel("issue"));
click("deskReset", () => chooseLabel(null));

async function playPending() {
  releaseDeskAudio();
  const index = queue.history.length;
  selected = queue.ids[index];
  const s = row();
  if (!s || s.review !== "pending") throw Error("复核列表已变化，请退出并重新选择。");
  cursor = Math.floor((s.start + s.end) / 2);
  trackReview(s.id);
  chooseLabel(s.feedback?.label || null, false);
  desk.dataset.id = s.id;
  $("deskBack").disabled = !index;
  $("deskCount").textContent = index + 1 + " / " + queue.ids.length + " 句";
  $("deskProgress").max = queue.ids.length;
  $("deskProgress").value = index + 1;
  $("deskMeta").textContent =
    "第 " +
    (position() + 1) +
    " 句 · " +
    s.speaker +
    " · " +
    s.language +
    "　" +
    clock(s.start) +
    " – " +
    clock(s.end);
  $("deskText").textContent = s.text || "训练文本为空，请返回编辑";
  $("deskScore").textContent = "风险 " + s.risk.score;
  $("deskScore").classList.toggle("urgent", s.risk.alert);
  $("deskSource").textContent = [
    s.subtitle && s.subtitle !== s.text ? (s.reference_only ? "参考字幕　" : "原字幕　") + s.subtitle : "",
    s.asr && s.asr !== s.text ? "识别文　" + s.asr : "",
    s.ocr_confidence != null ? "OCR 置信度 " + percent(s.ocr_confidence) : "",
    s.speaker_info?.status === "ok" ? "声纹 " + metric("speaker", s.speaker_info) : "",
  ]
    .filter(Boolean)
    .join("\n");
  const issues = s.flags.map((flag) => flag.reason);
  const noise = s.intermittent_info;
  if (noise?.intervals?.length) {
    const offsets = noise.intervals.slice(0, 4).map(([a]) => ((a - s.start) / rate).toFixed(2) + " 秒");
    issues.push(
      "距句首 " + offsets.join("、") + (noise.intervals.length > 4 ? " 等处" : "") + "，可返回编辑逐处试听。",
    );
  } else if (noise?.status === "not_run" && noise.reason) issues.push(noise.reason);
  const invalid = s.flags.some((f) => ["empty_text", "invalid_field", "invalid_duration"].includes(f.type));
  const end = Math.min(s.end, s.start + rate * 180);
  if (end < s.end) issues.unshift("本句较长，仅播放前 180 秒。请返回编辑检查后续内容。");
  $("deskKeep").disabled = invalid || end < s.end;
  $("deskIssues").classList.toggle("flagged", Boolean(issues.length));
  if (noise?.breath_like) issues.push(noise.breath_like.reason);
  $("deskIssues").textContent = issues.join("\n") || "现有检查未发现异常，请试听确认。";
  desk.scrollTop = 0;
  desk.focus({ preventScroll: true });
  try {
    const blob = await call("audio", { start: s.start, end });
    deskAudio.src = URL.createObjectURL(blob);
    await deskAudio.play();
  } catch (error) {
    if (!deskAudio.hasAttribute("src")) $("deskKeep").disabled = true;
    toast("未能自动播放，请检查本句或手动播放。" + error.message);
  }
}

click("startQueue", async () => {
  await flush();
  stop();
  const ids = displayedRows()
    .filter(({ s }) => s.review === "pending")
    .map(({ s }) => s.id);
  if (!ids.length) throw Error("当前筛选没有待复核句，请调整筛选条件。");
  queue = { ids, history: [], label: null };
  desk.showModal();
  await playPending();
});

async function exitQueue(finished = false) {
  releaseDeskAudio();
  const skipped = queue.history.filter((item) => item.skipped).length;
  const saved = queue.history.length - skipped;
  queue = null;
  desk.close();
  delete desk.dataset.id;
  render();
  await fit();
  if (finished) toast("本轮已提交 " + saved + " 句，跳过 " + skipped + " 句。跳过的句子仍待复核。");
}

async function advance(decision) {
  if (!queue || !desk.open || desk.dataset.id !== selected) return;
  deskAudio.pause();
  if (decision) {
    const fields = { review: decision };
    if (queue.voted) fields.label = queue.label;
    await timedDecision("review", fields);
  }
  queue.history.push({ skipped: !decision });
  if (queue.history.length === queue.ids.length) await exitQueue(true);
  else await playPending();
}
click("deskSkip", () => advance(null));
click("deskKeep", () => advance("keep"));
click("deskExclude", () => advance("exclude"));
click("deskClose", () => exitQueue());
click("deskEdit", () => exitQueue());
click("deskBack", async () => {
  const item = queue.history.at(-1);
  if (!item) return;
  deskAudio.pause();
  if (!item.skipped) await mutate("undo");
  queue.history.pop();
  await playPending();
});

desk.oncancel = (e) => {
  e.preventDefault();
  if (!busy) run(() => exitQueue());
};
desk.onkeydown = (e) => {
  if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
  const command = {
    KeyQ: "deskClear",
    KeyW: "deskIssue",
    KeyK: "deskKeep",
    KeyX: "deskExclude",
    KeyJ: "deskSkip",
  }[e.code];
  if (!command && e.code !== "Space") return;
  e.preventDefault();
  if (busy || e.repeat) return;
  if (command) $(command).click();
  else if (deskAudio.hasAttribute("src")) {
    if (deskAudio.paused) run(() => deskAudio.play());
    else deskAudio.pause();
  }
};
