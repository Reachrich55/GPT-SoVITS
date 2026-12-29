"""Optional timed browser benchmark. See docs/dataset-workbench/T4.md for invocation."""

import argparse
import json
import os
import tempfile
import threading
import time
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from dataset_workbench.project import Project
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"


def fixture(directory):
    """Preassign ground truth independently of any detector output."""
    with wave.open(str(DATA / "t2-voice.wav")) as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
    cases = []
    rng = np.random.default_rng(194)
    scripts = [
        (16000, 107342, "你好，欢迎使用语音工作台。"),
        (132942, 179945, "今天天气很好。"),
        (205545, 264805, "我们一起去公园散步。"),
    ]
    for a, b, sentence in scripts:
        x = pcm[a:b].astype(float)
        peak = max(abs(x))
        # A single full-scale extremum via linear gain, without hard clipping.
        normalized = x / peak * 32767
        if abs(x.min()) > x.max():
            normalized *= -1
        noisy = x + rng.normal(0, np.std(x) * 1.4, len(x))
        for label, signal, issue in [
            ("original", x, False),
            ("attenuated", x * 0.5, False),
            ("allowed_tail", np.pad(x, (0, 25600)), False),
            ("linear_peak", normalized, False),
            ("mute", x * 0, True),
            ("very_quiet", x * (50 / np.std(x)), True),
            ("overload", np.clip(x * 6 * 32767 / peak, -32768, 32767), True),
            ("added_noise", noisy * 20000 / max(abs(noisy)), True),
        ]:
            cases.append((label, sentence, np.rint(signal).astype("<i2"), issue))
    rng.shuffle(cases)
    parts, subtitles, truth = [], [], []

    def stamp(sample):
        ms = sample // 32
        return f"00:{ms // 60000:02}:{ms // 1000 % 60:02},{ms % 1000:03}"

    start = 0
    for i, (name, text, clip, issue) in enumerate(cases):
        clip = np.pad(clip, (0, (-len(clip)) % 32))
        end = start + len(clip)
        parts.append(clip)
        subtitles.append(f"{i + 1}\n{stamp(start)} --> {stamp(end)}\n{text}\n\n")
        truth.append({"case": name, "issue": issue})
        start = end
    source = directory / "review.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, 32000, 0, "NONE", ""))
        wav.writeframes(np.concatenate(parts).tobytes())
    sub = source.with_suffix(".srt")
    sub.write_text("".join(subtitles), encoding="utf8")
    return source, sub, truth


def evaluate(mode):
    from playwright.sync_api import expect, sync_playwright

    with (
        tempfile.TemporaryDirectory(dir=DATA) as temp,
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        sync_playwright() as playwright,
    ):
        directory = Path(temp)
        source, sub, truth = fixture(directory)
        ws = Workspace(directory, directory)
        p = Project.create(ws.projects, source, subtitle=sub)
        server.workspace = ws
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        browser = playwright.chromium.launch(
            channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
        )
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.locator("#projects button").first.click()
            expect(page.locator("#editor")).to_be_visible()

            def click(selector):
                page.locator(selector).click()
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")

            rows = p.data["segments"]
            assert len(rows) == len(truth) == 24
            start = time.perf_counter()
            if mode == "flags":
                page.select_option("#flag", "any")
            elif mode == "priority":
                page.select_option("#riskFilter", "high")
            selected = page.locator("#rows tr[data-id]").evaluate_all("items=>items.map(t=>t.dataset.id)")
            # Every selected item gets one full, muted, real-time playback and a scripted decision.
            for sid in selected:
                click(f'#rows tr[data-id="{sid}"]')
                click("#listen")
                expect(page.locator("#listen")).to_have_attribute("aria-pressed", "false", timeout=8000)
                i = next(i for i, r in enumerate(rows) if r["id"] == sid)
                click("#exclude" if truth[i]["issue"] else "#keep")
            elapsed = round(time.perf_counter() - start, 3)
            for item, row in zip(truth, rows, strict=True):
                item.update(
                    selected=row["id"] in selected,
                    frames=row["end"] - row["start"],
                    flags=[f["type"] for f in row["flags"]],
                    risk=row.get("risk", {}).get("score"),
                )
            counts = {
                key: sum(t["issue"] == actual and t["selected"] == pred for t in truth)
                for key, actual, pred in [
                    ("tp", True, True),
                    ("tn", False, False),
                    ("fp", False, True),
                    ("fn", True, False),
                ]
            }
            total = sum(t["frames"] for t in truth if t["selected"]) / 32000
            assert elapsed >= total * 0.96
            result = {
                "mode": mode,
                "scripted_seconds": elapsed,
                "playback_seconds": total,
                "selected": len(selected),
                **counts,
            }
            # Collect labels for ALL rows after stopping the stopwatch, so that
            # review time stays comparable with the pre-T4 single-decision run.
            if mode == "priority":
                page.select_option("#riskFilter", "")
                for item, row in zip(truth, rows, strict=True):
                    click(f'#rows tr[data-id="{row["id"]}"]')
                    page.select_option("#feedback", "issue" if item["issue"] else "clear")
                    expect(page.locator("body")).to_have_attribute("aria-busy", "false")
                click("#statistics")
                expect(page.locator("#reviewStats")).to_contain_text("24 / 24 句")
                summary = ws.current.view()["review_stats"]
                assert summary["matrix"] == counts
                assert summary["active_ms"] > 0
                result["review_stats_with_labeling"] = summary
            print(result, flush=True)
            target = DATA / f"t4-review-{mode}-{time.time_ns()}.json"
            with target.open("x", encoding="utf8") as out:
                json.dump({**result, "cases": truth}, out, ensure_ascii=False, indent=2)
            print(target)
        finally:
            browser.close()
            server.shutdown()
            thread.join()
            ws.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["all", "flags", "priority"])
    evaluate(parser.parse_args().mode)
