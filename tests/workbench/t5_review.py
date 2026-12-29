"""Compare equal work: 24 complete real-time playbacks, independent labels, and decisions."""

import argparse
import json
import os
import runpy
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from dataset_workbench.project import Project
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"
fixture = runpy.run_path(str(Path(__file__).with_name("review_benchmark.py")))["fixture"]


def evaluate(mode):
    from playwright.sync_api import sync_playwright

    with (
        tempfile.TemporaryDirectory(dir=DATA) as tmp,
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        sync_playwright() as playwright,
    ):
        folder = Path(tmp)
        source, sub, truth = fixture(folder)
        ws = Workspace(folder, folder)
        p = Project.create(ws.projects, source, subtitle=sub)
        rows = p.data["segments"]
        duration = sum(r["end"] - r["start"] for r in rows) / 32000
        assert len(truth) == len(rows) == 24
        server.workspace = ws
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        browser = playwright.chromium.launch(
            channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
        )
        try:
            errors = []
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(10000)
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.locator("#projects button").first.click()
            page.locator("#editor").wait_for()
            inputs = 0

            def act(selector, value=None, *, key=False):
                nonlocal inputs
                if key:
                    page.keyboard.press(selector)
                elif value is not None:
                    page.select_option(selector, value)
                else:
                    page.click(selector)
                inputs += 1
                page.wait_for_selector('body[aria-busy="false"]', state="attached")

            start = time.perf_counter()
            if mode == "queue":
                act("#startQueue")
            for index, (item, row) in enumerate(zip(truth, rows, strict=True)):
                issue = item["issue"]
                if mode == "queue":
                    assert page.locator("#reviewDesk").get_attribute("data-id") == row["id"]
                    page.wait_for_selector('#deskAudio[data-ended="true"]')
                    act("w" if issue else "q", key=True)
                    act("x" if issue else "k", key=True)
                else:
                    if index:
                        act(f'#rows tr[data-id="{row["id"]}"]')
                    act("#listen")
                    page.wait_for_selector('#listen[aria-pressed="false"]')
                    act("#feedback", "issue" if issue else "clear")
                    act("#exclude" if issue else "#keep")
            elapsed = time.perf_counter() - start
            assert elapsed >= duration * 0.98 and not errors, errors
            project = ws.dispatch("open", {"project": p.data["id"]})
            for item, row in zip(truth, project["segments"], strict=True):
                assert row["feedback"]["label"] == ("issue" if item["issue"] else "clear")
                assert row["review"] == ("exclude" if item["issue"] else "keep")
            stats = project["review_stats"]
            assert stats["labels"] == stats["timed_segments"] == 24
            result = {
                "mode": mode,
                "synthetic": True,
                "human": False,
                "rows": len(rows),
                "input_actions": inputs,
                "scripted_seconds": round(elapsed, 3),
                "playback_seconds": duration,
                "overhead_seconds": round(elapsed - duration, 3),
                "saved_revisions": project["revision"],
                "stats": stats,
            }
            path = DATA / f"t5-review-{mode}-{time.time_ns()}.json"
            with path.open("x", encoding="utf8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(path, result)
        finally:
            browser.close()
            server.shutdown()
            thread.join()
            ws.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["standard", "queue"])
    evaluate(parser.parse_args().mode)
