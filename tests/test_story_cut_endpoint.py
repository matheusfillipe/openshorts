"""HTTP tests for /api/story-cut, with the cut process stubbed at subprocess.Popen."""

import asyncio
import json
import os

import httpx
import pytest

app_module = pytest.importorskip("app")


def _request(method, path, json_body=None):
    async def _do():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, json=json_body)
    return asyncio.run(_do())


class FakeProc:
    def __init__(self, running):
        self.running = running

    def poll(self):
        return None if self.running else 0


@pytest.fixture
def started(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "_story_jobs", {})
    monkeypatch.setattr(app_module, "assert_public_url", lambda url: url)
    calls = []

    def popen(cmd, **kw):
        calls.append(cmd)
        return FakeProc(running=True)

    monkeypatch.setattr(app_module.subprocess, "Popen", popen)
    return calls


def test_a_url_starts_one_cut_and_a_second_waits(started):
    resp = _request("POST", "/api/story-cut", {"url": "https://example.com/v.mp4", "minutes": 3})
    assert resp.status_code == 200
    assert started[0][3:5] == ["https://example.com/v.mp4", os.path.join(
        app_module.OUTPUT_DIR, resp.json()["job_id"], "story.mp4")]
    assert _request("POST", "/api/story-cut", {"url": "https://example.com/w.mp4"}).status_code == 409


def test_a_request_without_a_source_or_with_a_wild_length_is_refused(started):
    assert _request("POST", "/api/story-cut", {}).status_code == 400
    assert _request("POST", "/api/story-cut", {"url": "https://e.com/v", "minutes": 600}).status_code == 400
    assert not started


def test_a_finished_cut_reports_its_video_and_shots(started, tmp_path):
    job_id = _request("POST", "/api/story-cut", {"url": "https://example.com/v.mp4"}).json()["job_id"]
    assert _request("GET", f"/api/story-cut/{job_id}").json()["status"] == "processing"
    app_module._story_jobs[job_id]["proc"].running = False
    (tmp_path / job_id / "work").mkdir()
    (tmp_path / job_id / "story.plan.json").write_text(json.dumps(
        {"logline": "x", "shots": [{"start": 1, "end": 4, "role": "hook", "why": ""}], "seconds": 3}))
    data = _request("GET", f"/api/story-cut/{job_id}").json()
    assert data["status"] == "completed"
    assert data["video_url"] == f"/videos/{job_id}/story.mp4"
    assert not (tmp_path / job_id / "work").exists()


def test_an_unknown_cut_is_404(started):
    assert _request("GET", "/api/story-cut/nope").status_code == 404
