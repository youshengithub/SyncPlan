"""Worker Agent API 冒烟测试。

使用 FastAPI TestClient 测试 Agent 的 submit/status/cancel/health 端点。
"""

import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm_chain_rl.worker.agent import (
    GPUPool,
    TaskManager,
    TaskStatus,
    app,
    _gpu_ids,
    _task_manager,
)


@pytest.fixture(autouse=True)
def setup_agent():
    """为测试设置 Agent 全局状态。"""
    import llm_chain_rl.worker.agent as agent_mod

    agent_mod._gpu_ids = [0, 1, 2, 3]
    agent_mod._task_manager = TaskManager(GPUPool([0, 1, 2, 3]))
    agent_mod._start_time = time.time()
    agent_mod._shared_root = "/tmp"
    yield
    agent_mod._task_manager = None


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "hostname" in data
        assert data["gpu_total"] == 4
        assert data["gpu_available"] == 4
        assert data["tasks_running"] == 0

    def test_health_gpu_ids(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data["gpu_ids"] == [0, 1, 2, 3]


class TestSubmitEndpoint:
    def test_submit_returns_accepted(self, client):
        payload = {
            "run_id": "test_run",
            "iteration": 0,
            "episode_id": "ep_0000",
            "episode_dir": "/tmp/test_episodes/ep_0000",
            "fixed_match": {},
            "gpu": "0",
            "inference_endpoints_file": "",
            "env": {},
        }
        resp = client.post("/tasks/submit", json=payload)
        # 可能因为子进程启动失败而返回非 running 状态，但 API 本身应返回 200
        assert resp.status_code == 200
        data = resp.json()
        assert "task_id" in data
        assert data["status"] in ("running", "failed")
        assert data["gpu_assigned"] == "0"

    def test_submit_503_when_no_gpu(self, client):
        """当所有 GPU 都被占用时应返回 503。"""
        import llm_chain_rl.worker.agent as agent_mod

        # 使用只有 1 个 GPU 的池
        agent_mod._task_manager = TaskManager(GPUPool([0]))

        # 第一次提交
        payload = {
            "run_id": "test_run",
            "iteration": 0,
            "episode_id": "ep_0001",
            "episode_dir": "/tmp/test_episodes/ep_0001",
        }
        resp1 = client.post("/tasks/submit", json=payload)
        assert resp1.status_code == 200

        # 第二次提交应该 503（GPU 已被占用）
        payload["episode_id"] = "ep_0002"
        payload["episode_dir"] = "/tmp/test_episodes/ep_0002"
        resp2 = client.post("/tasks/submit", json=payload)
        assert resp2.status_code == 503


class TestStatusEndpoint:
    def test_status_404_for_unknown_task(self, client):
        resp = client.get("/tasks/nonexistent/status")
        assert resp.status_code == 404

    def test_status_returns_task_info(self, client):
        # 先提交一个任务
        payload = {
            "run_id": "test_run",
            "iteration": 0,
            "episode_id": "ep_status_test",
            "episode_dir": "/tmp/test_episodes/ep_status_test",
        }
        submit_resp = client.post("/tasks/submit", json=payload)
        task_id = submit_resp.json()["task_id"]

        # 查询状态
        resp = client.get(f"/tasks/{task_id}/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == task_id
        assert data["episode_dir"] == "/tmp/test_episodes/ep_status_test"


class TestCancelEndpoint:
    def test_cancel_404_for_unknown_task(self, client):
        resp = client.post("/tasks/nonexistent/cancel")
        assert resp.status_code == 404

    def test_cancel_returns_cancelled(self, client):
        # 先提交一个任务
        payload = {
            "run_id": "test_run",
            "iteration": 0,
            "episode_id": "ep_cancel_test",
            "episode_dir": "/tmp/test_episodes/ep_cancel_test",
        }
        submit_resp = client.post("/tasks/submit", json=payload)
        task_id = submit_resp.json()["task_id"]

        # 取消
        resp = client.post(f"/tasks/{task_id}/cancel")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in ("cancelled", "failed", "done")
