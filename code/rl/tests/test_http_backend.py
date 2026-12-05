"""HTTPLauncherBackend 冒烟测试。

使用 mock 模拟 Worker Agent 响应，测试 HTTPLauncherBackend 的 launch/wait/cancel。
"""

import time
from unittest.mock import MagicMock, patch

import pytest

from llm_chain_rl.config.gpu_plan import NodeSlot, parse_gpu_plan
from llm_chain_rl.launcher.http_backend import (
    HTTPLauncherBackend,
    build_rollout_specs,
)
from llm_chain_rl.launcher.launcher import RolloutSpec


class TestParseGpuPlan:
    def test_default_plan(self):
        nodes = parse_gpu_plan(None)
        assert len(nodes) == 4
        assert nodes[0].host == "29.77.192.17"
        assert nodes[0].gpu_ids == list(range(8))
        assert nodes[1].host == "29.77.193.174"
        assert nodes[2].host == "29.77.213.174"
        assert nodes[3].host == "29.77.192.90"

    def test_single_node_debug(self):
        nodes = parse_gpu_plan("localhost:0-7")
        assert len(nodes) == 1
        assert nodes[0].host == "localhost"
        assert nodes[0].gpu_ids == list(range(8))

    def test_custom_plan(self):
        nodes = parse_gpu_plan("10.0.0.1:0-3,10.0.0.2:4-7")
        assert len(nodes) == 2
        assert nodes[0].host == "10.0.0.1"
        assert nodes[0].gpu_ids == [0, 1, 2, 3]
        assert nodes[1].host == "10.0.0.2"
        assert nodes[1].gpu_ids == [4, 5, 6, 7]

    def test_node_slot_base_url(self):
        node = NodeSlot(host="192.168.1.1", port=8090, gpu_ids=[0, 1])
        assert node.base_url == "http://192.168.1.1:8090"

    def test_empty_plan_uses_default(self):
        nodes = parse_gpu_plan("")
        assert len(nodes) == 4


class TestBuildRolloutSpecs:
    def test_basic_spec_generation(self):
        nodes = [
            NodeSlot(host="10.0.0.1", port=8090, gpu_ids=[0, 1, 2, 3]),
            NodeSlot(host="10.0.0.2", port=8090, gpu_ids=[0, 1, 2, 3]),
        ]
        specs = build_rollout_specs(
            run_id="test_run",
            iteration=0,
            episodes_per_iter=8,
            nodes=nodes,
        )
        assert len(specs) == 8
        # 检查 episode_id 格式
        assert specs[0].episode_id == "ep_0000_0000"
        assert specs[7].episode_id == "ep_0000_0007"
        # 检查 GPU 分配（轮转）
        assert specs[0].gpu == "0"
        assert specs[4].gpu == "0"  # 第二个节点的第一个 GPU

    def test_target_host_in_env(self):
        nodes = [
            NodeSlot(host="10.0.0.1", port=8090, gpu_ids=[0, 1]),
        ]
        specs = build_rollout_specs(
            run_id="test_run",
            iteration=1,
            episodes_per_iter=2,
            nodes=nodes,
        )
        assert specs[0].env["TARGET_HOST"] == "10.0.0.1"
        assert specs[1].env["TARGET_HOST"] == "10.0.0.1"


class TestHTTPLauncherBackend:
    def test_init_with_gpu_plan(self):
        backend = HTTPLauncherBackend(gpu_plan="localhost:0-3")
        assert len(backend.nodes) == 1
        assert backend.nodes[0].host == "localhost"

    def test_init_with_nodes(self):
        nodes = [NodeSlot(host="10.0.0.1", port=8090, gpu_ids=[0])]
        backend = HTTPLauncherBackend(nodes=nodes)
        assert backend.nodes == nodes

    @patch("llm_chain_rl.launcher.http_backend.requests.Session.post")
    def test_launch_success(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "task_id": "abc123",
            "status": "running",
            "gpu_assigned": "0",
        }
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        nodes = [NodeSlot(host="10.0.0.1", port=8090, gpu_ids=[0])]
        backend = HTTPLauncherBackend(nodes=nodes)

        spec = RolloutSpec(
            run_id="test",
            iteration=0,
            episode_id="ep_0000",
            episode_dir="/tmp/ep_0000",
            env={"TARGET_HOST": "10.0.0.1"},
        )
        handle = backend.launch(spec)
        assert handle.backend_data["task_id"] == "abc123"
        assert handle.backend_data["node_host"] == "10.0.0.1"

    @patch("llm_chain_rl.launcher.http_backend.requests.Session.get")
    def test_wait_done(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "done"}
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        nodes = [NodeSlot(host="10.0.0.1", port=8090, gpu_ids=[0])]
        backend = HTTPLauncherBackend(nodes=nodes)

        from llm_chain_rl.launcher.launcher import LaunchHandle
        handle = LaunchHandle(
            spec=RolloutSpec(run_id="t", iteration=0, episode_id="e", episode_dir="/tmp/e"),
            backend_data={
                "task_id": "abc123",
                "node_base_url": "http://10.0.0.1:8090",
            },
        )
        rc = backend.wait(handle, timeout=5.0)
        assert rc == 0

    @patch("llm_chain_rl.launcher.http_backend.requests.Session.get")
    def test_health_check_all(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        nodes = [
            NodeSlot(host="10.0.0.1", port=8090, gpu_ids=[0]),
            NodeSlot(host="10.0.0.2", port=8090, gpu_ids=[0]),
        ]
        backend = HTTPLauncherBackend(nodes=nodes)
        results = backend.health_check_all()
        assert results["10.0.0.1"] is True
        assert results["10.0.0.2"] is True
