"""Legendary L-09/L-10: контракт локального хука и CI."""

from pathlib import Path
import shlex
import socket

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_commit_and_ci_run_full_offline_suite():
    import yaml

    hook_config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hook = next(h for repo in hook_config["repos"] if repo["repo"] == "local"
                for h in repo["hooks"] if h["id"] == "pytest")
    assert hook["always_run"] and not hook["pass_filenames"]
    command = shlex.split(hook["entry"])
    assert command == ["uv", "run", "--offline", "--no-sync", "pytest", "-q"]

    workflow = yaml.load((ROOT / ".github/workflows/pytest.yml").read_text(), Loader=yaml.BaseLoader)
    assert {"push", "pull_request"} <= set(workflow["on"])
    steps = workflow["jobs"]["test"]["steps"]
    commands = [shlex.split(step["run"]) for step in steps if "run" in step]
    assert commands[-1] == command
    assert any(cmd[:2] == ["uv", "sync"] and "--locked" in cmd for cmd in commands[:-1])


def test_pytest_blocks_network_sockets():
    from pytest_socket import SocketBlockedError

    # Проверяем запрет при создании сокета, без попытки установить соединение.
    with pytest.raises(SocketBlockedError):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            pass
