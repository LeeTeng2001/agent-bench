from __future__ import annotations

import os
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path

from .models import CommandResult, CommandSpec

MAX_CAPTURE_BYTES = 1_000_000


class Executor(ABC):
    def __init__(self, workspace: Path, default_timeout: int = 600) -> None:
        self.workspace = workspace.resolve()
        self.default_timeout = default_timeout

    @abstractmethod
    async def run(self, spec: CommandSpec) -> CommandResult: ...

    async def _run_process(
        self,
        argv: list[str],
        spec: CommandSpec,
        started: float,
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        return self._run_process_sync(argv, spec, started, cwd, env)

    def _run_process_sync(
        self,
        argv: list[str],
        spec: CommandSpec,
        started: float,
        cwd: Path | None,
        env: dict[str, str] | None,
    ) -> CommandResult:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(
                timeout=spec.timeout_seconds or self.default_timeout
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        return CommandResult(
            argv=spec.argv,
            returncode=(process.returncode or 0) if not timed_out else 124,
            stdout=stdout[-MAX_CAPTURE_BYTES:].decode(errors="replace"),
            stderr=stderr[-MAX_CAPTURE_BYTES:].decode(errors="replace"),
            duration_seconds=time.monotonic() - started,
            timed_out=timed_out,
        )


class LocalExecutor(Executor):
    async def run(self, spec: CommandSpec) -> CommandResult:
        started = time.monotonic()
        env = os.environ.copy()
        env.update({"CI": "1", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        return await self._run_process(spec.argv, spec, started, cwd=self.workspace, env=env)


class DockerExecutor(Executor):
    def __init__(self, workspace: Path, image: str, default_timeout: int = 600) -> None:
        super().__init__(workspace, default_timeout)
        self.image = image

    async def run(self, spec: CommandSpec) -> CommandResult:
        started = time.monotonic()
        network = "bridge" if spec.network else "none"
        cache = (self.workspace.parent / "executor-cache").resolve()
        cache.mkdir(parents=True, exist_ok=True)
        argv = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{getattr(os, 'getuid', lambda: 1000)()}:{getattr(os, 'getgid', lambda: 1000)()}",
            "--network",
            network,
            "--cpus",
            "2",
            "--memory",
            "4g",
            "--pids-limit",
            "512",
            "--security-opt",
            "no-new-privileges",
            "-e",
            "CI=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "UV_CACHE_DIR=/cache/uv",
            "-e",
            "GOCACHE=/cache/go-build",
            "-e",
            "GOMODCACHE=/cache/go-mod",
            "-e",
            "npm_config_cache=/cache/npm",
            "-e",
            "UV_PROJECT_ENVIRONMENT=/workspace/.venv",
            "-v",
            f"{self.workspace}:/workspace",
            "-v",
            f"{cache}:/cache",
            "-w",
            "/workspace",
            self.image,
            *spec.argv,
        ]
        return await self._run_process(argv, spec, started)


def make_executor(kind: str, workspace: Path, *, image: str, default_timeout: int) -> Executor:
    if kind == "docker":
        return DockerExecutor(workspace, image, default_timeout)
    if kind == "local":
        return LocalExecutor(workspace, default_timeout)
    raise ValueError(f"unknown executor {kind!r}")
