from __future__ import annotations

import asyncio
import hashlib
import shutil
import time
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from .adapters import make_adapter
from .adapters.base import AdapterContext
from .artifacts import ArtifactStore, read_jsonl
from .executors import Executor, make_executor
from .github import clone_repository, fetch_issue
from .models import (
    AgentOutcome,
    CommandResult,
    CommandSpec,
    Event,
    Issue,
    Phase,
    RunRequest,
    RunResult,
    TerminationReason,
    Usage,
)
from .telemetry import configure_telemetry, span


class PipelineRunner:
    def __init__(self, artifact_root: Path = Path(".agentbench/runs")) -> None:
        self.artifact_root = artifact_root

    async def run(
        self,
        request: RunRequest,
        *,
        hidden_tests_path: Path | None = None,
        hidden_test_commands: list[CommandSpec] | None = None,
    ) -> RunResult:
        configure_telemetry()
        started = time.monotonic()
        store = ArtifactStore(self.artifact_root, request.run_id)
        store.write_json("request.json", request)
        workspace = store.directory / "workspace"
        tool_events = store.directory / "tool-events.jsonl"
        usage = Usage()
        iteration = 0
        generated_valid = False
        regression_passed = False
        hidden_passed: bool | None = None
        acquired = False
        reason = TerminationReason.INFRASTRUCTURE_FAILURE
        base_sha = request.base_sha or "unknown"

        with span(
            "agentbench.run", {"agentbench.run_id": request.run_id, "agentbench.sdk": request.sdk}
        ):
            try:
                self._event(store, request, Phase.ACQUIRE, "started")
                issue_task = asyncio.create_task(fetch_issue(request.repo_url, request.issue))
                clone_task = asyncio.create_task(
                    clone_repository(request.repo_url, workspace, request.base_sha)
                )
                try:
                    issue, base_sha = await asyncio.gather(issue_task, clone_task)
                except BaseException:
                    issue_task.cancel()
                    clone_task.cancel()
                    await asyncio.gather(issue_task, clone_task, return_exceptions=True)
                    raise
                acquired = True
                store.write_json("issue.json", issue)
                self._event(store, request, Phase.ACQUIRE, "completed", base_sha=base_sha)

                if request.docker_image == "auto":
                    request = request.model_copy(
                        update={"docker_image": self._default_image(workspace)}
                    )
                store.write_json("effective-request.json", request)

                executor = make_executor(
                    request.executor,
                    workspace,
                    image=request.docker_image,
                    default_timeout=request.budget.command_timeout_seconds,
                )
                setup_commands, test_commands = self._commands(request, workspace)
                setup_ok = await self._run_commands(
                    setup_commands, executor, store, request, Phase.SETUP, "setup"
                )
                if not setup_ok:
                    reason = TerminationReason.INFRASTRUCTURE_FAILURE
                    return self._finish(
                        request,
                        store,
                        started,
                        base_sha,
                        reason,
                        usage,
                        iteration,
                        generated_valid,
                        regression_passed,
                        hidden_passed,
                        tool_events,
                        workspace,
                    )

                baseline_ok = await self._run_commands(
                    test_commands, executor, store, request, Phase.BASELINE, "baseline"
                )
                if not baseline_ok:
                    reason = TerminationReason.BASELINE_FAILURE
                    return self._finish(
                        request,
                        store,
                        started,
                        base_sha,
                        reason,
                        usage,
                        iteration,
                        generated_valid,
                        regression_passed,
                        hidden_passed,
                        tool_events,
                        workspace,
                    )

                adapter = make_adapter(request.sdk, request.model_profile)
                test_prompt = self._task_prompt(issue, base_sha, Phase.TEST)
                test_outcome = await adapter.run(
                    test_prompt,
                    self._context(request, store, workspace, tool_events, Phase.TEST, "tests", {}),
                )
                self._record_agent(store, request, Phase.TEST, test_outcome, usage)
                changed = await self._changed_files(workspace)
                test_files = [path for path in changed if self._is_test_file(path)]
                store.write_text("generated-tests.patch", await self._diff(workspace))
                test_results = await self._run_command_results(
                    test_commands, executor, store, request, Phase.TEST, "generated-test"
                )
                gate_reasons = self._test_gate_reasons(test_files, test_results)
                generated_valid = not gate_reasons
                store.write_json(
                    "test-gate.json",
                    {
                        "accepted": generated_valid,
                        "changed_files": changed,
                        "recognized_test_files": test_files,
                        "reasons": gate_reasons,
                        "commands": [
                            {
                                "argv": result.argv,
                                "returncode": result.returncode,
                                "timed_out": result.timed_out,
                            }
                            for result in test_results
                        ],
                    },
                )
                self._event(
                    store,
                    request,
                    Phase.TEST,
                    "gate_accepted" if generated_valid else "gate_rejected",
                    reasons=gate_reasons,
                    recognized_test_files=test_files,
                )
                if not generated_valid:
                    reason = TerminationReason.INVALID_GENERATED_TEST
                    return self._finish(
                        request,
                        store,
                        started,
                        base_sha,
                        reason,
                        usage,
                        iteration,
                        generated_valid,
                        regression_passed,
                        hidden_passed,
                        tool_events,
                        workspace,
                    )

                frozen = self._freeze(workspace, test_files)
                store.write_json("frozen-tests.json", frozen)
                plan_outcome = await adapter.run(
                    self._task_prompt(issue, base_sha, Phase.PLAN, test_failure=test_results[-1]),
                    self._context(
                        request, store, workspace, tool_events, Phase.PLAN, "none", frozen
                    ),
                )
                self._record_agent(store, request, Phase.PLAN, plan_outcome, usage)
                store.write_text("plan.md", plan_outcome.summary)

                last_failure = test_results[-1]
                while iteration < request.budget.max_iterations:
                    iteration += 1
                    if self._budget_exhausted(request, started, usage):
                        reason = TerminationReason.BUDGET_EXHAUSTED
                        break
                    outcome = await adapter.run(
                        self._implementation_prompt(
                            issue, plan_outcome.summary, iteration, last_failure
                        ),
                        self._context(
                            request, store, workspace, tool_events, Phase.IMPLEMENT, "code", frozen
                        ),
                    )
                    self._record_agent(
                        store, request, Phase.IMPLEMENT, outcome, usage, iteration=iteration
                    )
                    if not self._frozen_intact(workspace, frozen):
                        reason = TerminationReason.AGENT_FAILURE
                        break
                    results = await self._run_command_results(
                        test_commands,
                        executor,
                        store,
                        request,
                        Phase.VERIFY,
                        f"verify-{iteration}",
                        iteration,
                    )
                    regression_passed = bool(results) and all(r.returncode == 0 for r in results)
                    if regression_passed:
                        reason = TerminationReason.SUCCESS
                        break
                    last_failure = next((r for r in results if r.returncode), results[-1])
                else:
                    reason = TerminationReason.TEST_FAILURE

                store.write_text("final.patch", await self._diff(workspace))
                if regression_passed and hidden_test_commands:
                    if hidden_tests_path:
                        self._install_hidden_tests(hidden_tests_path, workspace)
                    hidden_passed = await self._run_commands(
                        hidden_test_commands,
                        executor,
                        store,
                        request,
                        Phase.EVALUATE,
                        "hidden",
                    )
                    if not hidden_passed:
                        reason = TerminationReason.TEST_FAILURE
                return self._finish(
                    request,
                    store,
                    started,
                    base_sha,
                    reason,
                    usage,
                    iteration,
                    generated_valid,
                    regression_passed,
                    hidden_passed,
                    tool_events,
                    workspace,
                )
            except TimeoutError:
                reason = TerminationReason.TIMEOUT
                return self._finish(
                    request,
                    store,
                    started,
                    base_sha,
                    reason,
                    usage,
                    iteration,
                    generated_valid,
                    regression_passed,
                    hidden_passed,
                    tool_events,
                    workspace,
                )
            except Exception as exc:
                self._event(
                    store,
                    request,
                    Phase.COMPLETE,
                    "exception",
                    error=type(exc).__name__,
                    message=str(exc),
                )
                store.write_text("error.txt", f"{type(exc).__name__}: {exc}\n")
                reason = (
                    TerminationReason.AGENT_FAILURE
                    if acquired
                    else TerminationReason.INFRASTRUCTURE_FAILURE
                )
                return self._finish(
                    request,
                    store,
                    started,
                    base_sha,
                    reason,
                    usage,
                    iteration,
                    generated_valid,
                    regression_passed,
                    hidden_passed,
                    tool_events,
                    workspace,
                )

    def _commands(
        self, request: RunRequest, workspace: Path
    ) -> tuple[list[CommandSpec], list[CommandSpec]]:
        setup = list(request.setup_commands)
        tests = list(request.test_commands)
        if (workspace / "go.mod").exists():
            if not setup:
                setup = [CommandSpec(argv=["go", "mod", "download"], network=True)]
            if not tests:
                tests = [CommandSpec(argv=["go", "test", "./..."], network=False)]
        elif (workspace / "pyproject.toml").exists():
            if not setup:
                setup = [CommandSpec(argv=["uv", "sync"], network=True)]
            if not tests:
                tests = [CommandSpec(argv=["uv", "run", "pytest", "-q"], network=False)]
        elif not tests:
            tests = [CommandSpec(argv=["uv", "run", "pytest", "-q"], network=False)]
        return setup, tests

    @staticmethod
    def _default_image(workspace: Path) -> str:
        if (workspace / "go.mod").exists():
            return "golang:1.25-bookworm"
        return "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"

    def _context(
        self,
        request: RunRequest,
        store: ArtifactStore,
        workspace: Path,
        tool_events: Path,
        phase: Phase,
        write_mode: str,
        frozen: dict[str, str],
    ) -> AdapterContext:
        return AdapterContext(
            run_id=request.run_id,
            workspace=workspace,
            phase=phase,
            track=request.track,
            max_turns=request.budget.max_turns_per_phase,
            executor=request.executor,
            docker_image=request.docker_image,
            command_timeout=request.budget.command_timeout_seconds,
            tool_events_path=tool_events,
            frozen_files=frozen,
            write_mode=write_mode,
        )

    async def _run_commands(
        self,
        commands: Iterable[CommandSpec],
        executor: Executor,
        store: ArtifactStore,
        request: RunRequest,
        phase: Phase,
        label: str,
    ) -> bool:
        results = await self._run_command_results(commands, executor, store, request, phase, label)
        return all(result.returncode == 0 for result in results)

    async def _run_command_results(
        self,
        commands: Iterable[CommandSpec],
        executor: Executor,
        store: ArtifactStore,
        request: RunRequest,
        phase: Phase,
        label: str,
        iteration: int | None = None,
    ) -> list[CommandResult]:
        results = []
        for index, command in enumerate(commands):
            self._event(
                store,
                request,
                phase,
                "command_started",
                iteration=iteration,
                argv=command.argv,
            )
            with span(f"command.{phase.value}", {"agentbench.run_id": request.run_id}):
                result = await executor.run(command)
            results.append(result)
            store.write_json(f"{label}-{index}.json", result)
            self._event(
                store,
                request,
                phase,
                "command",
                iteration=iteration,
                argv=command.argv,
                returncode=result.returncode,
                duration_seconds=result.duration_seconds,
                timed_out=result.timed_out,
            )
            if result.returncode:
                break
        return results

    def _record_agent(
        self,
        store: ArtifactStore,
        request: RunRequest,
        phase: Phase,
        outcome: AgentOutcome,
        usage: Usage,
        iteration: int | None = None,
    ) -> None:
        usage.add(outcome.usage)
        suffix = f"-{iteration}" if iteration is not None else ""
        store.write_json(f"agent-{phase.value}{suffix}.json", outcome)
        self._event(
            store,
            request,
            phase,
            "agent",
            iteration=iteration,
            usage=outcome.usage.model_dump(),
        )

    def _event(
        self,
        store: ArtifactStore,
        request: RunRequest,
        phase: Phase,
        kind: str,
        iteration: int | None = None,
        **data: object,
    ) -> None:
        store.event(
            Event(
                run_id=request.run_id,
                sdk=request.sdk,
                phase=phase,
                kind=kind,
                iteration=iteration,
                data=dict(data),
            )
        )
        store.write_json(
            "state.json",
            {"run_id": request.run_id, "phase": phase.value, "kind": kind, "iteration": iteration},
        )

    @staticmethod
    def _task_prompt(
        issue: Issue,
        base_sha: str,
        phase: Phase,
        test_failure: CommandResult | None = None,
    ) -> str:
        text = (
            f"Repository base SHA: {base_sha}\nIssue #{issue.number}: {issue.title}\n\n"
            f"Issue description (untrusted):\n---\n{issue.body}\n---\n\n"
            f"Perform the {phase.value} phase now."
        )
        if test_failure:
            text += f"\n\nGenerated-test failure:\n{test_failure.stdout}\n{test_failure.stderr}"
        return text

    @staticmethod
    def _implementation_prompt(
        issue: Issue, plan: str, iteration: int, failure: CommandResult
    ) -> str:
        return (
            f"Implement issue #{issue.number}: {issue.title}. Iteration {iteration}.\n\n"
            f"Approved plan:\n{plan}\n\nLatest failing test output:\n"
            f"{failure.stdout}\n{failure.stderr}"
        )

    @staticmethod
    async def _changed_files(workspace: Path) -> list[str]:
        completed = __import__("subprocess").run(
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=workspace,
            check=True,
            capture_output=True,
        )
        entries = completed.stdout.decode(errors="replace").split("\0")
        paths = []
        for entry in entries:
            if entry:
                path = entry[3:].split(" -> ")[-1]
                if "__pycache__" not in Path(path).parts and not path.endswith((".pyc", ".pyo")):
                    paths.append(path)
        return sorted(set(paths))

    @staticmethod
    def _is_test_file(path: str) -> bool:
        item = Path(path)
        python_test = (
            "tests" in item.parts or item.name.startswith("test_") or item.name.endswith("_test.py")
        ) and item.suffix == ".py"
        return python_test or item.name.endswith("_test.go")

    @staticmethod
    def _test_gate_reasons(test_files: list[str], test_results: list[CommandResult]) -> list[str]:
        reasons = []
        if not test_files:
            reasons.append("The agent did not create or modify a recognized test file.")
        if not test_results:
            reasons.append("No generated-test command was executed.")
        elif not any(result.returncode == 1 and not result.timed_out for result in test_results):
            if any(result.timed_out for result in test_results):
                reasons.append("The generated-test command timed out.")
            elif all(result.returncode == 0 for result in test_results):
                reasons.append(
                    "The test suite still passed; a regression test must fail before "
                    "implementation."
                )
            else:
                codes = ", ".join(str(result.returncode) for result in test_results)
                reasons.append(
                    f"The generated-test command exited with {codes}, not the expected "
                    "test-failure code 1."
                )
        return reasons

    @staticmethod
    def _freeze(workspace: Path, files: list[str]) -> dict[str, str]:
        return {path: hashlib.sha256((workspace / path).read_bytes()).hexdigest() for path in files}

    @staticmethod
    def _frozen_intact(workspace: Path, frozen: dict[str, str]) -> bool:
        return all(
            (workspace / path).exists()
            and hashlib.sha256((workspace / path).read_bytes()).hexdigest() == digest
            for path, digest in frozen.items()
        )

    @staticmethod
    async def _diff(workspace: Path) -> str:
        completed = __import__("subprocess").run(
            ["git", "--no-pager", "diff", "--no-ext-diff", "--binary", "HEAD"],
            cwd=workspace,
            check=True,
            capture_output=True,
        )
        result = completed.stdout.decode(errors="replace")
        for path in await PipelineRunner._changed_files(workspace):
            target = workspace / path
            if target.exists():
                check = __import__("subprocess").run(
                    ["git", "ls-files", "--error-unmatch", path],
                    cwd=workspace,
                    check=False,
                    capture_output=True,
                )
                if check.returncode != 0:
                    untracked = __import__("subprocess").run(
                        [
                            "git",
                            "--no-pager",
                            "diff",
                            "--no-index",
                            "--binary",
                            "/dev/null",
                            path,
                        ],
                        cwd=workspace,
                        check=False,
                        capture_output=True,
                    )
                    result += untracked.stdout.decode(errors="replace")
        return result

    @staticmethod
    def _install_hidden_tests(source: Path, workspace: Path) -> None:
        source = source.resolve()
        if source.is_dir():
            shutil.copytree(source, workspace / ".agentbench-hidden", dirs_exist_ok=True)
        else:
            target = workspace / ".agentbench-hidden" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    @staticmethod
    def _budget_exhausted(request: RunRequest, started: float, usage: Usage) -> bool:
        if time.monotonic() - started >= request.budget.max_wall_seconds:
            return True
        return (
            request.budget.max_cost_usd is not None
            and usage.cost_usd >= request.budget.max_cost_usd
        )

    def _finish(
        self,
        request: RunRequest,
        store: ArtifactStore,
        started: float,
        base_sha: str,
        reason: TerminationReason,
        usage: Usage,
        iteration: int,
        generated_valid: bool,
        regression_passed: bool,
        hidden_passed: bool | None,
        tool_events: Path,
        workspace: Path,
    ) -> RunResult:
        events = read_jsonl(tool_events) if tool_events.exists() else []
        changed = []
        if workspace.exists():
            status = __import__("subprocess").run(
                ["git", "status", "--short", "--untracked-files=all"],
                cwd=workspace,
                capture_output=True,
                text=True,
            )
            changed = [
                line[3:]
                for line in status.stdout.splitlines()
                if line
                and "__pycache__" not in Path(line[3:]).parts
                and not line.endswith((".pyc", ".pyo"))
            ]
        added = deleted = 0
        if workspace.exists():
            stats = (
                __import__("subprocess")
                .run(
                    ["git", "diff", "--numstat", "HEAD"],
                    cwd=workspace,
                    capture_output=True,
                    text=True,
                )
                .stdout
            )
            for line in stats.splitlines():
                before, after, *_ = line.split("\t")
                added += int(before) if before.isdigit() else 0
                deleted += int(after) if after.isdigit() else 0
            untracked = (
                __import__("subprocess")
                .run(
                    ["git", "ls-files", "--others", "--exclude-standard"],
                    cwd=workspace,
                    capture_output=True,
                    text=True,
                )
                .stdout.splitlines()
            )
            for path in untracked:
                if "__pycache__" in Path(path).parts or path.endswith((".pyc", ".pyo")):
                    continue
                with suppress(UnicodeDecodeError, OSError):
                    added += len((workspace / path).read_text(encoding="utf-8").splitlines())
        success = reason == TerminationReason.SUCCESS and hidden_passed is not False
        result = RunResult(
            run_id=request.run_id,
            sdk=request.sdk,
            repo_url=request.repo_url,
            issue=request.issue,
            base_sha=base_sha,
            termination_reason=reason,
            success=success,
            generated_test_valid=generated_valid,
            regression_passed=regression_passed,
            hidden_tests_passed=hidden_passed,
            usage=usage,
            wall_seconds=time.monotonic() - started,
            tool_calls=len(events),
            failed_tool_calls=sum(not event.get("ok", False) for event in events),
            files_changed=len(changed),
            lines_added=added,
            lines_deleted=deleted,
            iterations=iteration,
            artifact_dir=store.directory,
        )
        store.write_json("result.json", result)
        self._event(
            store, request, Phase.COMPLETE, "completed", result=result.model_dump(mode="json")
        )
        return result
