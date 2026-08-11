from subprocess import CompletedProcess

from agentbench.executors import docker_user


def test_rootless_docker_uses_namespace_root(monkeypatch) -> None:
    docker_user.cache_clear()
    monkeypatch.setattr(
        "agentbench.executors.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(args=[], returncode=0, stdout='["name=rootless"]'),
    )

    assert docker_user() == "0:0"
    docker_user.cache_clear()


def test_rootful_docker_uses_host_identity(monkeypatch) -> None:
    docker_user.cache_clear()
    monkeypatch.setattr(
        "agentbench.executors.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(args=[], returncode=0, stdout='["name=seccomp"]'),
    )
    monkeypatch.setattr("agentbench.executors.os.getuid", lambda: 123)
    monkeypatch.setattr("agentbench.executors.os.getgid", lambda: 456)

    assert docker_user() == "123:456"
    docker_user.cache_clear()
