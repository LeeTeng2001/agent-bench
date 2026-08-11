from agentbench.telemetry import telemetry_disabled


def test_telemetry_can_be_disabled_globally(monkeypatch) -> None:
    monkeypatch.setenv("OTEL_SDK_DISABLED", "TRUE")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318/v1/traces")

    assert telemetry_disabled()


def test_trace_exporter_none_disables_telemetry(monkeypatch) -> None:
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")

    assert telemetry_disabled()
