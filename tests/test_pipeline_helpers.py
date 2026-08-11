from pathlib import Path

from agentbench.pipeline import PipelineRunner


def test_test_file_detection() -> None:
    assert PipelineRunner._is_test_file("tests/test_widget.py")
    assert PipelineRunner._is_test_file("pkg/widget_test.py")
    assert not PipelineRunner._is_test_file("src/widget.py")


def test_freeze_and_integrity(tmp_path: Path) -> None:
    path = tmp_path / "tests" / "test_x.py"
    path.parent.mkdir()
    path.write_text("one")
    frozen = PipelineRunner._freeze(tmp_path, ["tests/test_x.py"])
    assert PipelineRunner._frozen_intact(tmp_path, frozen)
    path.write_text("two")
    assert not PipelineRunner._frozen_intact(tmp_path, frozen)
