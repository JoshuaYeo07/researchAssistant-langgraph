import pytest

import agent.tools


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    (tmp_path / "solar.md").write_text(
        "Solar panels convert sunlight into electricity.\n\nSolar output drops at night.\n"
    )
    (tmp_path / "wind.md").write_text("Wind turbines turn moving air into electricity.\n")
    monkeypatch.setattr(agent.tools, "DOCS_DIR", tmp_path)
    return tmp_path
