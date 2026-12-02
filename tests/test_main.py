import builtins
import pytest
from langchain_core.messages import AIMessage
import main


class StubGraph:
    def __init__(self):
        self.calls = []

    def invoke(self, inputs, config):
        self.calls.append((inputs, config))
        return {"messages": [AIMessage("hi there")]}


def feed(monkeypatch, *lines):
    it = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(builtins, "input", fake_input)


def test_main_without_api_key_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert main.main([]) == 1
    assert "GOOGLE_API_KEY" in capsys.readouterr().err


def test_help_works_without_api_key(monkeypatch, capsys):
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main.main(["--help"])
    assert exc.value.code == 0
    assert "--thread" in capsys.readouterr().out


def test_chat_loop_skips_blank_and_answers(monkeypatch, capsys):
    graph = StubGraph()
    feed(monkeypatch, "", "What is solar?", "exit", "never read")
    main.chat_loop(graph, "t1")
    assert len(graph.calls) == 1
    assert graph.calls[0][1] == {"configurable": {"thread_id": "t1"}}
    assert "Assistant: hi there" in capsys.readouterr().out


def test_chat_loop_ends_on_eof(monkeypatch):
    graph = StubGraph()
    feed(monkeypatch)
    main.chat_loop(graph, "t1")  # returns instead of raising
    assert graph.calls == []


class FlakyGraph(StubGraph):
    def invoke(self, inputs, config):
        self.calls.append((inputs, config))
        if len(self.calls) == 1:
            raise RuntimeError("503 model overloaded")
        return {"messages": [AIMessage("hi there")]}

def test_chat_loop_reports_model_error_and_continues(monkeypatch, capsys):
    graph = FlakyGraph()
    feed(monkeypatch, "q1", "q2", "exit")
    main.chat_loop(graph, "t1")
    out = capsys.readouterr()
    assert "Error: 503 model overloaded" in out.err
    assert "Assistant: hi there" in out.out
    assert len(graph.calls) == 2

def test_chat_loop_ends_on_ctrl_c_during_answer(monkeypatch):
    class InterruptedGraph(StubGraph):
        def invoke(self, inputs, config):
            self.calls.append((inputs, config))
            raise KeyboardInterrupt
    graph = InterruptedGraph()
    feed(monkeypatch, "q1", "never read")
    main.chat_loop(graph, "t1")  # returns instead of raising
    assert len(graph.calls) == 1
