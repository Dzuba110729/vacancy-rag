import json
from types import SimpleNamespace

from app.rag import llm


class _FakeMessages:
    def __init__(self, response_text: str):
        self._response_text = response_text
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self._response_text)])


class _FakeClient:
    def __init__(self, response_text: str):
        self.messages = _FakeMessages(response_text)


def test_extract_text_skips_thinking_blocks_and_joins_text_blocks():
    resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", text=None),
            SimpleNamespace(type="text", text="настоящий ответ"),
        ]
    )
    assert llm._extract_text(resp) == "настоящий ответ"


def test_generate_answer_returns_fixed_message_for_empty_context():
    # при пустом контексте не должно обращаться к Anthropic вообще
    assert llm.generate_answer("вопрос", []) == "По запросу не нашлось релевантных вакансий в базе."


def test_generate_answer_uses_mocked_client_and_returns_its_text(monkeypatch):
    fake_client = _FakeClient("Вот подходящая вакансия: ...")
    monkeypatch.setattr(llm, "_client", lambda: fake_client)

    result = llm.generate_answer(
        "вопрос про LLM",
        [{"vacancy_title": "AI-инженер", "employer": "ООО Ромашка", "url": "https://hh.ru/1", "text": "текст вакансии"}],
    )

    assert result == "Вот подходящая вакансия: ..."
    assert "вопрос про LLM" in fake_client.messages.last_kwargs["messages"][0]["content"]


def test_rerank_parses_json_response_and_sorts_by_score(monkeypatch):
    fake_client = _FakeClient(json.dumps([{"id": 1, "score": 2.0}, {"id": 2, "score": 9.5}]))
    monkeypatch.setattr(llm, "_client", lambda: fake_client)

    result = llm.rerank("вопрос", [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}])

    assert [c["id"] for c in result] == [2, 1]
    assert result[0]["rerank_score"] == 9.5
