from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class FakeLLM(GenericFakeChatModel):
    """GenericFakeChatModel without bind_tools; scripted replies ignore tool binding."""

    def bind_tools(self, tools, **kwargs):
        return self
