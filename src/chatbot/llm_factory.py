"""Choose only the chatbot backend. Judge configuration is independent."""

from .gemini import Gemini


def create_chatbot(config):
    rag = config["rag"]
    provider = rag.get("provider", "gemini")
    if provider == "gemini":
        return Gemini(rag["model"])
    if provider == "llama_cpp":
        from .qwen import Qwen

        return Qwen(rag["model"], rag["llama_cpp"], config.get("device", "auto"))
    raise ValueError(f"Unknown chatbot provider: {provider}")
