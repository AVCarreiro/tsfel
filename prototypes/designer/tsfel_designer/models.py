"""Talk to a model with the key of the user."""


def make_model(model, options):
    """A function from messages to text. Any such function is accepted, so that users are not tied to a provider."""
    if model is None or callable(model):
        return model
    provider, separator, name = str(model).partition(":")
    if not separator:
        raise ValueError(
            f"model must look like 'provider:model', such as 'openai:MODEL' or 'ollama:MODEL'. Got {model!r}."
        )
    try:
        from any_llm import completion
    except ImportError as error:
        raise ImportError("Models by name need any-llm: pip install any-llm-sdk[PROVIDER]") from error

    def ask(messages):
        # The key comes from the environment variable of the provider, or from model_options
        answer = completion(model=name, provider=provider, messages=messages, **(options or {}))
        return answer.choices[0].message.content or ""

    return ask
