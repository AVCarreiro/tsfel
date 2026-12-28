"""Talk to a model with the key of the user."""

import os


def find_model(model, options):
    """The provider and the name for any-llm, and the options with the address and the key of a local model."""
    provider, separator, name = str(model).partition(":")
    if not (separator and name):
        raise ValueError(
            f"model must look like 'provider:model', such as 'openai:MODEL', 'anthropic:MODEL' or 'local:MODEL'. Got {model!r}."
        )
    options = dict(options or {})
    if provider == "local":
        options.setdefault("api_base", os.environ.get("LOCAL_MODEL_URL"))
        if not options["api_base"]:
            raise ValueError(
                "a local model needs an address, such as http://localhost:11434/v1 for Ollama. Set the environment variable "
                'LOCAL_MODEL_URL, or use model_options={"api_base": ...}.'
            )
        # A key is always given, so that the key of another provider is never sent to this address
        options["api_key"] = options.get("api_key") or os.environ.get("LOCAL_MODEL_KEY") or "none"
        provider = "vllm"  # in any-llm, this is any server that speaks the protocol of OpenAI
    if provider == "anthropic":
        options.setdefault("max_tokens", 16000)  # thinking counts too, and the 8192 of any-llm could cut the code
    return provider, name, options


def make_model(model, options):
    """A function from messages to text. Any such function is accepted, so that users are not tied to a provider."""
    if model is None or callable(model):
        return model
    provider, name, options = find_model(model, options)
    try:
        from any_llm import completion
    except ImportError as error:
        raise ImportError("Models by name need any-llm: pip install any-llm-sdk[PROVIDER]") from error

    def ask(messages):
        # The key comes from the environment variable of the provider, or from model_options
        answer = completion(model=name, provider=provider, messages=messages, **options)
        ask.usage.append(answer.usage)
        return answer.choices[0].message.content or ""

    ask.usage = []
    return ask


def count_tokens(usage):
    """The tokens of all calls as text, as the provider reported them. A call without a report is None."""
    known = [entry for entry in usage if entry]
    if not known:
        return "Tokens used: the server did not report them"

    def total(name, part=None):
        entries = [getattr(entry, part, None) for entry in known] if part else known
        return sum(getattr(entry, name, None) or 0 for entry in entries)

    cached = total("cached_tokens", "prompt_tokens_details")
    hidden = total("reasoning_tokens", "completion_tokens_details")
    text = f"Tokens used in {len(usage)} call{'s' * (len(usage) > 1)}: {total('prompt_tokens'):,} in"
    text += f" ({cached:,} of them cached)" if cached else ""
    text += f", {total('completion_tokens'):,} out"
    text += f" ({hidden:,} of them hidden reasoning)" if hidden else ""
    return text + (f". Calls without a report: {len(usage) - len(known)}" if len(known) < len(usage) else "")
