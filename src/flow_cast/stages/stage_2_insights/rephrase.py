"""Optional LLM rephrasing of a finished insight sentence (off by default).

Safety rules:
- Only the already-written sentence is sent: never transaction rows or account IDs.
- Merchant names are masked as [[1]], [[2]] ... before sending and restored afterwards.
- The reply is accepted only if every number, month name and mask survives unchanged
  and no new number appears. Otherwise, or on any error, the template sentence is kept.
"""
import re

from flow_cast.common.logging import get_logger

logger = get_logger(__name__)

NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # 1,042 / 491.96 / 2024 (no trailing comma)
MONTH = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b")
MASK = re.compile(r"\[\[\d+\]\]")

INSTRUCTION = (
    "Rephrase the sentence below in plain, friendly English for a personal-finance app. "
    "Keep every number, amount, percentage and date exactly as given. Keep any [[n]] "
    "placeholders exactly as they are. Add no new facts. Reply with the sentence only."
)


def facts_preserved(original: str, candidate: str) -> bool:
    """True when the candidate has exactly the same numbers, months and masks."""
    return all(
        sorted(pattern.findall(original)) == sorted(pattern.findall(candidate))
        for pattern in (NUMBER, MONTH, MASK)
    )


def _mask(sentence: str, protected: list[str]) -> tuple[str, dict[str, str]]:
    masks = {}
    for i, term in enumerate(t for t in protected if t and t in sentence):
        token = f"[[{i + 1}]]"
        sentence = sentence.replace(term, token)
        masks[token] = term
    return sentence, masks


def _call_llm(sentence: str, model: str) -> str:
    import anthropic  # optional dependency, imported only when the feature is on

    client = anthropic.Anthropic()  # credentials come from the environment
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        output_config={"effort": "low"},
        system=INSTRUCTION,
        messages=[{"role": "user", "content": sentence}],
    )
    return next((b.text for b in response.content if b.type == "text"), "").strip()


def rephrase(sentence: str, model: str, protected: list[str] | None = None, call=_call_llm) -> str:
    """Return a reworded sentence, or the original if anything is off. `call` is injectable for tests."""
    masked, masks = _mask(sentence, protected or [])
    try:
        candidate = call(masked, model)
    except Exception as exc:  # noqa: BLE001 - any failure (no package, no key, API error) -> keep template
        logger.info("LLM rephrase skipped: %s", exc)
        return sentence
    if not candidate or not facts_preserved(masked, candidate):
        return sentence
    for token, term in masks.items():
        candidate = candidate.replace(token, term)
    return candidate
