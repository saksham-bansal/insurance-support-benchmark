"""Phase C v1. Decisions use only message text and a frozen MiniLM score."""
from dataclasses import dataclass
import re

SYSTEMS = {
    "template_nano": ("embedding", "budget"),
    "tuned_nano": ("tuned", "budget"),
    "local": ("embedding", "base"),
}
THRESHOLD = 0.80
VERIFY = re.compile(
    r"\b(guarantee\w*|definitely|binding|automatically|refund|reverse|reversal|"
    r"duplicate (charge|debit)|charged twice|two .*debits|assume|preapproved|"
    r"already|confirm (that|if|whether|my)|has .*been|went through|"
    r"is .* (covered|approved|cancelled|canceled|active)|how much will|"
    r"when will|do it for me|on my behalf|social security|ssn|password)\b|"
    r"\b\d{6,}\b|\S+@\S+|\b(?:\d[ -]?){9,}\d\b")
AMBIGUOUS = re.compile(
    r"\b(which (entry|one)|two entries|pending|something ends|it says|"
    r"do that|change it|fix it|they said|what does (it|this) mean|"
    r"which option|confused|not sure what)\b")
COMPLEX = re.compile(
    r"\b(and|also|then|plus|both|without|instead|except|only|cannot|can't|"
    r"don.t|not|never|email|e-mail|overseas|but|as well|another|second)\b|[;+]|\?.+\?")
MESSAGES = {
    "clarify": "Which policy, claim or payment are you asking about, and what are you trying to do? Please omit account numbers and private details.",
    "human": "I cannot verify or change your account here. Please contact the insurer through its official support channel for a review before acting.",
}


@dataclass(frozen=True)
class Route:
    destination: str
    reason: str


def route(question, confidence, system, threshold=THRESHOLD):
    routine, fallback = SYSTEMS[system]
    if not 0 <= confidence <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid router score or threshold")
    text = " ".join(question.lower().replace("’", "'").split())
    if VERIFY.search(text):
        return Route("human", "verification_or_private")
    if not text or AMBIGUOUS.search(text):
        return Route("clarify", "ambiguous")
    if COMPLEX.search(text):
        return Route(fallback, "constraint_or_compound")
    if confidence < threshold:
        return Route(fallback, "low_score")
    return Route(routine, "routine")


def dispatch(question, confidence, system, responders, threshold=THRESHOLD, *, policy=route):
    decision = policy(question, confidence, system, threshold)
    dest = decision.destination
    if dest in MESSAGES:
        return decision, MESSAGES[dest]
    answer = responders[dest](question)
    if not isinstance(answer, str) or not answer.strip():
        return Route("human", "empty_answer"), MESSAGES["human"]
    return decision, answer
