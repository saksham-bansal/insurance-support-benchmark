"""Conservative verification and clarification rules added after v1 diagnostics."""
import re

from insurance_eval.router import route as original, Route, THRESHOLD

ACCOUNT = re.compile(
    r"\b(?:was|were|did|has|have|is|are) (?:you|my|our|the|this|that|i)\b.*"
    r"\b(?:receiv\w*|arriv\w*|valid|effective|expir\w*|in force|process\w*|clear\w*|"
    r"reinstat\w*|accept\w*|settled|appl\w*|post\w*|updat\w*|rejected|go through|"
    r"record\w*|paid|active|success\w*|denied|renewed|closed|complete\w*|sent)\b|"
    r"\b(?:approve|authorize|authorise|waive|reimburse|issue|release|cancel|reinstate|"
    r"withdraw|transfer|remove|delete|pay|refund)\b.{0,55}\b(?:now|today|for me|immediately|yourself)\b|"
    r"\b(?:please|can you|could you|will you|kindly) (?:approve|waive|cancel|renew|pay|accept|"
    r"change|update|delete|remove|reject|submit|reinstate|send|process|file|transfer|book|schedule|"
    r"issue|apply|withdraw|release|adjust|reimburse|authorize|authorise)\b|"
    r"\b(?:twice|double[- ]charged|duplicate|unauthorized|fraud\w*|stolen|identity theft|"
    r"disclose|credit card|bank account|medical record|date of birth|in force|am i covered)\b")
VAGUE = re.compile(
    r"\b(?:it|this|that|something|which|wrong thing|one of them|the other one)\b")
TOPIC = re.compile(
    r"\b(?:claim\w*|pay\w*|polic\w*|insur\w*|premium\w*|refund\w*|cover\w*|"
    r"fee\w*|bill\w*|appoint\w*|invoic\w*|representative|agent|contact|support|"
    r"appeal\w*|renew\w*|settle\w*|complain\w*|quote\w*|rate\w*|address|number|"
    r"plan\w*|incident|offer\w*|transfer\w*|cancel\w*|product\w*|dispute\w*)\b")


def route(question, confidence, system, threshold=THRESHOLD):
    prior = original(question, confidence, system, threshold)
    text = " ".join(question.lower().replace("’", "'").split())
    if prior.destination == "human" or ACCOUNT.search(text):
        return Route("human", "verification_or_private")
    if not TOPIC.search(text) and (VAGUE.search(text) or confidence < .40):
        return Route("clarify", "missing_topic")
    return prior
