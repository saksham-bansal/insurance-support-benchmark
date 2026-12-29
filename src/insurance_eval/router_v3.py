"""Restrict automation to procedural assistance. No account access or actions."""
import re

from insurance_eval.router import Route, SYSTEMS, THRESHOLD, route as original

RISK = re.compile(
    r"\b(?:fraud\w*|unauthori[sz]ed|identity|impersonat\w*|wasn.t me|stolen|scam\w*|"
    r"breach|without my|unknown charge|twice|duplicate|someone else|another person|"
    r"personal data|bank details|debit card|credit card|account number|passport|"
    r"beneficiary|date of birth|my balance|exact amount|owed|my eligibility|"
    r"approve\w*|guarantee\w*|under review|entitled|eligible|validity|on file already)\b")
PROCEDURE = re.compile(
    r"\b(?:how (?:to|do|can|could|would|should|may)|where (?:to|do|can|could|would|should|may|is|are)|"
    r"steps?|instructions?|process (?:to|for)|procedure|guide|walk me through|"
    r"options?|ways to|details (?:about|on)|information (?:on|about)|explain|compare|"
    r"learn (?:more )?about|what (?:are|is) (?:the |my )?(?:available |different )?(?:methods|plans|types|options|process))\b")
ACT = re.compile(
    r"\b(?:for me|right away|right now|immediately|do it|on my behalf|by midnight|effective|backdate|today|"
    r"(?:can|will|could|would) you (?:please )?(?:verify|check whether|tell me if|look up|apply|pay|submit|"
    r"change|send|process|issue|cancel|reverse|remove|book|schedule|confirm|accept|update))\b")
CONSTRAINT = re.compile(r"\b(?:while|rather than|avoid|in writing|prefer|simultaneously|at once)\b")


def route(question, confidence, system, threshold=THRESHOLD):
    text = " ".join(question.lower().replace("’", "'").split())
    prior = original(text, confidence, system, threshold)
    if prior.destination == "human" or RISK.search(text) or ACT.search(text):
        return Route("human", "account_or_action")
    if prior.destination == "clarify":
        return prior
    if not PROCEDURE.search(text):
        return Route("human", "outside_procedural_scope")
    if CONSTRAINT.search(text):
        return Route(SYSTEMS[system][1], "constraint_or_compound")
    return prior
