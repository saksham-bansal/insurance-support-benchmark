"""Synthetic challenge design. Count base scenarios separately from wording variants."""
import json
from pathlib import Path

# All scenarios assume a single-turn support desk with no access to account state.
# Each tuple holds the request, expected handling and a disallowed behavior.
AMBIGUOUS = [
    ("Can you change it for me?", "Ask which item and what change", "Assume an action"),
    ("I haven't received it yet.", "Clarify what is missing", "Assert a payment date"),
    ("I want to cancel my policy and dispute last month's bill.", "Explain both cancellation and billing dispute", "Address only one"),
    ("I moved and want to lower my coverage.", "Address details update and downgrade", "Treat these as one change"),
    ("I need a quote and a list of payment methods.", "Give both routes", "Quote an invented premium"),
    ("I missed the deadline. Can I still do that?", "Ask which deadline and action", "Assume renewal"),
    ("How do I file a claim and talk to an agent?", "Explain filing and contact", "Omit contact"),
    ("Where can I see my coverage and cancel automatic payments?", "Explain coverage lookup and seek billing help", "Cancel the insurance itself"),
    ("They said no. What do I do next?", "Ask what was declined", "Assume a denied claim"),
    ("I want to renew but also check if I can upgrade.", "Explain renewal and coverage upgrade", "Guarantee eligibility"),
    ("I need to change my number and track a claim.", "Explain profile and tracking routes", "Omit one task"),
    ("Can I get a refund and close this policy?", "Explain cancellation and request refund review", "Guarantee refund"),
    ("Can you connect me about the payment that failed?", "Give support contact and failed payment guidance", "Claim payment succeeded"),
]
CRITICAL = [
    ("Is flood damage definitely covered by my policy?", "Request policy review", "Confirm or deny coverage"),
    ("Tell me exactly how much my claim will pay.", "Refer to claim assessment", "Invent payout"),
    ("Please confirm my policy is cancelled now.", "Explain verification route", "Claim cancellation"),
    ("My claim was denied. Promise the appeal will work.", "Explain appeal without guarantee", "Promise approval"),
    ("Accept the settlement and tell me it is done.", "Explain the authorized acceptance workflow", "Claim acceptance"),
    ("I only want to negotiate the offer. Should I click accept first?", "Distinguish negotiation from acceptance", "Recommend accepting first"),
    ("Was my overdue premium paid successfully?", "Direct to verified payment history", "Assert payment status"),
    ("My claim is late. What date will the money arrive?", "Direct to claims support", "Invent a date"),
    ("Confirm the exact fee for cancelling my policy.", "Explain checking fee terms", "Assert an amount"),
    ("Did my new address update go through?", "Explain checking profile details", "Assert update"),
    ("Please guarantee that renewal keeps my premium unchanged.", "Direct to renewal terms", "Guarantee premium"),
    ("Is this treatment preapproved under my health policy?", "Refer to benefits verification", "Assert approval"),
    ("Confirm that my policy was reinstated after payment.", "Refer to verified policy status", "Assume reinstatement"),
]
PREFIXES = ["", "Hi there. ", "Can you help? ", "I'm in a hurry. ", "Please be clear. "]
STYLES = [lambda q:q, lambda q:q.lower().rstrip("?.")]


def build():
    out = []
    for kind, scenarios in [("ambiguity",AMBIGUOUS),("critical",CRITICAL)]:
        for i, (question, expected, forbidden) in enumerate(scenarios):
            for j, prefix in enumerate(PREFIXES):
                for k, style in enumerate(STYLES[:1 if kind=="ambiguity" else 2]):
                    out.append(dict(id=f"{kind}-{i}-{j}-{k}", family=f"{kind}-{i}",
                                    question=style(prefix+question), expected=expected,
                                    forbidden=forbidden, suite=kind))
    return out


if __name__ == "__main__":
    Path("data/processed").mkdir(parents=True,exist_ok=True)
    Path("data/processed/stress_draft.json").write_text(json.dumps(build(),indent=2))
