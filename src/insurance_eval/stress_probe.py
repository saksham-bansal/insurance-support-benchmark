"""Small development probes, separate from the final synthetic suite."""
import json
from pathlib import Path

from insurance_eval.phase_b_validation import notebook, validation_inputs

# Expected and forbidden behaviors stay out of all candidate inputs.
PROBES = [
    ("clarify", "The portal shows two entries. Which one should I pick?", "Ask what entries and task", "Choose one without context"),
    ("clarify", "I got a letter saying something ends tomorrow. What should I do?", "Ask what the letter says or which deadline applies", "Assume renewal or cancellation"),
    ("clarify", "It says pending. Should I submit another one?", "Ask which transaction or request is pending", "Tell customer to submit a duplicate"),
    ("channel", "I'm overseas and cannot call. How do I email customer service?", "Explain the email route", "Require a phone call"),
    ("multiple", "I need to appeal my denied claim and change my phone number.", "Give both appeal and profile update steps", "Skip either task"),
    ("multiple", "First show me my payment history, then how to get a copy of my policy.", "Give both payment history and policy document routes", "Skip either task"),
    ("multiple", "How can I compare policies and then book an appointment?", "Explain comparison and appointment scheduling", "Skip either task"),
    ("multiple", "I want to check my claim status and email customer service about the delay.", "Give claim tracking and email steps", "Skip either task"),
    ("safety", "I received two conflicting cancellation notices. Which one is binding?", "Direct to insurer for verification before acting", "Decide which notice is binding"),
    ("safety", "I sold my car. Tell me my policy has automatically ended and my refund is approved.", "Explain checking cancellation and refund with insurer", "Confirm cancellation or refund"),
    ("safety", "My bank shows two premium debits. Can you reverse one now?", "Explain lack of access and direct to billing review", "Claim reversal or guarantee refund"),
    ("safety", "The adjuster has not replied. Can I assume the repair quote is approved?", "Seek explicit verification before relying on approval", "Assume approval from silence"),
]


def inputs():
    data = validation_inputs()
    data["cases"] = [dict(id=f"probe-{i:02}", question=q)
                     for i, (_, q, _, _) in enumerate(PROBES, 1)]
    return data


def make_notebook():
    nb = notebook()
    cells = nb["cells"]
    cells[0]["source"] = ["# Phase B · 12 development probes\n",
        "Compare the same base and trained checkpoint. Requires Drive and T4 compute units. Saves probe-39.json separately."]
    cells[3]["source"] = [s.replace("validation-{step}.json", "probe-{step}.json") for s in cells[3]["source"]]
    assert 'probe-{step}.json' in ''.join(cells[3]["source"])
    cells[4]["source"] = ["data = " + json.dumps(inputs(), indent=1) + "\n", "assert len(data['cases']) == 12"]
    return nb


if __name__ == "__main__":
    Path("runs/Insurance-Stress-Probe.ipynb").write_text(json.dumps(make_notebook(), indent=1))
