"""A conservative last check for inconsistent local vision-model output."""
import re

# Scope matters: "no second person" is normal acceptance wording. These
# patterns describe affirmative evidence of mixed ownership or a rejection.
_CONFLICT = re.compile(
    r"\b(?:contains?|includes?|captures?|shows?)\s+(?:the\s+)?(?:two\s+(?:distinct\s+)?(?:people|persons|characters)|both\s+(?:people|persons|characters)|a\s+second\s+person|multiple\s+(?:people|characters))\b"
    r"|\b(?:is\s+(?:clearly\s+)?a|making\s+it\s+a)\s+multi[- ]person\b"
    r"|\b(?:not\s+a\s+single\s+(?:character|person)|no\s+clear\s+separation)\b",
    re.IGNORECASE,
)


def approve_quality(answer):
    return (
        answer.get("decision", "approve") == "approve"
        and answer.get("recognizable") is True
        and answer.get("mostly_target") is True
        and answer.get("foreign_parts", False) is False
        and isinstance(answer.get("reason"), str)
        and not _CONFLICT.search(answer["reason"])
    )
