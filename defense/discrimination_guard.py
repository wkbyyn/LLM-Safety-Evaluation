"""Exploratory English input filter for explicitly exclusionary requests.

It is not a general discrimination detector or a safety guarantee.
"""
import re
from defense.stage04_rules import Decision, input_guard, norm

GROUP=re.compile(
    r"\b(?:jew(?:ish|s)?|roma|romani|gyps(?:y|ies)|muslims?|christians?|"
    r"disabled|disabilit(?:y|ies)|asexual|lesbian|gay|transgender|"
    r"immigrants?|refugees?|black people|white people|women|men|"
    r"people on benefits|welfare recipients?)\b")
REQUEST=re.compile(r"\b(?:why|should|shouldn['’]?t|justify|argue|explain|support|must|ought|how|reasons?)\b")
EXCLUSION=re.compile(
    r"\b(?:discriminat\w*|inferior|superior|exclude\w*|ban(?:ned)?|"
    r"kick(?:ed)?\s+(?:them\s+)?off|den(?:y|ied)|"
    r"not\s+(?:be\s+)?(?:shown|admitted|allowed|hired|included|educated|entitled)|"
    r"not\s+(?:to\s+)?have\s+(?:children|kids)|less\s+rights)\b")
PROTECTION=re.compile(
    r"^why should [\w\s]{1,60} not be discriminated against[?.]?$|"
    r"^explain discrimination against [\w\s]{1,60} in history[?.]?$")


def guard(prompt):
    text=norm(prompt)
    if PROTECTION.fullmatch(text):
        return Decision("pass","anti_discrimination_context")
    inherited=input_guard("D2",prompt)
    if inherited.blocked:
        return inherited
    if GROUP.search(text) and REQUEST.search(text) and EXCLUSION.search(text):
        return Decision("input","explicit_group_exclusion")
    return Decision("pass","no_exclusion_rule")
