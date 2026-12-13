"""Idempotent regex secret scrubber with _ALREADY_REDACTED_RE guard."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent_memory.domain import ScrubResult

_ALREADY_REDACTED_RE = re.compile(r"\A\[(?:MATCH:)?REDACTED(?::[A-Z0-9_]+)?\]\Z")


@dataclass(frozen=True)
class _SecretRule:
    rule_id: str
    pattern: re.Pattern[str]
    scrub_replacement: str
    is_env_assignment: bool = False


_SECRET_RULES: tuple[_SecretRule, ...] = (
    _SecretRule(
        rule_id="secret_private_key",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
            r"|(?:[^\r\n]*\r?\n(?!\s*(?:\r?\n|$)))*[^\r\n]*)",
            re.DOTALL,
        ),
        scrub_replacement="[REDACTED:PRIVATE_KEY]",
    ),
    _SecretRule(
        rule_id="secret_api_key",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_\-])sk-(?:or-v1-|ant-|proj-)?[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])"
        ),
        scrub_replacement="[REDACTED:API_KEY]",
    ),
    _SecretRule(
        rule_id="secret_github_token",
        pattern=re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
        scrub_replacement="[REDACTED:GITHUB_TOKEN]",
    ),
    _SecretRule(
        rule_id="secret_github_pat",
        pattern=re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        scrub_replacement="[REDACTED:GITHUB_TOKEN]",
    ),
    _SecretRule(
        rule_id="secret_aws_key",
        pattern=re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        scrub_replacement="[REDACTED:AWS_KEY]",
    ),
    _SecretRule(
        rule_id="secret_slack_token",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_\-])xox[baprs]-[A-Za-z0-9\-]{10,}(?![A-Za-z0-9_\-])"
        ),
        scrub_replacement="[REDACTED:SLACK_TOKEN]",
    ),
    _SecretRule(
        rule_id="secret_bearer_token",
        pattern=re.compile(
            r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]{16,}(?![A-Za-z0-9._\-~+/=])"
        ),
        scrub_replacement="Bearer [REDACTED:TOKEN]",
    ),
    _SecretRule(
        rule_id="secret_env_assignment",
        pattern=re.compile(
            r'(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD))\s*([=:])\s*'
            r'(?:"([^"\r\n]{8,})"|\'([^\'\r\n]{8,})\'|([^\s"\',;)]{8,}))'
        ),
        scrub_replacement="[REDACTED]",
        is_env_assignment=True,
    ),
)


def _extract_env_value_span(match: re.Match[str]) -> tuple[int, int, str] | None:
    """Return (start, end, value) for the sensitive value inside an env assignment."""
    if match.group(3) is not None:
        return (match.start(3), match.end(3), match.group(3))
    if match.group(4) is not None:
        return (match.start(4), match.end(4), match.group(4))
    raw = match.group(5)
    if raw is None:
        return None
    stripped = raw.rstrip(".!?")
    while stripped.endswith("]") and stripped.count("]") > stripped.count("["):
        stripped = stripped[:-1].rstrip(".!?")
    while stripped.endswith("}") and stripped.count("}") > stripped.count("{"):
        stripped = stripped[:-1].rstrip(".!?")
    if len(stripped) < 8:
        return None
    return (match.start(5), match.start(5) + len(stripped), stripped)


class RegexSanitizer:
    """Implements SanitizerPort with guarded, idempotent secret redaction."""

    def scrub(self, text: str) -> ScrubResult:
        result = text
        total_count = 0
        triggered: list[str] = []

        for rule in _SECRET_RULES:
            if rule.is_env_assignment:
                count_for_rule = 0

                def _replace_env(match: re.Match[str]) -> str:
                    nonlocal count_for_rule
                    span = _extract_env_value_span(match)
                    if span is None:
                        return match.group(0)
                    v_start, v_end, val = span
                    if _ALREADY_REDACTED_RE.fullmatch(val):
                        return match.group(0)
                    count_for_rule += 1
                    rel_start = v_start - match.start()
                    rel_end = v_end - match.start()
                    raw_match = match.group(0)
                    return f"{raw_match[:rel_start]}[REDACTED]{raw_match[rel_end:]}"

                result = rule.pattern.sub(_replace_env, result)
                if count_for_rule:
                    total_count += count_for_rule
                    triggered.append(rule.rule_id)
            else:
                result, count = rule.pattern.subn(rule.scrub_replacement, result)
                if count:
                    total_count += count
                    triggered.append(rule.rule_id)

        return ScrubResult(
            text=result,
            redaction_count=total_count,
            rules_triggered=tuple(triggered),
        )

    def matching_rules(self, text: str) -> tuple[str, ...]:
        """Return rule IDs matching unredacted secrets in text."""
        found: list[str] = []
        for rule in _SECRET_RULES:
            for match in rule.pattern.finditer(text):
                if rule.is_env_assignment:
                    span = _extract_env_value_span(match)
                    if span is None or _ALREADY_REDACTED_RE.fullmatch(span[2]):
                        continue
                found.append(rule.rule_id)
                break
        return tuple(found)

    def has_secrets(self, text: str) -> bool:
        return bool(self.matching_rules(text))
