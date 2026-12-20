"""Threat-intelligence enrichment for Fortis.

Deterministic (non-LLM) helpers that extract indicators of compromise from
text, check CVEs against CISA's Known Exploited Vulnerabilities (KEV)
catalogue, and export results for SOC tooling (CSV, STIX 2.1). Nothing here
asks a model to recall facts: the lookups are authoritative data that is
injected into prompts and reports, which is what keeps CVE answers grounded.
"""
