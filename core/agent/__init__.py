"""SOC alert-triage agent.

A tool-using, verifiable agent: deterministic tools (IOC extraction, CISA KEV,
ATT&CK mapping, transparent scoring) establish the facts and a baseline
verdict; an optional LLM step refines the narrative; guardrails then make
sure the model can never lower a verdict below what the evidence supports,
invent ATT&CK techniques, or recommend destroying evidence. If the model is
unavailable or misbehaves, the deterministic verdict is returned unchanged.
"""
