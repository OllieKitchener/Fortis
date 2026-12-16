import re
from pathlib import Path
p = Path("core/analysis.py")
s = p.read_text(encoding="utf-8")
i = s.index("def _parse_json_response(")
j = s.index("\n# ---- Flat path")
fn = "def _parse_json_response(text: str) -> Dict:\n    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()\n    fence = re.search(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", cleaned, re.DOTALL | re.IGNORECASE)\n    if fence: cleaned = fence.group(1).strip()\n    a, b2 = cleaned.find("{"), cleaned.rfind("}")\n    if a != -1 and b2 != -1: cleaned = cleaned[a:b2+1]\n    dec = json.JSONDecoder()\n    try: data, _ = dec.raw_decode(cleaned)\n    except Exception:\n        fixed = re.sub(r",\s*[}\]])", r"\1", cleaned)\n        try: data, _ = dec.raw_decode(fixed)\n        except Exception:\n            s2 = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", fixed)\n            data, _ = dec.raw_decode(s2)\n    if isinstance(data, dict) and data.get("diagram") is not None and not is_valid_mermaid(data["diagram"]):\n        logger.warning("Invalid mermaid diagram in LLM response; setting to None")\n        data["diagram"] = None\n    return data\n"
p.write_text(s[:i] + fn + s[j:], encoding="utf-8")
print("UPDATED")