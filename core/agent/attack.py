"""Curated MITRE ATT&CK knowledge and evidence-based technique mapping.

The bundled framework corpus only carries parent techniques, so the agent
keeps its own table of the techniques SOC alerts most often map to
(including sub-techniques). The table doubles as the *allow-list* used to
reject technique IDs an LLM makes up.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

# id -> (name, tactic)
TECHNIQUES: Dict[str, tuple] = {
    "T1595": ("Active Scanning", "Reconnaissance"),
    "T1046": ("Network Service Discovery", "Discovery"),
    "T1566": ("Phishing", "Initial Access"),
    "T1566.001": ("Phishing: Spearphishing Attachment", "Initial Access"),
    "T1566.002": ("Phishing: Spearphishing Link", "Initial Access"),
    "T1190": ("Exploit Public-Facing Application", "Initial Access"),
    "T1133": ("External Remote Services", "Initial Access"),
    "T1078": ("Valid Accounts", "Initial Access"),
    "T1621": ("Multi-Factor Authentication Request Generation", "Credential Access"),
    "T1496": ("Resource Hijacking", "Impact"),
    "T1059": ("Command and Scripting Interpreter", "Execution"),
    "T1059.001": ("Command and Scripting Interpreter: PowerShell", "Execution"),
    "T1059.003": ("Command and Scripting Interpreter: Windows Command Shell", "Execution"),
    "T1059.004": ("Command and Scripting Interpreter: Unix Shell", "Execution"),
    "T1059.005": ("Command and Scripting Interpreter: Visual Basic", "Execution"),
    "T1059.007": ("Command and Scripting Interpreter: JavaScript", "Execution"),
    "T1204.002": ("User Execution: Malicious File", "Execution"),
    "T1203": ("Exploitation for Client Execution", "Execution"),
    "T1569.002": ("System Services: Service Execution", "Execution"),
    "T1053.005": ("Scheduled Task/Job: Scheduled Task", "Persistence"),
    "T1543.003": ("Create or Modify System Process: Windows Service", "Persistence"),
    "T1547.001": ("Boot or Logon Autostart Execution: Registry Run Keys / Startup Folder", "Persistence"),
    "T1136": ("Create Account", "Persistence"),
    "T1098": ("Account Manipulation", "Persistence"),
    "T1505.003": ("Server Software Component: Web Shell", "Persistence"),
    "T1548.002": ("Abuse Elevation Control Mechanism: Bypass User Account Control", "Privilege Escalation"),
    "T1055": ("Process Injection", "Defense Evasion"),
    "T1027": ("Obfuscated Files or Information", "Defense Evasion"),
    "T1036": ("Masquerading", "Defense Evasion"),
    "T1070.001": ("Indicator Removal: Clear Windows Event Logs", "Defense Evasion"),
    "T1562.001": ("Impair Defenses: Disable or Modify Tools", "Defense Evasion"),
    "T1218.005": ("System Binary Proxy Execution: Mshta", "Defense Evasion"),
    "T1218.011": ("System Binary Proxy Execution: Rundll32", "Defense Evasion"),
    "T1197": ("BITS Jobs", "Defense Evasion"),
    "T1003": ("OS Credential Dumping", "Credential Access"),
    "T1003.001": ("OS Credential Dumping: LSASS Memory", "Credential Access"),
    "T1003.002": ("OS Credential Dumping: Security Account Manager", "Credential Access"),
    "T1003.003": ("OS Credential Dumping: NTDS", "Credential Access"),
    "T1110": ("Brute Force", "Credential Access"),
    "T1110.003": ("Brute Force: Password Spraying", "Credential Access"),
    "T1558.003": ("Steal or Forge Kerberos Tickets: Kerberoasting", "Credential Access"),
    "T1087.002": ("Account Discovery: Domain Account", "Discovery"),
    "T1033": ("System Owner/User Discovery", "Discovery"),
    "T1018": ("Remote System Discovery", "Discovery"),
    "T1082": ("System Information Discovery", "Discovery"),
    "T1021.001": ("Remote Services: Remote Desktop Protocol", "Lateral Movement"),
    "T1021.002": ("Remote Services: SMB/Windows Admin Shares", "Lateral Movement"),
    "T1021.004": ("Remote Services: SSH", "Lateral Movement"),
    "T1570": ("Lateral Tool Transfer", "Lateral Movement"),
    "T1105": ("Ingress Tool Transfer", "Command and Control"),
    "T1071.001": ("Application Layer Protocol: Web Protocols", "Command and Control"),
    "T1071.004": ("Application Layer Protocol: DNS", "Command and Control"),
    "T1219": ("Remote Access Software", "Command and Control"),
    "T1560": ("Archive Collected Data", "Collection"),
    "T1041": ("Exfiltration Over C2 Channel", "Exfiltration"),
    "T1048": ("Exfiltration Over Alternative Protocol", "Exfiltration"),
    "T1567": ("Exfiltration Over Web Service", "Exfiltration"),
    "T1486": ("Data Encrypted for Impact", "Impact"),
    "T1485": ("Data Destruction", "Impact"),
    "T1490": ("Inhibit System Recovery", "Impact"),
}

_ID_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$")


def normalise_id(value: str) -> Optional[str]:
    v = (value or "").strip().upper()
    return v if _ID_RE.match(v) else None


def is_known(technique_id: str) -> bool:
    return (normalise_id(technique_id) or "") in TECHNIQUES


def describe(technique_id: str) -> Dict[str, str]:
    name, tactic = TECHNIQUES[technique_id]
    return {"id": technique_id, "name": name, "tactic": tactic}


@dataclass
class Mapping:
    id: str
    evidence: str          # the text that triggered the rule
    source: str = "rule"   # rule | llm
    weighted: bool = True  # False: shown as evidence only (its risk is already scored by a signal)


def _r(pattern: str) -> "re.Pattern":
    return re.compile(pattern, re.I)


# (pattern, [technique ids]) - every hit keeps the matched text as evidence.
RULES: List[tuple] = [
    (_r(r"powershell(?:\.exe)?[^\n]{0,80}?\s-(?:enc|encodedcommand|e)\s+[A-Za-z0-9+/=]{16,}"), ["T1059.001", "T1027"]),
    (_r(r"\b(?:powershell|pwsh)(?:\.exe)?\b"), ["T1059.001"]),
    (_r(r"\bcmd(?:\.exe)?\s+/c\b|(?:spawn\w*|launch\w*|start\w*)(?: by)?\s+cmd(?:\.exe)?\b"), ["T1059.003"]),
    (_r(r"\bssrf\b|(?:w3wp|httpd|nginx|tomcat|php-fpm)(?:\.exe)?[^\n]{0,60}(?:spawn\w*|launch\w*)"), ["T1190"]),
    (_r(r"\b(?:bash|sh)\s+-c\b|\|\s*(?:ba)?sh\b"), ["T1059.004"]),
    (_r(r"\b(?:wscript|cscript)(?:\.exe)?\b|\.vbs\b"), ["T1059.005"]),
    (_r(r"mimikatz|sekurlsa|procdump[^\n]{0,60}lsass|lsass(?:\.exe)?[^\n]{0,40}(?:dump|access)|comsvcs\.dll[^\n]{0,30}minidump"), ["T1003.001"]),
    (_r(r"reg(?:\.exe)?\s+save\s+hklm\\(?:sam|security)"), ["T1003.002"]),
    (_r(r"ntds\.dit|ntdsutil"), ["T1003.003"]),
    (_r(r"schtasks(?:\.exe)?\s+/create|scheduled task (?:was )?created|event id 4698"), ["T1053.005"]),
    (_r(r"\bsc(?:\.exe)?\s+create\b|new service (?:was )?(?:installed|created)|event id (?:7045|4697)"), ["T1543.003"]),
    (_r(r"psexec|psexesvc"), ["T1569.002", "T1021.002"]),
    (_r(r"\\\\[\w.\-]+\\(?:admin|c)\$|admin\$ share"), ["T1021.002"]),
    (_r(r"\brdp\b|remote desktop|port 3389|\bmstsc\b|logon type 10"), ["T1021.001"]),
    (_r(r"password[- ]spray(?:ing)?"), ["T1110.003"]),
    (_r(r"brute[- ]?force|(?:multiple|repeated|many|[1-9]\d+)\s+failed\s+(?:\w+\s+)?(?:logins?|logons?|passwords?|authentications?|attempts?)|failed (?:logins?|logons?)[^\n]{0,40}(?:multiple|repeated)|event(?: id)?\s*4625|invalid user"), ["T1110"]),
    (_r(r"\.(?:docm|xlsm|iso|lnk)\b|malicious attachment|macro[- ]enabled|attachment[^\n]{0,60}(?:macro|malware|payload)"), ["T1566.001"]),
    (_r(r"\b(?:opened|executed|ran|enabled macros?|double-?clicked|launched)\b[^\n]{0,60}(?:attachment|\.docm|\.xlsm|\.iso|\.lnk|macro)"
        r"|(?:attachment|\.docm|\.xlsm|\.iso|\.lnk)[^\n]{0,50}\b(?:opened|executed|launched|run)\b"), ["T1204.002"]),
    (_r(r"phish\w*[^\n]{0,80}(?:link|url|click)|(?:link|url|click)[^\n]{0,80}phish"), ["T1566.002"]),
    (_r(r"\bphish\w*"), ["T1566"]),
    (_r(r"certutil(?:\.exe)?[^\n]{0,40}-urlcache|invoke-webrequest|downloadstring|downloadfile|(?:curl|wget)[^\n]{0,80}\|\s*(?:ba)?sh"), ["T1105"]),
    (_r(r"bitsadmin(?:\.exe)?\s+/transfer|\bbits job"), ["T1197", "T1105"]),
    (_r(r"rundll32(?:\.exe)?"), ["T1218.011"]),
    (_r(r"\bmshta(?:\.exe)?\b"), ["T1218.005"]),
    (_r(r"vssadmin(?:\.exe)?\s+delete\s+shadows|wbadmin\s+delete|bcdedit[^\n]{0,40}recoveryenabled\s+no|wmic\s+shadowcopy\s+delete|shadow cop(?:y|ies)[^\n]{0,20}(?:deleted|removed)"), ["T1490"]),
    (_r(r"ransom note|files? (?:were |was )?(?:being )?encrypted|\d+ files? encrypted|\.(?:locked|lockbit|encrypted|crypt)\b|mass (?:file )?encryption"), ["T1486"]),
    (_r(r"wevtutil(?:\.exe)?\s+cl\b|(?:audit|security|event|system)\s+logs?\s+(?:was |were |has been |have been )?cleared|event(?: id)?\s*1102"), ["T1070.001"]),
    (_r(r"(?:defender|antivirus|edr|endpoint protection)[^\n]{0,60}(?:disabled|tamper\w*|stopped|turned off)|disablerealtimemonitoring"), ["T1562.001"]),
    (_r(r"\bwhoami(?:\.exe)?\b"), ["T1033"]),
    (_r(r"net\s+group\s+\"?domain admins|net\s+user\s+/domain|\bnltest\b|\bdsquery\b|adfind"), ["T1087.002"]),
    (_r(r"\bnet\s+view\b|\barp\s+-a\b|ping sweep"), ["T1018"]),
    (_r(r"\bsysteminfo\b"), ["T1082"]),
    (_r(r"\bnmap\b|port[- ]?scan\w*|\bmasscan\b|syn scan|sweep(?:ing)? (?:of )?ports"), ["T1046"]),
    (_r(r"dns[^\n]{0,60}(?:tunnel\w*|txt record|long (?:query|subdomain)|high entropy|dnscat|iodine)|(?:dnscat|iodine)|(?:[\d,]{3,}|thousands of|many)\s+txt\s+(?:queries|requests)"), ["T1071.004"]),
    (_r(r"beacon\w*|(?<![-.\w])c2(?![-.\w])|command[- ]and[- ]control|cobalt ?strike"), ["T1071.001"]),
    (_r(r"anydesk|teamviewer|screenconnect|ngrok|atera agent|remote access tool"), ["T1219"]),
    (_r(r"rclone|mega(?:sync|\.nz)|(?:uploaded?|transferred?|sent)\s+\d+(?:\.\d+)?\s?(?:gb|mb)\s+to\s+(?!the corporate|our |corporate)[^\n]{0,40}(?:external|unknown|personal|anonymous|dropbox|google drive|onedrive personal|ftp)|large outbound (?:transfer|upload)|data exfiltration|\bexfil\w*"), ["T1567"]),
    (_r(r"7z(?:\.exe)?\s+a\s+-p|rar\s+a\s+-hp|archive[^\n]{0,30}password[- ]protected"), ["T1560"]),
    (_r(r"web ?shell|china chopper|eval\(\$_post|\.aspx\?cmd="), ["T1505.003"]),
    (_r(r"sql injection|\bsqli\b|union select|' or 1=1|jndi:ldap|log4shell|path traversal|exploit(?:ed|ation)? (?:of )?(?:a |the )?(?:public[- ]facing|web) (?:server|application)|\bcve-\d{4}-\d{4,7}\b[^\n]{0,60}exploit"), ["T1190"]),
    (_r(r"net\s+user\s+\S+\s+\S+\s+/add|new (?:local |domain )?user account (?:was )?created|event(?: id)?\s*4720|\buser\s+\S+\s+(?:was |has been )?created\b"), ["T1136"]),
    (_r(r"net\s+localgroup\s+administrators\s+\S+\s+/add|added to (?:the )?(?:local )?(?:domain )?administrators|event(?: id)?\s*4732"), ["T1098"]),
    (_r(r"uac bypass|fodhelper|eventvwr[^\n]{0,30}bypass"), ["T1548.002"]),
    (_r(r"kerberoast\w*|4769[^\n]{0,40}0x17"), ["T1558.003"]),
    (_r(r"mfa (?:fatigue|push bombing|prompt bombing)|(?:\d+|multiple|many) (?:denied|rejected|declined) (?:mfa )?(?:pushes|push|prompts?)|approved an mfa push after"), ["T1621"]),
    (_r(r"launch(?:ed)?\s+\d+\s+(?:ec2 )?instances|crypto-?mining|\bxmrig\b|resource hijack\w*"), ["T1496"]),
    (_r(r"impossible travel|(?:valid|stolen|compromised) (?:credentials|accounts?)|from (?:a )?(?:new|unusual|unfamiliar) (?:country|location|geolocation|device)"), ["T1078"]),
    (_r(r"process injection|createremotethread|virtualallocex|process hollowing"), ["T1055"]),
    (_r(r"obfuscat\w+|frombase64string|base64[- ]encoded (?:command|payload)"), ["T1027"]),
    (_r(r"masquerad\w+|renamed[^\n]{0,30}(?:svchost|lsass|explorer)|svchost(?:\.exe)?[^\n]{0,30}(?:unusual|wrong|unexpected) (?:path|parent)"), ["T1036"]),
    (_r(r"currentversion\\run\b|\brun key\b|startup folder"), ["T1547.001"]),
]


def map_techniques(text: str) -> List[Mapping]:
    """Techniques supported by evidence in *text*. Deduplicated; first evidence wins."""
    seen: Dict[str, Mapping] = {}
    for pattern, ids in RULES:
        m = pattern.search(text or "")
        if not m:
            continue
        evidence = " ".join(m.group(0).split())[:90]
        for tid in ids:
            if tid in TECHNIQUES and tid not in seen:
                seen[tid] = Mapping(tid, evidence)
    # a specific sub-technique supersedes its generic parent (T1566.001 over T1566)
    for tid in list(seen):
        if "." not in tid and any(o.startswith(tid + ".") for o in seen):
            del seen[tid]
    return list(seen.values())
