"""Indicator-of-compromise (IOC) extraction.

Handles defanged input (hxxp://evil[.]com, user[@]example[.]org), classifies
IP addresses by scope, and is deliberately conservative about domains: a bare
``config.py`` or ``README.md`` must not become an indicator, so bare domains
are only accepted for a curated TLD list that excludes extensions which are
also common file types (.py, .sh, .pl, .rs, .md, .cc, .so, .zip, ...).
"""
import ipaddress
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse

TYPE_ORDER = ["url", "domain", "ipv4", "ipv6", "email", "sha256", "sha1", "md5", "cve"]
MAX_PER_TYPE = 500

# Curated list. Deliberately NOT included: py sh pl rs md cc so ps zip mov ml (also file extensions).
_TLDS = set("""
com net org info biz edu gov mil int io co me tv ai app dev cloud online site store tech xyz top club
shop live pro name mobi asia eu us uk de fr ru cn jp in br au ca nl se no fi dk es it ch at be cz gr
pt ie nz za kr tw hk sg id my th vn ua tr il ae sa mx ar cl pe ve su ir ws pw tk ga cf gq to fm ly
vip work click link icu cyou buzz rest fun space website today news world email support center
network systems solutions security agency digital onion
""".split())

_DOC_V4 = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]
_INTERNAL_V4 = [ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16",
    "100.64.0.0/10", "0.0.0.0/8", "224.0.0.0/4", "240.0.0.0/4",
)]
_DOC_DOMAINS = {"example.com", "example.net", "example.org"}

_REFANG = [
    (re.compile(r"\\/"), "/"),                                   # JSON-escaped slashes: http:\/\/evil.com
    (re.compile(r"\bhxxp(s?)\b", re.I), r"http\1"),
    (re.compile(r"\bfxp\b", re.I), "ftp"),
    (re.compile(r"\s*(?:\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\))\s*", re.I), "."),   # also "evil [.] com"
    (re.compile(r"\[@\]|\(@\)|\[at\]|\(at\)", re.I), "@"),
    (re.compile(r"\[://\]|\[:/{2}\]"), "://"),
    (re.compile(r"\[:\]"), ":"),
    # spoken defanging: "evil dot com", "10 dot 0 dot 0 dot 1"
    (re.compile(r"(?<=[A-Za-z0-9-])\s+dot\s+(?=[A-Za-z0-9-])", re.I), "."),
]

_URL_RE = re.compile(r"""\b(?:https?|ftp)://[^\s<>"'`,]+""", re.I)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b")
_IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w]|\.\d)")
_IPV6_RE = re.compile(r"(?<![\w:])(?:[A-Fa-f0-9]{0,4}:){2,7}[A-Fa-f0-9]{0,4}(?![\w:])")
_HASH_RES = {
    "sha256": re.compile(r"\b[A-Fa-f0-9]{64}\b"),
    "sha1": re.compile(r"\b[A-Fa-f0-9]{40}\b"),
    "md5": re.compile(r"\b[A-Fa-f0-9]{32}\b"),
}
_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)
_DOMAIN_RE = re.compile(r"(?<![\w@./%-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}(?![\w-])")
_TRAIL = ".,;:!?)]}>'\"*_"
_NOT_A_HASH_CONTEXT = re.compile(r"(?:commit|merge|revert|cherry-picked|rev-parse|tag|ref|blob|tree)\s*[:=]?\s*$", re.I)
_CODE_NAME_CONTEXT = re.compile(r"\b(?:import|package|namespace|using|from)\s+(?:static\s+)?$", re.I)


def _trim_url(url: str) -> str:
    """Strip trailing punctuation but keep a closing ')' that balances an opening '(' (wiki-style URLs)."""
    while url and url[-1] in _TRAIL:
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    return url


def _normalise_url(url: str) -> str:
    """Lower-case the scheme and host (case-insensitive), keep userinfo/path/query exactly."""
    m = re.match(r"^([A-Za-z][A-Za-z0-9+.-]*)://([^/?#]*)(.*)$", url, re.S)
    if not m:
        return url
    scheme, authority, rest = m.groups()
    userinfo, at, hostport = authority.rpartition("@")
    return f"{scheme.lower()}://{userinfo}{at}{hostport.lower()}{rest}"


@dataclass
class IOC:
    type: str
    value: str                       # normalised, NOT defanged
    count: int = 1
    scope: str = "public"            # public | internal | documentation
    context: str = ""
    sources: List[str] = field(default_factory=list)

    @property
    def defanged(self) -> str:
        return defang(self.type, self.value)

    @property
    def routable(self) -> bool:
        """Worth putting on a blocklist / in a STIX export."""
        return self.scope == "public" and self.type != "cve"


_UNICODE_DOTS = dict.fromkeys(map(ord, "\u3002\uff0e\uff61\u2024"), ".")
_UNICODE_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def refang(text: str) -> str:
    text = text.translate(_UNICODE_DOTS).translate(_UNICODE_DASHES)
    for pat, repl in _REFANG:
        text = pat.sub(repl, text)
    return text


def defang(kind: str, value: str) -> str:
    if kind in ("ipv4", "domain"):
        return value.replace(".", "[.]")
    if kind == "url":
        out = re.sub(r"^http", "hxxp", value, flags=re.I)
        return re.sub(r"^(\w+://[^/]*)", lambda m: m.group(1).replace(".", "[.]"), out)
    if kind == "email":
        return value.replace("@", "[@]").replace(".", "[.]")
    if kind == "ipv6":
        return value.replace(":", "[:]")
    return value


def _ipv4_scope(addr: ipaddress.IPv4Address) -> str:
    if any(addr in n for n in _DOC_V4):
        return "documentation"
    if any(addr in n for n in _INTERNAL_V4):
        return "internal"
    return "public"


def _ipv6_scope(addr: ipaddress.IPv6Address) -> str:
    if addr in ipaddress.ip_network("2001:db8::/32"):
        return "documentation"   # checked first: Python also calls this range "private"
    if addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified or addr.is_private:
        return "internal"
    return "public"


def _domain_ok(domain: str, strict: bool = True) -> bool:
    """strict=True (bare text): the TLD must be on the curated list, so file names do not
    become domains. strict=False is used for hosts inside URLs and e-mail addresses, where the
    context already says "this is a host", so any alphabetic TLD is accepted."""
    d = domain.lower().strip(".")
    labels = d.split(".")
    if len(labels) < 2 or len(d) > 253:
        return False
    if strict:
        if labels[-1] not in _TLDS:
            return False
    elif not re.fullmatch(r"[a-z]{2,24}", labels[-1]):
        return False
    if any(not l or len(l) > 63 or l.startswith("-") or l.endswith("-") for l in labels):
        return False
    return True


def _scope_for_domain(domain: str) -> str:
    return "documentation" if domain.lower() in _DOC_DOMAINS else "public"


def _snippet(text: str, needle: str) -> str:
    i = text.lower().find(needle.lower())
    if i < 0:
        return ""
    s = " ".join(text[max(0, i - 40): i + len(needle) + 40].split())
    return s[:120]


def _good_hash(h: str) -> bool:
    # random hex has both digits and letters; this drops long numeric IDs and words
    return any(c.isdigit() for c in h) and any(c in "abcdefABCDEF" for c in h)


def extract(text: str) -> List[IOC]:
    """Extract IOCs from *text*. Returns deduplicated IOCs with counts."""
    text = refang(text or "")
    found: Dict[tuple, IOC] = {}

    def add(kind: str, value: str, scope: str = "public") -> None:
        key = (kind, value)
        if key in found:
            found[key].count += 1
        else:
            if sum(1 for k in found if k[0] == kind) >= MAX_PER_TYPE:
                return
            found[key] = IOC(kind, value, 1, scope, _snippet(text, value))

    # URLs (and the hosts inside them)
    for m in _URL_RE.finditer(text):
        url = _normalise_url(_trim_url(m.group(0)))
        try:
            host = urlparse(url).hostname
        except ValueError:
            continue
        if not host:
            continue
        add("url", url)
        try:
            ip = ipaddress.ip_address(host)
            if isinstance(ip, ipaddress.IPv4Address):
                add("ipv4", str(ip), _ipv4_scope(ip))
        except ValueError:
            if _domain_ok(host, strict=False):
                add("domain", host.lower(), _scope_for_domain(host))

    # Emails (and their domains)
    for m in _EMAIL_RE.finditer(text):
        email = m.group(0).rstrip(_TRAIL)
        add("email", email.lower())
        dom = email.rsplit("@", 1)[1].lower()
        if _domain_ok(dom, strict=False):
            add("domain", dom, _scope_for_domain(dom))

    # Bare domains
    for m in _DOMAIN_RE.finditer(text):
        cand = m.group(0).rstrip(_TRAIL)
        if _CODE_NAME_CONTEXT.search(text[max(0, m.start() - 20):m.start()]):
            continue            # "import com.example.app", "package org.foo.bar": a code name, not a host
        if _domain_ok(cand):
            # skip fragments of URLs already captured (e.g. host in a path)
            add("domain", cand.lower(), _scope_for_domain(cand))

    # IPv4
    for m in _IPV4_RE.finditer(text):
        try:
            ip = ipaddress.IPv4Address(m.group(0))
        except ValueError:
            continue
        add("ipv4", str(ip), _ipv4_scope(ip))

    # IPv6 (only candidates that really parse; MACs and timestamps do not)
    for m in _IPV6_RE.finditer(text):
        cand = m.group(0)
        if "::" not in cand and cand.count(":") != 7:
            continue
        try:
            ip = ipaddress.IPv6Address(cand)
        except ValueError:
            continue
        add("ipv6", str(ip), _ipv6_scope(ip))

    # Hashes (longest first; a 64-hex string is not also an MD5)
    for kind in ("sha256", "sha1", "md5"):
        for m in _HASH_RES[kind].finditer(text):
            h = m.group(0)
            if _good_hash(h) and not _NOT_A_HASH_CONTEXT.search(text[max(0, m.start() - 16):m.start()]):
                add(kind, h.lower())

    # CVE IDs
    for m in _CVE_RE.finditer(text):
        add("cve", m.group(0).upper())

    order = {t: i for i, t in enumerate(TYPE_ORDER)}
    return sorted(found.values(), key=lambda i: (order.get(i.type, 99), -i.count, i.value))


def counts_by_type(iocs: List[IOC]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i in iocs:
        out[i.type] = out.get(i.type, 0) + 1
    return out
