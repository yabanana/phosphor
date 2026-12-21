"""Find repeated statement windows. Identifier substitutions must be consistent."""
from collections import defaultdict
from hashlib import blake2b
import re

from architecture import finding, strip_comments
from snapshot import sources

TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\w+|->|::|&&|\|\||==|!=|<=|>=|[^\s]')
KEYWORDS = set("""alignas auto bool break case catch char class const constexpr continue default delete device
do double else enum false float for half if inline int kernel namespace new nullptr operator private protected
public return short signed sizeof static static_cast struct switch template this throw true try typedef typename
uint union unsigned using virtual void volatile while""".split())


def fingerprint(tokens):
    names = {}
    normalized = []
    for token in tokens:
        if token.isidentifier() and token not in KEYWORDS:
            token = names.setdefault(token, f"@{len(names)}")
        normalized.append(token)
    return blake2b("\0".join(normalized).encode(), digest_size=16).hexdigest()


def analyze(files, minimum=100):
    windows = defaultdict(list)
    for path, body in sorted(sources(files).items()):
        tokens, lines = [], []
        for n, line in enumerate(strip_comments(body).splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            words = TOKEN.findall(line)
            tokens.extend(words)
            lines.extend([n] * len(words))
        for i in range(len(tokens) - minimum + 1):
            if i and tokens[i-1] not in (";", "{", "}"):
                continue
            window = tokens[i:i+minimum]
            if window.count(";") >= 3:
                windows[fingerprint(window)].append((path, lines[i], lines[i+minimum-1]))

    return representatives(windows, minimum)


def representatives(windows, minimum):
    """Keep one representative for overlapping windows at the same locations."""
    groups, findings = [], []
    through = defaultdict(int)
    for key, hits in windows.items():
        if len(hits) < 2:
            continue
        selected = []
        last = {}
        for path, line, end in hits:
            if line > last.get(path, through[path]):
                last[path] = end
                selected.append(dict(path=path, line=line, end_line=end))
        if len(selected) < 2:
            continue
        through.update(last)
        groups.append({"fingerprint": key, "locations": selected})
        other = selected[1]
        findings.append(finding("duplication.statement-window", selected[0]["path"], selected[0]["line"],
                                f"{len(selected)} similar {minimum}-token windows, including "
                                f"{other['path']}:{other['line']}. Check whether they represent one rule.", key))
    return dict(metrics={"clone_groups": len(groups), "clone_locations": sum(len(g["locations"]) for g in groups)},
                clones=groups, findings=findings, minimum_tokens=minimum)
