"""Helper for drafting: writes one ticket file from a dict and a markdown body (keeps the JSON block well formed)."""
import json
import pathlib

ORDER = ['id', 'title', 'epic', 'kind', 'roadmap', 'blocked_by', 'needs', 'decisions', 'lane', 'owns', 'shares', 'anchors',
         'tests', 'gates', 'size_waiver', 'state']
DEFAULT = {'roadmap': [], 'blocked_by': [], 'needs': [], 'decisions': [], 'owns': [], 'tests': [], 'gates': [], 'state': 'draft'}


def ticket(tid, slug, meta, body, base='.scratch/f17/tickets'):
    head = dict(DEFAULT, id=tid)
    head.update(meta)
    block = json.dumps({k: head[k] for k in ORDER if k in head}, indent=1, ensure_ascii=False)
    path = pathlib.Path(base) / f'{tid}-{slug}.md'
    path.write_text('```json plan-ticket\n' + block + '\n```\n\n' + body.strip() + '\n', encoding='utf-8')
    return path.name
