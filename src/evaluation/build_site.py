"""从中央评分输出生成可离线打开的静态榜单。"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.leaderboard import ROOT, display_name, render, require, validate_metrics
from evaluation.submit_dev import manifest_path


def build(folder):
    records = json.loads((folder / 'scores.json').read_text())
    for row in records:
        meta = dict(row)
        for key in ('run_sha256', 'domains', 'macro'):
            meta.pop(key)
        manifest_path(meta)
        validate_metrics(row)
    aliases = json.loads((ROOT / 'configs/dev_archive.json').read_text())['aliases']
    for row in records:
        row['display_name'] = display_name(row)
        if row['author'] == 'mianmian1660':
            names = [k for k, v in aliases.items() if v == row['experiment']]
            if names:
                row['equivalent_experiments'] = names
    template = (ROOT / 'web/index.html').read_text()
    site = folder / 'site'
    site.mkdir(exist_ok=True)
    data = json.dumps(records, ensure_ascii=False).replace('<', r'\u003c')
    require(template.count('__SCORES__') == 1, '模板数据占位错误')
    (site / 'index.html').write_text(template.replace('__SCORES__', data))
    (folder / 'README.md').write_text(render(records, central=True))


if __name__ == '__main__':
    build(Path('outputs'))
