"""Publication figures for a completed Train OOF snapshot. No model or data access."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
import numpy as np


def render(folder, rows, history, slices, shapley, dev=None):
    """Render from sealed summary rows, including separately aggregated follow-ups."""
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Heiti TC', 'Noto Sans CJK SC', 'Noto Sans CJK JP', 'PingFang SC', 'Microsoft YaHei',
                             'Source Han Sans SC', 'SimHei') if f in fonts), None)
    if not font:
        raise RuntimeError('Chinese report figures require a CJK font such as Noto Sans CJK SC')
    with mpl.rc_context({'font.family': ['DejaVu Sans', font], 'font.size': 11,
                         'pdf.fonttype': 42, 'text.color': '#162f48', 'axes.labelcolor': '#28455c',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#cad8df',
                         'xtick.color': '#405b70', 'ytick.color': '#405b70',
                         'legend.frameon': False}):
        _draw(Path(folder), rows, history, slices, shapley)
        if dev is not None:
            _dev_comparison(Path(folder), *dev)


def _draw(folder, rows, history, slices, shapley):
    folder.mkdir(exist_ok=True, parents=True)
    blue, green, gold, slate = '#28568e', '#007c73', '#c06a25', '#758698'

    def score(key):
        return float(rows[key]['ndcg10'])

    def panel(title, height=4.5, count=1, grid='y'):
        fig = Figure(figsize=(10, height), layout='constrained')
        axes = fig.subplots(1, count)
        fig.suptitle(title, fontsize=16, y=None)
        for ax in fig.axes:
            ax.set_axisbelow(True)
            ax.grid(axis=grid, color='#e3ebef')
            ax.tick_params(length=0, pad=7)
        return fig, axes

    def save(name):
        for ext in ('png', 'pdf'):
            fig.savefig(folder / f'fig_{name}.{ext}', dpi=200, bbox_inches='tight', pad_inches=.2,
                        metadata={'CreationDate': None} if ext == 'pdf' else None)

    def interval(ax, key, y, limit):
        r = rows[key]
        assert r['effect_left'] == 'A111' and r['effect_right'] == key
        v, lo, hi, p = (float(r[k]) for k in ('effect', 'ci_low', 'ci_high', 'p_holm'))
        color = green if p < .05 else slate
        ax.plot([lo, hi], [y, y], color=color, lw=2.2)
        ax.scatter(v, y, color=color, s=64, zorder=3)
        ax.text(limit, y, f'{v:+.5f}     p = {p:.4f}', va='center', color=color, fontsize=10)

    fig, a = panel('完整方案相对各对照的提升', grid='x')
    keys = ['A000', 'A101', 'N-random', 'A110', 'A011', 'M-block']
    labels = ['直接融合', '移除微调修正', '随机负例', '移除四视角', '移除折扣修正', '移除显式历史特征']
    for i, key in enumerate(keys):
        interval(a, key, i, .033)
    a.axvline(0, color=slate, ls='--')
    a.set(yticks=range(6), yticklabels=[f'{v}   {k}' for k, v in zip(keys, labels)],
          xlim=(-.008, .052), ylim=(5.6, -.6), xticks=[0, .01, .02, .03],
          xlabel='Train OOF   ·   A111 减对照的 nDCG@10   ·   逐项 95% 区间与 Holm 校正 p 值')
    save('a_core_contrasts')

    fig, (a, b) = panel('历史输入对独立打分与联合重排的影响', count=2)
    for kind, label, color in [('plain', '冻结模型', blue), ('lora', 'LoRA', green)]:
        scores = [score(f'H-{kind}-{k}') for k in ('none', 'last', 'full')]
        a.plot(range(3), scores, 'o-', color=color, lw=2, label=label)
        for x, v in enumerate(scores):
            a.text(x, v + (.012 if kind == 'lora' else -.026), f'{v:.4f}', ha='center', color=color)
    a.set(xticks=range(3), xticklabels=['当前问题', '最近一轮', '完整历史'],
          xlim=(-.3, 2.3), ylim=(.42, .77), ylabel='独立排序 nDCG@10')
    a.legend(loc='upper left', ncol=2)
    b.grid(False)
    b.axvline(0, color=slate, ls='--')
    for i, key in enumerate(['H-delta-none', 'H-delta-last']):
        interval(b, key, i, .0115)
    b.set(yticks=[0, 1], yticklabels=['仅当前问题', '仅最近一轮'], ylim=(1.7, -.7),
          xlim=(-.003, .027), xticks=[0, .005, .01],
          xlabel='A111 减仅替换 T 历史的对照\n逐项 95% 区间，两项 Holm 校正后均不显著')
    save('h_history_sensitivity')

    fig, a = panel('历史打分工作量  ·  每项 211,300 对', grid='x')
    keys = ['plain/none', 'plain/last', 'lora/none', 'lora/last']
    left = np.zeros(4)
    for field, label, color in [('computed', '实际新算', blue), ('reused', '直接复用', green),
                                ('dedupe_hits', '去重', gold)]:
        values = np.array([history['H'][k][field] for k in keys])
        a.barh(range(4), values, left=left, color=color, height=.56, label=label)
        for i, v in enumerate(values):
            if field == 'dedupe_hits':
                a.text(left[i]+v+1800, i, f'{v:,}', va='center', color=color)
            else:
                a.text(left[i]+v/2, i, f'{v:,}', ha='center', va='center', color='white')
        left += values
    a.set(yticks=range(4), yticklabels=['冻结 · 当前问题', '冻结 · 最近一轮', 'LoRA · 当前问题', 'LoRA · 最近一轮'],
          xlim=(0, 232000), ylim=(3.6, -1.1), xlabel='查询与文档对数   ·   缓存命中包含直接复用与去重')
    a.legend(ncol=3, loc='upper center')
    save('history_workload')

    fig, a = panel('首轮与追问中的排序增益')
    pairs = [('A111', 'A000'), ('A111', 'A101'), ('A111', 'N-random'), ('H-lora-full', 'H-lora-last')]
    for i, (field, label, color) in enumerate([('first_turn', '首轮', blue), ('follow_up', '全部追问', green),
                                               ('third_plus', '其中第三轮及以后', gold)]):
        def value(k):
            if field == 'follow_up':
                return history[field][k]
            return float(slices[k, field]['ndcg10'])
        v = [value(l)-value(r) for l, r in pairs]
        a.bar(np.arange(4)+(i-1)*.23, v, width=.21, color=color, label=label)
    a.set(xticks=range(4), xticklabels=[l+' −\n'+r for l, r in pairs], ylabel='域等权 nDCG@10 差值')
    a.legend(loc='upper left')
    save('slice_first_vs_followup')

    gain = score('A111') - score('N-random')
    fig, a = panel(f'同预算下，难负例相对随机负例的增益为 {gain:+.6f}', 3.6, grid='x')
    for i, key in enumerate(['A101', 'N-random', 'A111']):
        a.scatter(score(key), i, color=[slate, blue, green][i], s=90)
        a.text(score(key)+.001, i, f'{score(key):.6f}', va='center')
    a.set(yticks=range(3), yticklabels=['无微调修正   A101', '随机负例   N-random', '难负例   A111'],
          xlim=(.714, .747), ylim=(2.5, -.5), xlabel='Train OOF nDCG@10   ·   随机与难负例各一个训练种子')
    save('n_sampling_policies')

    fig, a = panel('三项修正对总增益的 Shapley 分摊', 3.6, grid='x')
    bars = a.barh(['E   四视角', 'D   折扣分支', 'T   微调'], [shapley[k] for k in 'EDT'],
                  color=[slate, blue, green], height=.55)
    a.bar_label(bars, fmt='%+.6f', padding=6)
    a.set(xlim=(0, sum(shapley.values())*1.1), xlabel='六种加入顺序的平均增量   ·   仅作描述')
    save('a_shapley')

    fig, a = panel('视角子集的排序得分  ·  各对照校正后均不显著', 6, grid='x')
    keys = sorted((k for k in rows if k.startswith(('V-', 'VN-'))), key=score)
    a.scatter([score(k) for k in keys], range(len(keys)), color=[green if k.startswith('VN') else blue for k in keys])
    a.set(yticks=range(len(keys)), yticklabels=keys, xlabel='Train OOF nDCG@10')
    for k, c in [('A110', slate), ('A111', gold)]:
        a.axvline(score(k), color=c, ls='--', label=k)
    a.legend(loc='lower right')
    save('v_view_subsets')

    fig, a = panel('打分范围与排序深度的影响')
    for name, depths, c, marker in [('mask', [10,20,30], blue, 'o'), ('lock', [10,20,30], green, 'x'),
                                    ('local', [10,20,30,50], gold, 's'), ('view', [10,20], slate, '^')]:
        a.plot(depths, [score(f'K-{name}{k}') for k in depths], marker=marker, color=c, label=name)
    a.axhline(score('A111'), color=slate, ls='--', label='A111')
    a.set(xticks=[10,20,30,50], ylabel='Train OOF nDCG@10', xlabel='深度 K   ·   得分相同并不保证排序相同')
    a.legend(ncol=3, loc='lower right')
    save('k_depth_curves')

    fig, a = panel('单独调整各项权重时的排序得分')
    for key, c in zip('DTE', [blue, green, gold]):
        a.plot(range(3), [score('W-'+key+'low'), score('A111'), score('W-'+key+'high')],
               'o-', label=key, color=c, lw=2)
    a.set(xticks=range(3), xticklabels=['降低', '预选权重', '提高'], ylabel='Train OOF nDCG@10')
    a.legend(ncol=3, loc='lower right')
    save('w_weight_curves')


def _dev_comparison(folder, methods, domains, stats):
    """One fixed-candidate Dev comparison, separately from Train OOF exhibits."""
    labels = dict(biology='生物学', drones='无人机', earth_science='地球科学', economics='经济学',
                  hardware='硬件', law='法律', medicalsciences='医学', politics='政治',
                  psychology='心理学', robotics='机器人学', sustainable_living='可持续生活')
    blue, green, orange = '#28568e', '#007c73', '#ba5625'
    fig = Figure(figsize=(11, 5.6), layout='constrained')
    a, b = fig.subplots(1, 2, width_ratios=[1, 1.22])
    fig.suptitle('公开 Dev   |   固定每轮 100 篇候选，比较前十名的排序质量', fontsize=16)
    for ax in (a, b):
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e3ebef')
    scores = [float(methods[k]['ndcg10']) for k in ('direct_fusion', 'joint_evidence')]
    x, y = scores
    a.set(xlim=(.685, .728), ylim=(-.9, 1.55), yticks=(1, 0),
          yticklabels=('直接融合', '联合重排'), xticks=[.69, .70, .71, .72],
          xlabel='11 域等权 nDCG@10')
    n = stats['expected']['dev_turns']
    a.set_title(f'{n} 轮，按域等权提升 {y-x:+.6f}', pad=14)
    for rank, val, color in [(1, x, blue), (0, y, green)]:
        a.scatter(val, rank, color=color, s=95)
        a.text(val, rank+.18, f'{val:.6f}', ha='center', color=color, fontsize=12)
    lo, hi = stats['bootstrap_ci95']
    recall = float(methods['direct_fusion']['recall100'])
    a.text(.5, .045, f'增益的 95% 配对区间 [{lo:.4f}, {hi:.4f}]\n两组 Recall@100 均为 {recall:.6f}',
           ha='center', va='bottom', transform=a.transAxes, fontsize=10, linespacing=1.6)
    pairs = sorted((float(r['delta_ndcg10']), labels[k]) for k, r in domains.items())
    b.axvline(0, color='#778ea2', lw=1)
    for i, (value, label) in enumerate(pairs):
        color = green if value >= 0 else orange
        b.barh(i, value, height=.52, color=color)
        b.text(value+(.001 if value >= 0 else -.001), i, f'{value:+.4f}', fontsize=10, va='center',
               ha='left' if value >= 0 else 'right', color=color)
    b.set(yticks=range(len(pairs)), yticklabels=[label for _, label in pairs],
          xlabel='联合重排减直接融合的 nDCG@10', xlim=(-.024, .076))
    b.set_title(f'{sum(v > 0 for v, _ in pairs)} 个领域改善，{sum(v < 0 for v, _ in pairs)} 个下降', pad=14)
    for ext in ('png', 'pdf'):
        fig.savefig(folder / f'fig_dev_comparison.{ext}', dpi=200, bbox_inches='tight', pad_inches=.2,
                    metadata={'CreationDate': None} if ext == 'pdf' else None)
