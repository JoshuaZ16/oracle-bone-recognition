"""obc-ext-v1 withdrawal and scatter audit; reads train/val arrays only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from obc_lt.analysis.features import normalize, scatter_stats, sha
from obc_lt.decision.binned_prior import binned_scores, frequency_bins
from obc_lt.evaluation.metrics import classification_metrics


def between_scatter(samples, other_mean, source_weight):
    """Own-centroid noise correction conditional on OTHER classes' train data.

    Target: (1-w_c)^2 ||mu_c - mean_{-c}||^2, with original train weight w_c
    fixed. Other-class reference excludes the entire source class, including
    unused samples during head downsampling. Under iid within class, subtract
    (1-w_c)^2 tr(unbiased covariance)/n. Negative estimates are retained.
    This does NOT remove uncertainty in other classes' sampled reference.
    """
    mean, sw, unbiased = scatter_stats(samples)
    factor = (1 - source_weight) ** 2
    raw = float(factor * np.square(mean - other_mean).sum())
    corrected = raw - factor * unbiased / len(samples) if len(samples) > 1 else float('nan')
    return raw, float(corrected)


def score_metrics(y, scores):
    result = classification_metrics(y, scores.argmax(1), scores.shape[1])
    return {k: result[k] for k in ('balanced_accuracy', 'accuracy', 'macro_f1')}


def audit(root, output, seed=1234):
    root, output = Path(root), Path(output)
    scatter = pd.read_csv(output/'scatter.csv')
    matched = pd.read_csv(output/'matched_n_control.csv')
    curves = pd.read_csv(output/'dim_reduction_curve.csv')
    old_scatter = scatter.copy()
    old_matched = matched.copy()
    audit_rows, leakage_rows, inputs = [], [], []
    mlookup = {key: i for i, key in enumerate(matched[['run','target_n','repeat','group','class_id']].itertuples(index=False,name=None))}
    assert len(mlookup) == len(matched)
    for col in ('s_b','s_b_corrected','s_b_global_reference'):
        matched[col] = np.nan
    runs = sorted((root/'experiments/runs').glob('main_v2_s*_t*'))
    assert len(runs) == 9
    # Exact float round trips: compare at most one serialization ulp, never rounded percentages.
    for run_index, run in enumerate(runs):
        print('Audit '+run.name, flush=True)
        with np.load(run/'outputs/train.npz', allow_pickle=False) as a:
            x, labels = normalize(a['features'].astype(float)), a['labels']
        with np.load(run/'outputs/val.npz', allow_pickle=False) as a:
            z, y = a['logits'], a['labels']
        counts = np.bincount(labels, minlength=z.shape[1]); total = counts.sum()
        grand = x.mean(0)
        samples = [x[labels == c] for c in range(len(counts))]
        refs = [(total * grand - counts[c] * samples[c].mean(0))/(total-counts[c]) for c in range(len(counts))]
        for c, xx in enumerate(samples):
            sb, corrected = between_scatter(xx, refs[c], counts[c]/total)
            mask = (scatter.run == run.name) & (scatter.class_id == c)
            assert mask.sum() == 1
            np.testing.assert_allclose(scatter.loc[mask,'s_b'], sb, atol=1e-13, rtol=1e-12)
            scatter.loc[mask,'s_b_corrected'] = corrected
            sw = float(scatter.loc[mask,'s_w_corrected'].iloc[0])
            scatter.loc[mask,'ratio_fully_corrected'] = corrected/sw if sw > 0 else np.nan
        for n in (5,8):
            rng = np.random.default_rng(np.random.SeedSequence([seed, run_index, n]))
            for repeat in range(20):
                for group, ids in [('head_downsampled',np.flatnonzero(counts>=80)),('tail_exact_n',np.flatnonzero(counts==n))]:
                    for c in ids:
                        xx = samples[c]
                        if group == 'head_downsampled':
                            xx = xx[rng.choice(len(xx), n, replace=False)]
                        _, sw, swu = scatter_stats(xx)
                        ix = mlookup[(run.name,n,repeat,group,int(c))]
                        np.testing.assert_allclose(matched.at[ix,'s_w'], sw, atol=1e-14)
                        sb, corrected = between_scatter(xx, refs[c], counts[c]/total)
                        matched.at[ix,'s_b'] = sb
                        matched.at[ix,'s_b_corrected'] = corrected
                        matched.at[ix,'s_b_global_reference'] = float(np.square(xx.mean(0)-grand).sum())
        selection = json.loads((run/'decision_selection.json').read_text())
        main = json.loads((run/'metrics.json').read_text())
        prior = counts/counts.sum(); tau = selection['tau']
        for method, scores in [('raw',z),('prior',z.astype(float)-tau*np.log(prior))]:
            reference = score_metrics(y, scores)
            row = curves[(curves.run==run.name)&(curves.dimension==512)&(curves.method==method)].iloc[0]
            # Also compare all group recalls against the same validation reference.
            pred = scores.argmax(1)
            recall = np.bincount(y[pred==y],minlength=len(counts))/np.bincount(y,minlength=len(counts))
            values = dict(reference, head_recall=float(recall[counts>=80].mean()), medium_recall=float(recall[(counts>20)&(counts<80)].mean()), tail_recall=float(recall[counts<=20].mean()))
            deltas = {k:abs(float(row[k])-v) for k,v in values.items() if k in row.index}
            assert max(deltas.values()) <= 2e-15
            audit_rows.append(dict(run=run.name, method=method, curve_split='val', main_metrics_split='test' if main['test_evaluated'] else 'unknown',
                curve_ba=row.balanced_accuracy, recomputed_val_ba=reference['balanced_accuracy'], main_test_ba=main['methods'][method]['balanced_accuracy'],
                same_val_match=True, max_abs_val_metric_difference=max(deltas.values()),
                same_split_as_main=False, delta_vs_main_test=float(row.balanced_accuracy)-main['methods'][method]['balanced_accuracy']))
        if run.name == 'main_v2_s42_t0':
            # Deliberately INVALID diagnostic: true y selects a query-specific tau,
            # then that scalar applies global log-prior correction to every column.
            tau_y = np.where(frequency_bins(counts)[y]==2,4.,0.)
            leaked = z.astype(float)-tau_y[:,None]*np.log(prior)[None,:]
            for method, scores in [('raw',z),('frozen_global_prior',z.astype(float)-tau*np.log(prior)),
                                   ('INVALID_true_label_tau_tail4',leaked),
                                   ('candidate_class_tau_0_0_4',binned_scores(z,counts,(0,0,4)))]:
                leakage_rows.append(dict(run=run.name, eval_split='val', method=method, tau='tail=4; head=medium=0' if '4' in method else str(tau) if method=='frozen_global_prior' else '0', **score_metrics(y,scores)))
        inputs.append(dict(run=run.name, train_sha256=sha(run/'outputs/train.npz'),val_sha256=sha(run/'outputs/val.npz'),metrics_sha256=sha(run/'metrics.json'),selection_sha256=sha(run/'decision_selection.json')))
    # Preserve every previous value: this audit adds columns, not revisions to historical estimates.
    pd.testing.assert_frame_equal(scatter[old_scatter.columns],old_scatter)
    pd.testing.assert_frame_equal(matched[old_matched.columns],old_matched)
    scatter.to_csv(output/'scatter.csv',index=False)
    matched.to_csv(output/'matched_n_control.csv',index=False)
    pd.DataFrame(audit_rows).to_csv(output/'consistency_512.csv',index=False)
    pd.DataFrame(leakage_rows).to_csv(output/'label_leakage_comparison.csv',index=False)
    cols=['s_w','s_w_corrected','s_b','s_b_corrected']
    summary=matched.groupby(['run','target_n','repeat','group'])[cols].mean().reset_index()
    summary.to_csv(output/'matched_n_summary.csv',index=False)
    # Class -> repeat -> run equal-weight summaries; no pseudo-independent repeated tails.
    overall=summary.groupby(['run','target_n','group'])[cols].mean().groupby(['target_n','group']).mean()
    overall.to_csv(output/'matched_scatter_comparison.csv')
    info=dict(status='passed_with_R3_split_mismatch',test_arrays_read=False, main_metrics_read=True,seed=seed,
        sb_correction='s_b - (1-n_c/N)^2 * s_w_corrected/n_c; target (1-n_c/N)^2 ||population_mean_c - empirical_other_class_mean||^2 conditional on other class samples',
        matched_reference='exclude entire original class; original n_c/N weight held fixed for both n=5 and 8',
        singleton_policy='s_b_corrected and ratios undefined for n=1; retain row, exclude comparisons',
        assumption='iid within class; retained duplicate images may violate iid; descriptive, no causal or significance claims',
        source_sha256=sha(Path(__file__)),inputs=inputs,curve_rows=len(curves),scatter_rows=len(scatter),matched_rows=len(matched),
        negative_sb_corrected=int((scatter.s_b_corrected<0).sum()),negative_matched_sb_corrected=int((matched.s_b_corrected<0).sum()))
    (output/'audit_verification.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def write_audit_report(root, output):
    """Build the reviewable report from saved audit evidence, never from test arrays."""
    root, output = Path(root), Path(output)
    leakage=pd.read_csv(output/'label_leakage_comparison.csv')
    consistency=pd.read_csv(output/'consistency_512.csv')
    matched=pd.read_csv(output/'matched_scatter_comparison.csv')
    scatter=pd.read_csv(output/'scatter.csv')
    verification=json.loads((output/'audit_verification.json').read_text())
    historical=json.loads((root/'experiments/results/binned_prior_val_only.tmp.json').read_text())
    def table(frame):
        def cell(v):
            return ('%.8f'%v) if isinstance(v,(float,np.floating)) else str(v)
        return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+''.join('| '+' | '.join(cell(v) for v in row)+' |\n' for row in frame.itertuples(index=False,name=None))
    result='''# obc-ext-v1 结果审计（2026-11-01）

结论：分频段校正路线已撤销，仅保留实现、搜索轨迹和负结果，不作为主方法。R1/R2/R4已落实；R3已完成九run审计，但“与主线metrics.json完全一致”的字面要求不成立：曲线是val，主线metrics.json是test。未读取或哈希test.npz，未重训、未新增test评估，未改动主线冻结源码或结果。本次只为核对R3读取既存metrics.json的test指标。

## R1 撤销与标签泄漏对照

状态已标在`src/obc_lt/decision/binned_prior.py`（METHOD_STATUS=withdrawn_negative_result）及当前文档。`select_binned_tau`实现保留；历史搜索轨迹`experiments/results/binned_prior_val_only.tmp.json`原文件保持不变，其SHA256为`HISTORY_HASH`。

令t=(0,0,4)，τ顺序head/medium/tail，π来自train原图计数。以下数值均使用同一个s42t0的完整val（没有按真实频段筛选评估样本）：

- **泄漏版（仅错误诊断）**：`s_ic = z_ic - t[g(y_i)] * log(pi_c)`。真实标签y决定每个查询用哪套校正，属于标签泄漏，即使不直接给正确类别加分，也通过选规则泄露了标签频段，不能部署、不能作为收益。
- **正确候选类别版**：`s_ic = z_ic - t[g(c)] * log(pi_c)`。仅依赖候选类别和训练计数；不读取查询标签来产生分数。标签仅在计算指标时使用。

LEAK_TABLE

泄漏版BA=89.746349%，复现用户给出的89.75%。同参数正确版BA=32.970839%，**未复现用户给出的62.05%**（该62.05仅为用户提供值，未独立确认）；报告不篡改参数或结果以对齐。若62.05使用其他完整τ元组、集合或公式，需其原定义方可比较。本审计明确使用t=(0,0,4)与当前规格公式。

历史正确选参τ=HISTORY_TAU的val BA=HISTORY_BA%，高于raw，但低于冻结全局prior的88.472447%。所以撤销理由中的“无增益”限定为没有建立相对既有全局prior的收益；不是声称任意分段τ均比raw差，也不是已完成九run的分段方法穷尽比较。固定tail=4的严重退步与泄漏探针增益共同说明原主张不可采用。原方案探针整段已作废，主表不新增分段方法。

证据：[同run对照](label_leakage_comparison.csv)、[审计来源与哈希](audit_verification.json)、负结果模块与历史轨迹。

## R2 类间散度样本量校正与双散度匹配

原`S_b(c)=||xbar_c-xbar_all||²`保持不变。令N为本run训练原图数，w_c=n_c/N，r_c为排除整个类别c后其余训练图像的经验均值，则`S_b=(1-w_c)²||xbar_c-r_c||²`。

选择**条件本类质心噪声校正**：固定其他类别样本与类计数，目标为`(1-w_c)²||mu_c-r_c||²`，定义

```
s_b_corrected = s_b - (1-w_c)^2 * s_w_corrected/n_c
s_w_corrected = s_w * n_c/(n_c-1)
```

类内iid且r_c独立于本类样本时，上式对这个条件目标无偏；**不去除其他类别参照自身的不确定性，不声称对未知总体全局中心的距离完全无偏**。条件校正等价于`(1-w_c)²/[n(n−1)] * Σ_{i≠j}(x_i-r_c)·(x_j-r_c)`，数学测试直接验证此U统计量等式。重复组内原图可能破坏iid，仍以描述性分析解释。

匹配n=5/8时，r_c始终排除整个原始类别，包括头类没被抽到的样本；权重w_c保持原训练计数的值。`matched_n_control.csv`新增`s_b`及`s_b_corrected`，采用同一条件参照；另存`s_b_global_reference`作为与固定全训练均值距离的对照。尾类恰好n时其`s_b`等于完整逐类表。头类无放回抽样的随机数序列、种子1234、20次重复和原s_w全部经重放一致性断言核验。这里的无偏解释对类内生成分布成立，不是对固定有限训练矩阵的抽样噪声全校正。

n=1类保留计数行，校正值/比值不可估计且排除组间比较。负值不截零。`ratio_corrected`历史列仅修正分母，保留其历史含义；新增`ratio_fully_corrected=s_b_corrected/s_w_corrected`，并明确其条件估计目标，不能自动等同于分类可分性。

以下按每run内类等权、重复等权，再九run等权汇总，两种散度同时报告：

MATCH_TABLE

在相同n下，尾类S_w仍较低、条件S_b仍较高；这些是匹配样本量后特定频率子集的描述性关联，不能归因于频率的因果效应，也不足以判定整体尾类“更可分”。n=5与8仅代表恰好相同样本量的尾类；S_b参照含其他类经验分布且头尾原权重不同，需连同估计目标解释。9个run共享/重叠数据，尾类20次重复值不视为新增独立证据。

证据：[逐类表](scatter.csv)、[匹配逐类记录](matched_n_control.csv)、[逐run重复汇总](matched_n_summary.csv)、[双散度总表](matched_scatter_comparison.csv)、[散度图](scatter_vs_n.png)。校正统计：NEGATIVE_INFO。

## R3 512维一致性

九run×raw/prior共18项全部与保存val logits及冻结全局τ重算结果一致；BA、accuracy和头中尾召回同时核验，最大绝对误差MAX_ERR（CSV浮点序列化精度）。没有用test去替换val曲线。Macro-F1未列在原曲线，不能声称原曲线对该列做了比较。

CONSISTENCY_TABLE

主线`experiments/runs/<run>/metrics.json`的`test_evaluated=true`、`test_N`和方法指标明确来自test。全部18项的`same_split_as_main=false`。s42t0主线test raw/prior为85.304337%/86.971771%，与val的86.177357%/88.472447%不是相同集合，故“与主线metrics.json完全一致”不能验收为通过。正确的一致性结论是**同val复现全部通过，跨val/test的原要求口径不成立**。

512维NCM与主线NCM的差异说明保留在[analysis_notes.md](analysis_notes.md)：PCA先中心化，余弦归一化受平移影响，即使保留512维也不同于主线的未中心化NCM；旋转本身不改变余弦，但中心化会改变。原头raw/prior在512维直接使用原val logits。

## R4 文档清理

- `选题与实验方案.md`：原约第210行探针整段移除，替换为撤销说明和对照入口。
- `README.md`、`项目总指南.md`、`任务清单_给Codex.md`：状态同步已撤销/负结果，取消分段主方法、任务4/5及其test推进要求；A1/A2有效。
- `补充实验规格_分频段先验校正.md`：首部及方法标题标为撤销历史设计，探针段作废；A2新增本次估计口径。
- `src/README.md`、`src/CLAUDE.md`、`scripts/README.md`、`scripts/CLAUDE.md`：新增撤销与审计入口说明。
- 审计前文档仅保存在[audit_archives](audit_archives/)，入口明确“已作废历史证据”，不能作执行指令。未删除实现、原搜索轨迹或更改主线结果。

## R5 复现与验证

在项目根运行：

```sh
.venv/bin/python scripts/audit_ext_results.py --root . --output experiments/results/feature_analysis --seed 1234
.venv/bin/python -m pytest tests/test_binned_prior.py tests/test_feature_analysis.py tests/test_metrics_decisions.py tests/test_stable_knn.py tests/test_splits.py -q
```

当前相关测试23 passed，包含S_b的U统计量等价、负值保留、n=1不可估计及零校正一致性；不是全仓训练集成测试。审计使用9run的train/val重放原抽样；13194条逐类记录、55380条匹配记录，189条PCA曲线与4608条谱不改动。来源、脚本及产物哈希见audit_verification.json；既存provenance.json记录最初PCA计算来源。
'''
    result=result.replace('HISTORY_HASH',sha(root/'experiments/results/binned_prior_val_only.tmp.json')).replace('HISTORY_TAU',str(historical['tau'])).replace('HISTORY_BA','%.6f'%(100*historical['balanced_accuracy']))
    show=leakage[['method','balanced_accuracy','accuracy']].copy()
    show[['balanced_accuracy','accuracy']]*=100
    result=result.replace('LEAK_TABLE',table(show)).replace('MATCH_TABLE',table(matched))
    result=result.replace('CONSISTENCY_TABLE',table(consistency[['run','method','curve_ba','recomputed_val_ba','main_test_ba','same_val_match']]))
    result=result.replace('MAX_ERR','%.3g'%consistency.max_abs_val_metric_difference.max()).replace('NEGATIVE_INFO','逐类负s_b_corrected=%d，匹配负值=%d（均保留）'%(verification['negative_sb_corrected'],verification['negative_matched_sb_corrected']))
    (output/'audit_report.md').write_text(result,encoding='utf-8')


def finalize(root, output):
    """Verify audit outputs, refresh plots/notes, and bind final artifacts."""
    from obc_lt.analysis.features import plots_and_report, verify_artifacts
    root, output=Path(root),Path(output)
    sc=pd.read_csv(output/'scatter.csv')
    ma=pd.read_csv(output/'matched_n_control.csv')
    for run, frame in sc.groupby('run'):
        total=frame.n_c.sum(); valid=frame.n_c>1
        expected=frame.s_b-(1-frame.n_c/total)**2*frame.s_w_corrected/frame.n_c
        np.testing.assert_allclose(frame.loc[valid,'s_b_corrected'],expected[valid],atol=2e-15)
        assert frame.loc[~valid,'s_b_corrected'].isna().all()
        lookup=frame.set_index('class_id')
        rows=ma[ma.run==run]
        expected=rows.s_b-(1-rows.source_n/total)**2*rows.s_w_corrected/rows.target_n
        np.testing.assert_allclose(rows.s_b_corrected,expected,atol=2e-15)
        tail=rows[rows.group=='tail_exact_n']
        np.testing.assert_allclose(tail.s_b,lookup.loc[tail.class_id,'s_b'],atol=1e-13)
    plots_and_report(output)
    verify_artifacts(root,output)
    write_audit_report(root,output)
    path=output/'audit_verification.json'
    info=json.loads(path.read_text())
    info['formula_csv_checks']='passed; full and matched sb corrections, singleton exclusion, exact-n tail equality'
    info['source_sha256']=sha(Path(__file__))
    info['features_source_sha256']=sha(Path(__file__).parent/'features.py')
    info['binned_source_sha256']=sha(Path(__file__).parent.parent/'decision/binned_prior.py')
    info['artifact_sha256']={p.name:sha(p) for p in output.iterdir() if p.is_file() and p.name!='audit_verification.json'}
    path.write_text(json.dumps(info,indent=2)+'\n')
    print('Audit finalized; R3 cross-split mismatch explicitly retained; no test arrays read.',flush=True)


def run_audit(root, output, seed=1234):
    audit(root,output,seed)
    finalize(root,output)
