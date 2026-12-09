"""Train-only PCA/scatter analysis; validation evaluation; never opens test."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd

DIMS = (8, 16, 32, 64, 128, 256, 512)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def scatter_stats(x):
    n = len(x)
    mean = x.mean(axis=0)
    sw = float(np.square(x - mean).sum() / n)
    return mean, sw, sw * n / (n - 1) if n > 1 else float('nan')


def pca_and_head(x, logits):
    """Recover existing affine map algebraically, without training a new classifier."""
    mean = x.mean(axis=0)
    u, s, vt = svd(x - mean, full_matrices=False, check_finite=False)
    if s[-1] <= s[0] * 1e-10:
        raise ValueError('Feature matrix rank deficient: cannot uniquely recover head')
    zmean = logits.mean(axis=0)
    weights_pca = (u.T @ (logits - zmean)) / s[:, None]
    return mean, s, vt, zmean, weights_pca


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(labels, pred, counts):
    support = np.bincount(labels, minlength=len(counts))
    tp = np.bincount(labels[pred == labels], minlength=len(counts))
    recall = tp / support
    return dict(balanced_accuracy=float(recall.mean()), accuracy=float((labels == pred).mean()),
                head_recall=float(recall[counts >= 80].mean()),
                medium_recall=float(recall[(counts > 20) & (counts < 80)].mean()),
                tail_recall=float(recall[counts <= 20].mean()))


def analyze(root, output, seed=1234):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spectra, curves, scatters, matched, provenance = [], [], [], [], []
    runs = sorted((root / 'experiments/runs').glob('main_v2_s*_t*'))
    if len(runs) != 9:
        raise ValueError('Expected exactly nine runs')
    for run_index, run in enumerate(runs):
        print('Analyzing ' + run.name, flush=True)
        train_path, val_path = run / 'outputs/train.npz', run / 'outputs/val.npz'
        with np.load(train_path) as z:
            x, logits, labels = z['features'].astype(float), z['logits'].astype(float), z['labels']
        with np.load(val_path) as z:
            v, vz, vl = z['features'].astype(float), z['logits'].astype(float), z['labels']
        if not all(np.isfinite(a).all() for a in (x, logits, v, vz)):
            raise ValueError('Nonfinite train/val data')
        if not np.all(np.bincount(vl, minlength=logits.shape[1]) > 0):
            raise ValueError('Validation must cover every class')
        counts = np.bincount(labels, minlength=logits.shape[1])
        if np.any(counts == 0):
            raise ValueError('Training must cover every class')
        prior = counts / counts.sum()
        selection_path = run / 'decision_selection.json'
        selection = json.loads(selection_path.read_text())
        tau = selection['tau']
        mean, s, vt, zmean, wp = pca_and_head(x, logits)
        tx, vx = (x - mean) @ vt.T, (v - mean) @ vt.T
        reconstruction = vx @ wp + zmean
        max_error = float(np.abs(reconstruction - vz).max())
        disagreements = int(np.count_nonzero(reconstruction.argmax(1) != vz.argmax(1)))
        if max_error > 1e-3 or disagreements:
            raise AssertionError('Recovered affine head failed validation: %s, %s' % (max_error, disagreements))
        variance_ratio = s ** 2 / (s ** 2).sum()
        for i in range(len(s)):
            spectra.append(dict(run=run.name, component=i+1, explained_variance=float(s[i]**2/(len(x)-1)),
                                explained_variance_ratio=float(variance_ratio[i]),
                                cumulative_explained_variance=float(variance_ratio[:i+1].sum()),
                                fit_split='train', fit_source=str(train_path.relative_to(root))))
        for dim in DIMS:
            # Project centered features then reconstruct into the original affine head.
            reduced_logits = vx[:, :dim] @ wp[:dim] + zmean if dim < 512 else vz
            train_projected = normalize(tx[:, :dim])
            prototypes = np.zeros((len(counts), dim))
            np.add.at(prototypes, labels, train_projected)
            prototypes = normalize(prototypes / counts[:, None])
            ncm = normalize(vx[:, :dim]) @ prototypes.T
            for method, scores in [('raw', reduced_logits), ('prior', reduced_logits - tau*np.log(prior)), ('ncm', ncm)]:
                curves.append(dict(run=run.name, dimension=dim, method=method, eval_split='val',
                                   tau=tau if method == 'prior' else '', **metrics(vl, scores.argmax(1), counts)))
        xn = normalize(x)
        grand_mean = xn.mean(0)
        class_samples = [xn[labels == c] for c in range(len(counts))]
        for c, samples in enumerate(class_samples):
            cm, sw, corrected = scatter_stats(samples)
            sb = float(np.square(cm - grand_mean).sum())
            valid = len(samples) > 1
            scatters.append(dict(run=run.name, class_id=c, n_c=len(samples),
                                 group='head' if len(samples)>=80 else 'medium' if len(samples)>20 else 'tail',
                                 included=valid, s_w=sw if valid else '', s_w_corrected=corrected if valid else '',
                                 s_b=sb, ratio=sb/sw if valid and sw>0 else '',
                                 ratio_corrected=sb/corrected if valid and corrected>0 else ''))
        # Each exact-n tail class remains intact; head classes are sampled without replacement.
        for target_n in (5, 8):
            rng = np.random.default_rng(np.random.SeedSequence([seed, run_index, target_n]))
            tail_ids = np.flatnonzero(counts == target_n)
            for repeat in range(20):
                for group, ids in [('head_downsampled', np.flatnonzero(counts >= 80)), ('tail_exact_n', tail_ids)]:
                    for c in ids:
                        samples = class_samples[c]
                        if group == 'head_downsampled':
                            samples = samples[rng.choice(len(samples), target_n, replace=False)]
                        _, sw, corrected = scatter_stats(samples)
                        matched.append(dict(run=run.name, target_n=target_n, repeat=repeat, seed=seed,
                                            group=group, class_id=int(c), source_n=int(counts[c]),
                                            s_w=sw, s_w_corrected=corrected))
        provenance.append(dict(run=run.name, train_source=str(train_path.relative_to(root)),
                               val_source=str(val_path.relative_to(root)), train_sha256=sha(train_path),
                               val_sha256=sha(val_path), selection_source=str(selection_path.relative_to(root)),
                               selection_sha256=sha(selection_path), frozen_tau=tau,
                               affine_validation_max_error=max_error, affine_validation_argmax_disagreements=disagreements,
                               n_singletons=int((counts == 1).sum()), seed_sequence=[seed, run_index]))
        del x, logits, v, vz, tx, vx, xn, class_samples
    write_csv(output/'pca_spectrum.csv', spectra)
    write_csv(output/'dim_reduction_curve.csv', curves)
    write_csv(output/'scatter.csv', scatters)
    write_csv(output/'matched_n_control.csv', matched)
    (output/'provenance.json').write_text(json.dumps(dict(seed=seed, fit_split='train', eval_split='val',
        test_read=False, dimensions=DIMS, normalization_for_scatter='L2 each original feature',
        affine_head='train-only algebraic recovery from features/logits; PCA reconstruction through original affine map; full dimension uses saved val logits',
        ncm='centered PCA coordinates; L2 each sample; recompute class mean in reduced space; L2 each prototype; cosine',
        scatter_between='s_b(c)=squared distance from class mean to image-weighted global train mean',
        runs=provenance), indent=2))
    from obc_lt.analysis.result_audit import run_audit
    run_audit(root, output, seed)
    print('Completed: %s curve rows; %s scatter rows; %s matched rows' % (len(curves), len(scatters), len(matched)), flush=True)


def plots_and_report(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'savefig.dpi':180})
    curves = pd.read_csv(output/'dim_reduction_curve.csv')
    fig, ax = plt.subplots(figsize=(7,4.4), constrained_layout=True)
    for method, color in [('raw','#2962a0'), ('prior','#c96b2c'), ('ncm','#438564')]:
        grouped = curves[curves.method == method].groupby('dimension').balanced_accuracy
        means, stds = grouped.mean()*100, grouped.std()*100
        ax.plot(means.index, means, marker='o', color=color, label=method)
        ax.fill_between(means.index, means-stds, means+stds, alpha=.12, color=color)
    ax.set(xscale='log', xlabel='PCA dimension', ylabel='Validation balanced accuracy (%)', title='Train-fitted PCA: nine runs (mean ± SD)')
    ax.set_xticks(DIMS, [str(d) for d in DIMS]); ax.legend(); ax.grid(alpha=.15)
    fig.savefig(output/'dim_reduction_curve.png'); plt.close(fig)
    scatter = pd.read_csv(output/'scatter.csv')
    valid = scatter[scatter.included]
    fig, axes = plt.subplots(1,3,figsize=(12,4), constrained_layout=True)
    for ax, columns, title in zip(axes, [('s_w','s_w_corrected'), ('s_b','s_b_corrected'), ('ratio','ratio_fully_corrected')], ['Within-class scatter','Between-class scatter','Between / within']):
        grouped = valid.groupby('n_c')
        for col in columns:
            values = grouped[col].mean()
            ax.plot(values.index, values, '.', markersize=3, alpha=.6, label=col)
        ax.set(xscale='log', xlabel='Training images per class', title=title)
        ax.legend(); ax.grid(alpha=.15)
    if (valid.groupby('n_c')[['ratio','ratio_fully_corrected']].mean() <= 0).any().any():
        axes[2].set_yscale('symlog', linthresh=.1)
    else:
        axes[2].set_yscale('log')
    fig.suptitle('L2-normalized train features; n=1 excluded; mean across class/run at each n')
    fig.savefig(output/'scatter_vs_n.png'); plt.close(fig)
    matched = pd.read_csv(output/'matched_n_control.csv')
    # Aggregate by class, then repeat, then run to avoid treating repeated tail records as independent data.
    matched_summary = matched.groupby(['run','target_n','repeat','group'])[['s_w','s_w_corrected','s_b','s_b_corrected']].mean().reset_index()
    matched_summary.to_csv(output/'matched_n_summary.csv', index=False)
    group_summary = valid.groupby(['run','group'])[['s_w','s_w_corrected','s_b','s_b_corrected','ratio','ratio_corrected','ratio_fully_corrected']].mean().groupby('group').mean()
    matched_means = matched_summary.groupby(['target_n','group'])[['s_w','s_w_corrected','s_b','s_b_corrected']].mean()
    singleton = scatter.groupby('run').apply(lambda g: int((g.n_c == 1).sum()), include_groups=False)
    text = '''# A1/A2 离线分析说明\n\n计算使用 train.npz、val.npz 和已冻结 decision_selection.json，不读取 test 数组、不重训；审计另读取主线 metrics.json 的既存 test 指标，仅披露集合差异。分频段校正路线已撤销，现有实现与轨迹保留为负结果，不作为主方法。所有指标为验证集描述性结果；prior 沿用原主线全局 τ，未因降维重调。本次仅比较 raw/prior/ncm，不能据此断言三段校正的维数稳健性。\n\nPCA 使用各 run 的原始 train 特征中心化后完整 SVD；无白化。raw/prior 的降维定义为保留前 k 个 PCA 坐标后重建特征，再送入原仿射头。由于仅允许读 NPZ，仿射头由 train features/logits 代数恢复，未做分类优化；各 run 的 val 恢复最大误差和预测一致性记录在 provenance.json，512 维使用保存的原始 logits。NCM 在中心化的 PCA 空间中逐样本 L2，重算类均值并 L2，不投影原全维原型。因此 512 维 NCM 含中心化影响，并非原主线 NCM 的完全复刻。\n\nA2 使用逐样本 L2 的原始 train 特征。类间散度定义为类均值与按图像加权的全局 train 均值之平方距离。n=1 的原始散度不参与比较；CSV 保留计数行并留空类内估计。重复组内保留原图仍参与计数，未假定它们为独立新增信息。\n\n## 实测汇总\n\n头中尾统计先在每个 run 内对类等权平均，再对九个 run 等权平均：\n\n'''
    text += '```csv\n' + group_summary.to_csv(float_format='%.5f') + '```' + '\n\n单样本类计数（每个 run）：\n\n' + singleton.to_string() + '\n\n'
    text += '严格匹配相同 n 的对照（head 无放回抽 n=5/8，每类每 n 20 次；tail 选原始恰好 n=5/8 的类，重复值仅作配对参照，不作为额外独立样本）：\n\n' + '```csv\n' + matched_means.to_csv(float_format='%.5f') + '```' + '\n\n'
    text += '''## 频率效应与样本量效应\n\n未经校正的 S_w 存在小样本向下偏差，原始组间差异混合了频率和样本量效应；n/(n−1) 校正降低此偏差，但不移除其他混杂。匹配对照让头尾比较使用相同 n，剩余差异属于控制样本量后的描述性频率组关联，不能认定为频率的因果效应，也不能单凭 S_w 认定尾类更可分或更难。恰好 n=5/8 的尾类只是尾类子集；结论不能推广至所有尾类。20 次抽样反映头类下采样波动，九个 run 共享数据且模型/划分相关，不应把全部行视作独立样本做显著性推断。\n\nS_b_corrected 的定义为 S_b − (1−n_c/N)² S_w_corrected/n_c；其他类别的经验均值作为条件固定参照，参照排除整个源类别。该式去除本类质心噪声，不校正其他类参照的不确定性；要求类内iid，重复图像会影响此假设。匹配子样本仍使用原类别权重和排除整个源类别的参照。负估计保留，不截零；n=1不可估计。ratio_corrected 旧列仅修正S_w，完整修正比值见ratio_fully_corrected。组间解释必须同时检查匹配S_w与S_b。所有实际输入及哈希见 provenance.json 与 audit_verification.json；两图为验证集降维曲线和 train 散度图，主表未改动。\n'''
    for n in (5,8):
        h = matched_means.loc[(n,'head_downsampled'),'s_w']
        t = matched_means.loc[(n,'tail_exact_n'),'s_w']
        hb = matched_means.loc[(n,'head_downsampled'),'s_b']
        tb = matched_means.loc[(n,'tail_exact_n'),'s_b']
        text += '\n实测同样本量 n=%d：head/tail S_w=%.5f/%.5f，同时S_b=%.5f/%.5f；二者校正版见上表。两种散度共同解释，不能单凭其一判定可分性。\n' % (n,h,t,hb,tb)
    text += '\n\n撤销、标签泄漏对照与九run一致性审计见 [audit_report.md](audit_report.md)。主线metrics.json为test，512维曲线为val，禁止宣称二者同集合完全一致。\n'
    leakage_path = output/'label_leakage_comparison.csv'
    if leakage_path.exists():
        comparison = pd.read_csv(leakage_path).set_index('method')
        leaked = 100*comparison.loc['INVALID_true_label_tau_tail4','balanced_accuracy']
        correct = 100*comparison.loc['candidate_class_tau_0_0_4','balanced_accuracy']
        text += '\n\n## 已撤销路线与标签泄漏负结果\n\n分频段校正已撤销，不作为主方法。s42t0同一完整val，固定τ=(0,0,4)：按真实标签选择每条查询的τ再对全部候选做全局校正，是标签泄漏，BA=%.6f%%；按候选类别施加τ的正确版BA=%.6f%%。前者复现89.75%%，后者未复现用户提供的62.05%%，不改动公式或参数凑数。原探针增益作废。正确版历史选中τ=(0,0,0.5)有raw以上收益，但低于冻结全局prior，不声称所有正确版参数均比raw差。公式、完整参数及来源见audit_report.md和label_leakage_comparison.csv。\n' % (leaked,correct)
    (output/'analysis_notes.md').write_text(text, encoding='utf-8')


def verify_artifacts(root, output):
    """Independent input and row-coverage audit; train/val only."""
    import pandas as pd
    root, output = Path(root), Path(output)
    curves = pd.read_csv(output/'dim_reduction_curve.csv')
    spectrum = pd.read_csv(output/'pca_spectrum.csv')
    scatter = pd.read_csv(output/'scatter.csv')
    matched = pd.read_csv(output/'matched_n_control.csv')
    provenance = json.loads((output/'provenance.json').read_text())
    records = []
    assert len(curves) == 189 and len(spectrum) == 4608 and len(scatter) == 9*1466
    assert curves[['balanced_accuracy','accuracy','head_recall','medium_recall','tail_recall']].notna().all().all()
    assert set(curves.eval_split) == {'val'}
    for info in provenance['runs']:
        run = info['run']
        nclasses = 1466
        counts = None
        for split in ('train','val'):
            path = root/info[split+'_source']
            assert sha(path) == info[split+'_sha256']
            with np.load(path) as z:
                for key in ('features','logits'):
                    assert np.isfinite(z[key]).all()
                support = np.bincount(z['labels'], minlength=nclasses)
                assert len(support) == nclasses and (support > 0).all()
                if split == 'train':
                    counts = support
        c = curves[curves.run == run]
        assert len(c) == 21 and not c.duplicated(['dimension','method']).any()
        assert set(c.dimension) == set(DIMS) and set(c.method) == {'raw','prior','ncm'}
        assert (c[c.method == 'prior'].tau == info['frozen_tau']).all()
        s = spectrum[spectrum.run == run]
        assert np.isclose(s.cumulative_explained_variance.iloc[-1],1)
        sc = scatter[scatter.run == run].sort_values('class_id')
        np.testing.assert_array_equal(sc.n_c, counts)
        assert sc.loc[sc.n_c == 1,'s_w'].isna().all()
        m = matched[matched.run == run]
        assert not m.duplicated(['target_n','repeat','group','class_id']).any()
        for n in (5,8):
            for repeat in range(20):
                subset = m[(m.target_n == n) & (m['repeat'] == repeat)]
                assert set(subset[subset.group == 'head_downsampled'].class_id) == set(np.flatnonzero(counts>=80))
                assert set(subset[subset.group == 'tail_exact_n'].class_id) == set(np.flatnonzero(counts==n))
        records.append(dict(run=run, input_finite=True, all_train_val_classes_covered=True,
                            singleton_count=int((counts == 1).sum()), curve_rows=len(c), matched_rows=len(m)))
    result = dict(status='passed', source_sha256=sha(Path(__file__)),
                  audit='Post-computation independent train/val input, hashes, class coverage, output completeness checks',
                  test_read=False, curve_rows=len(curves), spectrum_rows=len(spectrum), scatter_rows=len(scatter),
                  matched_rows=len(matched), runs=records)
    (output/'verification.json').write_text(json.dumps(result, indent=2))
    return result
