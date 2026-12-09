"""V1--V5 descriptive validation only; no deployable decision method."""
import inspect
import itertools
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

GRID=(0,.25,.5,.75,1,1.25,1.5,2,2.5,3,3.5,4,5,6,8)
BOOTSTRAPS=1000


def predict(logits, prior, tau):
    """Candidate-column correction only. Labels are never an input."""
    z=np.asarray(logits,dtype=np.float64)
    p=np.asarray(prior,dtype=np.float64)
    t=np.asarray(tau,dtype=np.float64)
    assert p.ndim==1 and z.shape[1]==len(p) and np.all(p>0)
    assert t.ndim==0 or t.shape==(len(p),)
    assert np.isfinite(t).all()
    return (z-t*np.log(p)[None,:]).argmax(1)


def assert_no_label_input():
    assert tuple(inspect.signature(predict).parameters)==('logits','prior','tau')


def load_arrays(run, split):
    assert split in ('train','val')
    with np.load(Path(run)/'outputs'/(split+'.npz'),allow_pickle=False) as a:
        if split=='train':
            return {'labels':a['labels']}
        return {'labels':a['labels'],'logits':a['logits']}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def ols(x, y, weights=None):
    x,y=np.asarray(x,float),np.asarray(y,float)
    w=np.ones(len(x)) if weights is None else np.asarray(weights,float)
    xm,ym=np.average(x,weights=w),np.average(y,weights=w)
    xx=np.sum(w*(x-xm)**2)
    if xx<=1e-20:
        raise ValueError('Slope not identifiable')
    b=np.sum(w*(x-xm)*(y-ym))/xx; a=ym-b*xm
    tss=np.sum(w*(y-ym)**2); sse=np.sum(w*(y-(a+b*x))**2)
    return float(a),float(b),float(1-sse/tss) if tss>0 else float('nan')


def hierarchical_bootstrap(logprior, values, seed, repetitions=BOOTSTRAPS):
    """Resample classes uniformly, then independently samples in EACH occurrence.

    Repeated occurrences of one class get separate within-class draws. This is
    a hierarchical class+image bootstrap, not resampling nine correlated runs.
    """
    rng=np.random.default_rng(seed)
    c=len(values)
    ids=rng.integers(0,c,size=(repetitions,c))
    flat=ids.ravel(); order=np.argsort(flat,kind='stable')
    sizes=np.bincount(flat,minlength=c); edges=np.r_[0,np.cumsum(sizes)]
    means=np.empty(len(flat))
    for k,data in enumerate(values):
        positions=order[edges[k]:edges[k+1]]
        if len(positions):
            draws=rng.integers(0,len(data),size=(len(positions),len(data)))
            means[positions]=np.asarray(data)[draws].mean(1)
    yy=means.reshape(ids.shape); xx=np.asarray(logprior)[ids]
    dx=xx-xx.mean(1,keepdims=True); dy=yy-yy.mean(1,keepdims=True)
    denominator=np.square(dx).sum(1)
    b=np.divide((dx*dy).sum(1),denominator,out=np.full(repetitions,np.nan),where=denominator>1e-20)
    if not np.isfinite(b).all():
        raise ValueError('Degenerate bootstrap replicate; no silent discard')
    return np.quantile(b,[.025,.975]), b


def ci_overlap(intervals):
    return all(max(a[0],b[0])<=min(a[1],b[1]) for a,b in itertools.combinations(intervals,2))


def recalls(labels, pred, c):
    support=np.bincount(labels,minlength=c)
    return np.bincount(labels[labels==pred],minlength=c)/support


def cv(values):
    return float(np.std(values,ddof=1)/abs(np.mean(values)))


def run(root, output, seed=1234, grid=GRID):
    assert tuple(grid)==GRID
    assert_no_label_input()
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    # Freeze all analysis choices before data loading. No reading previous metrics/selection files.
    protocol=dict(seed=seed,bootstrap_repetitions=BOOTSTRAPS,tau_star_extended15_grid=list(grid),tau_scope=tau_scope_metadata(),selection='all-class val BA; smallest grid value on ties within 1e-12',
        weighting='class equal OLS on class mean true logits; sample OLS on individual true logits; both reported',
        bootstrap='hierarchical: uniformly resample classes then independently resample images in each selected class occurrence',
        V2='all three bin slope 95% CIs pairwise overlap; otherwise withdraw mechanism',
        V3_A='report positive/negative residual class macro flip rates and rates conditional on originally correct; directional concentration only, no causal threshold',
        V3_B='classwise maximum recall over fixed global-tau grid plus b; metric-only oracle upper bound, never assemble predictions by true label; report gap without arbitrary large/small cutoff',
        V4='LOO OLS tau_star_extended15~b versus prespecified constant 2.06; MAE no improvement -> b has no predictive use',
        V5_strong_scale='absolute Pearson r >= 0.7 is descriptive strong association; no temperature identification claim',
        no_deployable_method=True,allowed_array_splits=['train','val'])
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    slopes,bins,residuals,gaps,flips,bootstrap_rows,provenance=[],[],[],[],[],[],[]
    runs=[root/'experiments/runs'/('main_v2_s%d_t%d'%(s,t)) for s in (42,43,44) for t in (0,1,2)]
    for index,folder in enumerate(runs):
        print('V1--V5 '+folder.name,flush=True)
        train=load_arrays(folder,'train'); val=load_arrays(folder,'val')
        z,y=val['logits'],val['labels'];c=z.shape[1]
        assert c==1466 and np.isfinite(z).all()
        counts=np.bincount(train['labels'],minlength=c);support=np.bincount(y,minlength=c)
        assert (counts>0).all() and (support>0).all() and len(counts)==c
        prior=counts/counts.sum(); lp=np.log(prior)
        true=z[np.arange(len(y)),y].astype(float)  # STATISTICS ONLY, never scoring.
        values=[true[y==k] for k in range(c)]
        means=np.array([v.mean() for v in values])
        a,b,r2=ols(lp,means); sa,sb,sr2=ols(lp[y],true)
        _,_,weighted_class_r2=ols(lp,means,support)
        keep=support>1; ea,eb,er2=ols(lp[keep],means[keep])
        lohi,bs=hierarchical_bootstrap(lp,values,np.random.SeedSequence([seed,index,0]))
        for iteration,bvalue in enumerate(bs):
            bootstrap_rows.append(dict(run=folder.name,scope='all',replicate=iteration,b=bvalue))
        # A single global tau per scoring pass; y only used AFTER predictions exist.
        assert_no_label_input()
        candidates=[]; by_tau=[]
        for t in grid:
            pred=predict(z,prior,t); rec=recalls(y,pred,c)
            candidates.append(dict(tau_candidate_extended15=float(t),balanced_accuracy=float(rec.mean())))
            by_tau.append(rec)
        best=0
        for j in range(1,len(grid)):
            if candidates[j]['balanced_accuracy']>candidates[best]['balanced_accuracy']+1e-12: best=j
        tau=float(grid[best]);resid=means-(a+b*lp)
        rho,pvalue=spearmanr(resid,np.log(counts))
        scales=np.std(z,dtype=np.float64)
        import torch
        checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        weight=checkpoint['state_dict']['classifier.weight'].detach().cpu().numpy().astype(float)
        assert weight.shape[0]==c
        weight_norm=float(np.linalg.norm(weight,axis=1).mean())
        del checkpoint,weight
        slopes.append(dict(run=folder.name,a=a,b=b,r_squared=r2,sample_a=sa,sample_b=sb,sample_r_squared=sr2,
            sample_weighted_class_mean_r_squared=weighted_class_r2,exclude_singleton_a=ea,exclude_singleton_b=eb,
            exclude_singleton_r_squared=er2,validation_singleton_classes=int((support==1).sum()),
            validation_classes=c,validation_images=len(y),head_val_image_fraction=float(support[counts>=80].sum()/len(y)),head_class_fraction=float((counts>=80).mean()),b_ci_low=lohi[0],b_ci_high=lohi[1],tau_star_extended15=tau,tau_star_extended15_over_b=tau/b,
            logits_std=float(scales),mean_classifier_weight_norm=weight_norm,residual_frequency_spearman=rho,
            residual_frequency_spearman_p_descriptive=pvalue,seed=seed,bootstrap_repetitions=BOOTSTRAPS))
        intervals=[]
        for group,mask,scope in [('head',counts>=80,1),('medium',(counts>=21)&(counts<=79),2),('tail',counts<=20,3)]:
            ids=np.flatnonzero(mask);ba,bb,br=ols(lp[ids],means[ids])
            ci,draws=hierarchical_bootstrap(lp[ids],[values[k] for k in ids],np.random.SeedSequence([seed,index,scope]))
            intervals.append(ci)
            bins.append(dict(run=folder.name,group=group,a=ba,b=bb,r_squared=br,b_ci_low=ci[0],b_ci_high=ci[1],
                num_classes=len(ids),validation_singleton_classes=int((support[ids]==1).sum()),seed=seed))
            for iteration,bvalue in enumerate(draws):
                bootstrap_rows.append(dict(run=folder.name,scope=group,replicate=iteration,b=bvalue))
        overlap=ci_overlap(intervals)
        for row in bins[-3:]: row['pairwise_ci_overlap']=overlap;row['V2_decision']='未见分段差异' if overlap else '核心命题不成立，撤回解释'
        for k in range(c):
            residuals.append(dict(run=folder.name,class_id=k,train_n=int(counts[k]),val_n=int(support[k]),log_prior=lp[k],
                true_logit_mean=means[k],fitted_true_logit=a+b*lp[k],residual=resid[k],
                group='head' if counts[k]>=80 else 'medium' if counts[k]>=21 else 'tail',
                residual_frequency_spearman=rho,residual_frequency_spearman_p_descriptive=pvalue))
        rawpred=predict(z,prior,0.)
        correct=rawpred==y
        original=np.bincount(y[correct],minlength=c)
        evals=[('zero',0.),('tau_star_extended15',tau),('b',b)]
        metrics_at={}
        for name,t in evals:
            pred=predict(z,prior,t)
            lost=np.bincount(y[correct & (pred!=y)],minlength=c)
            corrected=np.bincount(y[(~correct)&(pred==y)],minlength=c)
            rec=recalls(y,pred,c);metrics_at[name]=float(rec.mean())
            for k in range(c):
                flips.append(dict(run=folder.name,class_id=k,point=name,tau_applied_diagnostic=t,residual=resid[k],positive_residual=bool(resid[k]>0),
                    val_n=int(support[k]),raw_correct=int(original[k]),raw_correct_to_wrong=int(lost[k]),raw_wrong_to_correct=int(corrected[k]),
                    loss_rate_all=float(lost[k]/support[k]),loss_rate_among_raw_correct=float(lost[k]/original[k]) if original[k]>0 else np.nan))
            for sign,mask in [('positive',resid>0),('nonpositive',resid<=0)]:
                valid=mask&(original>0)
                gaps.append(dict(run=folder.name,analysis='A_flips',point=name,residual_group=sign,tau_applied_diagnostic=t,
                    num_classes=int(mask.sum()),originally_correct_samples=int(original[mask].sum()),raw_correct_to_wrong=int(lost[mask].sum()),
                    class_macro_flip_rate_all=float((lost[mask]/support[mask]).mean()),
                    class_macro_flip_rate_given_correct=float((lost[valid]/original[valid]).mean()) if valid.any() else np.nan,
                    sample_micro_flip_rate_given_correct=float(lost[mask].sum()/original[mask].sum()),
                    balanced_accuracy=float(rec.mean())))
        # B1: r explicitly constructs candidate-axis coefficients; these algebraically
        # equalize validation true-class mean logits. NOT an accuracy optimum.
        diagnostic_t=b+resid/lp
        residual_pred=predict(z,prior,diagnostic_t)
        residual_ba=float(recalls(y,residual_pred,c).mean())
        # B2: metric-only per-class oracle; no y-indexed score or prediction path.
        rec_b=recalls(y,predict(z,prior,b),c)
        all_rec=np.vstack(by_tau+[rec_b]); oracle_indices=all_rec.argmax(0)
        oracle_t=np.array(list(grid)+[b])[oracle_indices]
        oracle_rec=all_rec.max(0)
        for k,row in enumerate(residuals[-c:]):
            row.update(residual_equalizing_tau=diagnostic_t[k],metric_only_oracle_tau=oracle_t[k],
                oracle_recall=oracle_rec[k],uniform_b_recall=rec_b[k])
        gaps.append(dict(run=folder.name,analysis='B_diagnostic',point='residual_equalizing_candidate_tau',
            balanced_accuracy=residual_ba,uniform_b_ba=metrics_at['b'],oracle_ba=float(oracle_rec.mean()),
            oracle_gap_vs_b=float(oracle_rec.mean()-metrics_at['b']),
            residual_equalizing_gap_vs_b=residual_ba-metrics_at['b'],tau_star_extended15_ba=metrics_at['tau_star_extended15'],raw_ba=metrics_at['zero'],
            oracle_tau_residual_spearman=float(spearmanr(oracle_t,resid).statistic),
            diagnostic_tau_min=float(diagnostic_t.min()),diagnostic_tau_max=float(diagnostic_t.max())))
        provenance.append(dict(run=folder.name,inputs={name:digest(folder/name) for name in ['outputs/train.npz','outputs/val.npz','best.pt']},
            tau_star_extended15_search=candidates,b_bootstrap_seed_sequence=[seed,index,0],bin_bootstrap_scopes={'head':1,'medium':2,'tail':3},
            pairwise_ci_overlap=overlap))
        # Persist after each run; an interrupted run leaves reviewable partial evidence.
        for name,rows in [('b_slope.csv',slopes),('bin_slopes.csv',bins),('residual_vs_frequency.csv',residuals),
                          ('tau_gap_analysis.csv',gaps),('tau_flip_by_class.csv',flips),('bootstrap_slopes.csv',bootstrap_rows)]:
            pd.DataFrame(rows).to_csv(output/name,index=False)
        assert_no_label_input()
    slope_frame=pd.DataFrame(slopes)
    # A nine-run mean CI combines independent within-run bootstrap replicates;
    # it does not resample runs or assert the runs/data are independent.
    all_bs=np.array([[r['b'] for r in bootstrap_rows if r['run']==folder.name and r['scope']=='all'] for folder in runs])
    aggregate_ci=np.quantile(all_bs.mean(0),[.025,.975])
    summary=dict(seed=seed,b_mean=float(slope_frame.b.mean()),b_sd=float(slope_frame.b.std(ddof=1)),b_cv=cv(slope_frame.b),
        tau_star_extended15_mean=float(slope_frame.tau_star_extended15.mean()),tau_star_extended15_sd=float(slope_frame.tau_star_extended15.std(ddof=1)),tau_star_extended15_cv=cv(slope_frame.tau_star_extended15),
        nine_fixed_runs_mean_b_ci_low=float(aggregate_ci[0]),nine_fixed_runs_mean_b_ci_high=float(aggregate_ci[1]),
        tau_scope=tau_scope_metadata(),mean_ci_caveat='conditional descriptive bootstrap for nine fixed runs; overlapping data not treated as nine independent experiments',
        corr_b_tau_star_extended15=float(pearsonr(slope_frame.b,slope_frame.tau_star_extended15).statistic),
        corr_b_logits_std=float(pearsonr(slope_frame.b,slope_frame.logits_std).statistic),
        corr_b_weight_norm=float(pearsonr(slope_frame.b,slope_frame.mean_classifier_weight_norm).statistic))
    predictions=[]
    for i,row in slope_frame.iterrows():
        train=slope_frame.drop(i)
        a,coef,_=ols(train.b,train.tau_star_extended15)
        estimate=a+coef*row.b
        predictions.append(dict(run=row.run,b=row.b,tau_star_extended15=row.tau_star_extended15,loo_intercept=a,loo_slope=coef,loo_tau_star_extended15_prediction=estimate,
            loo_tau_star_extended15_abs_error=abs(estimate-row.tau_star_extended15),constant_tau_star_extended15_prediction=2.06,constant_tau_star_extended15_abs_error=abs(2.06-row.tau_star_extended15)))
    pf=pd.DataFrame(predictions);pf.to_csv(output/'predictive_check.csv',index=False)
    summary.update(loo_tau_star_extended15_mae=float(pf.loo_tau_star_extended15_abs_error.mean()),constant_tau_star_extended15_mae=float(pf.constant_tau_star_extended15_abs_error.mean()),
        V4_b_predictive_use=bool(pf.loo_tau_star_extended15_abs_error.mean()<pf.constant_tau_star_extended15_abs_error.mean()),
        V2_runs_with_pairwise_ci_overlap=int(sum(p['pairwise_ci_overlap'] for p in provenance)))
    for name in ('corr_b_tau_star_extended15','corr_b_logits_std','corr_b_weight_norm','b_cv','tau_star_extended15_cv'):
        slope_frame[name]=summary[name]
    slope_frame.to_csv(output/'b_slope.csv',index=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'provenance.json').write_text(json.dumps(dict(runs=provenance,tau_scope=tau_scope_metadata(),source_sha256=digest(Path(__file__)),no_label_in_predict=True),indent=2)+'\n')
    label_tau_scopes(output)
    report(output)
    verify(output)
    assert_no_label_input()
    return summary


def report(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    slopes=pd.read_csv(output/'b_slope.csv'); bins=pd.read_csv(output/'bin_slopes.csv')
    gap=pd.read_csv(output/'tau_gap_analysis.csv'); summary=json.loads((output/'summary.json').read_text())
    fig,ax=plt.subplots(figsize=(7.6,5.2),constrained_layout=True)
    colors={42:'#2962a0',43:'#c96b2c',44:'#438564'}
    for _,r in slopes.iterrows():
        split=int(r.run.split('_s')[1].split('_')[0]);seed=r.run.split('_t')[1]
        ax.hlines(r.tau_star_extended15,r.b_ci_low,r.b_ci_high,color=colors[split],alpha=.20,lw=1.5)
        ax.plot(r.b,r.tau_star_extended15,marker={'0':'o','1':'s','2':'^'}[seed],color=colors[split],ms=6)
        offsets={'44/2':(-65,-32),'43/2':(-8,-56),'44/1':(55,-32),'42/2':(-38,24),'43/0':(25,43),'43/1':(35,24)}
        label='%d/%s'%(split,seed);delta=offsets.get(label,(8,10))
        ax.annotate(label,(r.b,r.tau_star_extended15),xytext=delta,textcoords='offset points',fontsize=9,
                    arrowprops=dict(arrowstyle='-',color=colors[split],alpha=.6,lw=.7))
    ax.set_ylim(1.35,2.72)
    ax.set_yticks([1.5,2.,2.5])
    ax.axhline(2.06,color='gray',ls='--',label='Extended-15 probe constant = 2.06')
    ax.set(xlabel='Class-equal slope b (95% hierarchical bootstrap CI)',ylabel='tau_star_extended15 (validation probe)',
        title='Extended-15 validation probe: not main-table tau\nMain frozen-7 tau unchanged: 7/9 at upper bound 2')
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(loc='best')
    fig.savefig(output/'b_vs_tau.png',dpi=180);plt.close(fig)
    def csv(frame): return '```csv\n'+frame.to_csv(index=False,float_format='%.6f')+'```\n'
    text='''# 先验敏感度验证 V1—V5（obc-ext-v2）

本任务只作统计验证，不新增可部署方法，不复活已撤销的分段校正，不重训，不读保留集合数组，也不读取既存主表指标。数据输入严格为每run的train/val NPZ和best.pt。预测函数只接收logits、prior、tau；真实标签仅用于统计估计与评分，签名断言通过。完整选择规则在读取数据前写入protocol.json；随机种子1234，逐run/子集派生种子，层级bootstrap 1000次。

## V1 稳健估计

类等权：每类val的真实类logit均值为一个观测；样本口径：每条val真实类logit为一个观测。二者斜率分别是等权类回归与按val支持数加权的类均值回归，后者的个体级R²还包含类内噪声；不能仅将R²下降归因于头类主导。另列样本加权类均值R²，以区分权重变化与聚合消除噪声这两个因素。排除val单样本类的版本也单列，不把它们当作训练单样本类。数据是否支持“头类主导”取决于这些实际差异，不能只套用探针解释。

Bootstrap先均匀有放回抽取类，再对每次类出现独立重抽其原val样本数；同类重复出现有独立的类内抽样。采用百分位95% CI，不静默丢弃退化样本。n=1类类内bootstrap退化，无法估计其内部变异，CI需带此局限。逐run及分段的全部36000次斜率保存在bootstrap_slopes.csv。九固定run均值CI按对齐的bootstrap重复求均值，不声称是重叠数据下严格的总体覆盖率区间。

'''
    text+=tau_scope_note()
    text+=csv(slopes[['run','a','b','r_squared','sample_b','sample_r_squared','sample_weighted_class_mean_r_squared','exclude_singleton_b','validation_singleton_classes','b_ci_low','b_ci_high','tau_star_extended15']])
    text+='\nb均值=%.6f，SD=%.6f，CV=%.2f%%；τ*均值=%.6f，SD=%.6f，CV=%.2f%%。九固定run均值的描述性bootstrap95%%区间[%.6f, %.6f]。所有CV为样本SD(ddof=1)/均值。\n'%(summary['b_mean'],summary['b_sd'],100*summary['b_cv'],summary['tau_star_extended15_mean'],summary['tau_star_extended15_sd'],100*summary['tau_star_extended15_cv'],summary['nine_fixed_runs_mean_b_ci_low'],summary['nine_fixed_runs_mean_b_ci_high'])
    text+='头类占类别比例范围%.2f%%—%.2f%%，却占val样本权重%.2f%%—%.2f%%；样本回归相应偏向头部。同时类均值聚合会消除部分个体噪声，R²的变化必须同时考虑聚合与权重。\n'%(100*slopes.head_class_fraction.min(),100*slopes.head_class_fraction.max(),100*slopes.head_val_image_fraction.min(),100*slopes.head_val_image_fraction.max())
    text+='稳健性限制：排除val单样本类后b均值=%.6f（范围%.6f—%.6f），样本口径b均值=%.6f，均低于类等权原始均值。低跨run CV不等于对加权方式或单样本类处理稳健，也不等于逐run置信区间很窄；不能只报告2.906而隐去这些差异。\n'%(slopes.exclude_singleton_b.mean(),slopes.exclude_singleton_b.min(),slopes.exclude_singleton_b.max(),slopes.sample_b.mean())
    count=summary['V2_runs_with_pairwise_ci_overlap']
    text+='\n## V2 核心命题\n\n严格执行三段95%% CI两两重叠规则：%d/9 run满足。'%(count)
    text+= '未见分段差异，按预定规则支持核心命题。' if count==9 else '存在分段CI不重叠，核心命题不成立，撤回“分段失败由斜率相同解释”的机制主张。'
    text+='CI重叠不是等价性证明，不重叠也不是本任务另做的多重检验；不改判定规则。\n\n'+csv(bins)
    text+='残差Spearman逐run见b_slope.csv及residual_vs_frequency.csv；OLS残差只保证与线性自变量的Pearson正交，并不保证Spearman为零。p值仅描述，类间及run间相关限制推断；不凭n=9做强机制结论。\n'
    text+='残差Spearman实测范围[%.6f, %.6f]，九run均为负，说明OLS线性均值模型仍留下频率的秩相关结构，线性模型不足以概括该关系；此处不把常规p值当作独立类/独立run的严格检验。\n'%(slopes.residual_frequency_spearman.min(),slopes.residual_frequency_spearman.max())
    text+=csv(slopes[['run','residual_frequency_spearman','residual_frequency_spearman_p_descriptive']])
    text+='''
## V3 τ*与b的差距：两个解释同时检查

A按类输出三点τ=0、τ*、b的raw正确→错误数，以及按全部val样本数、按raw正确数归一化的类宏平均翻转率；正/非正残差组都报，避免把大类的绝对翻转数当作集中性。详见tau_flip_by_class.csv和tau_gap_analysis.csv。

B同时给两种明确区分的诊断：①用残差构造`tau_c=b+r_c/log(pi_c)`，使该类val平均真实logit校正到全局截距a；所有分数只按候选类别轴计算。这是均值消残差诊断，允许签名系数，不是准确率最优。②在固定全局τ网格加上b点上，先分别构造完整预测，再对每类召回取最大，得到“逐类自己的最优τ”指标上界。它只在统计层使用真实类别，不拼装任何按y选参数的预测向量；不能部署、不能作为方法收益。残差、均值校正τ、oracle τ及召回逐类联存，用于量化b无法概括的异质性。两者都在同val拟合并评分，具有乐观选择偏差。

A与B并非逻辑上互斥的统计机制；本任务分别检查，不事后择一。大oracle差距只能说明同val上界与统一b的差异，不能单独证明拟合噪声因果解释。

'''
    diagnostic=gap[gap.analysis=='B_diagnostic']
    text+=csv(diagnostic[['run','uniform_b_ba','tau_star_extended15_ba','oracle_ba','oracle_gap_vs_b','residual_equalizing_gap_vs_b']])
    at_b=gap[(gap.analysis=='A_flips')&(gap.point=='b')]
    pivot=at_b.pivot(index='run',columns='residual_group',values='class_macro_flip_rate_given_correct')
    differences=pivot.positive-pivot.nonpositive
    text+='A：τ=b时，正残差相对非正残差的“类宏平均、条件于raw正确”的翻转率差，九run平均为%.6f；%d/9 run为正。'%(differences.mean(),(differences>0).sum())
    text+='方向上支持高残差类更受伤，但不是互斥因果归因。\n' if differences.mean()>0 else '未支持预设的高残差类伤害集中方向，不能据此采纳解释A。\n'
    text+='B：oracle BA相对统一b的平均差为%.6f（比例单位），均值消残差诊断的平均差为%.6f。报告数值而不事后设定“大”的门槛；不能从同val乐观上界识别噪声原因。总体上，两项诊断都不足以唯一解释τ*<b；不强行二选一。\n'%(diagnostic.oracle_gap_vs_b.mean(),diagnostic.residual_equalizing_gap_vs_b.mean())
    text+='\n## V4 预测性\n\ncorr(b,τ*)=%.6f（n=9）。逐run留一线性预测MAE=%.6f；预先指定常数2.06的MAE=%.6f。'%(summary['corr_b_tau_star_extended15'],summary['loo_tau_star_extended15_mae'],summary['constant_tau_star_extended15_mae'])
    text+= '按本次留一标准线性预测优于常数，但只有9个相关run，不构成可部署用途或新方法。\n' if summary['V4_b_predictive_use'] else '线性留一预测不优于常数基线：**b 无预测用途**（限定为本数据、本次预注册线性检验）。\n'
    text+='只比较这两个扩展15点口径模型，无二次项、协变量或其他基线；LOO不截断、不投影预测值。固定2.06是扩展15点τ*均值2.055556的预指定两位小数口径，来自用户规格；不是主实验7点τ的基线。\n'
    text+='''
## V5 理论锚点、尺度与可识别性

**规格中的理论前提需要更正。** 仅“训练类别均衡、模型完美校准”不能推出当前统计量b=1：均衡先验使logπ为常数，回归斜率反而不可识别；概率完美校准也不固定logit的公共平移。对每个查询加任意h(x)不改变softmax/argmax，却可改变各真实类别的平均logit和b。

更强的理想模型是`z_c(x)=log p(x|c)+log pi_c+h(x)`（实际长尾训练先验、准确后验、固定单位温度和logit规范）。取真实类条件均值后，`E[z_c|Y=c]=log pi_c+q_c`；只有再假设`Cov_classes(log pi_c,q_c)=0`，该类级回归才有b=1。单位系数的先验项不等于类级均值回归必有单位斜率。因此不能把b≈2.91单独解释成“均衡且完美校准假设被违反”的量化证据，也不能把b本身识别为温度。

该区分来自Bayes/softmax代数；logit adjustment的后验/先验依据参见[Menon et al., ICLR 2021](https://openreview.net/pdf?id=37nvvqkCo5)。温度缩放参见[Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html)。引用用于背景，不声称两篇论文证明了本项目的b回归锚点。

'''
    rs, rw=summary['corr_b_logits_std'],summary['corr_b_weight_norm']
    text+='实测corr(b,std(val logits))=%.6f，corr(b,mean||w_c||)=%.6f。预注册描述性强相关阈值|r|≥0.7。'%(rs,rw)
    text+='至少一个尺度指标达到强相关，削弱将b解读为独立频率效应的力度；尺度混杂相容，但不能由9点相关识别“主要就是温度”。\n' if max(abs(rs),abs(rw))>=.7 else '未达到强相关阈值；这也不能排除尺度影响，相关检验并非温度识别。\n'
    text+='''
对任何T>0，`z'=z/T`，则`a'=a/T, b'=b/T`，R²不变；且

```
argmax_c [z_c/T - tau' log pi_c]
  = argmax_c [z_c - (T*tau') log pi_c]
```

连续参数族下，最优集合变成`tau_opt'=tau_opt/T`，故`tau_opt'/b'=tau_opt/b`（tau_opt指连续最优值；扩展15点探针仅在网格同步缩放时等价）。离散网格也必须相应除以T才保证完全等价；若固定旧网格，最优点不必精确按比例变化。本任务只推导，不做额外温度实验。对线性头若W与bias同步除以T，其权重范数也除以T；观测到的各run权重相关性本身不等价于仅温度变化。

## 结论与来源

核心命题按V2预定规则判断；τ差距的A/B两组诊断均已报告，未宣称唯一原因；b是否有预测用途按V4的两模型MAE判断；b是否只是温度不能由上述相关性独立识别，强尺度相关时已明确削弱解释。原探针数字未当作正式结果填入表格。

全部输入哈希、逐runτ扫描与派生种子见provenance.json；CI重复值见bootstrap_slopes.csv；完整性/预测签名检查见verification.json。主线数值、原冻结参数、已撤销分段路线及主表均未改动。
'''
    (output/'analysis_notes.md').write_text(text,encoding='utf-8')
    # Dedicated V3 notes repeat actual diagnostic evidence with no independent alternate conclusion.
    a=text.index('## V3');b=text.index('## V4',a)
    (output/'tau_gap_notes.md').write_text('# 扩展15点τ*与b：两组诊断\n\n'+tau_scope_note()+text[a:b],encoding='utf-8')


def verify(output):
    output=Path(output)
    b=pd.read_csv(output/'b_slope.csv');bins=pd.read_csv(output/'bin_slopes.csv');r=pd.read_csv(output/'residual_vs_frequency.csv')
    g=pd.read_csv(output/'tau_gap_analysis.csv');p=pd.read_csv(output/'predictive_check.csv');boot=pd.read_csv(output/'bootstrap_slopes.csv')
    assert len(b)==9 and len(bins)==27 and len(r)==9*1466 and len(p)==9 and len(boot)==9*4*BOOTSTRAPS
    assert len(g[g.analysis=='A_flips'])==9*3*2 and len(g[g.analysis=='B_diagnostic'])==9
    for run,frame in bins.groupby('run'):
        intervals=frame[['b_ci_low','b_ci_high']].to_numpy()
        assert (frame.pairwise_ci_overlap==ci_overlap(intervals)).all()
    assert np.isfinite(b.select_dtypes(include='number')).all().all()
    flip=pd.read_csv(output/'tau_flip_by_class.csv')
    assert len(flip)==9*1466*3
    assert (flip[flip.point=='zero'].raw_correct_to_wrong==0).all()
    assert (flip.raw_correct_to_wrong<=flip.raw_correct).all()
    assert (flip.raw_wrong_to_correct<=flip.val_n-flip.raw_correct).all()
    for name,row in b.set_index('run').iterrows():
        frame=r[r.run==name]
        assert len(frame)==1466 and frame.class_id.nunique()==1466
        a,coef,r2=ols(frame.log_prior,frame.true_logit_mean)
        np.testing.assert_allclose([a,coef,r2],[row.a,row.b,row.r_squared],atol=1e-12)
        assert np.all(frame.oracle_recall+1e-14>=frame.uniform_b_recall)
        bb=boot[boot.run==name]
        assert set(bb.scope)=={'all','head','medium','tail'}
        for scope,part in bb.groupby('scope'):
            assert len(part)==BOOTSTRAPS and set(part.replicate)==set(range(BOOTSTRAPS))
            expected=np.quantile(part.b,[.025,.975])
            if scope=='all':
                observed=[row.b_ci_low,row.b_ci_high]
            else:
                match=bins[(bins.run==name)&(bins.group==scope)].iloc[0]
                observed=[match.b_ci_low,match.b_ci_high]
            np.testing.assert_allclose(expected,observed,atol=1e-12)
    summary=json.loads((output/'summary.json').read_text())
    assert summary['V4_b_predictive_use']==bool(p.loo_tau_star_extended15_abs_error.mean()<p.constant_tau_star_extended15_abs_error.mean())
    for path in output.glob('*.csv'):
        header=pd.read_csv(path,nrows=0)
        assert 'tau_main_frozen7_scope' in header and 'tau_star_extended15_scope' in header
        assert not {'tau','tau_star','tau_over_b','corr_b_tau','tau_cv'}.intersection(header.columns)
    assert (p.constant_tau_star_extended15_prediction==2.06).all()
    assert_no_label_input()
    result=dict(status='passed',tau_scope=tau_scope_metadata(),runs=9,bootstrap_replicates=len(boot),bootstrap_per_scope=BOOTSTRAPS,
        class_rows=len(r),gap_rows=len(g),prediction_parameters=list(inspect.signature(predict).parameters),
        source_sha256=digest(Path(__file__)),artifact_sha256={path.name:digest(path) for path in output.iterdir() if path.is_file() and path.name!='verification.json'})
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def tau_scope_metadata():
    return dict(tau_main_frozen7_grid=[0,.25,.5,.75,1,1.5,2],
        tau_main_frozen7_upper_bound=2,tau_main_frozen7_at_upper_bound_runs=7,total_runs=9,
        tau_main_status='frozen main experiment; not recomputed or replaced by this probe',
        tau_star_extended15_grid=list(GRID),tau_star_extended15_status='validation-only descriptive probe; never substitute in main table',
        V4_target='tau_star_extended15',V4_constant_tau_star_extended15=2.06,
        main_bound_count_source='user clarification; previous main experiment records',
        clarification='main frozen7 tau and extended15 probe optimum are different quantities')


def tau_scope_note():
    return """\n## 两种τ的口径（禁止混用）\n\n- 主实验τ来自冻结7点网格`{0,0.25,0.5,0.75,1,1.5,2}`，9次中7次取上界2；这是已有主实验参数，本验证不重算、不修改。\n- 本报告V1—V4中的τ*统一指`tau_star_extended15`，来自扩展15点网格`{0,0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,3.5,4,5,6,8}`，是val探针量，**不是主实验τ，不可替换主表**。\n- V4目标、线性留一预测和常数2.06均为扩展15点口径；2.06是该探针τ*均值2.055556的预指定两位小数基线，不是主实验τ的均值。\n- 7/9触及主网格上界说明受网格截断，不能拿主实验τ与扩展τ*的CV、相关性或MAE混算。`tau_applied_diagnostic`列另标V3实际应用的0、b或扩展τ*，point列标明来源。\n\n"""


def label_tau_scopes(output):
    """Schema/metadata clarification only; preserves every numeric observation."""
    output=Path(output)
    renames={
        'tau_star':'tau_star_extended15','tau_star_ba':'tau_star_extended15_ba',
        'tau_over_b':'tau_star_extended15_over_b','tau_mean':'tau_star_extended15_mean',
        'tau_sd':'tau_star_extended15_sd','tau_cv':'tau_star_extended15_cv',
        'corr_b_tau':'corr_b_tau_star_extended15',
        'loo_prediction':'loo_tau_star_extended15_prediction','loo_abs_error':'loo_tau_star_extended15_abs_error',
        'constant_prediction':'constant_tau_star_extended15_prediction','constant_abs_error':'constant_tau_star_extended15_abs_error',
        'loo_mae':'loo_tau_star_extended15_mae','constant_mae':'constant_tau_star_extended15_mae',
        'tau':'tau_applied_diagnostic','tau_main_scope':'tau_main_frozen7_scope','tau_star_scope':'tau_star_extended15_scope'}
    for path in output.glob('*.csv'):
        frame=pd.read_csv(path,float_precision='round_trip')
        original=frame.copy()
        frame=frame.rename(columns=renames)
        if 'point' in frame:
            frame['point']=frame['point'].replace({'tau_star':'tau_star_extended15'})
        frame['tau_main_frozen7_scope']='frozen7;7of9_at_upper2;unchanged'
        frame['tau_star_extended15_scope']='extended15_val_probe;not_main_table'
        for col in original.select_dtypes(include='number').columns:
            np.testing.assert_array_equal(frame[renames.get(col,col)],original[col])
        frame.to_csv(path,index=False)
        restored=pd.read_csv(path,float_precision='round_trip')
        for col in original.select_dtypes(include='number').columns:
            np.testing.assert_array_equal(restored[renames.get(col,col)],original[col])
    for path in output.glob('*.json'):
        if path.name=='verification.json':
            continue
        data=json.loads(path.read_text())
        data={renames.get(key,key):value for key,value in data.items()}
        data['tau_scope']=tau_scope_metadata()
        if path.name=='protocol.json':
            if 'grid' in data:
                data['tau_star_extended15_grid']=data.pop('grid')
            data['V4']='LOO OLS target tau_star_extended15 versus same extended15 constant 2.06; main frozen7 tau is not the target'
        if path.name=='provenance.json':
            for run in data['runs']:
                if 'tau_search' in run:
                    run['tau_star_extended15_search']=run.pop('tau_search')
                for candidate in run['tau_star_extended15_search']:
                    if 'tau' in candidate:
                        candidate['tau_candidate_extended15']=candidate.pop('tau')
        path.write_text(json.dumps(data,indent=2)+'\n')


assert_no_label_input()
