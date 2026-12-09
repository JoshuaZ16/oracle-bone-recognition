"""Explicit-manifest hierarchical analysis. All numbers derive from evaluated runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw
from obc_lt.common import file_hash,save_json
from obc_lt.evaluation.metrics import classification_metrics

METRICS=['balanced_accuracy','accuracy','macro_f1','head','medium','tail']


def hierarchical_summary(rows):
    deep=rows[rows.method!='hog']
    split=deep.groupby(['split_seed','method'])[METRICS].agg(['mean','std'])
    split.columns=['_'.join(c) for c in split.columns]; split=split.reset_index()
    means=deep.groupby(['split_seed','method'])[METRICS].mean().reset_index()
    means=pd.concat([means,rows[rows.method=='hog'][['split_seed','method']+METRICS]])
    overall=means.groupby('method')[METRICS].agg(['mean','std'])
    overall.columns=['_'.join(c) for c in overall.columns]
    overall=overall.reset_index()
    count_columns=[g+'_'+suffix for g in ['head','medium','tail'] for suffix in ['C','N']]
    if set(count_columns).issubset(rows.columns):
        grouped=rows.groupby(['split_seed','method'])[count_columns]
        if (grouped.nunique()>1).any().any(): raise ValueError('Group C/N differs between seeds of the same split')
        split=split.merge(grouped.first().reset_index(),on=['split_seed','method'],validate='one_to_one')
        ranges=rows.groupby('method')[count_columns].agg(['min','max'])
        ranges.columns=['_'.join(c) for c in ranges.columns]
        overall=overall.merge(ranges.reset_index(),on='method',validate='one_to_one')
    return split,overall


def correction_counts(raw,prior,ncm):
    a=(~raw)&prior; b=(~raw)&ncm; union=a|b
    return dict(prior_corrected=int(a.sum()),prior_new_errors=int((raw&~prior).sum()),
                ncm_corrected=int(b.sum()),ncm_new_errors=int((raw&~ncm).sum()),
                both_corrected=int((a&b).sum()),prior_only=int((a&~b).sum()),ncm_only=int((b&~a).sum()),
                union=int(union.sum()),jaccard=float((a&b).sum()/union.sum()) if union.any() else None,
                prior_both_right=int((raw&prior).sum()),prior_both_wrong=int((~raw&~prior).sum()),
                ncm_both_right=int((raw&ncm).sum()),ncm_both_wrong=int((~raw&~ncm).sum()),
                both_right=int((prior&ncm).sum()),both_wrong=int((~prior&~ncm).sum()),
                oracle_accuracy=float((prior|ncm).mean()) if len(raw) else None)


def select_cases(candidates,maximum=6,excluded_groups=None):
    """Round-robin groups, each internally sorted; no repeated duplicate group."""
    chosen=[]; seen=set(excluded_groups or [])
    ordered=candidates.sort_values(['split_seed','train_seed','path'])
    buckets=[list(ordered[ordered.group==g].to_dict('records')) for g in ['head','medium','tail']]
    while len(chosen)<maximum and any(buckets):
        for bucket in buckets:
            while bucket and bucket[0]['dup_group'] in seen: bucket.pop(0)
            if bucket and len(chosen)<maximum:
                row=bucket.pop(0);chosen.append(row);seen.add(row['dup_group'])
    return chosen


def aggregate(manifest_path,out,context_split_root='data/meta/splits'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text())
    tasks=manifest['tasks']
    if {(t['split_seed'],t['train_seed']) for t in tasks}!={(s,t) for s in (42,43,44) for t in (0,1,2)} or len(tasks)!=9: raise ValueError('Incomplete formal matrix')
    runs=[Path(t['run']) for t in tasks]+[Path('experiments/runs/baseline_final_s{}'.format(s)) for s in (42,43,44)]
    rows=[];allpc=[];allpred=[];hashes={};curves=[]
    for run in runs:
        if not (run/'EVAL_COMPLETE.json').exists(): raise ValueError('Unevaluated run '+str(run))
        m=json.loads((run/'metrics.json').read_text())
        if m['protocol_hash']!=manifest['protocol_hash']: raise ValueError('Mixed protocols')
        hashes[str(run)]={p:file_hash(run/p) for p in ['metrics.json','predictions.csv','per_class_metrics.csv']}
        for method,metric in m['methods'].items():
            row=dict(run_id=run.name,split_seed=m['split_seed'],train_seed=m['train_seed'],method=method)
            for k in METRICS:
                row[k]=metric['groups'][k]['balanced_accuracy'] if k in ('head','medium','tail') else metric[k]
            for g in ('head','medium','tail'):
                row[g+'_C']=metric['groups'][g]['num_classes'];row[g+'_N']=metric['groups'][g]['num_images']
            rows.append(row)
        allpc.append(pd.read_csv(run/'per_class_metrics.csv',dtype={'class_id':str}))
        allpred.append(pd.read_csv(run/'predictions.csv',dtype={'class_id':str,'predicted_class_id':str}))
        if (run/'train_log.csv').exists():
            history=pd.read_csv(run/'train_log.csv');history['run_id']=run.name;curves.append(history)
    rows=pd.DataFrame(rows);rows.to_csv(out/'run_metrics.csv',index=False)
    bysplit,main=hierarchical_summary(rows)
    hog=rows[rows.method=='hog'].copy()
    for k in METRICS: hog[k+'_mean']=hog[k];hog[k+'_std']=np.nan
    pd.concat([bysplit,hog[bysplit.columns]]).to_csv(out/'by_split.csv',index=False)
    main.to_csv(out/'main_table.csv',index=False)
    comparison=[]
    for (s,m),q in rows[rows.method!='hog'].groupby(['split_seed','method']):
        reference=rows[(rows.method=='hog')&(rows.split_seed==s)].iloc[0]
        comparison.append(dict(split_seed=int(s),method=m,**{k:(q[k].mean()-reference[k] if reference[k] is not None else np.nan) for k in METRICS}))
    pd.DataFrame(comparison).to_csv(out/'deep_vs_hog_by_split.csv',index=False)
    deltas=[]
    for _,r in rows[rows.method.isin(['prior','ncm'])].iterrows():
        raw=rows[(rows.run_id==r.run_id)&(rows.method=='raw')].iloc[0]
        deltas.append(dict(run_id=r.run_id,split_seed=r.split_seed,train_seed=r.train_seed,method=r.method,**{k:(r[k]-raw[k] if r[k] is not None and raw[k] is not None else np.nan) for k in METRICS}))
    delta=pd.DataFrame(deltas);delta.to_csv(out/'paired_deltas.csv',index=False)
    pc=pd.concat(allpc,ignore_index=True);pc.to_csv(out/'per_class_metrics_all.csv',index=False)
    deep_pc=pc[pc.method!='hog']
    changes=deep_pc.pivot(index=['run_id','split_seed','train_seed','label','class_id','char','train_images','train_groups','group','test_support'],columns='method',values='recall').reset_index()
    changes['prior_delta']=changes.prior-changes.raw;changes['ncm_delta']=changes.ncm-changes.raw
    changes.to_csv(out/'per_class_changes.csv',index=False)
    class_overlap=[]
    for run_id,q in changes.groupby('run_id'):
        for g in ['all','head','medium','tail']:
            sub=q if g=='all' else q[q.group==g]
            a=sub.prior_delta.to_numpy()>0;b=sub.ncm_delta.to_numpy()>0
            class_overlap.append(dict(run_id=run_id,group=g,C=len(sub),prior_improved=int(a.sum()),ncm_improved=int(b.sum()),
                                      intersection=int((a&b).sum()),prior_only=int((a&~b).sum()),ncm_only=int((b&~a).sum()),
                                      union=int((a|b).sum()),jaccard=float((a&b).sum()/(a|b).sum()) if (a|b).any() else None))
    pd.DataFrame(class_overlap).to_csv(out/'class_improvement_overlap.csv',index=False)
    pred=pd.concat(allpred,ignore_index=True);pred.to_csv(out/'all_predictions.csv',index=False)
    complement=[];sources=[];confusions=[];candidates=[]
    for run_id,group in pred.groupby('run_id'):
        if 'raw' in group.method.unique():
            wide=group.pivot(index=['split_seed','train_seed','path','label','class_id','group','dup_group'],columns='method',values='correct').reset_index()
            for g in ['all','head','medium','tail']:
                q=wide if g=='all' else wide[wide.group==g]
                complement.append(dict(run_id=run_id,group=g,N=len(q),**correction_counts(q.raw.to_numpy(bool),q.prior.to_numpy(bool),q.ncm.to_numpy(bool))))
            masks={'corrected':(~wide.raw)&(wide.prior|wide.ncm),'new_error':wide.raw&(~wide.prior|~wide.ncm),'common_failure':(~wide.raw)&(~wide.prior)&(~wide.ncm)}
            for name,mask in masks.items():
                q=wide[mask].copy();q['case_type']=name;q['run_id']=run_id;candidates.append(q)
        for (method,source),q in group.groupby(['method','source']):
            m=classification_metrics(q.label.to_numpy(),q.predicted_label.to_numpy(),1466)
            sources.append(dict(run_id=run_id,method=method,source=source,N=len(q),covered_classes=m['covered_classes'],
                                BA_over_covered_classes=m['balanced_accuracy'],accuracy=m['accuracy'],macro_f1_over_1466=m['macro_f1']))
        errors=group[~group.correct]
        counts=errors.groupby(['method','class_id','predicted_class_id']).size().reset_index(name='count')
        counts['run_id']=run_id;confusions.append(counts)
    comp=pd.DataFrame(complement);comp.to_csv(out/'complementarity.csv',index=False)
    pd.DataFrame(sources).to_csv(out/'source_metrics.csv',index=False)
    confusion=pd.concat(confusions).groupby(['method','class_id','predicted_class_id'])['count'].sum().reset_index().sort_values(['method','count'],ascending=[True,False])
    mapping=pd.read_csv('data/meta/manifest.csv',dtype={'class_id':str}).groupby('class_id').char.first().to_dict()
    confusion['true_char']=confusion.class_id.map(mapping);confusion['predicted_char']=confusion.predicted_class_id.map(mapping)
    confusion.to_csv(out/'confusion_pairs.csv',index=False)
    cand=pd.concat(candidates,ignore_index=True);cand.to_csv(out/'case_candidates.csv',index=False)
    selected=[];seen_groups=set()
    for kind in ['corrected','new_error','common_failure']:
        q=cand[cand.case_type==kind]
        chosen=select_cases(q,excluded_groups=seen_groups)
        selected.extend(chosen);seen_groups.update(r['dup_group'] for r in chosen)
    cases=pd.DataFrame(selected,columns=cand.columns)
    for method in ('raw','prior','ncm'):
        lookup=pred[pred.method==method].set_index(['run_id','path']).predicted_class_id
        cases[method+'_prediction']=[lookup.loc[(r.run_id,r.path)] for r in cases.itertuples()]
    cases.to_csv(out/'cases.csv',index=False)
    from obc_lt.evaluation.case_context import render_case_context
    render_case_context(cases,out,split_root=context_split_root)
    save_json(out/'case_selection_rule.json',{'rule':'Types in fixed order corrected/new_error/common_failure; each type round-robin head/medium/tail; internally ascending (split_seed,train_seed,path); max 6 each; globally unique dup_group','fixed_before_visual_review':True})
    canvas=Image.new('RGB',(1200,280*max(1,(len(cases)+5)//6)), 'white'); draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(cases.to_dict('records')):
        with Image.open(Path('data/raw/HUST-OBC')/row['path']) as im: thumb=ImageOps.contain(im.convert('RGB'),(175,160))
        x=(i%6)*200;y=(i//6)*280;canvas.paste(thumb,(x,y))
        draw.text((x,y+162),'{}: {}'.format(i,row['case_type']),fill='black')
        draw.text((x,y+178),'true ID {} / s{} t{}'.format(row['class_id'],row['split_seed'],row['train_seed']),fill='black',font=__import__('PIL.ImageFont',fromlist=['load_default']).load_default(size=13))
        for j,m in enumerate(('raw','prior','ncm')):
            draw.text((x,y+196+j*19),'{}: {}'.format(m,row[m+'_prediction']),fill='black',font=__import__('PIL.ImageFont',fromlist=['load_default']).load_default(size=13))
    if cases.empty: draw.text((30,40),'No cases matched the prespecified rules; see empty cases.csv.',fill='black')
    canvas.save(out/'cases.png')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    colors=['#3B5BA9','#D37B37','#32947D','#8177B7'];methods=['raw','prior','ncm','hog']
    def save(fig,name):
        if manifest['protocol_hash'].startswith('fixture'): fig.text(.5,-.03,'PIPELINE FIXTURE - NOT EXPERIMENT RESULTS',ha='center',fontsize=9,color='gray')
        fig.savefig(out/(name+'.png'),bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    table=main.set_index('method').loc[methods]
    ax.bar(methods,table.balanced_accuracy_mean*100,yerr=table.balanced_accuracy_std*100,color=colors,capsize=4)
    ax.set(ylabel='Balanced accuracy (%)',title='Mean over three split means; error bars: split SD');save(fig,'method_comparison')
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
    for j,m in enumerate(methods):
        r=table.loc[m];ax.bar(x+(j-1.5)*.18,[r[g+'_mean']*100 for g in ('head','medium','tail')],.18,label=m,color=colors[j],yerr=[r[g+'_std']*100 for g in ('head','medium','tail')],capsize=2)
    ax.set_xticks(x,['Head','Medium','Tail']);ax.set_ylabel('Class mean recall (%)');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));save(fig,'group_recall')
    fig,ax=plt.subplots(figsize=(7,4))
    for s in (42,43,44):
        f=pd.read_csv('data/meta/splits/split_s{}/split.csv'.format(s));ax.hist(f[f.split=='train'].groupby('label').size(),bins=np.geomspace(1,5000,30),histtype='step',label=str(s))
    ax.set(xscale='log',xlabel='Training images per class',ylabel='Classes');ax.legend(title='Split');save(fig,'training_frequency')
    curve=pd.concat(curves);curve.to_csv(out/'learning_curves.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r,q in curve.groupby('run_id'):
        axes[0].plot(q.epoch,q.train_loss,marker='.',alpha=.6,label=r.replace('main_v2_',''));axes[1].plot(q.epoch,q.val_balanced_accuracy*100,marker='.',alpha=.6)
    axes[0].set(xlabel='Epoch',ylabel='Training cross entropy');axes[1].set(xlabel='Epoch',ylabel='Validation BA (%)');axes[0].legend(fontsize=7,ncol=3);save(fig,'learning_curves')
    fig,ax=plt.subplots(figsize=(8,4));q=comp[comp.group=='all'];x=np.arange(len(q))
    bottom=np.zeros(len(q))
    for field,col in zip(['prior_only','both_corrected','ncm_only'],colors):
        ax.bar(x,q[field],bottom=bottom,label=field,color=col);bottom+=q[field].to_numpy()
    ax.set_xticks(x,[r.replace('main_v2_','') for r in q.run_id],rotation=35);ax.set_ylabel('Corrected samples');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));save(fig,'complementarity')
    provenance={'protocol_hash':manifest['protocol_hash'],'runs':hashes,'manifest_sha256':file_hash(manifest_path),'generator':'scripts/aggregate.py','split_SD_ddof':1,'flat_nine_not_independent':True}
    review_path=Path('report/experiment_analysis_notes.md')
    if review_path.exists(): provenance['review_notes_source']={'path':str(review_path),'sha256':file_hash(review_path)}
    save_json(out/'provenance.json',provenance)
    lines=['# 实验分析（由正式结果表生成）','', '所有比率按百分数展示；波动为划分均值之间的样本标准差，非显著性检验。','']
    for method in methods:
        r=table.loc[method];lines.append('- {}：BA {:.3f} ± {:.3f}%；accuracy {:.3f}%；Macro-F1 {:.3f}%；头/中/尾 {:.3f}/{:.3f}/{:.3f}%。'.format(method,r.balanced_accuracy_mean*100,r.balanced_accuracy_std*100,r.accuracy_mean*100,r.macro_f1_mean*100,r.head_mean*100,r.medium_mean*100,r.tail_mean*100))
    lines+=['','## 尾类改善与常见类代价','']
    for method in ['prior','ncm']:
        d=delta[delta.method==method];aver=d.groupby('split_seed')[METRICS].mean().mean()
        lines.append('{} 相对原始头：尾类 {:+.3f}、头类 {:+.3f}、中类 {:+.3f}、总体准确率 {:+.3f}、BA {:+.3f} 个百分点。各运行差值见 paired_deltas.csv，逐类变化见 per_class_changes.csv；不将未改善的类别描述为受益。'.format(method,*[aver[k]*100 for k in ['tail','head','medium','accuracy','balanced_accuracy']]))
    for method in ['prior','ncm']:
        d=delta[delta.method==method]
        lines.append('{}：尾类改善的运行数 {}/9，BA改善 {}/9；同划分种子均值的BA差范围 {:+.3f} 至 {:+.3f} 个百分点。'.format(method,int((d['tail']>0).sum()),int((d.balanced_accuracy>0).sum()),d.groupby('split_seed').balanced_accuracy.mean().min()*100,d.groupby('split_seed').balanced_accuracy.mean().max()*100))
        classes=changes[changes[method+'_delta']>0]
        lines.append('逐运行类别改善记录 {} 条（跨运行同一类会重复计数），退步记录 {} 条；这描述效果分布，不能把类别记录数当作独立重复实验。'.format(len(classes),int((changes[method+'_delta']<0).sum())))
    lines+=['','## 纠错互补','']
    allcomp=comp[comp.group=='all']
    lines.append('9次运行中的纠正集合计数（同一样本跨运行重复出现）：先验独有 {}，共同 {}，原型独有 {}；各运行及头中尾 Jaccard 见 complementarity.csv。并集准确率仅为不可部署的 oracle 诊断上界。'.format(allcomp.prior_only.sum(),allcomp.both_corrected.sum(),allcomp.ncm_only.sum()))
    lines+=['','## 稳定性与传统参照','', 'by_split.csv 分离同划分的训练种子波动；main_table.csv 先取同划分3种子均值再跨划分汇总。HOG只有每划分一份，未复制成9次。', '', '## 局限与解释边界','', '尾类可能每类仅1个测试样本，召回为0或1；组均值和跨划分重复不能消除这种离散性。三个划分来自同一批图像，测试集互有重叠，标准差仅描述波动。开发集 split42 用于30/60/90轮数选择，存在开发选择偏差。去重阈值预先固定但不保证排除所有字形变形重复；208个跨类别重复组保留原标签，不能从图形推断标签错误。排除122类194张，结论仅适用于主实验1466类。来源表是在同分布划分内分层评估，并非跨来源留出实验。不同方法得分不是已校准概率。', '', '来源与高频混淆见 source_metrics.csv、confusion_pairs.csv；固定规则案例见 cases.csv、cases.png。案例图仍须人工视觉核验并补充字形观察；本自动分析不编造肉眼观察结论。']
    if review_path.exists(): lines=[line.replace('案例图仍须人工视觉核验并补充字形观察；本自动分析不编造肉眼观察结论。','图表核验与案例观察见以下补记；自动统计不自行推断字形或标签错误。') for line in lines]
    if review_path.exists(): lines+=['','## 图表核验与研究解释补记','',review_path.read_text()]
    (out/'analysis.md').write_text('\n'.join(lines)+'\n')
    save_json(out/'AGGREGATE_COMPLETE.json',{'runs':12,'deep_method_rows':27,'baseline_rows':3,'visual_review_pending':True,'review_notes_present':review_path.exists()})
