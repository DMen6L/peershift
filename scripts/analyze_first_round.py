"""Audit and derive First Round CSVs/figures without tuning or rerunning training."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

POLICIES=['top_k','random','fixed_exploration','closest','adaptive','adaptive_v2']
LABELS={'top_k':'Top-K','random':'Random','fixed_exploration':'Fixed exploration','closest':'Closest', 'adaptive':'Adaptive V1','adaptive_v2':'Adaptive V2'}
T4=2.7764451051977987


def rows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mean(values):return stats.mean(values) if values else None
def write_csv(path, values):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in values for k in row)))
        writer.writeheader();writer.writerows(values)


def analyze(root, output):
    output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text())
    records=[]; client_records=[]; episode_records=[]; grouped=defaultdict(list); curves=defaultdict(dict); paired_artifacts={}; audit=[]
    inventory={}
    for item in protocol['order']:
        job=root/item['id']; folder=job/'results'
        assert sha(job/'submitted.toml')==item['submitted_sha256'], 'Submitted config changed'
        execution=json.loads((job/'execution.json').read_text())
        if execution['returncode']!=0:raise ValueError(f'Failed job {item["id"]}; do not silently drop it')
        config=json.loads(json.dumps(__import__('tomllib').loads((folder/'config.toml').read_text())))
        assert config==__import__('tomllib').loads((job/'submitted.toml').read_text()), 'Effective config differs from submitted config'
        summary=json.loads((folder/'summary.json').read_text()); manifest=json.loads((folder/'manifest.json').read_text())
        selections=rows(folder/'selections.jsonl'); evaluations=rows(folder/'evaluations.jsonl'); aggregation=rows(folder/'aggregation.jsonl')
        controller=rows(folder/'controller.jsonl') if (folder/'controller.jsonl').exists() else []
        n,r=config['num_clients'],config['rounds']; events=n*r
        for stream in (selections,evaluations,aggregation,controller):
            assert all(type(row['round']) is int and type(row['client']) is int for row in stream), 'Invalid record identifier types'
        for row in evaluations:
            assert all(type(row[k]) in (int,float) and math.isfinite(row[k]) for k in ('test_accuracy','test_loss','validation_loss')), 'Nonfinite evaluation'
            assert 0<=row['test_accuracy']<=1 and row['test_loss']>=0 and row['validation_loss']>=0, 'Invalid evaluation range'
        assert all(math.isfinite(row['aggregation_benefit']) for row in aggregation)
        # Audit coverage as sets as well as lengths, so duplicates cannot hide gaps.
        assert len(selections)==len(aggregation)==events
        assert {(row['round'],row['client']) for row in aggregation}=={(t,c) for t in range(r) for c in range(n)}
        assert {(row['round'],row['client']) for row in selections}=={(t,c) for t in range(r) for c in range(n)}
        assert len(evaluations)==n*(r+1)
        assert {(row['round'],row['client']) for row in evaluations}=={(t,c) for t in range(-1,r) for c in range(n)}
        assert all(len(row.get('selected_peers',[row.get('selected_peer')]))==1 for row in selections)
        assert all((peer:=row.get('selected_peer',(row.get('selected_peers') or [None])[0])) in range(n) and peer!=row['client'] for row in selections)
        assert summary['local_steps']==events*config['local_steps']
        assert summary['selected_model_contributions']==events
        assert summary['discovery_sent_model_messages']==events*(n-1)
        assert summary['discovery_received_model_messages']==events*(n-1)
        assert summary['selected_payload_retransmission_messages']==summary['selected_payload_retransmission_bytes']==0
        assert summary['discovery_sent_model_bytes']==summary['discovery_received_model_bytes']
        assert manifest['code_source_sha256']==protocol['code_source_sha256']
        assert manifest['dataset']==item['dataset'] and manifest['dataset_class']==protocol['datasets'][item['dataset']]['dataset_class']
        for c in range(n):assert (folder/f'rank-{c}/final_model.pt').stat().st_size>0
        if item['policy'] in ('adaptive','adaptive_v2'):
            assert len(controller)==events
            assert {(row['round'],row['client']) for row in controller}=={(t,c) for t in range(r) for c in range(n)}
        # Compare all six policies within the paired seed, not across distributions.
        common={k:v for k,v in config.items() if k!='policy'}
        key=(item['dataset'],item['partition'],item['seed'])
        evidence=(common,manifest['initial_model'],sha(folder/'partitions.json'))
        if key in paired_artifacts:assert paired_artifacts[key]==evidence, f'Pairing mismatch: {item["id"]}'
        else:paired_artifacts[key]=evidence
        byround={t:[row for row in evaluations if row['round']==t] for t in range(-1,r)}
        curve={t:mean([row['test_accuracy'] for row in values]) for t,values in byround.items()}
        final=byround[r-1]; initial=byround[-1]
        entropy=[row.get('entropy',row.get('peer_selection_entropy')) for row in selections]
        repeat=[row.get('repetition_rate',row.get('adjacent_peer_set_repetition_rate')) for row in selections]
        outside=sum(row['selection_branch']=='exploration' for row in selections)
        episodes=summary.get('controller_episodes',[])
        for episode in episodes:
            episode_records.append(dict(dataset=item['dataset'],partition=item['partition'],seed=item['seed'],policy=item['policy'],**episode))
        for client in range(n):
            row=next(x for x in final if x['client']==client)
            selected=[x for x in selections if x['client']==client]
            peer_ids={x.get('selected_peer',(x.get('selected_peers') or [None])[0]) for x in selected}
            client_records.append(dict(dataset=item['dataset'],partition=item['partition'],seed=item['seed'],policy=item['policy'],client=client,
                test_accuracy=row['test_accuracy'],test_loss=row['test_loss'],validation_loss=row['validation_loss'],unique_collaborators=len(peer_ids),
                outside_selections=sum(x['selection_branch']=='exploration' for x in selected)))
        point=dict(dataset=item['dataset'],partition=item['partition'],seed=item['seed'],policy=item['policy'],
            initial_accuracy=mean([x['test_accuracy'] for x in initial]),final_accuracy=mean([x['test_accuracy'] for x in final]),
            worst_client_accuracy=min(x['test_accuracy'] for x in final),best_client_accuracy=max(x['test_accuracy'] for x in final),
            final_test_loss=mean([x['test_loss'] for x in final]),final_validation_loss=mean([x['validation_loss'] for x in final]),
            mean_round_accuracy=mean([curve[t] for t in range(r)]),last10_accuracy=mean([curve[t] for t in range(r-10,r)]),
            mean_entropy=mean(entropy),mean_repetition=mean(repeat),outside_pool_selections=outside,
            controller_normal_ready_checks=sum(x['state_before']=='normal' and x['ready'] for x in controller),
            controller_joint_warning_checks=sum(x['state_before']=='normal' and x['ready'] and x['concentrated'] and x['no_sufficient_improvement'] for x in controller),
            controller_concentrated_but_improving=sum(x['state_before']=='normal' and x['ready'] and x['concentrated'] and not x['no_sufficient_improvement'] for x in controller),
            triggers=summary.get('controller_triggers',0),exploring_client_rounds=summary.get('controller_rounds_by_state',{}).get('exploring',0),
            cooldown_client_rounds=summary.get('controller_rounds_by_state',{}).get('cooldown',0),
            truncated_v2_episodes=sum(not e['followup_complete'] for e in episodes),
            mean_aggregation_benefit=summary['mean_aggregation_benefit'],worsened_merges=summary['worsened'],
            local_steps=summary['local_steps'],model_contributions=summary['selected_model_contributions'],
            discovery_messages=summary['discovery_sent_model_messages'],discovery_bytes=summary['discovery_sent_model_bytes'],
            logging_bytes=summary['logging_local_encoded_bytes'],metadata_bytes=summary['metadata_local_encoded_bytes'],
            algorithm_seconds=summary['runtime_seconds'],launcher_seconds=execution['launcher_wall_seconds'])
        records.append(point); grouped[(item['dataset'],item['partition'],item['policy'])].append(point)
        curves[(item['dataset'],item['partition'],item['policy'])][item['seed']]=curve
        for path in [*folder.glob('*.json*'),*folder.rglob('final_model.pt')]:inventory[str(path.relative_to(root))]=sha(path)
        inventory[str((job/'submitted.toml').relative_to(root))]=sha(job/'submitted.toml')
        inventory[str((job/'execution.json').relative_to(root))]=sha(job/'execution.json')
        audit.append(dict(job=item['id'],records=events,paired_seed_verified=True,work_verified=True,code_verified=True))
    assert len(records)==protocol['job_count']
    for values in grouped.values():assert sorted(p['seed'] for p in values)==protocol['seeds']
    aggregates=[]
    metrics=[k for k in records[0] if k not in ('dataset','partition','policy','seed')]
    for (dataset,partition,policy),values in grouped.items():
        row=dict(dataset=dataset,partition=partition,policy=policy,seeds=len(values))
        for metric in metrics:
            values_for_metric=[v[metric] for v in values]
            row[metric+'_mean']=mean(values_for_metric)
            row[metric+'_sd']=stats.stdev(values_for_metric)
        aggregates.append(row)
    differences=[]
    for dataset,partition in sorted({(row['dataset'],row['partition']) for row in records}):
        cells={p:{row['seed']:row for row in grouped[(dataset,partition,p)]} for p in POLICIES}
        for policy,baseline in [(p,'top_k') for p in POLICIES if p!='top_k']+[('adaptive_v2','adaptive')]:
            deltas=[100*(cells[policy][seed]['final_accuracy']-cells[baseline][seed]['final_accuracy']) for seed in protocol['seeds']]
            avg,sd=mean(deltas),stats.stdev(deltas);half=T4*sd/math.sqrt(len(deltas))
            differences.append(dict(dataset=dataset,partition=partition,policy=policy,baseline=baseline,
                n=len(deltas),accuracy_delta_pp=avg,delta_sd_pp=sd,nominal95_low_pp=avg-half,nominal95_high_pp=avg+half,
                seed_wins=sum(d>1e-12 for d in deltas),seed_ties=sum(abs(d)<=1e-12 for d in deltas),seed_losses=sum(d< -1e-12 for d in deltas),
                paired_deltas_pp=json.dumps(deltas)))
    write_csv(output/'per_client.csv',client_records)
    if episode_records:write_csv(output/'v2_episodes.csv',episode_records)
    else:(output/'v2_episodes.csv').write_text('dataset,partition,seed,policy,client,id,planned_rounds,followup_complete,status\n')
    write_csv(output/'per_run.csv',records);write_csv(output/'aggregate.csv',aggregates);write_csv(output/'paired_differences.csv',differences)
    (output/'audit.json').write_text(json.dumps(dict(jobs_verified=len(audit),audits=audit,artifact_sha256=inventory),indent=2)+'\n')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (output/'learning_curves.json').write_text(json.dumps({':'.join(k):v for k,v in curves.items()})+'\n')
    plots(output,curves,aggregates,differences,protocol)
    print(json.dumps(dict(jobs=len(records),groups=len(aggregates),paired_comparisons=len(differences),
        total_model_payload_bytes=sum(p['discovery_bytes'] for p in records),total_launcher_seconds=sum(p['launcher_seconds'] for p in records),
        adaptive_triggered_jobs=sum(p['triggers']>0 for p in records if p['policy'] in ('adaptive','adaptive_v2'))),indent=2))


def plots(output,curves,aggregates,differences,protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    names=list(protocol['datasets']); colors=dict(zip(POLICIES,['#2667a5','#da8f22','#31a5a2','#888888','#278044','#9463bf']))
    fig,axes=plt.subplots(3,2,figsize=(12,11),sharex=True,sharey=True)
    for i,name in enumerate(names):
        for j,partition in enumerate(['iid','label_skew']):
            ax=axes[i,j]
            for policy in POLICIES:
                values=curves[(name,partition,policy)]; rounds=sorted(next(iter(values.values())))
                center=[mean([curve[r] for curve in values.values()])*100 for r in rounds]
                spread=[stats.stdev([curve[r] for curve in values.values()])*100 for r in rounds]
                ax.plot(rounds,center,label=LABELS[policy],color=colors[policy],linewidth=1.6,linestyle='--' if policy=='adaptive_v2' else '-')
                ax.fill_between(rounds,[a-b for a,b in zip(center,spread)],[a+b for a,b in zip(center,spread)],color=colors[policy],alpha=.07)
            ax.set_title(f'{name} · {partition}');ax.set_ylabel('Mean client test accuracy (%)');ax.set_xlabel('Round (−1 initial)');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3)
    fig.suptitle('First Round: five paired seeds; curves mean ± 1 SD across seed means',y=.995)
    fig.tight_layout(rect=(0,.06,1,.975));fig.savefig(output/'learning_curves.png',dpi=180);fig.savefig(output/'learning_curves.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,7),sharey=False)
    for ax,baseline in zip(axes,['top_k','adaptive']):
        chosen=[d for d in differences if d['policy'] in ('adaptive','adaptive_v2') and d['baseline']==baseline]
        labels=[]
        for i,d in enumerate(chosen):
            delta=d['accuracy_delta_pp'];half=d['nominal95_high_pp']-delta
            raw=json.loads(d['paired_deltas_pp'])
            ax.scatter(raw,[i+(j-2)*.04 for j in range(len(raw))],color=colors[d['policy']],alpha=.35,s=14)
            ax.errorbar(delta,i,xerr=half,fmt='o',color=colors[d['policy']],capsize=3)
            labels.append(f'{d["dataset"]} / {d["partition"]} / {LABELS[d["policy"]]}')
        ax.axvline(0,color='#777',linewidth=1);ax.set_yticks(range(len(labels)),labels);ax.set_xlabel(f'Accuracy difference vs {LABELS[baseline]} (pp)');ax.grid(axis='x',alpha=.2)
    # Independent row sets: each panel labels its own comparisons.
    for ax in axes:ax.tick_params(labelleft=True)
    fig.suptitle('Exploratory paired differences · nominal 95% t intervals · no multiplicity correction')
    fig.tight_layout();fig.savefig(output/'paired_differences.png',dpi=180,bbox_inches='tight');fig.savefig(output/'paired_differences.svg',bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();analyze(args.input.resolve(),args.output.resolve())
