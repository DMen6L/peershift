"""Validation-only N/K diagnostics; test-accuracy fields are never read here."""
import argparse
from collections import defaultdict, deque
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import tomllib

from peershift.detector import peer_entropy

LABELS={'top_k':'Top-K','adaptive':'V1','adaptive_v2':'V2','random':'Random'}


def readrows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def shadow_trace(config, selections, evaluations):
    """Non-intervening rolling observations; no cooldown/reset or test feedback.

    A streak onset is counted once when patience is first reached; subsequent
    qualifying windows in the same streak are not additional episodes.
    """
    n=config['num_clients'];w=config['adaptive_history_window'];loss_w=config['adaptive_loss_window']
    warm=config['adaptive_warmup_rounds'];patience=config['adaptive_patience'];hmax=config['adaptive_entropy_threshold'];imin=config['adaptive_min_relative_improvement']
    choices={(r['round'],r['client']):r['selected_peer'] for r in selections}
    losses={(r['round'],r['client']):r['validation_loss'] for r in evaluations if r['round']>=0}
    records=[]
    for client in range(n):
        history=deque(maxlen=w);window=deque(maxlen=loss_w);streak=0
        for t in range(config['rounds']):
            ready=len(history)==w and len(window)==loss_w and t>=warm
            if ready:
                h=min(1.,max(0.,peer_entropy(history,min(n-1,w))))
                values=list(window);half=loss_w//2
                old=sum(v/half for v in values[:half]);recent=sum(v/half for v in values[half:])
                improvement=(old-recent)/max(abs(old),1e-12)
                concentrated=h<=hmax;stagnant=improvement<=imin
                streak=streak+1 if concentrated and stagnant else 0
                records.append(dict(round=t,client=client,entropy=h,relative_improvement=improvement,
                    concentrated=concentrated,stagnant=stagnant,joint=concentrated and stagnant,
                    streak=streak,raw_streak_onset=streak==patience,
                    eligible_streak_onset=streak==patience and config['k']<n-1))
            else:streak=0
            history.append(choices[t,client]);window.append(losses[t,client])
    return records


def analyze(root,out):
    out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text())
    points=[];shadows=[];live_records=[];all_shadow=[];curves={};controls=[];evidence={};initial_groups={};models={};inventory={}
    for item in protocol['order']:
        job=root/item['id'];folder=job/'results'
        assert sha(job/'submitted.toml')==item['submitted_sha256']
        cfg=tomllib.loads((job/'submitted.toml').read_text());assert cfg==tomllib.loads((folder/'config.toml').read_text())
        execution=json.loads((job/'execution.json').read_text());assert execution['returncode']==0
        summary=json.loads((folder/'summary.json').read_text());manifest=json.loads((folder/'manifest.json').read_text())
        selection=readrows(folder/'selections.jsonl');evaluation=readrows(folder/'evaluations.jsonl');aggregation=readrows(folder/'aggregation.jsonl')
        controller=readrows(folder/'controller.jsonl') if (folder/'controller.jsonl').exists() else []
        n,r=cfg['num_clients'],cfg['rounds'];events=n*r
        expected={(t,c) for t in range(r) for c in range(n)}
        for stream in (selection,aggregation):
            assert len(stream)==events and {(v['round'],v['client']) for v in stream}==expected
        assert len(evaluation)==n*(r+1) and {(v['round'],v['client']) for v in evaluation}=={(t,c) for t in range(-1,r) for c in range(n)}
        assert all(type(v['selected_peer']) is int and v['selected_peer'] in range(n) and v['selected_peer']!=v['client'] for v in selection)
        # No test_loss or test_accuracy is consumed by the diagnostic/report.
        assert all(type(v['validation_loss']) in (int,float) and math.isfinite(v['validation_loss']) and v['validation_loss']>=0 for v in evaluation)
        assert summary['local_steps']==events*cfg['local_steps'] and summary['selected_model_contributions']==events
        assert summary['discovery_sent_model_messages']==events*(n-1) and summary['discovery_received_model_messages']==events*(n-1)
        assert summary['selected_payload_retransmission_messages']==summary['selected_payload_retransmission_bytes']==0
        assert manifest['code_source_sha256']==protocol['code_source_sha256'] and manifest['dataset']==cfg['dataset']
        shared={k:v for k,v in cfg.items() if k not in ('policy','k')}
        cell=(cfg['dataset'],cfg['seed'],n)
        identity=(shared,manifest['initial_model'],sha(folder/'partitions.json'))
        if cell in initial_groups:assert identity==initial_groups[cell], 'Cross-K data pairing mismatch'
        else:initial_groups[cell]=identity
        key=cell+(cfg['k'],cfg['policy'])
        evidence[key]=dict(selection=[v['selected_peer'] for v in selection],validation=[v['validation_loss'] for v in evaluation])
        models[key]=[folder/f'rank-{rank}/final_model.pt' for rank in range(n)]
        assert all(path.is_file() and path.stat().st_size>0 for path in models[key])
        val_curve={t:stats.mean(v['validation_loss'] for v in evaluation if v['round']==t) for t in range(-1,r)}
        curves[':'.join(str(v) for v in key)] = val_curve
        normal=[v for v in controller if v['state_before']=='normal'];ready=[v for v in normal if v['ready']]
        neither=sum(not v['concentrated'] and not v['no_sufficient_improvement'] for v in ready)
        conly=sum(v['concentrated'] and not v['no_sufficient_improvement'] for v in ready)
        lonly=sum(not v['concentrated'] and v['no_sufficient_improvement'] for v in ready)
        joint=sum(v['concentrated'] and v['no_sufficient_improvement'] for v in ready)
        assert neither+conly+lonly+joint==len(ready)
        if cfg['policy'] in ('adaptive','adaptive_v2'):
            assert len(controller)==events and {(v['round'],v['client']) for v in controller}==expected
            assert len(ready)+(len(normal)-len(ready))+(events-len(normal))==events
            for row in controller:
                if row['transitions']:live_records.append(dict(dataset=cfg['dataset'],seed=cfg['seed'],num_clients=n,k=cfg['k'],policy=cfg['policy'],**row))
        reference=math.log(cfg['k'])/math.log(n-1)
        point=dict(dataset=cfg['dataset'],seed=cfg['seed'],num_clients=n,k=cfg['k'],policy=cfg['policy'],
            fixed_pool_population_entropy=reference,intervention_available=cfg['k']<n-1,
            total_client_rounds=events,controller_records=len(controller),ready_normal=len(ready),not_ready_normal=len(normal)-len(ready),non_normal=len(controller)-len(normal),
            neither=neither,concentration_only=conly,plateau_only=lonly,joint=joint,
            triggers=summary.get('controller_triggers',0),exploring=summary.get('controller_rounds_by_state',{}).get('exploring',0),
            cooldown=summary.get('controller_rounds_by_state',{}).get('cooldown',0),
            outside_choices=sum(v['selection_branch']=='exploration' for v in selection),
            final_validation_loss=val_curve[r-1],initial_validation_loss=val_curve[-1],
            local_steps=summary['local_steps'],model_contributions=events,discovery_messages=summary['discovery_sent_model_messages'],
            discovery_bytes=summary['discovery_sent_model_bytes'],logging_bytes=summary['logging_local_encoded_bytes'],launcher_seconds=execution['launcher_wall_seconds'])
        points.append(point)
        if cfg['policy']=='top_k':
            trace=shadow_trace(cfg,selection,evaluation)
            shadow=dict(dataset=cfg['dataset'],seed=cfg['seed'],num_clients=n,k=cfg['k'],ready=len(trace),
                concentrated=sum(v['concentrated'] for v in trace),stagnant=sum(v['stagnant'] for v in trace),
                joint=sum(v['joint'] for v in trace),raw_streak_onsets=sum(v['raw_streak_onset'] for v in trace),
                eligible_streak_onsets=sum(v['eligible_streak_onset'] for v in trace),
                fixed_pool_population_entropy=reference,mean_observed_entropy=stats.mean(v['entropy'] for v in trace))
            shadows.append(shadow)
            all_shadow.extend(dict(dataset=cfg['dataset'],seed=cfg['seed'],num_clients=n,k=cfg['k'],**row) for row in trace)
        for path in [*folder.glob('*.json*'),*models[key]]:inventory[str(path.relative_to(root))]=sha(path)
    # Full-pool negative controls must be byte-value identical at every checkpoint.
    import torch
    for cell in initial_groups:
        dataset,seed,n=cell;k=n-1;base_key=cell+(k,'top_k')
        for policy in ('adaptive','adaptive_v2'):
            key=cell+(k,policy)
            assert evidence[key]==evidence[base_key], 'Full-pool choices/validation differ'
            point=next(v for v in points if (v['dataset'],v['seed'],v['num_clients'],v['k'],v['policy'])==key)
            assert point['triggers']==point['exploring']==point['outside_choices']==0
            for a,b in zip(models[key],models[base_key]):
                sa=torch.load(a,weights_only=True);sb=torch.load(b,weights_only=True)
                assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa), 'Full-pool tensors differ'
            controls.append(dict(dataset=dataset,seed=seed,num_clients=n,k=k,policy=policy,exact_selection_validation_and_models=True))
    groups=defaultdict(list)
    for row in points:groups[(row['dataset'],row['num_clients'],row['k'],row['policy'])].append(row)
    aggregate=[]
    for key,values in groups.items():
        assert sorted(v['seed'] for v in values)==protocol['seeds']
        row=dict(zip(('dataset','num_clients','k','policy'),key));row['seeds']=len(values)
        for metric in ('controller_records','triggers','exploring','outside_choices','ready_normal','not_ready_normal','non_normal','concentration_only','plateau_only','joint','neither','final_validation_loss','launcher_seconds','logging_bytes'):
            row[metric+'_mean']=stats.mean(v[metric] for v in values);row[metric+'_sd']=stats.stdev(v[metric] for v in values)
        row['triggered_jobs']=sum(v['triggers']>0 for v in values);aggregate.append(row)
    pairs=[]
    for dataset,seed,n in initial_groups:
        for nn,k in protocol['cases']:
            if nn!=n:continue
            base_point=next(v for v in points if (v['dataset'],v['seed'],v['num_clients'],v['k'],v['policy'])==(dataset,seed,n,k,'top_k'))
            for policy in ('adaptive','adaptive_v2','random'):
                point=next(v for v in points if (v['dataset'],v['seed'],v['num_clients'],v['k'],v['policy'])==(dataset,seed,n,1 if policy=='random' else k,policy))
                pairs.append(dict(dataset=dataset,seed=seed,num_clients=n,k=k,policy=policy,validation_loss_delta=point['final_validation_loss']-base_point['final_validation_loss'],random_reference_reused=policy=='random'))
    write_csv(out/'per_run.csv',points);write_csv(out/'aggregate.csv',aggregate);write_csv(out/'baseline_shadow.csv',shadows);write_csv(out/'shadow_rounds.csv',all_shadow);write_csv(out/'validation_deltas.csv',pairs);write_csv(out/'full_pool_controls.csv',controls)
    # Preserve complex episode/transition fields without flattening them into CSV strings.
    (out/'live_transitions.json').write_text(json.dumps(live_records)+'\n')
    (out/'validation_curves.json').write_text(json.dumps(curves)+'\n')
    (out/'audit.json').write_text(json.dumps(dict(jobs=len(points),cross_k_pairing_cells=len(initial_groups),full_pool_controls=len(controls),heldout_metrics_consumed=False,artifact_sha256=inventory),indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    plots(out,protocol,shadows,aggregate,pairs)
    print(json.dumps(dict(jobs=len(points),full_pool_controls=len(controls),triggered_jobs={p:sum(v['triggers']>0 for v in points if v['policy']==p) for p in ('adaptive','adaptive_v2')}),indent=2))


def plots(out,p,shadows,aggregate,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases=[tuple(c) for c in p['cases']];names=list(p['datasets'])
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
    for ax,metric,title in zip(axes,['concentrated','joint'],['Top-K shadow: concentration','Top-K shadow: joint warning']):
        matrix=[]
        for name in names:
            row=[]
            for n,k in cases:
                values=[s for s in shadows if (s['dataset'],s['num_clients'],s['k'])==(name,n,k)]
                row.append(100*stats.mean(v[metric]/v['ready'] for v in values))
            matrix.append(row)
        image=ax.imshow(matrix,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(len(cases)),[f'N{n}/K{k}' for n,k in cases],rotation=35);ax.set_yticks(range(len(names)),names);ax.set_title(title)
        for i,row in enumerate(matrix):
            for j,value in enumerate(row):ax.text(j,i,f'{value:.1f}%',ha='center',va='center',color='white' if value>55 else 'black',fontsize=9)
    fig.colorbar(image,ax=axes.ravel().tolist(),label='% of ready fixed-window checks',fraction=.025,pad=.04)
    fig.suptitle('Second Round · non-intervening Top-K traces · mean of 3 seed rates')
    fig.savefig(out/'signal_exposure.png',dpi=180);fig.savefig(out/'signal_exposure.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    matrix=[];labels=[]
    for name in names:
        for policy in ('adaptive','adaptive_v2'):
            matrix.append([next(v for v in aggregate if (v['dataset'],v['num_clients'],v['k'],v['policy'])==(name,n,k,policy))['triggered_jobs'] for n,k in cases]);labels.append(f'{name} / {LABELS[policy]}')
    image=ax.imshow(matrix,vmin=0,vmax=3,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(range(len(cases)),[f'N{n}/K{k}' for n,k in cases],rotation=30);ax.set_yticks(range(len(labels)),labels)
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):ax.text(j,i,f'{value}/3',ha='center',va='center',color='white' if value>1 else 'black')
    ax.set_title('Live controller: jobs with at least one intervention (not detection accuracy)')
    fig.tight_layout();fig.savefig(out/'live_activation.png',dpi=180);fig.savefig(out/'live_activation.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True,constrained_layout=True)
    colors={'adaptive':'#2878b5','adaptive_v2':'#d57920'}
    for ax,name in zip(axes,names):
        for k in (1,2):
            for offset,policy in enumerate(('adaptive','adaptive_v2')):
                values=sorted([v for v in pairs if (v['dataset'],v['num_clients'],v['k'],v['policy'])==(name,6,k,policy)],key=lambda v:v['seed'])
                y=[v['validation_loss_delta'] for v in values];x=(k-1)*3+offset
                ax.errorbar(x,stats.mean(y),yerr=stats.stdev(y),fmt='s',capsize=4,color=colors[policy],label=LABELS[policy] if k==1 else None)
                ax.scatter([x-.12,x,x+.12],y,s=22,color=colors[policy],alpha=.65,zorder=3)
        ax.axhline(0,color='black',linewidth=.8)
        ax.set_xticks([.5,3.5],['N6 / K1','N6 / K2']);ax.set_title(name);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Final validation loss − paired Top-K\nNegative = lower observed loss')
    axes[-1].legend()
    fig.suptitle('Validation diagnostic · dots: 3 seeds · squares: mean · bars: sample SD (not confidence intervals)')
    fig.savefig(out/'validation_effects.png',dpi=180);fig.savefig(out/'validation_effects.svg');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();analyze(args.input.resolve(),args.output.resolve())
