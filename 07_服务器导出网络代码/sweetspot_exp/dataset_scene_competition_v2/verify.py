"""Audit saved scenes, sample provenance, normalization and model input shapes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from .scenes import (CFG, CROSS_ANGLES, PAIR_COUNT, KINDS, LAMBDAS, LAYOUTS, ROOT, SEED, TIME,
                     as_candidates, label_rows, load_scene, points_for)
from .build import CAP, PROTOCOL, TEST_INDEX_START, quotas, schedule, write_json
from .near import NEAR_SEED
from binary_track_initiation_6f.common.dataset import TrackCandidateDataset
from binary_track_initiation_6f.common.features import track_features
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.graph_postprocess.model import CandidateGATv2PostProcessor
from binary_track_initiation_6f.graph_postprocess.graph_builder import build_candidate_graph


def scored_graph(model, stats, path, threshold=.5):
    """Use a caller-supplied frozen model and matching normalization to score one scene."""
    if model.training:
        raise ValueError('Frontend must be in eval mode')
    frames, ids, rows = load_scene(path)
    candidates = as_candidates(frames, ids, rows)
    device = next(model.parameters()).device
    scale = (stats['max']-stats['min']).clamp_min(1e-8)
    kept = []
    with torch.inference_mode():
        for start in range(0,len(rows),64):
            block = candidates[start:start+64]
            raw = torch.from_numpy(np.stack([track_features(c.points, CFG.dt) for c in block]))
            x = ((raw-stats['min'])/scale).clamp(0,1)
            score = torch.sigmoid(model(x.to(device))).reshape(-1).cpu()
            assert len(score)==len(block) and torch.isfinite(score).all()
            kept.extend(c.with_score(s) for c,s in zip(block,score.tolist()) if s>=threshold)
    return build_candidate_graph(kept, CFG.dt, max_soft_neighbors=6)


def verify(out):
    m=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    count=m['near_count']
    assert m['protocol']==PROTOCOL and count in (1,2,3)
    plan=json.loads((out/'test_plan.json').read_text(encoding='utf8'))
    assert plan['seed']==SEED and plan['role']=='test' and plan['lambdas']==list(LAMBDAS)
    assert plan['parent_index_start']==TEST_INDEX_START and plan['near_count']==count and plan['near_seed']==NEAR_SEED
    assert Counter(plan['layouts'])==dict(zip(LAYOUTS,(200,150,150))) and not plan['test_scenes_generated']
    for relative, expected in plan['code_sha256'].items():
        assert sha256((ROOT/relative).read_bytes()).hexdigest()==expected
    entries=[json.loads(x) for x in (out/'scenes.jsonl').read_text(encoding='utf8').splitlines()]
    assert len({x['parent_id'] for x in entries})==len(entries)==3400
    assert {x['role'] for x in entries}=={'frontend_train','frontend_val','graph_train','graph_val'}
    stats=torch.load(out/'normalization.pt',map_location='cpu')
    scale=(stats['max']-stats['min']).clamp_min(1e-8)
    datasets={n:torch.load(out/f'{n}.pt',map_location='cpu') for n in ('train','val')}
    index={}
    for n, d in datasets.items():
        goal=8000 if n=='train' else 2000
        assert d['features'].shape==(10*goal,6,11) and torch.isfinite(d['features']).all()
        assert torch.equal(d['labels'], (d['kind']==0).float())
        for lam in LAMBDAS:
            mask=d['clutter_lambda']==lam
            assert int(mask.sum())==2*goal and int(d['labels'][mask].sum())==goal
            expected=quotas(f'frontend_{n}',lam,goal)
            assert [int(((d['kind']==j)&mask).sum()) for j in range(len(KINDS))]==expected
        where=np.argsort(d['parent_index'].numpy(),kind='stable')
        sorted_ids=d['parent_index'].numpy()[where]
        index[n]=dict(zip(np.unique(sorted_ids),np.split(where,np.flatnonzero(np.diff(sorted_ids))+1)))
    lo=torch.full((11,),float('inf')); hi=-lo.clone(); audited=Counter(); truth_hashes=set(); graph_examples={}
    role_schedule={role:schedule(role) for role in {x['role'] for x in entries}}
    for e in entries:
        role, i=e['role'],e['index']; scene=out/e['scene']
        assert e['parent_id']==f'{role}/{i}' and (e['layout'],e['lam'])==role_schedule[role][i]
        assert sha256(scene.read_bytes()).hexdigest()==e['sha256']
        with np.load(scene,allow_pickle=False) as f:
            truth=f['truth']; pairs=f['pairs']; obs=f['obs']; angles=f['angles']; anchors=f['anchors']
            assert truth.shape==(25,6,2) and np.isfinite(truth).all() and ((truth>=0)&(truth<=100000)).all()
            digest=sha256(truth.tobytes()).digest(); assert digest not in truth_hashes; truth_hashes.add(digest)
            if e['layout'] != 'random':
                assert pairs.shape == (PAIR_COUNT, 2) and len(np.unique(pairs)) == 2 * PAIR_COUNT
                h = f['heading'][pairs] + np.deg2rad(f['yaw'][pairs]) * TIME[anchors, None]
                actual = np.abs(np.rad2deg(np.arctan2(np.sin(h[:,1]-h[:,0]), np.cos(h[:,1]-h[:,0]))))
                assert np.allclose(angles, actual, atol=1e-10, rtol=0)
            if e['layout']==LAYOUTS[1]:
                ds=np.linalg.norm(truth[pairs[:,0]]-truth[pairs[:,1]],axis=-1)
                assert np.allclose(angles,CROSS_ANGLES) and np.array_equal(ds.argmin(1),anchors)
                assert np.all(np.isin(anchors,[2,3])) and np.all((ds.min(1)>=300)&(ds.min(1)<=700))
            elif e['layout']=='formation':
                assert np.all((actual>=0)&(actual<=5))
                close=np.linalg.norm(truth[pairs[:,0]]-truth[pairs[:,1]],axis=-1)<=2000
                assert (close[:,:-2]&close[:,1:-1]&close[:,2:]).any(1).all()
            assert np.array_equal(np.bincount(f['speed_bin']),np.full(5,5))
            saved_kinds=f['kinds']
            near_idx=f['near_indices']; near_anchor=f['near_anchors']
            assert near_idx.shape==near_anchor.shape==(6,count) and len(np.unique(near_anchor))==6*count
            assert np.all((near_anchor>=0)&(near_anchor<25))
        frames, ids, rows=load_scene(scene)
        assert len(rows)==len(np.unique(rows,axis=0)) and len(frames)==6
        for f in range(6):
            assert np.all((rows[:,f]>=0)&(rows[:,f]<len(frames[f])))
            live=ids[f]>=0
            replace_idx=near_idx[f]
            assert np.all((replace_idx>=0)&(replace_idx<len(ids[f])))
            assert len(np.unique(replace_idx))==count and np.all(ids[f][replace_idx]==-1)
            p=frames[f][replace_idx].astype(np.float64); t=truth[near_anchor[f],f]
            dr=(np.linalg.norm(p,axis=-1)-np.linalg.norm(t,axis=-1))/CFG.range_noise_std
            da=np.rad2deg(np.arctan2(p[:,1],p[:,0])-np.arctan2(t[:,1],t[:,0]))/CFG.angle_noise_std_deg
            q=np.hypot(dr,da)
            assert np.all((q>=2-1e-3)&(q<=4+1e-3))
            assert np.array_equal(np.sort(ids[f][live]),np.arange(25))
            assert np.array_equal(frames[f][live],obs[ids[f][live],f])
            assert np.isfinite(frames[f]).all() and np.all((frames[f][~live]>=0)&(frames[f][~live]<=100000))
        target, kinds=label_rows(ids,rows)
        assert np.array_equal(kinds,saved_kinds) and np.bincount(kinds,minlength=4).tolist()==e['counts']
        audited[role]+=1
        if role.startswith('graph'):
            if role not in graph_examples or len(rows)<graph_examples[role][0]: graph_examples[role]=(len(rows),scene)
            continue
        n=role.split('_',1)[1]; d=datasets[n]; idx=index[n].pop(i,[])
        if not len(idx): continue
        rows_d=d['point_indices'][idx].numpy(); k=d['kind'][idx].numpy()
        assert len(rows_d)==len(np.unique(rows_d,axis=0)) and set(map(tuple,rows_d))<=set(map(tuple,rows))
        assert np.array_equal(label_rows(ids,rows_d)[1],k)
        assert max(np.bincount(k,minlength=4)[1:])<=CAP
        assert (d['clutter_lambda'][idx]==e['lam']).all() and (d['layout'][idx]==LAYOUTS.index(e['layout'])).all()
        raw=torch.from_numpy(np.stack([track_features(x,CFG.dt) for x in points_for(frames,rows_d)]))
        torch.testing.assert_close(((raw-stats['min'])/scale).clamp(0,1),d['features'][idx],rtol=0,atol=0)
        if n=='train':
            lo=torch.minimum(lo,raw.amin((0,1))); hi=torch.maximum(hi,raw.amax((0,1)))
    assert not any(index.values()) and audited==Counter({k:len(v) for k,v in role_schedule.items()})
    assert torch.equal(stats['min'],lo) and torch.equal(stats['max'],hi)
    torch.manual_seed(1)
    ttgn=TTGN(11,6,CFG.hidden_dim,CFG.dropout).eval(); datcn=DATCN(11,6,CFG.hidden_dim,CFG.dropout).eval()
    with torch.inference_mode():
        for n in datasets:
            ds=TrackCandidateDataset(out,n)
            assert len(ds)==len(datasets[n]['labels'])
            x,y=next(iter(torch.utils.data.DataLoader(ds,batch_size=8)))
            for model in (ttgn,datcn):
                pred=model(x); assert pred.numel()==len(y) and torch.isfinite(pred).all()
    probe={}
    gat=CandidateGATv2PostProcessor(13, 6).eval()
    for role, (_,path) in graph_examples.items():
        graph=scored_graph(ttgn,stats,path,threshold=0.)  # interface probe only; preserve all nodes
        assert len(graph.candidates)>0 and graph.node_features.shape==(len(graph.candidates),13)
        with torch.inference_mode():
            logits=gat(graph.node_features,graph.edge_index,graph.edge_features)
            assert logits.numel()==len(graph.candidates) and torch.isfinite(logits).all()
        assert graph.edge_features.shape==(graph.edge_index.shape[1],6)
        assert torch.isfinite(graph.node_features).all() and torch.isfinite(graph.edge_features).all()
        probe[role]=dict(nodes=len(graph.candidates),edges=graph.edge_index.shape[1])
    signed=('train.pt','val.pt','normalization.pt','manifest.json','scenes.jsonl','run_config.json','test_plan.json')
    report=dict(passed=True,near_count=count,audited_scenes=dict(audited),audited_frontend_samples=100000,
                cross_split_duplicate_truth=0,verified_graph_shapes=probe,
                frontend_forward='TTGN and DATCN; random weights, no training',test_generated=False,
                data_sha256={name:sha256((out/name).read_bytes()).hexdigest() for name in signed})
    write_json(out/'verification.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,required=True)
    torch.set_num_threads(2); verify(p.parse_args().data)
