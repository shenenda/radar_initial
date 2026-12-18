"""Build and verify scene-competition data; never train or evaluate a model."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from .scenes import (CFG, KINDS, LAMBDAS, LAYOUTS, ROOT, SEED,
                     base_scene, enumerate_indices, label_rows, points_for, rng)
from .near import NEAR_SEED, replace_scene
from binary_track_initiation_6f.common.features import minmax_normalize_splits, track_features

HERE = Path(__file__).resolve().parent
CAP = 40  # per scene per negative type
SCHEDULE = {'frontend_train': (160,120,120), 'frontend_val': (40,30,30),
            'graph_train': (50,50,50), 'graph_val': (10,10,10)}
PURE_QUOTAS = {'frontend_train': (0,58,800,800,800), 'frontend_val': (0,14,200,200,200)}
PROTOCOL = 'scene_competition_near_v1'
TEST_INDEX_START = 10000


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2)+'\n', encoding='utf8')


def scene_data(role, index, layout, lam, near_count):
    base = base_scene(role, index, layout)
    base, frames, ids = replace_scene(role, index, base, lam, near_count)
    rows = enumerate_indices(frames)
    targets, kinds = label_rows(ids, rows)
    return base, frames, ids, rows, targets, kinds


def quotas(role, lam, goal):
    pure = PURE_QUOTAS[role][LAMBDAS.index(lam)]
    hard = goal - pure
    return [goal, hard//2, hard-hard//2, pure]


def write_scene(path, d):
    base, frames, ids, rows, _, kinds = d
    np.savez_compressed(path, **base, xy=np.concatenate(frames), target_ids=np.concatenate(ids),
                        offsets=np.r_[0,np.cumsum([len(f) for f in frames])],
                        candidates=rows, kinds=kinds)


def schedule(role):
    combos = [(layout,lam) for lam in LAMBDAS for layout,n in zip(LAYOUTS,SCHEDULE[role]) for _ in range(n)]
    return [combos[i] for i in rng(role, 0, 98).permutation(len(combos))]


def sample_frontend(out, role, goal, near_count, index_stream):
    folder=out/'scenes'/role; folder.mkdir(parents=True)
    pool=defaultdict(list); groups=defaultdict(lambda: np.zeros(4,dtype=int)); features=[]; metadata=[]
    for index,(layout,lam) in enumerate(schedule(role)):
        d=scene_data(role,index,layout,lam,near_count)
        base,frames,_,rows,targets,kinds=d
        path=folder/f'{index:05d}.npz'; write_scene(path,d)
        count=np.bincount(kinds,minlength=4); groups[lam,layout] += count
        index_stream.write(json.dumps(dict(role=role,index=index,parent_id=f'{role}/{index}',layout=layout,lam=lam,
                    scene=path.relative_to(out).as_posix(),counts=count.tolist(),sha256=sha256(path.read_bytes()).hexdigest()))+'\n')
        g=rng(role,index,99)
        for k in range(4):
            eligible=np.flatnonzero(kinds==k)
            if k and len(eligible)>CAP:
                eligible=g.choice(eligible,CAP,replace=False)
            if len(eligible):
                xy=points_for(frames,rows[eligible]); speed=np.full(len(eligible),-1,dtype=np.int16)
                if k==0: speed[:]=base['speed_bin'][targets[eligible,0]]
                meta=np.column_stack((np.full(len(eligible),index),np.full(len(eligible),lam),
                          np.full(len(eligible),LAYOUTS.index(layout)),np.full(len(eligible),k),speed,rows[eligible]))
                pool[lam,k].append((xy,meta))
        if (index+1)%250==0: print(role,index+1,flush=True)
    used={}
    for lam in LAMBDAS:
        supply=[sum(len(x) for x,_ in pool[lam,k]) for k in range(4)]
        selected=quotas(role,lam,goal)
        used[lam]=dict(available_after_cap=supply, selected=dict(zip(KINDS,selected)),
                       total_candidates={layout:groups[lam,layout].tolist() for layout in LAYOUTS})
        for k,n in enumerate(selected):
            if not n: continue
            if supply[k]<n: raise ValueError(f'{role}/{lam}/{KINDS[k]}: only {supply[k]} for {n}')
            x,m=map(np.concatenate,zip(*pool[lam,k]))
            take=rng(role,lam,97+k).choice(len(x),n,replace=False)
            features.append(x[take]); metadata.append(m[take])
    points=np.concatenate(features); meta=np.concatenate(metadata)
    order=rng(role,0,97).permutation(len(meta)); meta=meta[order]; points=points[order]
    cov=np.unique(meta[:,[0,5,6,7,8,9,10]], axis=0)
    if len(cov)!=len(meta): raise AssertionError('Duplicated candidate')
    feature=torch.from_numpy(np.stack([track_features(x,CFG.dt) for x in points]))
    return feature, meta, used


def graph_pool(out,role,near_count,index_stream):
    path=out/'scenes'/role; path.mkdir(parents=True)
    summary=defaultdict(lambda:np.zeros(4,dtype=int)); max_candidates=0
    for i,(layout,lam) in enumerate(schedule(role)):
        d=scene_data(role,i,layout,lam,near_count)
        dst=path/f'{i:05d}.npz'; write_scene(dst,d)
        n=np.bincount(d[-1],minlength=4); summary[f'{layout}/{lam}']+=n
        max_candidates=max(max_candidates,len(d[3]))
        index_stream.write(json.dumps(dict(role=role,index=i,parent_id=f'{role}/{i}',layout=layout,lam=lam,
                     scene=dst.relative_to(out).as_posix(),counts=n.tolist(),sha256=sha256(dst.read_bytes()).hexdigest()))+'\n')
        if (i+1)%250==0: print(role,i+1,flush=True)
    return dict(scene_count=len(schedule(role)), total_candidates={k:v.tolist() for k,v in summary.items()},
                max_candidates=max_candidates)


def build(out,near_count):
    out.mkdir(parents=True,exist_ok=False)
    layouts=np.repeat(LAYOUTS,[200,150,150]); layouts=rng('test',TEST_INDEX_START,98).permutation(layouts).tolist()
    tracked = [HERE/'scenes.py', HERE/'near.py', HERE/'build.py', ROOT/'dataset_true_tracks_v1/generate.py',
               ROOT/'dataset_true_tracks_v1/pilot_geometry.py', ROOT/'binary_track_initiation_6f/common/scene_eval.py']
    write_json(out/'test_plan.json',dict(seed=SEED,near_seed=NEAR_SEED,role='test',parent_index_start=TEST_INDEX_START,
                near_count=near_count,lambdas=list(LAMBDAS),layouts=layouts,
                code_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in tracked},
                gate=CFG.to_dict(),numpy_version=np.__version__,test_scenes_generated=False))
    write_json(out/'run_config.json',CFG.to_dict())
    with (out/'scenes.jsonl').open('w',encoding='utf8') as stream:
        train,xtr,ts=sample_frontend(out,'frontend_train',8000,near_count,stream)
        val,xva,vs=sample_frontend(out,'frontend_val',2000,near_count,stream)
        graph={role:graph_pool(out,role,near_count,stream) for role in ('graph_train','graph_val')}
    norm,stats=minmax_normalize_splits(dict(train=train,val=val))
    for name,m in [('train',xtr),('val',xva)]:
        with (out/f'{name}.pt').open('wb') as stream:
            torch.save(dict(features=norm[name], labels=torch.from_numpy((m[:,3]==0).astype(np.float32)),
                 parent_index=torch.from_numpy(m[:,0].copy()),clutter_lambda=torch.from_numpy(m[:,1].copy()),
                 layout=torch.from_numpy(m[:,2].copy()),kind=torch.from_numpy(m[:,3].copy()),
                 speed_bin=torch.from_numpy(m[:,4].copy()),point_indices=torch.from_numpy(m[:,5:].copy())),stream)
    with (out/'normalization.pt').open('wb') as stream:
        torch.save(stats,stream)
    write_json(out/'manifest.json',dict(protocol=PROTOCOL,near_count=near_count,seed=SEED,near_seed=NEAR_SEED,layout_codes=list(LAYOUTS),
              kind_codes=list(KINDS), max_negatives_per_type_per_scene=CAP,
              frontend=dict(train=ts,val=vs),graph=graph, verification_report='verification.json'))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--near',type=int,choices=(1,2,3),nargs='+',default=[1,2,3])
    p.add_argument('--out-root',type=Path,default=ROOT/'data')
    args=p.parse_args(); torch.set_num_threads(2)
    if len(set(args.near))!=len(args.near): p.error('Repeated replacement count')
    for count in args.near:
        print(f'Building k{count}',flush=True)
        build(args.out_root/f'k{count}',count)


if __name__=='__main__': main()
