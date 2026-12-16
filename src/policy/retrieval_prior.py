"""Offline RETECO prior fitting/application. Python standard library only.

Inputs are explicit exported records; no tokenizer, model, old experiment, or network.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

DOMAINS = ('biology','drones','earth_science','economics','hardware','law',
           'medicalsciences','politics','psychology','robotics','sustainable_living')
LONG_GROUP = frozenset(('biology','earth_science','economics','psychology','robotics','sustainable_living'))
LENGTH = 'untruncated-content-token-count-excluding-special-tokens'
SOURCES = ('maxp','calibrated')

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def unique(pairs):
    result=dict(pairs);require(len(result)==len(pairs),'Duplicate JSON key');return result

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique)

def records(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            require(bool(line.strip()),'Empty JSONL record')
            yield json.loads(line,object_pairs_hook=unique)

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)

def group(domain,tokens):
    require(domain in DOMAINS,'Unknown domain')
    require(type(tokens) is int and tokens>=0,'Missing or invalid document length')
    bucket=0 if tokens<=128 else 1 if tokens<=256 else 2 if tokens<=512 else 3
    return str(int(domain not in LONG_GROUP))+'-'+str(bucket)

def key(row):
    require(isinstance(row,dict),'Candidate must be an object')
    require(row.get('domain') in DOMAINS,'Unknown domain')
    for field in ('topic','doc_id'):
        require(isinstance(row.get(field),str) and row[field] and not any(x.isspace() for x in row[field]),'Invalid '+field)
    return row['domain'],row['topic'],row['doc_id']

def roster(manifest,split):
    """A shared partition seal catches contamination of the fit whitelist."""
    plan=manifest['partitions'];require(set(plan)=={'fit','valid','dev'},'Missing partition seal')
    pairs={};convs={}
    for name,rows in plan.items():
        require(isinstance(rows,list),'Invalid partition list')
        pairs[name]=set();convs[name]=set()
        for row in rows:
            require(set(row)=={'domain','topic','conversation'},'Invalid roster record')
            d=row['domain'];q=row['topic'];c=row['conversation']
            require(d in DOMAINS and isinstance(q,str) and isinstance(c,str),'Invalid partition identifier')
            require(q.startswith(c+'_turn_'),'Conversation/topic mismatch')
            require((d,q) not in pairs[name],'Duplicate roster query')
            pairs[name].add((d,q));convs[name].add((d,c))
    for a,b in (('fit','valid'),('fit','dev'),('valid','dev')):
        require(not(pairs[a]&pairs[b]) and not(convs[a]&convs[b]),'Cross-partition leakage')
    require(split in plan and pairs[split],'Empty or unknown partition')
    return pairs[split]

def validate_candidates(rows,allowed,depth,ties=False):
    by=defaultdict(list);lengths={};used_ties={};doc_ties={}
    for row in rows:
        require(set(row)<={'domain','topic','doc_id','rank','doc_tokens','tie_key'},'Unexpected field in candidate export')
        d,q,doc=key(row);require((d,q) in allowed,'Candidate outside permitted split')
        group(d,row.get('doc_tokens'))
        require(type(row.get('rank')) is int and 1<=row['rank']<=depth,'Invalid rank')
        ident=(d,doc)
        require(ident not in lengths or lengths[ident]==row['doc_tokens'],'Inconsistent document length')
        lengths[ident]=row['doc_tokens'];by[d,q].append(row)
        if ties:
            require(type(row.get('tie_key')) is int and row['tie_key']>=0,'Missing integer tie_key')
            tk=row['tie_key'];require(ident not in doc_ties or doc_ties[ident]==tk,'Inconsistent tie key')
            require((d,tk) not in used_ties or used_ties[d,tk]==ident,'Duplicate tie key')
            used_ties[d,tk]=ident;doc_ties[ident]=tk
    require(set(by)==allowed,'Missing/extra query in candidate export')
    for k,v in by.items():
        v.sort(key=lambda x:x['rank'])
        require([r['rank'] for r in v]==list(range(1,depth+1)),'Missing/noncontiguous candidate ranks')
        require(len({r['doc_id'] for r in v})==depth,'Duplicate candidate document')
    return by

def checked_manifest(path,rows,split,source):
    m=load(path)
    require(m['schema']=='retrieval-prior-input-v1' and m['split']==split and m['source']==source,'Wrong candidate source or split')
    require(isinstance(m.get('model_fingerprint'),str) and len(m['model_fingerprint'])==64,'Missing model fingerprint')
    require(m['length_definition']==LENGTH,'Wrong length definition')
    require(sha(rows)==m['candidate_sha256'],'Candidate hash mismatch')
    require(m['domain_groups']=={d:int(d not in LONG_GROUP) for d in DOMAINS},'Wrong domain groups')
    return m

def fit(candidates,labels,manifest,output):
    output=Path(output);require(not output.exists(),'Prior output already exists')
    started=time.perf_counter();m=checked_manifest(manifest,candidates,'fit','first')
    allowed=roster(m,'fit')
    require(sha(labels)==m['labels_sha256'],'Fit label hash mismatch')
    by=validate_candidates(records(candidates),allowed,30)
    gold={}
    for row in records(labels):
        require(set(row)=={'domain','topic','doc_id','rel'},'Unexpected fit label fields')
        d,q,doc=key(row);require((d,q) in allowed,'Label outside fit whitelist')
        require(type(row.get('rel')) is int and row['rel']>=0,'Invalid relevance')
        k=(d,q,doc);require(k not in gold or gold[k]==row['rel'],'Conflicting labels');gold[k]=row['rel']
    cells={f'{a}-{b}':{'P':0,'U':0} for a in range(2) for b in range(4)}
    for (d,q),rows in by.items():
        for r in rows:
            cells[group(d,r['doc_tokens'])]['P' if gold.get((d,q,r['doc_id']),0)>0 else 'U']+=1
    for cell in cells.values():
        cell.update(total=cell['P']+cell['U'],O=(cell['P']+1)/(cell['U']+1),empty=cell['P']+cell['U']==0)
    result={'schema':'retrieval-prior-v1','model_fingerprint':m['model_fingerprint'],
        'model':m['model'],'length_definition':LENGTH,'domain_groups':m['domain_groups'],
        'cells':cells,'fit_queries':len(by),'fit_pairs':sum(len(v) for v in by.values()),
        'partitions_sha256':hashlib.sha256(json.dumps(m['partitions'],sort_keys=True).encode()).hexdigest(),
        'inputs':{'manifest_sha256':sha(manifest),'candidates_sha256':sha(candidates),'labels_sha256':sha(labels)},
        'seconds':time.perf_counter()-started}
    write(output,result);return result

def apply_rows(prior,rows,source,model_fingerprint):
    require(source in SOURCES,'Explicit maxp/calibrated source required')
    require(prior['schema']=='retrieval-prior-v1' and prior['model_fingerprint']==model_fingerprint,'Model fingerprint mismatch')
    require(prior['length_definition']==LENGTH,'Wrong prior length definition')
    require(set(prior['cells'])=={f'{a}-{b}' for a in range(2) for b in range(4)},'Invalid prior cells')
    require(prior['domain_groups']=={d:int(d not in LONG_GROUP) for d in DOMAINS},'Prior domain mapping changed')
    for cell in prior['cells'].values():
        require(type(cell.get('P')) is int and type(cell.get('U')) is int and min(cell['P'],cell['U'])>=0,'Invalid prior counts')
        require(cell.get('total')==cell['P']+cell['U'] and cell.get('O')==(cell['P']+1)/(cell['U']+1),'Prior smoothing/count mismatch')
    out=[]
    for row in rows:
        odds=prior['cells'][group(row['domain'],row['doc_tokens'])]['O']
        require(type(odds) in (int,float) and math.isfinite(odds) and odds>0,'Invalid prior odds')
        out.append({**row,'input_rank':row['rank'],'prior':odds,'fusion_score':odds/(row['rank']**2)})
    head=sorted(out[:30],key=lambda x:(-x['fusion_score'],x['tie_key']))
    combined=head+out[30:]
    for i,r in enumerate(combined,1):r['rank']=i
    require([r['doc_id'] for r in combined[30:]]==[r['doc_id'] for r in rows[30:]],'Tail changed')
    require({r['doc_id'] for r in combined}=={r['doc_id'] for r in rows},'Candidate set changed')
    return combined

def apply(prior_file,candidates,manifest,output,source):
    output=Path(output);require(not output.exists(),'Application output already exists')
    started=time.perf_counter();m=load(manifest);split=m['split']
    require(split in ('valid','dev'),'Prior application requires valid/dev')
    m=checked_manifest(manifest,candidates,split,source);allowed=roster(m,split)
    prior=load(prior_file)
    require(sha(prior_file)==m['prior_sha256'],'Frozen prior hash mismatch')
    require(prior['partitions_sha256']==hashlib.sha256(json.dumps(m['partitions'],sort_keys=True).encode()).hexdigest(),'Prior partition mismatch')
    by=validate_candidates(records(candidates),allowed,100,ties=True)
    output.mkdir(parents=True);streams={};diagnostics=[]
    try:
        for (d,q),rows in sorted(by.items()):
            ranked=apply_rows(prior,rows,source,m['model_fingerprint'])
            if d not in streams:streams[d]=(output/(d+'.trec.partial')).open('w',encoding='utf-8',newline='\n')
            for r in ranked:
                streams[d].write(f'{q} Q0 {r["doc_id"]} {r["rank"]} {101-r["rank"]} prior\n')
                diagnostics.append(r)
    finally:
        for f in streams.values():f.close()
    for d in streams:(output/(d+'.trec.partial')).replace(output/(d+'.trec'))
    path=output/'diagnostics.jsonl'
    with path.open('w',encoding='utf-8',newline='\n') as f:
        for r in diagnostics:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    write(output/'complete.json',{'schema':'prior-application-v1','source':source,'split':split,
        'model_fingerprint':m['model_fingerprint'],'prior_sha256':sha(prior_file),
        'candidate_sha256':sha(candidates),'queries':len(by),'seconds':time.perf_counter()-started,
        'files':{p.name:sha(p) for p in output.glob('*.trec')}})

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('fit');f.add_argument('--labels',required=True)
    a=sub.add_parser('apply');a.add_argument('--prior',required=True);a.add_argument('--source',choices=SOURCES,required=True)
    for cmd in (f,a):
        for n in ('candidates','manifest','output'):cmd.add_argument('--'+n,required=True)
    args=p.parse_args()
    if args.command=='fit':fit(args.candidates,args.labels,args.manifest,args.output)
    else:apply(args.prior,args.candidates,args.manifest,args.output,args.source)

if __name__=='__main__':main()
