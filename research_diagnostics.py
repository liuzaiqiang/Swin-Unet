"""Read-only research diagnostics on already produced segmentation masks."""
import csv
import hashlib
import json
import logging
import math
import os
import re
import struct
import zlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure, label

KEYS=("tp","tn","fp","fn")

def ratio(a,b):
    return float(a/b) if b else None

def matrix_for(p,g,n):
    p,g=np.asarray(p),np.asarray(g)
    if p.shape!=g.shape or p.ndim not in (2,3) or not p.size:
        raise ValueError("unaligned or empty evaluation grid")
    if any(a.dtype.kind not in "biuf" or (a.dtype.kind=="f" and (not np.isfinite(a).all() or not np.equal(a,np.floor(a)).all())) for a in (p,g)):
        raise ValueError("noninteger or nonfinite labels")
    if min(p.min(),g.min())<0 or max(p.max(),g.max())>=n:
        raise ValueError("invalid label ID")
    return np.bincount(g.astype(np.int64).ravel()*n+p.astype(np.int64).ravel(),minlength=n*n).reshape(n,n)

def case_matrices(p,g,n):
    if np.shape(p)!=np.shape(g):raise ValueError('unaligned evaluation grid')
    if np.ndim(p)==3:
        slices=np.stack([matrix_for(a,b,n) for a,b in zip(p,g)])
        return slices.sum(0),slices
    return matrix_for(p,g,n),None

def counts_from_matrix(m,k):
    tp=int(m[k,k]);fp=int(m[:,k].sum())-tp;fn=int(m[k,:].sum())-tp
    return tp,int(m.sum())-tp-fp-fn,fp,fn

def region_fields(counts):
    tp,tn,fp,fn=map(int,counts)
    gt,pr=tp+fn,tp+fp
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,precision=ratio(tp,pr),recall=ratio(tp,gt),
                dice_unified=ratio(2*tp,gt+pr),iou_unified=ratio(tp,tp+fp+fn),
                gt_count=gt,pred_count=pr,foreground_ratio=ratio(gt,tp+tn+fp+fn),
                relative_volume_error=ratio(pr-gt,gt),absolute_relative_volume_error=ratio(abs(pr-gt),gt),volume_error_count=pr-gt,
                fp_ratio_to_gt=ratio(fp,gt),fn_ratio_to_gt=ratio(fn,gt),specificity=ratio(tn,tn+fp),fpr=ratio(fp,tn+fp),fnr=ratio(fn,gt),
                empty_status="both" if not(gt or pr) else "gt" if not gt else "pred" if not pr else "none")

def crop_pair(p,g):
    roi=[]
    for axis in range(p.ndim):
        other=tuple(i for i in range(p.ndim) if i!=axis)
        occupied=np.flatnonzero(p.any(axis=other)|g.any(axis=other))
        if not len(occupied):return p,g
        roi.append(slice(int(occupied[0]),int(occupied[-1])+1))
    return p[tuple(roi)],g[tuple(roi)]

def surface_stats(a,b,far_fp,hd95=None):
    r=dict(nsd_tolerance_grid=2.,far_fp_threshold_grid=3.,far_fp_count=far_fp,
           hd95_grid=float(np.percentile(np.concatenate([a,b]),95)) if hd95 is None else float(hd95),
           nsd_boundary_voxel=ratio(np.count_nonzero(a<=2)+np.count_nonzero(b<=2),a.size+b.size))
    for prefix,v in (("pred_to_gt",a),("gt_to_pred",b)):
        r[prefix+"_n"]=int(v.size)
        r[prefix+"_mean"]=float(v.mean())
        for q,value in zip((50,95,99),np.percentile(v,[50,95,99])):
            r[prefix+"_p"+str(q)]=float(value)
        r[prefix+"_max"]=float(v.max())
    return r

def surface_bundle(p,g,spacing=None):
    """Use only where existing surface computation cannot supply distances."""
    p,g=crop_pair(np.asarray(p,bool),np.asarray(g,bool))
    if not p.any() or not g.any():return None
    st=generate_binary_structure(p.ndim,1)
    ps=p^binary_erosion(p,structure=st,border_value=0)
    gs=g^binary_erosion(g,structure=st,border_value=0)
    dt=distance_transform_edt(~gs,sampling=spacing);a=dt[ps]
    far=int(np.count_nonzero((dt>3)&p&~g));del dt
    b=distance_transform_edt(~ps,sampling=spacing)[gs]
    return a,b,surface_stats(a,b,far)

def geometry_fields(p,g):
    p,g=crop_pair(np.asarray(p,bool),np.asarray(g,bool))
    st=generate_binary_structure(p.ndim,1);r={}
    for name in ("gt","pred","fp","fn"):
        mask=g if name=="gt" else p if name=="pred" else (p&~g) if name=="fp" else (g&~p)
        if mask.any():
            lab,n=label(mask,structure=st)
            sizes=np.bincount(lab[mask])[1:]
            r[name+"_components"]=int(n)
            r[name+"_largest_component_ratio"]=ratio(int(sizes.max()),int(sizes.sum()))
            del lab,sizes
        else:
            r[name+"_components"]=0;r[name+"_largest_component_ratio"]=None
        if name in ("gt","pred"):
            faces=sum(int(np.count_nonzero(np.diff(mask,axis=a)))+
                      int(np.count_nonzero(np.take(mask,0,axis=a)))+
                      int(np.count_nonzero(np.take(mask,-1,axis=a))) for a in range(mask.ndim))
            size=int(np.count_nonzero(mask))
            r[name+"_boundary_grid_faces"]=faces
            r[name+"_compactness_grid"]=ratio(4*math.pi*size,faces**2) if mask.ndim==2 else ratio(36*math.pi*size**2,faces**3)
    return r

class Confidence:
    """Streaming confidence of the actual predicted class, not a second forward."""
    def __init__(self,n):
        self.n=n
        self.sums=np.zeros((n,3),np.float64)
        self.counts=np.zeros((n,3),np.int64)
        self.high=np.zeros((n,3),np.int64)
    def add(self,p,g,c):
        p,g,c=np.asarray(p),np.asarray(g),np.asarray(c)
        if p.shape!=g.shape or p.shape!=c.shape or not np.isfinite(c).all() or c.min()<0 or c.max()>1:
            raise ValueError("invalid confidence grid")
        for k in range(1,self.n):
            for i,mask in enumerate(((p==k)&(g==k),(p==k)&(g!=k),(p!=k)&(g==k))):
                v=c[mask]
                self.sums[k,i]+=v.sum(dtype=np.float64);self.counts[k,i]+=v.size
                self.high[k,i]+=np.count_nonzero(v>=.9)
    def fields(self,k):
        r={"confidence_threshold":.9}
        for i,key in enumerate(("tp","fp","fn")):
            r["confidence_"+key+"_mean"]=ratio(self.sums[k,i],self.counts[k,i])
            r["high_confidence_"+key+"_count"]=int(self.high[k,i])
            r["high_confidence_"+key+"_fraction"]=ratio(self.high[k,i],self.counts[k,i])
        return r

def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def write_json(path,v):
    Path(path).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")

def finite(v):
    try:
        v=float(v);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def distribution(values):
    v=[x for x in map(finite,values) if x is not None]
    if not v:return dict(n=0,mean=None,std=None,min=None,p25=None,median=None,p75=None,max=None)
    return dict(n=len(v),mean=float(np.mean(v)),std=float(np.std(v)),min=min(v),
                p25=float(np.percentile(v,25)),median=float(np.median(v)),p75=float(np.percentile(v,75)),max=max(v))

def _png(path,fp,fn,tp):
    rgb=np.zeros(fp.shape+(3,),np.uint8)
    rgb[tp]=(42,165,109);rgb[fp]=(255,164,35);rgb[fn]=(224,51,64)
    def chunk(k,d):return struct.pack(">I",len(d))+k+d+struct.pack(">I",zlib.crc32(k+d)&0xffffffff)
    raw=b"".join(b"\x00"+row.tobytes() for row in rgb)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",rgb.shape[1],rgb.shape[0],8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))

class Report:
    def __init__(self,out,dataset,names,spacing=None):
        self.path=Path(out)/"research_diagnostics"
        self.path.mkdir(parents=True,exist_ok=False);(self.path/"error_maps").mkdir()
        self.dataset=str(dataset);self.names=list(names);self.n=len(self.names)
        self.spacing='unit_grid' if spacing is None or all(float(x)==1. for x in spacing) else 'x'.join(str(float(x)) for x in spacing)
        self.rows=[];self.matrix=np.zeros((self.n,self.n),np.int64);self.case_matrices=[]
        self.baseline=os.environ.get("RESEARCH_BASELINE_CSV","").strip()
        if self.baseline and not Path(self.baseline).is_file():raise FileNotFoundError(self.baseline)
        write_json(self.path/"policy.json",dict(dataset=self.dataset,labels=self.names,
            matrix="GT rows, prediction columns",distance_unit="voxel_grid" if self.spacing=="unit_grid" else "configured_weighted_grid",spacing=self.spacing,
            nsd="equal boundary voxel counts, tolerance 2 grid units; not surfel-area weighted",
            far_fp="outside GT, distance to GT surface >3 grid units; undefined when GT absent",
            connectivity="4-neighbor 2D, 6-neighbor 3D",compactness="grid-face perimeter/surface proxy",
            size_groups="fixed GT fraction cutoffs 0.001,0.01,0.05; not test-fitted quantiles",
            confidence="probability of actual predicted class, nearest resize if needed, >=0.9; missing if unavailable",
            empty="undefined ratios and surface metrics null",std="population standard deviation",
            error_maps="worst nonempty slice per organ; TP green FP orange FN red TN black",
            baseline_csv=self.baseline or None))
    def add_case(self,case,pred,gt,original_rows,matrices=None,confidence=None):
        p,g=np.asarray(pred),np.asarray(gt)
        m,slices=matrices if matrices is not None else case_matrices(p,g,self.n)
        self.matrix+=m;self.case_matrices.append(dict(case=str(case),matrix=m.tolist()))
        digest=hashlib.sha256()
        for plane in (g if g.ndim==3 else (g,)):
            digest.update(np.ascontiguousarray(plane,dtype=np.uint8))
        gh=digest.hexdigest()
        row_start=len(self.rows)
        sr=[]
        for k in range(1,self.n):
            base=original_rows[k-1]
            row=dict(dataset=self.dataset,case=str(case),class_id=k,organ=self.names[k],
                     shape="x".join(map(str,g.shape)),gt_sha256=gh,spacing=self.spacing,
                     count_unit="voxel" if g.ndim==3 else "pixel",
                     dice_author=finite(base.get("dice")),hd95_author=finite(base.get("hd95")))
            row.update(region_fields(counts_from_matrix(m,k)))
            row.update(geometry_fields(p==k,g==k));row.update(base.get("surface_diagnostics") or {})
            if confidence is not None:row.update(confidence.fields(k))
            row["confidence_available"]=confidence is not None
            row["surface_available"]="nsd_boundary_voxel" in row
            f=row["foreground_ratio"]
            row["size_group"]="absent" if row["gt_count"]==0 else "tiny" if f<.001 else "small" if f<.01 else "medium" if f<.05 else "large"
            z=None;best=None
            if slices is not None:
                for i,sm in enumerate(slices):
                    d=region_fields(counts_from_matrix(sm,k))
                    sr.append(dict(dataset=self.dataset,case=str(case),slice_index=i,class_id=k,organ=self.names[k],**d))
                    score=d["dice_unified"]
                    if score is not None and (best is None or score<best):best,z=score,i
            pp,gg=(p[z],g[z]) if z is not None else (p,g)
            if pp.ndim==2:
                safe=re.sub(r"[^A-Za-z0-9_.-]","_",str(case))[:80]+"_"+hashlib.sha256(str(case).encode()).hexdigest()[:10]
                file="{}_class{}_slice{}.png".format(safe,k,z if z is not None else 0)
                _png(self.path/"error_maps"/file,(pp==k)&(gg!=k),(pp!=k)&(gg==k),(pp==k)&(gg==k))
                row["error_map"]="error_maps/"+file;row["error_map_slice"]=z
            self.rows.append(row)
        if sr:
            with (self.path/"per_slice_organ.csv").open("a",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(sr[0]))
                if f.tell()==0:w.writeheader()
                w.writerows(sr)
        with (self.path/"case_records.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(case=str(case),matrix=m.tolist(),rows=self.rows[row_start:]),ensure_ascii=False,allow_nan=False)+"\n")
    def finish(self):
        write_csv(self.path/"per_case_organ.csv",self.rows)
        write_json(self.path/"per_case_confusion.json",self.case_matrices)
        for filename,norm in (("confusion_matrix_raw.csv",False),("confusion_matrix_normalized.csv",True)):
            write_csv(self.path/filename,[dict(gt=self.names[i],**{self.names[j]:ratio(int(v),int(row.sum())) if norm else int(v) for j,v in enumerate(row)}) for i,row in enumerate(self.matrix)])
        groups=[]
        for k in range(1,self.n):
            for size in ("all","absent","tiny","small","medium","large"):
                r=[x for x in self.rows if x["class_id"]==k and (size=="all" or x["size_group"]==size)]
                if not r:continue
                item=dict(organ=self.names[k],size_group=size,n=len(r))
                for key in ("dice_author","dice_unified","hd95_author","hd95_grid","nsd_boundary_voxel","precision","recall","relative_volume_error","far_fp_count"):
                    item.update({key+"_"+name:v for name,v in distribution([x.get(key) for x in r]).items()})
                item.update({key:sum(x[key] for x in r) for key in KEYS});groups.append(item)
        write_csv(self.path/"organ_size_distributions.csv",groups)
        for key,rev in (("dice_unified",False),("hd95_grid",True),("fp",True),("fn",True),("far_fp_count",True),("high_confidence_fp_count",True),("high_confidence_fn_count",True)):
            ranked=sorted((x for x in self.rows if finite(x.get(key)) is not None),key=lambda x:float(x[key]),reverse=rev)
            write_csv(self.path/("rank_"+key+".csv"),ranked)
        paired=pair_reports(self.rows,self.baseline,self.path) if self.baseline else []
        write_json(self.path/"summary.json",dict(dataset=self.dataset,records=len(self.rows),case_count=len(self.case_matrices),
                   confidence_records=sum(x["confidence_available"] for x in self.rows),surface_records=sum(x["surface_available"] for x in self.rows),
                   pair_status="matched" if paired else "no_matches" if self.baseline else "baseline_not_provided",paired_count=len(paired),groups=groups))
        lines=["========== RESEARCH DIAGNOSTICS (grid spacing={}, ratios 0..1) ==========".format(self.spacing)]
        for row in self.rows:
            lines.append("DIAG_CASE_ORGAN "+" ".join("{}={}".format(k,v) for k,v in row.items() if k not in ("gt_sha256","dataset","shape")))
        for row in groups:
            if row["size_group"]=="all":lines.append("DIAG_ORGAN "+" ".join("{}={}".format(k,v) for k,v in row.items()))
        lines.append("DIAG_CONFUSION GT rows, prediction columns: "+",".join(self.names))
        for name,row in zip(self.names,self.matrix):
            lines.append("DIAG_CONFUSION "+name+" "+",".join(str(int(v)) for v in row))
        lines.append("DIAG_OUTPUT {} paired_count={}".format(self.path,len(paired)))
        (self.path/"diagnostics.log").write_text("\n".join(lines)+"\n",encoding="utf-8")
        logger=logging.getLogger(__name__)
        if logger.isEnabledFor(logging.INFO):logger.info("\n%s","\n".join(lines))
        else:print("\n".join(lines),flush=True)

def append_epoch(out,epoch,names,values,scope="validation"):
    row=dict(epoch=int(epoch),scope=scope,**{str(n):finite(v) for n,v in zip(names,values)})
    path=Path(out)/"epoch_organ_dice.csv"
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:w.writeheader()
        w.writerow(row)
    logging.info("EPOCH_ORGAN_DICE %s",row)

def pooled_author_metrics(p,g,counts,spacing=None):
    """Equivalent MedPy 0.5.2 nonempty DC/JC/HD95/pooled ASSD; keep legacy empties."""
    tp,tn,fp,fn=counts
    if tp+fp and tp+fn:
        a,b,extra=surface_bundle(p,g,spacing=spacing)
        return (2.*tp/(2*tp+fp+fn),extra["hd95_grid"],tp/(tp+fp+fn),float(np.concatenate([a,b]).mean())),extra
    return ((1,0,1,0) if tp+fp and not tp+fn else (0,0,0,0)),{}

def read_report(path):
    with Path(path).open(newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        required={"dataset","case","class_id","organ","shape","gt_sha256","dice_unified"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Not a research per_case_organ.csv: "+str(path))
        rows=list(reader)
    keys=[(r["dataset"],r["case"],str(r["class_id"])) for r in rows]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate dataset/case/class in "+str(path))
    return rows

def pair_reports(current,baseline_path,out):
    baseline={(r["dataset"],r["case"],str(r["class_id"])):r for r in read_report(baseline_path)}
    paired=[]
    unmatched=0
    for row in current:
        old=baseline.get((row["dataset"],row["case"],str(row["class_id"])))
        if old is None or any(old.get(k)!=row[k] for k in ("gt_sha256","shape","organ")):
            unmatched+=1
            continue
        item={k:row[k] for k in ("dataset","case","class_id","organ","gt_sha256")}
        spacing_match=old.get("spacing","unit_grid")==row.get("spacing","unit_grid")
        item["spacing_match"]=spacing_match
        for k in ("dice_unified","hd95_grid","fp","fn","precision","recall"):
            a,b=finite(old.get(k)),finite(row.get(k))
            item["baseline_"+k]=a;item["current_"+k]=b
            item["delta_"+k]=b-a if (k!="hd95_grid" or spacing_match) and a is not None and b is not None else None
        paired.append(item)
    out=Path(out)
    write_csv(out/"paired_comparison.csv",paired)
    for key,reverse in (("dice_unified",False),("hd95_grid",True),("fp",True),("fn",True)):
        ranked=sorted([r for r in paired if r["delta_"+key] is not None],key=lambda r:r["delta_"+key],reverse=reverse)
        filename="rank_regression_dice.csv" if key=="dice_unified" else "rank_regression_"+key+".csv"
        write_csv(out/filename,ranked)
    summary=dict(paired_count=len(paired),unmatched_current_count=unmatched,baseline_count=len(baseline),
                 spacing_mismatch_count=sum(not r["spacing_match"] for r in paired))
    for k in ("dice_unified","hd95_grid","fp","fn","precision","recall"):
        summary["delta_"+k]=distribution([r["delta_"+k] for r in paired])
    write_json(out/"comparison_summary.json",summary)
    return paired

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Compare saved case-organ reports without model inference")
    parser.add_argument("--baseline",required=True)
    parser.add_argument("--current",required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    current=read_report(args.current)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    paired=pair_reports(current,args.baseline,out)
    print("PAIRED",len(paired),"of",len(current),"output",out)
