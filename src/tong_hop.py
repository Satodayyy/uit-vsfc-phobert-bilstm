"""Tạo bảng, ma trận, khoảng tin cậy và hình từ các dự đoán test đã lưu."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from .du_lieu import ROOT, NHAN, doc, ghi
from .chi_so import diem

def f1_ma_tran(cm):
    diag=np.diagonal(cm,axis1=-2,axis2=-1)*2.
    den=cm.sum(axis=-1)+cm.sum(axis=-2)
    return np.divide(diag,den,out=np.zeros_like(diag),where=den>0).mean(axis=-1)

def bootstrap(y,preds,lap=1000,seed=2026):
    rng=np.random.default_rng(seed)
    phien={k:[] for k in preds}
    for start in range(0,lap,25):
        b=min(25,lap-start)
        ix=rng.integers(0,len(y),size=(b,len(y)),dtype=np.int32)
        off=np.arange(b)[:,None]*9
        for k,p in preds.items():
            code=(3*y[ix]+p[ix]+off).ravel()
            cms=np.bincount(code,minlength=b*9).reshape(b,3,3)
            phien[k].extend(f1_ma_tran(cms))
    return {k:np.array(v) for k,v in phien.items()}

def tong_hop(dest,protocol,lengths):
    dest=Path(dest)
    cases=doc(protocol)["cases"]
    preds={}; rows=[]; cm={}; y=None
    def bang(ds,ten):pd.DataFrame(ds).to_csv(dest/ten,index=False)
    for k,c in cases.items():
        fr=pd.read_csv(dest/"du_doan"/f"{k}.csv")
        if not np.array_equal(fr.id_dong,np.arange(3166)):raise ValueError(k+" thiếu hoặc sai thứ tự ID.")
        if y is None:y=fr.nhan_that.to_numpy()
        if not np.array_equal(fr.nhan_that,y):raise ValueError(k+" khác nhãn tham chiếu.")
        p=preds[k]=fr.du_doan.to_numpy()
        cm[k]=np.bincount(3*y+p,minlength=9).reshape(3,3)
        log=doc(dest/"nhat_ky"/f"{k}.json")
        r=log["huan_luyen"]
        rows.append(dict(ma=k,nhom=c["nhom"],ten=c["ten"],pham_vi=c["pham_vi"],seed=c["seed"],
                         n_train=r["so_cau_train"],n_val=r["so_cau_validation"],n_test=len(y),
                         val_macro_f1=r["validation"],**diem(y,p),tham_so=r["tham_so"],tham_so_hoc=r["tham_so_hoc"],
                         epoch_chon=r["best_epoch"],giay_hoc=r["giay"],ms_moi_cau=1000*log["giay_suy_luan"]/len(y)))
    bang(rows,"tat_ca.csv")
    df=pd.DataFrame(rows).set_index("ma")
    ghi(dest/"ma_tran_nham_lan.json",{k:v.tolist() for k,v in cm.items()})
    e1=[]
    for fam in ("lr","bi","att","pho"):
        ids=[k for k in df.index if k.startswith(fam+"_") and k.split("_")[-1] in ["42","43","44"]]
        col=df.loc[ids,"macro_f1"]
        e1.append(dict(mo_hinh=fam,seed=",".join(x.split("_")[1] for x in ids),n_seed=len(ids),
                       macro_f1_trung_binh=col.mean(),sd_mau=col.std(ddof=1) if len(col)>1 else None))
    bang(e1,"E1_nhieu_seed.csv")
    ds=[]
    for p in (10,25,50,100):
        for fam in ("bi","pho"):
            key=f"e4_{fam}_{p}" if p!=100 else f"{fam}_42"
            ds.append(dict(ty_le=p,ho=fam,ma=key,n_train=df.loc[key,"n_train"],macro_f1=df.loc[key,"macro_f1"]))
    bang(ds,"E4_ty_le_train.csv")
    boot=bootstrap(y,preds); scoring=df.macro_f1.to_dict(); pairs=[]
    def contrast(nom,trong_so):
        delta=sum(w*scoring[k] for k,w in trong_so.items())
        draws=sum(w*boot[k] for k,w in trong_so.items())
        a,b=np.percentile(draws,[2.5,97.5])
        pairs.append(dict(so_sanh=nom,delta=delta,can_duoi=a,can_tren=b))
    for pct in [10,25,50,100]:
        a=(f"e4_pho_{pct}" if pct<100 else "pho_42")
        b=(f"e4_bi_{pct}" if pct<100 else "bi_42")
        contrast(f"E4_khoang_cach_{pct}",{a:1,b:-1})
        if pct<100:contrast(f"E4_tang_khoang_cach_{pct}",{a:1,b:-1,"pho_42":-1,"bi_42":1})
    contrast("E2_tach_bi",{"it_bi_100":1,"e2_bi_am":-1})
    contrast("E2_tach_pho",{"it_pho_100":1,"e2_pho_am":-1})
    contrast("E2_tuong_tac",{"it_pho_100":1,"e2_pho_am":-1,"it_bi_100":-1,"e2_bi_am":1})
    for k in ["e2_bo_attention","e2_bo_fasttext","e2_bo_tach_tu"]:contrast("att_tru_"+k,{"att_42":1,k:-1})
    for k in ["e3_4_tang","e3_chi_head","e3_khong_trong_so"]:contrast("full_tru_"+k,{"it_pho_100":1,k:-1})
    bang(pairs,"bootstrap.csv")
    sizes=pd.read_csv(lengths)
    if sizes.id_dong.tolist()!=list(range(3166)): raise ValueError("ID độ dài khác test.")
    lens=sizes.do_dai.to_numpy()
    ds=[]
    for k in ["bi_42","pho_42"]:
        for label,mask in [("1–10",lens<=10),("11–20",(lens>10)&(lens<=20)),("21+",lens>20)]:
            ds.append(dict(ma=k,do_dai=label,n=int(mask.sum()),so_sai=int((y[mask]!=preds[k][mask]).sum()),
                           **diem(y[mask],preds[k][mask])))
    bang(ds,"E5_do_dai.csv")
    make_figs(dest,df,cm)
    return df

def make_figs(dest,df,cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    path=dest/"hinh";path.mkdir(exist_ok=True)
    xanh="#12675D";cam="#AF5026";mui="#20363B"
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":mui,"text.color":mui,"axes.edgecolor":"#bbcac5","savefig.facecolor":"white"})
    fig,axes=plt.subplots(1,2,figsize=(9,3.45),layout="constrained")
    col=LinearSegmentedColormap.from_list("ngoc",["#eff6f3","#78b5a7","#10564e"])
    for ax,k,title in zip(axes,["bi_42","pho_42"],["BiLSTM","PhoBERT"]):
        m=cm[k];freq=m/m.sum(1)[:,None]
        ax.imshow(freq,vmin=0,vmax=1,cmap=col)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f"{m[i,j]:,}".replace(",","."),ha="center",va="center",color="white" if freq[i,j]>.65 else mui,size=12,weight="bold")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=["Tiêu cực","Trung tính","Tích cực"],yticklabels=["Tiêu cực","Trung tính","Tích cực"],xlabel="Nhãn dự đoán",ylabel="Nhãn thật",title=title)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(path/"nham_lan.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.55),layout="constrained")
    for f,color,title,marker in [("bi",cam,"BiLSTM","o"),("pho",xanh,"PhoBERT","s")]:
        xx=[10,25,50,100]; yy=[df.loc[f"e4_{f}_{i}" if i<100 else f"{f}_42","macro_f1"] for i in xx]
        ax.plot(xx,yy,marker=marker,linewidth=2.3,color=color,label=title)
        for x,y in zip(xx,yy):ax.annotate(f"{y:.3f}",(x,y),xytext=(0,8 if f=="pho" else -15),textcoords="offset points",ha="center",color=color,size=9)
    vals=df.loc[[f"{x}_42" for x in ["bi","pho"]]+[f"e4_{x}_{i}" for x in ["bi","pho"] for i in [10,25,50]],"macro_f1"]
    ax.set(xticks=[10,25,50,100],xticklabels=["10%","25%","50%","100%"],xlabel="Tỷ lệ của 11.346 câu train",ylabel="Macro-F1 trên test",ylim=(max(0,vals.min()-.075),min(1,vals.max()+.065)),xlim=(3,108))
    ax.legend(frameon=False,ncol=2,loc="lower right");ax.grid(axis="y",alpha=.18)
    fig.savefig(path/"luong_nhan.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(8.8,5.0),layout="constrained")
    for j,(k,title) in enumerate([("bi_42","BiLSTM"),("pho_42","PhoBERT")]):
        h=pd.DataFrame(doc(dest/"nhat_ky"/f"{k}.json")["huan_luyen"]["history"])
        for i,(col,yl) in enumerate([("loss","Cross-entropy"),("f1","Macro-F1")]):
            ax=axes[i,j]
            for split,lab,color,marker in [("train","Train",cam,"o"),("val","Validation",xanh,"s")]:
                ax.plot(h.epoch,h[split+"_"+col],marker=marker,ms=3,linewidth=1.6,label=lab,color=color)
            if i==0:ax.set_title(title);ax.legend(frameon=False,fontsize=8)
            if j==0:ax.set_ylabel(yl)
            if i==1:ax.set_xlabel("Epoch")
            ax.set_xticks(list(h.epoch) if len(h)<=5 else list(h.epoch)[::2]);ax.grid(axis="y",alpha=.18)
    fig.savefig(path/"qua_trinh_hoc.png",dpi=165);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ket-qua",type=Path,required=True)
    args=p.parse_args()
    tong_hop(args.ket_qua,ROOT/"configs/giao_thuc.json",ROOT/"ket_qua/do_dai_test.csv")
