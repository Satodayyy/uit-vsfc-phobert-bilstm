"""Gọi API Gradio cục bộ, lưu phân bố đầu ra và vẽ đúng xác suất nhận được."""
from pathlib import Path
import sys
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("NO_PROXY","localhost,127.0.0.1")
os.environ.setdefault("no_proxy","localhost,127.0.0.1")
os.environ["GRADIO_ANALYTICS_ENABLED"]="False"
from demo import ung_dung, mo_mo_hinh
from src.hoc_sau import xac_suat
from gradio_client import Client
from src.du_lieu import NHAN

CAU="Thầy giải thích rõ, nhưng phần thực hành hơi ngắn."

def hinh(cau,du_doan,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig=plt.figure(figsize=(10.8,4.5),layout="constrained",facecolor="white")
    grid=fig.add_gridspec(2,2,height_ratios=[.32,1],wspace=.16)
    top=fig.add_subplot(grid[0,:]);top.axis("off")
    top.text(0,.86,"PHẢN HỒI ĐƯA VÀO DEMO",fontsize=10,weight="bold",color="#17675e",transform=top.transAxes)
    top.text(0,.28,"“"+cau+"”",fontsize=15,weight="medium",color="#16363d",transform=top.transAxes)
    for j,m in enumerate(["BiLSTM","PhoBERT"]):
        ax=fig.add_subplot(grid[1,j]);v=[du_doan[m][l]*100 for l in NHAN]
        colors=["#a7beb7"]*3;colors[int(np.argmax(v))]="#12675d" if j==1 else "#a9502c"
        bars=ax.barh([2,1,0],v,height=.48,color=colors)
        for rect,p in zip(bars,v):
            ax.text(min(p+2.5,99),rect.get_y()+rect.get_height()/2,f"{p:.1f}%".replace(".",","),va="center",size=11)
        ax.set(yticks=[2,1,0],yticklabels=["Tiêu cực","Trung tính","Tích cực"],xlim=(0,116),ylim=(-.6,2.6))
        ax.set_title(m,loc="left",fontweight="bold",color="#16363d",pad=9)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"]);ax.tick_params(axis="both",length=0)
        ax.set_axisbelow(True);ax.grid(axis="x",alpha=.14)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.savefig(path,dpi=155,bbox_inches="tight");plt.close(fig)

def do_tre(out):
    """Độ trễ riêng từng câu, gồm chuẩn hóa, tách từ, mã hóa và forward."""
    import csv
    import time
    import numpy as np
    import torch
    sentences=[CAU,"Em đã nhận được đề cương môn học.","Bài giảng rất dễ hiểu.",
               "Phòng máy thường gặp lỗi nên lớp mất nhiều thời gian chờ.",
               "Môn học có hai buổi thực hành mỗi tuần."]
    rows=[]
    for name,(model,info) in zip(["BiLSTM","PhoBERT"],mo_mo_hinh()):
        for phrase in sentences:xac_suat(model,info,phrase)
        for lap in range(1,6):
            for i,phrase in enumerate(sentences):
                start=time.perf_counter()
                xac_suat(model,info,phrase)
                rows.append((name,lap,i+1,1000*(time.perf_counter()-start)))
    with (out/"do_tre.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(["mo_hinh","lap","cau","ms"]);writer.writerows(rows)
    return {"so_luong_luong_cpu":torch.get_num_threads(),"cau_tu_viet":sentences,
            "cach_do":"Làm nóng một vòng, năm vòng đo. Bao gồm tiền xử lý và suy luận từng câu; loại thời gian tải mô hình và HTTP.",
            "ms":{name:{"p50":float(np.median([v[3] for v in rows if v[0]==name])),
                        "p95":float(np.percentile([v[3] for v in rows if v[0]==name],95))} for name in ["BiLSTM","PhoBERT"]}}

def main():
    out=ROOT/"demo"
    app=ung_dung()
    app.launch(server_name="127.0.0.1",server_port=7869,share=False,prevent_thread_lock=True,quiet=True)
    try:
        client=Client("http://127.0.0.1:7869",verbose=False)
        values=client.predict(CAU,api_name="/chay")
        result={}
        for name,o in zip(["BiLSTM","PhoBERT"],values):
            result[name]={a["label"]:float(a["confidence"]) for a in o["confidences"]}
            assert set(result[name])==set(NHAN) and abs(sum(result[name].values())-1)<.00001
        evidence={"cau":CAU,"du_doan":result,"thoi_diem":datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(timespec="seconds"),
                  "pham_vi":"API Gradio chạy tại localhost, dùng hai checkpoint E1 seed 42.","api":"/chay"}
        evidence["do_tre"]=do_tre(out)
        (out/"du_doan.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding="utf-8")
        hinh(CAU,result,out/"demo.png")
        print(json.dumps(result,ensure_ascii=False),flush=True)
    finally:app.close()

if __name__=="__main__":main()
