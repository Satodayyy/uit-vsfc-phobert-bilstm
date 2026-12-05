"""Chấm một checkpoint đã khóa trên toàn bộ 3.166 ID test, lưu đủ từng dự đoán."""
import time
from pathlib import Path
import pandas as pd
import torch
from .du_lieu import checksum, doc, ghi, luc_nay
from .hoc_sau import ma_hoa_cau, nap_mo_hinh, tao_batch, do_tren_tap, DEVICE
from .pho_toan_bo import predict_seq

def ghi_du_doan(ma, case, checkpoint, test, dest, giao_thuc):
    dst=Path(dest)
    checkpoint=Path(checkpoint)
    if not ma.startswith("lr_"):
        info_co_san=doc(checkpoint/"run.json")
        if (ma=="pho_42" or ma.startswith("e4_pho_")) and len(info_co_san["history"])!=3:
            raise ValueError("Lượt PhoBERT toàn tập cần hoàn thành đủ ba epoch trước khi chấm.")
        if case["pham_vi"]=="mau_341" and info_co_san["so_cau_validation"]!=316:
            raise ValueError("Tập validation không khớp đối chứng đã chốt.")
        if case["pham_vi"]=="toan_tap" and info_co_san["so_cau_validation"]!=1576:
            raise ValueError("Tập validation không khớp giao thức toàn tập.")
    file=checkpoint if ma.startswith("lr_") else checkpoint/"model.pt"
    khoa={"ma":ma, "seed":case["seed"], "sha256_checkpoint":checksum(file),
          "sha256_giao_thuc":checksum(giao_thuc), "chot_truoc_suy_luan":luc_nay()}
    trace=dst/"nhat_ky"/f"{ma}.json"
    if trace.exists() and (dst/"du_doan"/f"{ma}.csv").exists():
        saved=doc(trace)
        if all(saved[k]==khoa[k] for k in ("ma","seed","sha256_checkpoint","sha256_giao_thuc")):
            return saved
        raise ValueError("Checkpoint hoặc giao thức khác lượt đã lưu. Chọn thư mục kết quả riêng.")
    ghi(trace,khoa)
    if ma.startswith("lr_"):
        import joblib
        vec,models=joblib.load(checkpoint)
        record,lr=next((r,m) for r,m in models if r["seed"]==case["seed"])
        begin=time.perf_counter()
        pred=lr.predict(vec.transform(test.tach_tu))
        info=dict(seed=case["seed"],validation=record["macro_f1"],giay=record["giay"],
                  tham_so=int(lr.coef_.size+lr.intercept_.size),tham_so_hoc=int(lr.coef_.size+lr.intercept_.size),
                  so_cau_train=11346,so_cau_validation=1576,config={"C":record["C"]},history=[],
                  thiet_bi="CPU",best_epoch=None,cot_van_ban="tach_tu")
    else:
        model,info=nap_mo_hinh(checkpoint)
        if info["seed"]!=case["seed"] or info.get("kiem_tra_ngan",False):
            raise ValueError("Checkpoint không khớp seed hoặc thuộc chế độ kiểm thử.")
        pho=info["spec"]["ho"]=="phobert"
        begin=time.perf_counter()
        seq=ma_hoa_cau(test[info["cot_van_ban"]],pho,info["vocab"],info["limit"])
        if pho:
            pred,_=predict_seq(model,seq,32,DEVICE,bf=False)
        else:
            pred,_=do_tren_tap(model,tao_batch(seq,test.sentiment,info["pad"],64,42),False)
    elapsed=time.perf_counter()-begin
    frame=pd.DataFrame({"id_dong":test.id_dong.to_numpy(),"nhan_that":test.sentiment.to_numpy(),"du_doan":pred})
    if len(frame)!=3166 or frame.id_dong.tolist()!=list(range(3166)) or not frame.du_doan.isin([0,1,2]).all():
        raise ValueError("Bộ dự đoán test không đủ ID hoặc chứa nhãn sai miền.")
    f=dst/"du_doan"/f"{ma}.csv"
    f.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(f.with_suffix(".tmp"),index=False)
    f.with_suffix(".tmp").replace(f)
    from .chi_so import diem
    summary={k:v for k,v in info.items() if k!="vocab"}
    khoa.update(huan_luyen=summary,so_cau_test=len(frame),sau_suy_luan=luc_nay(),giay_suy_luan=elapsed,
                so_luong_luong_cpu=torch.get_num_threads(),sha256_du_doan=checksum(f),test=diem(frame.nhan_that,frame.du_doan))
    ghi(trace,khoa)
    print(f"{ma} · {len(frame)} câu test · {elapsed:.1f} s",flush=True)
    return khoa
