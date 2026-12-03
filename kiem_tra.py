"""Kiểm tra gói bằng thư viện chuẩn Python. Không cần PyTorch, dữ liệu gốc hoặc mạng."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def doc(path):
    return json.loads(path.read_text(encoding="utf-8"))

def bam(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    kq=ROOT/"ket_qua"
    protocol=ROOT/"configs/giao_thuc.json"
    ds=doc(protocol)["cases"]
    with (kq/"tat_ca.csv").open(encoding="utf-8",newline="") as f:
        tong={r["ma"]:r for r in csv.DictReader(f)}
    assert set(tong)==set(ds),"Bảng tổng hợp khác danh sách cấu hình."
    matrices=doc(kq/"ma_tran_nham_lan.json")
    first=None
    for ma in ds:
        f=kq/"du_doan"/f"{ma}.csv"
        with f.open(encoding="utf-8",newline="") as stream:
            rows=[(int(r["id_dong"]),int(r["nhan_that"]),int(r["du_doan"])) for r in csv.DictReader(stream)]
        assert [i for i,_,_ in rows]==list(range(3166)),ma
        true=[v for _,v,_ in rows]
        if first is None:first=true
        assert true==first and [true.count(i) for i in range(3)]==[1409,167,1590],ma
        cm=[[0]*3 for _ in range(3)]
        for _,v,p in rows:
            assert 0<=p<3
            cm[v][p]+=1
        assert cm==matrices[ma],f"Ma trận nhầm lẫn không khớp ở {ma}."
        fs=[2*cm[i][i]/(sum(cm[i])+sum(row[i] for row in cm)) for i in range(3)]
        acc=sum(cm[i][i] for i in range(3))/len(rows)
        for col,v in zip(["f1_tieu_cuc","f1_trung_tinh","f1_tich_cuc","macro_f1","accuracy"],fs+[sum(fs)/3,acc]):
            assert math.isclose(float(tong[ma][col]),v,abs_tol=1e-11),f"{ma}/{col}"
        trace=doc(kq/"nhat_ky"/f"{ma}.json")
        assert trace["sha256_du_doan"]==bam(f) and trace["sha256_giao_thuc"]==bam(protocol),ma
    with (kq/"E4_ty_le_train.csv").open(encoding="utf-8",newline="") as f:
        learning=list(csv.DictReader(f))
    assert {(r["ho"],r["ty_le"]) for r in learning}=={(fam,str(p)) for fam in ("bi","pho") for p in (10,25,50,100)}
    for row in learning:
        n=sum(round(v*int(row["ty_le"])/100) for v in [5322,455,5569])
        assert int(row["n_train"])==n and math.isclose(float(row["macro_f1"]),float(tong[row["ma"]]["macro_f1"]))
    with (kq/"E5_vi_du.csv").open(encoding="utf-8",newline="") as f:
        ex=list(csv.DictReader(f))
    ids=set()
    for row in ex:
        idx=int(row["id_dong"])
        with (kq/"du_doan"/(row["ma"]+".csv")).open(encoding="utf-8",newline="") as f:
            raw=next(r for r in csv.DictReader(f) if int(r["id_dong"])==idx)
        assert raw["nhan_that"]==row["nhan_that"] and raw["du_doan"]==row["du_doan"]
        if raw["nhan_that"]!=raw["du_doan"]:ids.add(idx)
    assert len(ids)>=20,"Cần ít nhất 20 ID lỗi riêng biệt."
    for line in (ROOT/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        hash_,rel=line.split("  ",1)
        assert bam(ROOT/rel)==hash_,rel
    print(f"Đã khớp {len(ds)} bộ dự đoán × 3.166 ID, 5 chỉ số mỗi bộ, {len(ids)} ví dụ sai khác ID và SHA-256 của các tệp phát hành.")

if __name__=="__main__":
    main()
