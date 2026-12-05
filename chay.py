"""Lệnh tái lập riêng; thành phẩm và số đo đã nộp nằm sẵn trong gói."""
from pathlib import Path
import argparse
import os

def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("viec",choices=["danh-sach","du-lieu","tuning","huan-luyen","cham-test"])
    p.add_argument("ma",nargs="?",help="Mã trong configs/giao_thuc.json hoặc tat-ca")
    p.add_argument("--thu-muc",type=Path,default=root/"tai_lap")
    arg=p.parse_args()
    out=arg.thu_muc.resolve()
    if out==root or root/"ket_qua" in {out,*out.parents} or root/"mo_hinh" in {out,*out.parents}:
        p.error("Chọn thư mục tái lập riêng, ví dụ tai_lap/.")
    os.environ["UIT_KET_QUA"]=str(out)
    from filelock import FileLock
    from src.du_lieu import doc,du_lieu,ghi
    from src.giao_thuc import huan_luyen,CONF_TUNE
    from src.pho_toan_bo import huan_luyen as hoc_pho
    from src.thiet_ke import CASES
    from src.hoc_sau import chay_mot_luot
    from src.baseline import baseline
    from src.danh_gia import ghi_du_doan
    from src.eda import xuat_eda
    protocol=root/"configs"/"giao_thuc.json"
    cases=doc(protocol)["cases"]
    if arg.viec=="danh-sach":
        for ma,c in cases.items(): print(ma,c["ten"],c["seed"],c["pham_vi"],c["phan_tram"])
        return
    data,stats=du_lieu()
    if arg.viec=="du-lieu":
        ghi(out/"thong_ke_du_lieu.json",stats)
        xuat_eda(data,stats,out/"EDA")
        return
    if arg.viec=="tuning":
        for fam in ("bilstm","attention"):
            for i,config in enumerate(CONF_TUNE):
                chay_mot_luot(data,CASES[fam],config,42,out/"tuning"/fam/f"c{i:02d}")
        return
    if not arg.ma or (arg.ma not in cases and arg.ma!="tat-ca"):p.error("Cần mã hợp lệ; xem lệnh danh-sach.")
    for ma in cases if arg.ma=="tat-ca" else [arg.ma]:
        c=cases[ma]
        dest=out/"checkpoints"/ma
        lr=ma.startswith("lr_")
        lock_dir=out/"khoa"
        lock_dir.mkdir(parents=True,exist_ok=True)
        lock_name="baseline" if lr else ma
        with FileLock(str(lock_dir/(lock_name+".lock"))):
            if arg.viec=="cham-test":
                ghi_du_doan(ma,c,out/"baseline.joblib" if lr else dest,data["test"],out/"ket_qua",protocol)
            elif lr:
                if not (out/"baseline.json").exists() or not (out/"baseline.joblib").exists():baseline(data)
            elif ma=="pho_42" or ma.startswith("e4_pho_"):
                if not (dest/"run.json").exists() or len(doc(dest/"run.json")["history"])!=3:
                    hoc_pho(data,dest,c["phan_tram"])
            else:
                huan_luyen(c["ma_huan_luyen"],data,dest)


if __name__=="__main__":
    main()
