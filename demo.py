"""So sánh hai mô hình đã huấn luyện trên cùng một phản hồi tiếng Việt."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
# Bộ BPE và cấu hình đã có trong gói để mở demo khi không có mạng.
os.environ["UIT_CACHE"]=str(ROOT/"mo_hinh"/"tai_nguyen")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")

from src.du_lieu import NHAN
from src.dong_goi import thu_muc_suy_luan
from src.hoc_sau import nap_mo_hinh, xac_suat

@lru_cache(maxsize=1)
def mo_mo_hinh():
    return [nap_mo_hinh(ROOT/"mo_hinh"/"bi_42"),nap_mo_hinh(thu_muc_suy_luan(ROOT))]

def phan_loai(cau):
    if not isinstance(cau,str) or not cau.strip():
        raise ValueError("Hãy nhập ít nhất một từ.")
    if len(cau)>5000:
        raise ValueError("Mỗi lần demo nhận tối đa 5.000 ký tự.")
    return tuple(dict(zip(NHAN,xac_suat(model,info,cau))) for model,info in mo_mo_hinh())

def ung_dung():
    import gradio as gr
    def chay(text):
        try:
            return phan_loai(text)
        except ValueError as err:
            raise gr.Error(str(err)) from err
    with gr.Blocks(title="UIT-VSFC · Nhóm 07") as ui:
        gr.Markdown("# Phản hồi này mang cảm xúc gì?\nNhập một phản hồi tiếng Việt để so sánh **BiLSTM** và **PhoBERT** của Nhóm 07.")
        text=gr.Textbox(label="Phản hồi của sinh viên",lines=2,placeholder="Nhập câu cần phân loại…")
        submit=gr.Button("Phân loại",variant="primary")
        with gr.Row():
            bi=gr.Label(label="BiLSTM",num_top_classes=3)
            pho=gr.Label(label="PhoBERT",num_top_classes=3)
        gr.Examples([["Thầy giải thích rõ, nhưng phần thực hành hơi ngắn."],
                     ["Môn học có hai buổi thực hành mỗi tuần."],
                     ["Cô hướng dẫn tận tình và bài tập rất hữu ích."]],inputs=text,label="Câu thử")
        gr.Markdown("Ba giá trị là xác suất softmax chưa hiệu chỉnh. Với ý kiến trái chiều, nên đọc lại cả câu.")
        submit.click(chay,text,[bi,pho])
        text.submit(chay,text,[bi,pho])
    return ui

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cau",help="In dự đoán trực tiếp khi đã cài các thư viện lõi.")
    cli.add_argument("--cong",type=int,default=7860)
    opt=cli.parse_args()
    if opt.cau is not None:
        print(json.dumps(dict(zip(["BiLSTM","PhoBERT"],phan_loai(opt.cau))),ensure_ascii=False,indent=2))
    else:
        ung_dung().launch(server_name="127.0.0.1",server_port=opt.cong,share=False)
