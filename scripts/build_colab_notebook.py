"""Build notebooks/hc18_dl_colab.ipynb: a Colab notebook that carries the DL code inside it.

The GitHub repo is private, so the notebook cannot clone it. Instead the files below are
zipped (fixed timestamps, so the same code gives the same notebook), base64-encoded and
unpacked on Colab. Rebuild after every change: bash scripts/build_colab_notebook.sh
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "hc18_dl_colab.ipynb"
FILES = [
    "src/hc18/__init__.py",
    "src/hc18/data/__init__.py", "src/hc18/data/dataset.py", "src/hc18/data/annotations.py",
    "src/hc18/eval/__init__.py", "src/hc18/eval/metrics.py", "src/hc18/eval/aggregate.py",
    "src/hc18/eval/submission.py",
    "src/hc18/geometry/__init__.py", "src/hc18/geometry/ellipse_fit.py", "src/hc18/geometry/hc.py",
    "configs/splits/folds_v1.csv",
]  # fmt: skip
GLOBS = ["src/hc18/dl/*.py", "configs/dl/*.yaml"]


def source_zip() -> bytes:
    names = sorted(
        set(FILES) | {p.relative_to(ROOT).as_posix() for g in GLOBS for p in ROOT.glob(g)}
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in names:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            z.writestr(info, data)
    return buf.getvalue()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}  # fmt: skip


INTRO = """
# HC18 · Mô hình deep learning của nhóm trên Colab

U-Net với encoder ResNet-34 (ImageNet) phân vùng đầu thai nhi, sau đó fit ellipse bằng moment
vùng, kiểm tra hình học và tính chu vi đầu (HC) theo mm. Mô tả mô hình: `docs/MO_HINH_DE_XUAT.html`.
Notebook chứa sẵn mã của repo (sinh bằng `bash scripts/build_colab_notebook.sh`), nên không cần clone repo private.

**Trước khi chạy:** *Runtime → Change runtime type → T4 GPU*, rồi **Run all**.

| `TASK` | Làm gì | Thời gian ước tính trên T4 |
|---|---|---|
| `all` | train 5 fold → báo cáo out-of-fold → file nộp tập test | khoảng 1,5–2,5 giờ |
| `train` | chỉ train các fold trong `FOLDS` (mỗi fold kèm đánh giá out-of-fold) | 15–30 phút một fold |
| `report` | gom kết quả các fold đã xong: bảng, hình | 1 phút |
| `test` | dự đoán 335 ảnh test bằng trung bình 5 fold | 2–3 phút |

**Dữ liệu:** đặt file chính thức của HC18 vào **My Drive → HC18 → data** (`training_set.zip`,
`training_set_pixel_size_and_HC.csv`, `test_set.zip`, `test_set_pixel_size.csv`). Thiếu file nào,
notebook tự tải từ [Zenodo](https://zenodo.org/records/1327317) và kiểm tra md5.

**Bị ngắt giữa chừng?** Checkpoint mỗi epoch được ghi vào **My Drive → HC18 → dl_runs**.
Mở lại notebook (kể cả tài khoản khác, miễn là cùng thư mục Drive), giữ nguyên cấu hình và
**Run all**: fold đã xong được bỏ qua, fold dở dang chạy tiếp từ epoch cuối đã lưu.
Kết quả: **My Drive → HC18 → dl_reports** (`tables/`, `figures/`, `submissions/`).
"""

CONFIG = """
# @title 1. Cấu hình
from pathlib import Path

DRIVE_PROJECT = Path("/content/drive/MyDrive/HC18")
TASK = "all"  # all | train | report | test
FOLDS = "0,1,2,3,4"  # ví dụ "0,1" để chia việc cho nhiều phiên/tài khoản
RUN_NAME = "unet_r34"  # đổi tên khi đổi cấu hình, để không ghi đè kết quả cũ
OVERRIDES = []  # ví dụ ["train.epochs=40", "input.width=384", "input.height=256"]
TIME_BUDGET_MIN = 0  # >0: dừng êm sau N phút (checkpoint đã lưu), chạy lại để tiếp tục
DOWNLOAD_MISSING = True
ALLOW_CPU = False  # True chỉ để thử: trên CPU một fold mất nhiều giờ

if TASK not in {"all", "train", "report", "test"}:
    raise ValueError("TASK phải là all, train, report hoặc test")
"""

GPU = """
# @title 2. Kiểm tra GPU
import torch

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
elif TASK in {"all", "train"} and not ALLOW_CPU:
    raise RuntimeError("Chưa có GPU. Vào Runtime → Change runtime type → T4 GPU rồi chạy lại.")
else:
    print("Không có GPU: chỉ nên dùng cho TASK='report' (hoặc thử nghiệm với ALLOW_CPU=True).")
"""

DRIVE = """
# @title 3. Kết nối Google Drive
from google.colab import drive

drive.mount("/content/drive")
DRIVE_DATA = DRIVE_PROJECT / "data"
RUNS_DIR = DRIVE_PROJECT / "dl_runs"
REPORTS_DIR = DRIVE_PROJECT / "dl_reports"
for d in (DRIVE_DATA, RUNS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("Dữ liệu:", DRIVE_DATA)
print("Checkpoint:", RUNS_DIR / RUN_NAME)
print("Kết quả:", REPORTS_DIR)
"""

UNPACK = """
# @title 4. Giải nén mã đã nhúng
import base64, hashlib, io, zipfile

SOURCE_ZIP = (
{chunks}
)
SOURCE_SHA256 = "{sha}"
blob = base64.b64decode(SOURCE_ZIP)
if hashlib.sha256(blob).hexdigest() != SOURCE_SHA256:
    raise ValueError("Mã nhúng bị hỏng: tải lại notebook.")
WORK_ROOT = Path("/content/hc18_dl")
CODE_DIR = WORK_ROOT / ("code_" + SOURCE_SHA256[:12])
if not (CODE_DIR / "src/hc18/dl/__main__.py").exists():
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(CODE_DIR)
print("Mã:", CODE_DIR)
"""

DATA = """
# @title 5. Chuẩn bị dữ liệu HC18
import shutil, tempfile, urllib.request

DATASET_MD5 = {
    "training_set.zip": "00eb8198b9a505b2b3a6dfc740382497",
    "training_set_pixel_size_and_HC.csv": "c0761518fece2bd2d2ad4218f2cd9777",
    "test_set.zip": "8402af5d137ef40a2888c1011ef3fe7e",
    "test_set_pixel_size.csv": "8476dc198cc6542f26c57e87faeee033",
}
RAW_DIR = WORK_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def md5_of(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def file_on_drive(name):
    dest = DRIVE_DATA / name
    if dest.is_file():
        return dest
    if not DOWNLOAD_MISSING:
        raise FileNotFoundError(f"Đặt {name} vào {DRIVE_DATA} hoặc bật DOWNLOAD_MISSING.")
    print("Đang tải:", name, flush=True)
    url = f"https://zenodo.org/records/1327317/files/{name}?download=1"
    partial = DRIVE_DATA / (name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "HC18-Colab/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(partial, "wb") as out:
        shutil.copyfileobj(r, out, length=1 << 20)
    if md5_of(partial) != DATASET_MD5[name]:
        partial.unlink()
        raise ValueError(f"{name} tải về không khớp md5 của Zenodo.")
    partial.replace(dest)
    return dest


def stage_set(split, csv_name):
    shutil.copy2(file_on_drive(csv_name), RAW_DIR / csv_name)
    image_dir = RAW_DIR / split
    if image_dir.is_dir():
        return
    if (DRIVE_DATA / split).is_dir():  # thư mục đã giải nén sẵn trên Drive
        image_dir.symlink_to(DRIVE_DATA / split, target_is_directory=True)
        return
    archive = file_on_drive(split + ".zip")
    with tempfile.TemporaryDirectory(dir=WORK_ROOT) as tmp:
        local = Path(tmp) / archive.name
        shutil.copyfile(archive, local)
        if md5_of(local) != DATASET_MD5[archive.name]:
            raise ValueError(f"{archive} không khớp bản Zenodo: xóa file đó trên Drive rồi chạy lại.")
        with zipfile.ZipFile(local) as z:
            z.extractall(Path(tmp) / "x")
        src = Path(tmp) / "x" / split
        if not any(src.glob("*HC.png")):
            raise FileNotFoundError(f"Không thấy ảnh HC18 trong {archive.name}.")
        src.replace(image_dir)


stage_set("training_set", "training_set_pixel_size_and_HC.csv")
if TASK in {"all", "test"}:
    stage_set("test_set", "test_set_pixel_size.csv")
print("Ảnh train:", len(list((RAW_DIR / "training_set").glob("*HC.png"))))
if TASK in {"all", "test"}:
    print("Ảnh test:", len(list((RAW_DIR / "test_set").glob("*HC.png"))))
"""

RUN = """
# @title 6. Chạy
import os, subprocess, sys

env = {
    **os.environ,
    "PYTHONPATH": str(CODE_DIR / "src"),
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "HC18_ROOT": str(CODE_DIR),
    "HC18_DATA_DIR": str(WORK_ROOT / "data"),
    "HC18_CACHE_DIR": str(WORK_ROOT / "cache"),
    "HC18_RUNS_DIR": str(RUNS_DIR),
    "HC18_REPORTS_DIR": str(REPORTS_DIR),
    "TORCH_HOME": str(WORK_ROOT / "torch"),
}
cmd = [sys.executable, "-m", "hc18.dl", TASK, "--folds", FOLDS,
       "--time-budget-min", str(TIME_BUDGET_MIN), f"run_name={RUN_NAME}", *OVERRIDES]
print("$", " ".join(cmd[1:]), flush=True)
proc = subprocess.Popen(cmd, cwd=CODE_DIR, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                        errors="replace", bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
code = proc.wait()
if code == 3:
    print("\\nĐã dừng theo TIME_BUDGET_MIN. Checkpoint đã lưu trên Drive: chạy lại ô này để tiếp tục.")
elif code != 0:
    raise RuntimeError(f"hc18.dl dừng với mã lỗi {code}: xem log ở trên.")
"""

SHOW = """
# @title 7. Xem kết quả
import json
from IPython.display import Image, display

summary = REPORTS_DIR / "tables" / f"{RUN_NAME}_summary.json"
if summary.exists():
    s = json.loads(summary.read_text())
    print(f"{s['n']} ảnh, fold {s['folds']}: ADF {s['adf_mean']:.2f} ± {s['adf_std']:.2f} mm, "
          f"trung vị {s['adf_median']:.2f} mm, Dice {s['dice_mean']:.4f}, "
          f"lỗi > 10 mm {100 * s['failure_rate']:.1f} %")
    for png in sorted((REPORTS_DIR / "figures" / RUN_NAME).glob("*.png")):
        print(png.name)
        display(Image(filename=str(png), width=850))
else:
    print("Chưa có báo cáo: chạy TASK='report' sau khi train xong ít nhất một fold.")
sub = REPORTS_DIR / "submissions" / f"{RUN_NAME}_test.csv"
if sub.exists():
    print("File nộp HC18 (tải lên grand-challenge):", sub)
"""


def main() -> None:
    blob = source_zip()
    b64 = base64.b64encode(blob).decode()
    chunks = "\n".join(f'    "{b64[i : i + 100]}"' for i in range(0, len(b64), 100))
    cells = [md(INTRO), code(CONFIG), code(GPU), code(DRIVE),
             code(UNPACK.format(chunks=chunks, sha=hashlib.sha256(blob).hexdigest())),
             code(DATA), code(RUN), code(SHOW)]  # fmt: skip
    for i, c in enumerate(cells):
        c["id"] = f"cell{i}"
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}}  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"wrote {OUT.relative_to(ROOT)} ({len(blob) / 1024:.0f} KB of code, sha256 {hashlib.sha256(blob).hexdigest()[:12]})"
    )


if __name__ == "__main__":
    sys.exit(main())
