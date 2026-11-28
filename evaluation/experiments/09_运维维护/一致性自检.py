# -*- coding: utf-8 -*-
"""跨层一致性自检：常量 / 权重元数据 / 训练脚本 / 页面文案 / 全量编译。

用途：改完任何一处默认值或文案后，跑一遍确认"每一处都对得上"。
运行：.venv\\Scripts\\python.exe tools\\09_运维维护\\一致性自检.py
返回码 0=全部通过，1=存在不一致。
"""
# 论文支撑：跨层一致性自检（常量 / 权重元数据 / 训练脚本 / 页面文案对账）
import os
import re
import sys
import json
import subprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")

RESULTS = []


def ck(group, name, ok, detail=""):
    RESULTS.append((group, name, bool(ok), detail))


def main():
    import django
    django.setup()
    from check_system.views import common, detect
    import torch

    # ── 1. 权重与词表 ─────────────────────────────────────────────
    ck("模型", "默认权重存在", os.path.exists(common.DEFAULT_MODEL_PATH),
       os.path.basename(common.DEFAULT_MODEL_PATH))
    ck_model_loaded = common.ensure_model()
    ck("模型", "权重可加载", ck_model_loaded, str(common.model_config.get("arch")))

    ckpt = torch.load(common.DEFAULT_MODEL_PATH, map_location="cpu")
    vf = ckpt.get("vocab_file")
    ck("模型", "权重声明词表文件", bool(vf), str(vf))
    vocab_path = os.path.join(common.MODEL_SAVE_DIR, vf) if vf else common.DEFAULT_VOCAB_PATH
    ck("模型", "词表文件存在", os.path.exists(vocab_path), os.path.basename(vocab_path))

    vocab = {}
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
    ck("模型", "词表规模=权重 vocab_size",
       len(vocab) == ckpt.get("vocab_size") == common.model_config.get("vocab_size"),
       f"词表{len(vocab)} / 权重{ckpt.get('vocab_size')}")
    ck("模型", "词表规模=30000", len(vocab) == 30000, str(len(vocab)))
    ck("模型", "架构标记", ckpt.get("arch") == "v3", str(ckpt.get("arch")))
    ck("模型", "卷积核=[2,3,4]", ckpt.get("filter_sizes") == [2, 3, 4], str(ckpt.get("filter_sizes")))
    ck("模型", "max_seq_len=32", ckpt.get("max_seq_len") == 32, str(ckpt.get("max_seq_len")))
    ck("模型", "Word2Vec 文件存在",
       os.path.exists(os.path.join(common.MODEL_SAVE_DIR, "word2vec.model")), "")

    # ── 2. 线上最优配置 vs 训练日志 ───────────────────────────────
    log_path = os.path.join(BASE_DIR, "train", "train_log_v31_best.json")
    log = {}
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            log = json.load(f)
    ck("配置", "训练日志 best_acc=权重 best_acc",
       round(float(log.get("best_acc", -1)), 4) == round(float(ckpt.get("best_acc", -2)), 4),
       f"log={log.get('best_acc')} / pth={round(float(ckpt.get('best_acc', -2)), 4)}")
    ck("配置", "训练轮数=best_epoch=30", log.get("best_epoch") == 30 and len(log.get("epochs", [])) == 30,
       f"best_epoch={log.get('best_epoch')}")
    ck("配置", "学习率=0.001",
       abs(float(log.get("config", {}).get("lr", 0)) - 0.001) < 1e-12,
       str(log.get("config", {}).get("lr")))

    # ── 3. 前端表单默认值与后端兜底值 ─────────────────────────────
    tpl = os.path.join(BASE_DIR, "templates", "index.html")
    html = open(tpl, "r", encoding="utf-8").read()
    epoch_val = re.search(r'id="trainEpoch"[^>]*value="(\d+)"', html)
    ck("前端", "表单默认轮次=30", epoch_val and epoch_val.group(1) == "30",
       epoch_val.group(1) if epoch_val else "未找到")
    ck("前端", "说明块文案",
       "当前默认值为当前最优训练配置：" in html
       and "30 轮 / lr 0.001 / 卷积核 [2,3,4]" in html
       and "textcnn_v31_best.pth，dev acc 77.51%" in html, "")
    ck("前端", "下拉框默认选中 [2,3,4]", 'value="2,3,4" selected' in html, "")
    ck("前端", "归档与 30 天保留说明",
       "train/train_runs/训练TextCNNv3.1模型" in html and "保留 30 天" in html, "")

    src = open(os.path.join(BASE_DIR, "check_system", "views", "common.py"), "r", encoding="utf-8").read()
    ck("后端", "start_train 缺参兜底 30/0.001/[2,3,4]",
       'data.get("epochs", 30)' in src
       and 'data.get("lr", 0.001)' in src
       and 'data.get("filter_sizes", "2,3,4")' in src, "")

    import inspect
    sig = inspect.signature(common.train_task)
    ck("后端", "train_task 默认 30/0.001/[2,3,4]",
       sig.parameters["epochs"].default == 30
       and sig.parameters["lr"].default == 0.001
       and sig.parameters["filter_sizes"].default == "2,3,4",
       str({k: v.default for k, v in sig.parameters.items()}))

    # ── 4. 训练链路（v3.1）+ 归档策略 ─────────────────────────────
    ck("训练链路", "TRAIN_SCRIPT=train_v31.py",
       os.path.basename(common.TRAIN_SCRIPT) == "train_v31.py",
       os.path.basename(common.TRAIN_SCRIPT))
    tr_path = common.TRAIN_SCRIPT
    tr = open(tr_path, "r", encoding="utf-8").read()

    def const(name, cast=float, src=None):
        m = re.search(rf"^{name}\s*=\s*([0-9.]+)", src or tr, re.M)
        return cast(m.group(1)) if m else None

    ck("训练脚本", "VOCAB_SIZE=30000", const("VOCAB_SIZE", int) == 30000, str(const("VOCAB_SIZE", int)))
    ck("训练脚本", "VOCAB_SIZE 与线上词表一致",
       const("VOCAB_SIZE", int) == ckpt.get("vocab_size"),
       f"{const('VOCAB_SIZE', int)} vs {ckpt.get('vocab_size')}")
    ck("训练脚本", "EMBED_DIM=128", const("EMBED_DIM", int) == ckpt.get("embed_dim"), str(const("EMBED_DIM", int)))
    ck("训练脚本", "NUM_FILTERS=64", const("NUM_FILTERS", int) == ckpt.get("num_filters"), str(const("NUM_FILTERS", int)))
    ck("训练脚本", "DROPOUT=0.3", abs(const("DROPOUT") - 0.3) < 1e-9, str(const("DROPOUT")))
    ck("训练脚本", "MAX_SEQ_LEN=32", const("MAX_SEQ_LEN", int) == ckpt.get("max_seq_len"), str(const("MAX_SEQ_LEN", int)))
    ck("训练脚本", "BATCH_SIZE=64", const("BATCH_SIZE", int) == 64, str(const("BATCH_SIZE", int)))
    ck("训练脚本", "支持 --filter 任意卷积核",
       'add_argument("--filter"' in tr and "def parse_filters" in tr, "")
    ck("训练脚本", "默认卷积核 [2,3,4]", 'default="2,3,4"' in tr, "")
    ck("训练脚本", "逐轮记录 dev_loss", '"dev_loss": round(vloss, 4)' in tr, "")
    ck("训练脚本", "每次训练独立归档", "archive_run(" in tr and "训练TextCNNv3.1模型_" in tr, "")
    ck("训练脚本", "归档保留 30 天", "RUN_KEEP_DAYS = 30" in tr and "cleanup_old_runs" in tr, "")
    ck("训练脚本", "权重自带 vocab_file/arch",
       '"vocab_file": f"vocab_v31_{sfx}.json"' in tr and '"arch": "v3"' in tr, "")

    v2 = open(os.path.join(BASE_DIR, "train", "train_textcnn_v2.py"), "r", encoding="utf-8").read()
    ck("基线脚本", "v2 可复现 10000 词表", "TXTCNN_VOCAB_SIZE" in v2, "")
    ck("上线指针", "指针文件名=active_model.json",
       os.path.basename(common.ACTIVE_MODEL_FILE) == "active_model.json", "")
    active_path = common.get_active_model_path()
    ck("上线指针", "指针可解析到存在的权重", os.path.exists(active_path),
       os.path.basename(active_path))
    ck("模型信息", "接口以实际上线权重为准",
       "model_path = get_active_model_path()" in src, "")

    # ── 5. 阈值与权重常量 ─────────────────────────────────────────
    ck("阈值", "SIM_THRESHOLD=0.82/0.72/0.58",
       common.SIM_THRESHOLD == {"high": 0.82, "mid": 0.72, "basic": 0.58},
       str(common.SIM_THRESHOLD))
    ck("权重", "FUSION_WEIGHTS 和为 1", abs(sum(detect.FUSION_WEIGHTS.values()) - 1.0) < 1e-9,
       str(detect.FUSION_WEIGHTS))
    ck("权重", "FUSION=0.45/0.40/0.15",
       detect.FUSION_WEIGHTS == {"semantic": 0.45, "tfidf": 0.40, "freq": 0.15},
       str(detect.FUSION_WEIGHTS))
    ck("权重", "SHORT=0.85/0.10/0.05",
       detect.SHORT_TEXT_WEIGHTS == {"semantic": 0.85, "tfidf": 0.10, "freq": 0.05},
       str(detect.SHORT_TEXT_WEIGHTS))
    ck("权重", "自适应切换=200/600", tuple(detect.ADAPTIVE_SWITCH) == (200, 600),
       str(detect.ADAPTIVE_SWITCH))

    # ── 6. 页面实验表与实测值 ─────────────────────────────────────
    for val in ["75.6%", "95.5%", "79.6%", "53.4%", "88.4%", "65.5%", "51.8%", "98.0%", "67.1%",
                "74.2%", "78.9%", "99.5%", "97.4%"]:
        ck("页面", f"实测值 {val} 已上屏", val in html, "")
    for old in ["78.6%", "85.6%", "80.0%", "59.3%", "93.5%", "77.6%"]:
        ck("页面", f"旧值 {old} 已清除", old not in html, "" if old not in html else "仍存在旧值")

    # ── 7. 全量编译 ───────────────────────────────────────────────
    targets = ["check_system", "txtcnn", "train", "evaluation/experiments", "工具代码", "evaluation/tests"]
    bad = []
    for t in targets:
        p = os.path.join(BASE_DIR, t)
        if not os.path.isdir(p):
            continue
        for root, _, files in os.walk(p):
            for fn in files:
                if fn.endswith(".py"):
                    fp = os.path.join(root, fn)
                    r = subprocess.run([sys.executable, "-m", "py_compile", fp],
                                       capture_output=True, text=True)
                    if r.returncode != 0:
                        bad.append(f"{os.path.relpath(fp, BASE_DIR)}: {r.stderr.strip()[:80]}")
    ck("编译", "全量 py 语法检查", not bad, bad[0] if bad else "0 错误")

    # ── 输出 ─────────────────────────────────────────────────────
    print("=" * 72)
    print(f"{'分组':<8}{'检查项':<34}{'结果':<6}说明")
    print("-" * 72)
    passed = 0
    for g, n, ok, d in RESULTS:
        print(f"{g:<8}{n:<34}{'PASS' if ok else 'FAIL':<6}{d}")
        passed += 1 if ok else 0
    total = len(RESULTS)
    print("-" * 72)
    print(f"通过 {passed}/{total}" + ("" if passed == total else "  ← 存在不一致，需修复"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
