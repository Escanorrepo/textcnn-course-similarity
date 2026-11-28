# -*- coding: utf-8 -*-
"""第 7.8 节系统增强功能测试：真实运行 2 轮短训 + 隔离环境上线/回滚 + 归档清理。"""
import os, sys, json, time, shutil, tempfile
from datetime import datetime

BASE = r"D:\TxtCNN"
sys.path.insert(0, BASE)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()

from check_system.views import common
import train.train_v31 as tv

out = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "cases": []}


def add(group, name, ok, detail):
    out["cases"].append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(("[通过] " if ok else "[失败] ") + f"{group} / {name}: {detail}")


# 1) 页面下拉框
from django.test import Client
c = Client(SERVER_NAME="localhost")
assert c.login(username="admin", password="admin123")
r = c.get("/")
html = r.content.decode("utf-8", errors="ignore")
for val, label in [("2", "[2]"), ("2,3", "[2,3]"), ("2,3,4", "[2,3,4]")]:
    add("卷积核下拉框", f"选项 {label}", f'<option value="{val}"' in html, "页面存在该选项")
add("卷积核下拉框", "默认选中 [2,3,4]",
    '<option value="2,3,4" selected>' in html, "默认项为当前最优配置")
# 非法参数校验：不触发训练
r = c.post("/api/train/", data=json.dumps({"epochs": 1, "lr": 0.001, "filter_sizes": "6"}),
           content_type="application/json")
body = json.loads(r.content.decode("utf-8"))
add("卷积核参数校验", "非法卷积核 6 被拒绝", body.get("code") == 400, str(body))
# 缺省参数校验：epochs=0 被拒绝，不触发训练
r = c.post("/api/train/", data=json.dumps({"epochs": 0, "lr": 0.001, "filter_sizes": "2"}),
           content_type="application/json")
body = json.loads(r.content.decode("utf-8"))
add("训练参数校验", "轮数 0 被拒绝", body.get("code") == 400, str(body))

# 2) 真实 2 轮短训（直接调用训练任务，避免长训练）
res = common.train_task(epochs=2, lr=0.001, filter_sizes="2", username=None)
res = common.TRAIN_RESULT or {}
add("训练任务", "2 轮短训完成", res.get("new_best") is not None,
    f"new_best={res.get('new_best')} old_best={res.get('old_best')} deployed={res.get('deployed')} msg={res.get('msg')}")
run_dir = os.path.join(BASE, "train", "train_runs", res.get("run_dir", ""))
files = os.listdir(run_dir) if os.path.isdir(run_dir) else []
add("训练归档", "本次训练目录生成", os.path.isdir(run_dir),
    f"{run_dir} 文件={files}")
add("训练归档", "日志/曲线/权重/配置齐全",
    all(x in files for x in ["训练日志.json", "训练曲线.png", "模型权重.pth", "训练配置.txt"]),
    str(files))
add("训练上线判定", "短训未超过线上时保留原权重",
    res.get("deployed") is False and "未超过线上" in res.get("msg", ""), res.get("msg", ""))

# 3) 30 天清理（隔离目录）
tmp_runs = tempfile.mkdtemp(prefix="runs_test_")
old_dir = os.path.join(tmp_runs, "过期训练")
new_dir = os.path.join(tmp_runs, "保留训练")
os.makedirs(old_dir); os.makedirs(new_dir)
old_t = time.time() - 31 * 86400
os.utime(old_dir, (old_t, old_t))
old_runs_dir = tv.RUNS_DIR
tv.RUNS_DIR = tmp_runs
removed = tv.cleanup_old_runs(30)
add("30 天清理", "31 天前目录被删除", not os.path.exists(old_dir), f"removed={removed}")
add("30 天清理", "当前目录保留", os.path.exists(new_dir), new_dir)
tv.RUNS_DIR = old_runs_dir
shutil.rmtree(tmp_runs, ignore_errors=True)

# 4) 隔离环境：上线成功与失败回滚
tmp_model = tempfile.mkdtemp(prefix="model_test_")
old_model_dir, old_active = common.MODEL_SAVE_DIR, common.ACTIVE_MODEL_FILE
try:
    shutil.copy2(os.path.join(BASE, "model_save", "textcnn_v31_best.pth"),
                 os.path.join(tmp_model, "textcnn_v31_best.pth"))
    shutil.copy2(os.path.join(BASE, "model_save", "vocab_v31_kA-F_mse.json"),
                 os.path.join(tmp_model, "vocab_v31_kA-F_mse.json"))
    active = os.path.join(tmp_model, "active_model.json")
    with open(active, "w", encoding="utf-8") as f:
        json.dump({"path": "textcnn_v31_best.pth", "best_acc": 0.775051,
                   "tag": "best", "vocab_file": "vocab_v31_kA-F_mse.json"}, f)
    common.MODEL_SAVE_DIR = tmp_model
    common.ACTIVE_MODEL_FILE = active
    common.load_model()
    add("权重上线", "初始权重加载", common.model is not None,
        common.model_config.get("model_file", ""))

    # 用与线上同架构的权重副本做一次真实热切换（实验权重为 --no-norm，架构不兼容，不能用于上线测试）
    src_model = os.path.join(BASE, "model_save", "textcnn_v31_best.pth")
    src_vocab = os.path.join(BASE, "model_save", "vocab_v31_kA-F_mse.json")
    shutil.copy2(src_model, os.path.join(tmp_model, "textcnn_v31_test_copy.pth"))
    shutil.copy2(src_vocab, os.path.join(tmp_model, "vocab_v31_kA-F_mse.json"))
    ok, msg = common._deploy_model(os.path.join(tmp_model, "textcnn_v31_test_copy.pth"),
                                   0.7751, "test_copy", "vocab_v31_kA-F_mse.json", None)
    ptr = json.load(open(active, encoding="utf-8"))
    add("权重上线", "新权重点指针切换并热加载", ok and ptr.get("path") == "textcnn_v31_test_copy.pth",
        f"ok={ok} msg={msg} active={ptr}")

    # 失败回滚：写入损坏权重，加载失败后应恢复上一份可用指针
    before = open(active, "rb").read()
    bad = os.path.join(tmp_model, "bad.pth")
    with open(bad, "wb") as f:
        f.write(b"not a torch checkpoint")
    ok2, msg2 = common._deploy_model(bad, 0.9999, "bad", "vocab_v31_kA-F_mse.json", None)
    after = open(active, "rb").read()
    add("权重回滚", "加载失败自动回滚原指针", (not ok2) and after == before,
        f"ok={ok2} msg={msg2}")
finally:
    common.MODEL_SAVE_DIR, common.ACTIVE_MODEL_FILE = old_model_dir, old_active
    common.load_model()
    shutil.rmtree(tmp_model, ignore_errors=True)

out["summary"] = {"total": len(out["cases"]),
                  "passed": sum(1 for x in out["cases"] if x["ok"]),
                  "failed": sum(1 for x in out["cases"] if not x["ok"])}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "enhancement_test_result.json"),
                    "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out["summary"], ensure_ascii=False))
