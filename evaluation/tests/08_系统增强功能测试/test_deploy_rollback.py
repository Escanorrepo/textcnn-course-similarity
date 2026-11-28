# -*- coding: utf-8 -*-
"""权重热切换与失败回滚（隔离目录，不触碰线上指针）"""
import os, sys, json, shutil, tempfile
BASE = r"D:\TxtCNN"
sys.path.insert(0, BASE)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()
from check_system.views import common

out = {"cases": []}
def add(name, ok, detail):
    out["cases"].append({"name": name, "ok": bool(ok), "detail": detail})
    print(("[通过] " if ok else "[失败] ") + name + ": " + detail)

tmp_model = tempfile.mkdtemp(prefix="model_test_")
old_model_dir, old_active = common.MODEL_SAVE_DIR, common.ACTIVE_MODEL_FILE
try:
    shutil.copy2(os.path.join(BASE, "model_save", "textcnn_v31_best.pth"),
                 os.path.join(tmp_model, "textcnn_v31_best.pth"))
    shutil.copy2(os.path.join(BASE, "model_save", "vocab_v31_kA-F_mse.json"),
                 os.path.join(tmp_model, "vocab_v31_kA-F_mse.json"))
    active = os.path.join(tmp_model, "active_model.json")
    json.dump({"path": "textcnn_v31_best.pth", "best_acc": 0.775051, "tag": "best",
               "vocab_file": "vocab_v31_kA-F_mse.json"},
              open(active, "w", encoding="utf-8"), ensure_ascii=False)
    common.MODEL_SAVE_DIR = tmp_model
    common.ACTIVE_MODEL_FILE = active
    common.load_model()
    add("初始权重加载", common.model is not None, common.model_config.get("model_file", ""))

    shutil.copy2(os.path.join(tmp_model, "textcnn_v31_best.pth"),
                 os.path.join(tmp_model, "textcnn_v31_test_copy.pth"))
    ok, msg = common._deploy_model(os.path.join(tmp_model, "textcnn_v31_test_copy.pth"),
                                   0.7751, "test_copy", "vocab_v31_kA-F_mse.json", None)
    ptr = json.load(open(active, encoding="utf-8"))
    add("新权重点指针切换并热加载", ok and ptr.get("path") == "textcnn_v31_test_copy.pth",
        f"ok={ok} msg={msg} active={ptr}")

    before = open(active, "rb").read()
    bad = os.path.join(tmp_model, "bad.pth")
    open(bad, "wb").write(b"not a torch checkpoint")
    ok2, msg2 = common._deploy_model(bad, 0.9999, "bad", "vocab_v31_kA-F_mse.json", None)
    after = open(active, "rb").read()
    add("加载失败自动回滚原指针", (not ok2) and after == before, f"ok={ok2} msg={msg2}")
finally:
    common.MODEL_SAVE_DIR, common.ACTIVE_MODEL_FILE = old_model_dir, old_active
    common.load_model()
    shutil.rmtree(tmp_model, ignore_errors=True)

out["summary"] = {"total": len(out["cases"]),
                  "passed": sum(1 for x in out["cases"] if x["ok"]),
                  "failed": sum(1 for x in out["cases"] if not x["ok"])}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "deploy_test_result.json"),
                    "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out["summary"], ensure_ascii=False))
