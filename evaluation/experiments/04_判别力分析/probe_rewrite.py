# -*- coding: utf-8 -*-
"""可行性验证：TextCNN 能否区分「改写文本」与「原文」。

若语义分支对「原文-改写」「原文-无关」给出的余弦相近，说明模型只识别"同主题"，
无法识别"同语义"，则改写样本实验不可行（B 路线失效），需转 A。
"""
# 论文支撑：TextCNN 区分「改写文本/原文」的可行性验证（第 5 章语义改写识别讨论）
import os, sys, json
sys.path.insert(0, r"D:\TxtCNN")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()
import torch
from check_system.views import common
from check_system.text_preprocess import seg_text, filter_stopwords
from check_system.similarity import calc_tfidf_similarity, calc_cosine_similarity
from collections import Counter

common.model = None
common.load_model()

# 三组对照：原文 / 同义改写（字面不同、语义相同）/ 同主题但不同内容
CASES = [
    ("云计算的定义",
     "云计算是一种通过互联网按需提供计算资源的服务模式，用户无需自建和维护硬件，按实际使用量付费。",
     "云端运算指的是一种依托网络、依使用需求弹性供给算力资源的新型服务形态，使用者不必自行搭建底层设施，仅按实际消耗结算。",
     "云计算的分层架构通常划分为基础设施层、平台层与软件层，三层分别面向运维人员、开发者与终端用户。"),
    ("IaaS 与 PaaS 的区别",
     "IaaS 提供服务器、存储、网络等底层硬件资源，用户自行安装操作系统与数据库；PaaS 提供开发运行平台，用户只需部署应用。",
     "基础设施即服务交付的是算力、存储与网络等底层资源，操作系统与数据库由租户自理；平台即服务则连运行环境一并提供，租户仅负责应用部署。",
     "SaaS 直接交付可用的软件，用户通过浏览器访问即可，无需关心底层的服务器、操作系统与中间件。"),
    ("OpenStack 组件",
     "Keystone 负责身份认证与权限管理，Nova 负责虚拟机的生命周期管理，Glance 提供镜像服务，Neutron 管理虚拟网络。",
     "身份认证与权限由 Keystone 承担，虚拟机从创建到销毁由 Nova 调度，镜像的注册与分发归 Glance，虚拟网络的编排归 Neutron。",
     "OpenStack 还包含 Cinder 提供块存储、Swift 提供对象存储，二者共同构成存储层能力。"),
]

def semsim(a, b):
    fa, fb = common.extract_feature(a), common.extract_feature(b)
    if fa is None or fb is None:
        return None
    return float(torch.nn.functional.cosine_similarity(
        torch.tensor(fa).unsqueeze(0), torch.tensor(fb).unsqueeze(0), dim=1).item())

def tfidf(a, b):
    wa, wb = filter_stopwords(seg_text(a)), filter_stopwords(seg_text(b))
    return calc_tfidf_similarity(wa, wb) if wa and wb else 0.0

print(f"{'案例':<20}{'配对':<14}{'语义':>8}{'TF-IDF':>9}")
print("-" * 54)
rows = []
for name, src, rewrite, other in CASES:
    for tag, txt in (("原文↔改写", rewrite), ("原文↔同主题无关", other)):
        s, t = semsim(src, txt), tfidf(src, txt)
        rows.append((name, tag, s, t))
        print(f"{name:<20}{tag:<14}{s:>8.4f}{t:>9.4f}")

rw = [r for r in rows if r[1] == "原文↔改写"]
ot = [r for r in rows if r[1] == "原文↔同主题无关"]
ms_rw = sum(r[2] for r in rw) / len(rw)
ms_ot = sum(r[2] for r in ot) / len(ot)
mt_rw = sum(r[3] for r in rw) / len(rw)
mt_ot = sum(r[3] for r in ot) / len(ot)

print("\n" + "=" * 54)
print(f"语义分支：改写 {ms_rw:.4f}  vs  同主题无关 {ms_ot:.4f}   差值 {ms_rw-ms_ot:+.4f}")
print(f"TF-IDF  ：改写 {mt_rw:.4f}  vs  同主题无关 {mt_ot:.4f}   差值 {mt_rw-mt_ot:+.4f}")
print("\n[判定]")
if ms_rw - ms_ot > 0.05:
    print("  语义分支能区分「改写」与「无关」→ B 路线可行")
else:
    print("  语义分支对两者给出相近分数 → 只识别「同主题」，无法识别「同语义」")
    print("  → 改写样本实验无法凸显 TextCNN 优势，B 路线不成立")
