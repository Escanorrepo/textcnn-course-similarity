# -*- coding: utf-8 -*-
"""
题库引导的题目屏蔽机制 · 可运行验证脚本
=========================================
对应论文 4.5 节"题库引导的题目屏蔽机制"的量化评价实验。

设计原则：
  1. 直接调用系统真实实现 check_system.views.common.mask_question_lines()，
     不另写一套掩码算法，保证"论文写的 = 系统跑的"。
  2. 模拟作业覆盖论文所述的四种变体：标准题号、无题号、加发语词"请"、l/i 混淆。
  3. 逐行判定"题目行是否被屏蔽""答案行是否被保留"，输出可复核的明细与汇总。

运行：
  cd D:\\TxtCNN
  .\\.venv\\Scripts\\python.exe tools\\11_题库屏蔽验证\\verify_question_mask.py

输出：
  控制台报告 + mask_result.json（存证文件）
"""
# 论文支撑：题库题干屏蔽机制验证（4.3 节题目屏蔽设计）

import os
import sys
import json
import io

# ── Django 环境（mask_question_lines 依赖 settings.BASE_DIR） ──────────────
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")

import django
django.setup()

from check_system.views.common import mask_question_lines, _load_question_bank  # noqa: E402

# ── 模拟作业：9 个题目行（覆盖四种变体）+ 6 个答案行 ────────────────────────
# 变体说明：
#   题1  标准题号
#   题2  无题号 + 加发语词"请"
#   题3  无题号 + l/i 混淆（题库为 laaS，此处写 IaaS）
#   题4  标准题号 + 修正题库错拼 Neutorn→Neutron
#   题5-9 标准题号
SIM_DOC = """云计算技术作业
班级：人工智能255（专升本） 姓名：张三 序号：01
1.简述云计算的定义。
请简述云计算的特点。
简述IaaS、PaaS、SaaS云计算平台的区别。
4.简述OpenStack中核心组件Keystone、Nova、Glance、Neutron的功能。
5.在VMware虚拟机中，如果宿主主机物理网络的网段为172.10.0.0/24，那么在桥接模式下虚拟机所在的网段是多少？
6.在VMware虚拟机中，如果NAT模式虚拟网络的网段为172.10.0.0/24，那么默认的NAT网关是多少？
7.在VMware虚拟机中，如果仅主机模式虚拟网络的网段为10.0.0.0/24，那么宿主机中虚拟网卡VMnet1的默认IP地址是多少？
8.openEuler操作系统与openEuler开源社区的关系是什么？
9.openEuler操作系统的超级用户的用户名是什么？
答：云计算是一种通过网络按需提供可配置计算资源的服务模式，具有弹性伸缩、按量付费的特点。
答：云计算具有虚拟化、高可靠性、通用性、高可扩展性和按需服务等特点。
答：IaaS提供基础设施，PaaS提供平台，SaaS提供软件，三者依次向上封装。
答：Keystone负责身份认证，Nova负责计算，Glance负责镜像，Neutron负责网络。
答：桥接模式下虚拟机与宿主机处于同一网段，因此为172.10.0.0/24。
答：简述云计算的定义，还应包括资源池化和服务可度量两个特征。"""

# 人工标注：按内容判定行类型，不依赖行号
HEADER_PREFIX = ("云计算技术作业", "班级：")          # 头部信息行（标题/班级姓名序号）
ANSWER_PREFIX = ("答：",)                            # 答案行


def classify_line(line: str):
    """返回 '头部' / '题目' / '答案' / None"""
    s = line.strip()
    if not s:
        return None
    if s.startswith(HEADER_PREFIX):
        return "头部"
    if s.startswith(ANSWER_PREFIX):
        return "答案"
    return "题目"


def main():
    bank = _load_question_bank(None)
    bank_lines = []
    for item in bank:
        for ln in item.get("content", "").split("\n"):
            if ln.strip():
                bank_lines.append(ln.strip())

    masked = mask_question_lines(SIM_DOC, None)

    orig_lines = SIM_DOC.splitlines()
    masked_lines = masked.splitlines()

    rows = []
    q_total = q_masked = 0
    h_total = h_masked = 0
    a_total = a_kept = a_masked = 0

    for i, (o, m) in enumerate(zip(orig_lines, masked_lines)):
        s = o.strip()
        if not s:
            continue
        # 掩码判定：非换行字符是否全部变成空格
        line_masked = (m.strip() == "" and s != "")
        kind = classify_line(o)
        if kind == "头部":
            h_total += 1
            if line_masked:
                h_masked += 1
        elif kind == "题目":
            q_total += 1
            if line_masked:
                q_masked += 1
        elif kind == "答案":
            a_total += 1
            if line_masked:
                a_masked += 1
            else:
                a_kept += 1
        rows.append({
            "line_no": i + 1,
            "kind": kind,
            "masked": line_masked,
            "orig": s,
            "masked_preview": m.strip()[:30] if m.strip() else "(整行变为空格)",
        })

    q_recall = (q_masked / q_total * 100) if q_total else 0.0

    print("=" * 78)
    print("题库引导的题目屏蔽机制 · 验证报告")
    print("=" * 78)
    print("题库来源: config/question_bank/question_bank.json")
    print("题库条目数: %d   题库有效行数: %d" % (len(bank), len(bank_lines)))
    print("系统实现: check_system.views.common.mask_question_lines()")
    print("掩码长度守恒: %s (原文 %d 字符 / 掩码后 %d 字符)"
          % ("是" if len(SIM_DOC) == len(masked) else "否", len(SIM_DOC), len(masked)))
    print()
    print("-" * 78)
    print("%-4s %-5s %-6s %s" % ("行", "类型", "已屏蔽", "内容"))
    print("-" * 78)
    for r in rows:
        print("%-4d %-5s %-6s %s" % (
            r["line_no"], r["kind"],
            "是" if r["masked"] else "否",
            r["orig"][:44]))
    print("-" * 78)
    print()
    print("【头部信息行】总计 %d 行，被正确屏蔽 %d 行" % (h_total, h_masked))
    print("【题目行】总计 %d 行，被正确屏蔽 %d 行，题目屏蔽召回率 %.2f%%"
          % (q_total, q_masked, q_recall))
    print("【答案行】总计 %d 行，完整保留 %d 行，被误屏蔽 %d 行"
          % (a_total, a_kept, a_masked))
    print()

    if a_masked:
        print("被误屏蔽的答案行：")
        for r in rows:
            if r["kind"] == "答案" and r["masked"]:
                print("  行%d: %s" % (r["line_no"], r["orig"]))
        print()

    result = {
        "bank_file": "config/question_bank/question_bank.json",
        "bank_items": len(bank),
        "bank_lines": len(bank_lines),
        "impl": "check_system.views.common.mask_question_lines",
        "length_preserved": len(SIM_DOC) == len(masked),
        "header_total": h_total,
        "header_masked": h_masked,
        "question_total": q_total,
        "question_masked": q_masked,
        "question_recall_pct": round(q_recall, 2),
        "answer_total": a_total,
        "answer_kept": a_kept,
        "answer_masked": a_masked,
        "rows": rows,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mask_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("存证已写入: %s" % out)

    return 0 if (q_recall == 100.0) else 1


if __name__ == "__main__":
    sys.exit(main())
