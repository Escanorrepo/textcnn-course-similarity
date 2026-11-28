# -*- coding: utf-8 -*-
"""测试报告排版工具：供各评测脚本调用，生成本环节的 PDF 报告。

设计说明：
    各评测脚本在跑完计算后，直接调用本模块的「生成报告」输出 PDF，
    使「数据」与「报告」出自同一次运行，避免数据更新而报告未同步的问题。
    版式、字体、图表样式集中在此处维护，各脚本只提供内容。

    脚本位于 tools 的子目录，通过 sys.path 引入本模块：
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from _报告工具 import 生成报告, 段落, 表格, 图表
"""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image)

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"

# ── 中文字体注册（reportlab 排版 + matplotlib 绘图） ──────────────────────
for _idx in (0, 1):
    try:
        pdfmetrics.registerFont(TTFont("CN", FONT_PATH, subfontIndex=_idx))
        break
    except Exception:
        continue

for _f in ("Microsoft YaHei", "SimHei", "SimSun"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ── 版式 ──────────────────────────────────────────────────────────────────
_SS = getSampleStyleSheet()
ST_TITLE = ParagraphStyle("T", parent=_SS["Title"], fontName="CN", fontSize=18,
                          leading=26, alignment=TA_CENTER, spaceAfter=6)
ST_SUB = ParagraphStyle("S", parent=_SS["Normal"], fontName="CN", fontSize=10,
                        leading=16, alignment=TA_CENTER,
                        textColor=colors.HexColor("#666666"), spaceAfter=16)
ST_H = ParagraphStyle("H", parent=_SS["Heading2"], fontName="CN", fontSize=13,
                      leading=20, spaceBefore=12, spaceAfter=6,
                      textColor=colors.HexColor("#1a1a1a"),
                      keepWithNext=True)   # 标题不与其后内容分离到两页
ST_BODY = ParagraphStyle("B", parent=_SS["Normal"], fontName="CN", fontSize=10,
                         leading=17, spaceAfter=6)
ST_NOTE = ParagraphStyle("N", parent=_SS["Normal"], fontName="CN", fontSize=9,
                         leading=15, textColor=colors.HexColor("#555555"))


def 段落(text, style=ST_BODY):
    """生成一段文字；style 可取 ST_BODY / ST_H / ST_NOTE"""
    return Paragraph(text, style)


def 标题(text):
    return Paragraph(text, ST_H)


def 表格(header, rows, widths=None, align_from=1):
    """生成数据表：首行表头，从 align_from 列起居中"""
    data = [header] + rows
    t = Table(data, colWidths=widths, hAlign="CENTER")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "CN"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4e9f0")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#ccd2da")),
        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#9aa5b4")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.HexColor("#9aa5b4")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#fafbfc")]),
    ]
    for c in range(align_from, len(header)):
        style.append(("ALIGN", (c, 0), (c, -1), "CENTER"))
    t.setStyle(TableStyle(style))
    return t


def 图表(draw_fn, width=15.5 * cm, height=7.6 * cm):
    """绘制图表并返回可插入 PDF 的图片对象；draw_fn 接收 matplotlib 的 ax"""
    fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=170)
    draw_fn(ax)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width, height=height)


def 生成报告(out_dir, filename, title, subtitle, blocks):
    """输出 PDF 到指定目录。

    参数：
        out_dir  (str): 输出目录，通常传脚本所在目录
        filename (str): PDF 文件名
        title    (str): 报告主标题
        subtitle (str): 副标题（说明环节）
        blocks   (list): platypus 流式元素列表
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    doc = SimpleDocTemplate(path, pagesize=A4,
                            leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2.0 * cm, bottomMargin=2.0 * cm,
                            title=title, author="文本相似度检测系统")
    story = [Paragraph(title, ST_TITLE), Paragraph(subtitle, ST_SUB)] + list(blocks)
    try:
        doc.build(story)
    except PermissionError:
        # 目标文件正被其他程序打开（如 PDF 阅读器），另存为带时间戳的副本，避免丢失报告
        import time as _t
        alt = os.path.join(out_dir, filename.replace(".pdf", f"_{_t.strftime('%H%M%S')}.pdf"))
        doc2 = SimpleDocTemplate(alt, pagesize=A4,
                                 leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                                 topMargin=2.0 * cm, bottomMargin=2.0 * cm,
                                 title=title, author="文本相似度检测系统")
        doc2.build([Paragraph(title, ST_TITLE), Paragraph(subtitle, ST_SUB)] + list(blocks))
        print(f"\n[报告] {filename} 被占用，已另存为 {os.path.basename(alt)} "
              f"({os.path.getsize(alt)/1024:.0f} KB)")
        return alt
    print(f"\n[报告] {filename}  ({os.path.getsize(path)/1024:.0f} KB)")
    return path
