"""
模块：views/reports.py
功能：报告导出模块：PDF / Word / 选中PDF 查重报告生成
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       PDF 中文字体与样式工具（ReportLab）
#  二       PDF 查重报告（汇总表 + 原文对照高亮）
#  三       Word 查重报告（python-docx）
#  四       批量导出选中记录 PDF
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖

import html
import re

import logging

logger = logging.getLogger(__name__)


# ── 一、PDF 中文字体与样式工具 ───────────────────────────────────────────────
#    用途：用途：注册黑体字体并定义 ReportLab 段落样式，供 PDF 报告统一排版
#    包含：包含：字体注册 / 样式常量
def _register_chinese_font():
    """注册中文字体，返回字体名；Windows 优先黑体，Linux 回退文泉驿/Noto。"""
    font_name = "SimHei"
    # 字体候选按平台优先级排列：Windows 原路径保持第一，Linux 使用发行版自带中文字体
    candidates = [
        "C:\\Windows\\Fonts\\simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for font_path in candidates:
        try:
            pdfmetrics.registerFont(TTFont(font_name, font_path))
            return font_name
        except Exception as exc:
            logger.debug("中文字体候选不可用 fpath=%s: %s", font_path, exc)
            continue
    # 缺字体时降级为 Helvetica（中文会变成方块），必须留痕说明报告排版降级
    logger.warning("中文字体注册失败，报告降级为 Helvetica，候选=%s", candidates)
    return "Helvetica"


def _highlight_text(text, segments, font_name):
    """把文本中的重复片段用黄色背景高亮，返回Paragraph对象列表"""
    if not text:
        return [Paragraph("（无内容）", _get_normal_style(font_name))]
    # 过滤长度<2 与含换行的片段：换行会在按行分段时把 <font> 标签截断
    segs = sorted(
        {s for s in segments if s and len(s) >= 2 and "\n" not in s and "\r" not in s},
        key=len,
        reverse=True,
    )
    # 转义HTML特殊字符
    escaped = html.escape(text)
    if segs:
        # 单次正则扫描替换：逐条 replace 会让后续片段命中已插入的标签，导致 <font> 不闭合
        pattern = "|".join(re.escape(html.escape(s)) for s in segs)
        escaped = re.sub(
            pattern,
            lambda m: '<font backColor="#FFFF00">%s</font>' % m.group(0),
            escaped,
        )
    style = ParagraphStyle(
        "body",
        fontName=font_name,
        fontSize=10,
        leading=16,
        wordWrap="CJK",
    )
    # 分段处理，避免单段过长
    paragraphs = []
    for line in escaped.split("\n"):
        if line.strip():
            paragraphs.append(Paragraph(line, style))
        else:
            paragraphs.append(Spacer(1, 6))
    return paragraphs


# _get_normal_style：报告正文段落样式（字号10/行距16）
def _get_normal_style(font_name):
    return ParagraphStyle(
        "normal",
        fontName=font_name,
        fontSize=10,
        leading=16,
        wordWrap="CJK",
    )


# _get_title_style：报告大标题样式（字号18/行距24）
def _get_title_style(font_name):
    return ParagraphStyle(
        "title",
        fontName=font_name,
        fontSize=18,
        leading=24,
        alignment=1,
        spaceAfter=20,
    )


# _get_heading_style：报告小节标题样式（字号13/行距18）
def _get_heading_style(font_name):
    return ParagraphStyle(
        "heading",
        fontName=font_name,
        fontSize=13,
        leading=18,
        spaceBefore=12,
        spaceAfter=8,
        textColor=colors.HexColor("#1e5bb8"),
    )


# ── 二、PDF 查重报告 ────────────────────────────────────────────────────
#    用途：用途：生成单条记录的 PDF 查重报告——汇总表 + 两份原文的重复片段对照高亮
#    包含：包含：_render_pdf_report / export_pdf
def _render_pdf_report(records, request, title_text, filename):
    """按统一版式生成 PDF 查重报告（供「全部记录」与「选中记录」两个入口共用）。

    参数：
        records (QuerySet|list): 已过滤、已排序的比对记录
        request (HttpRequest): 当前请求（重复片段定位需要按当前用户取题库）
        title_text (str): 报告标题
        filename (str): 下载文件名
    """
    font_name = _register_chinese_font()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
    )
    story = []
    title_style = _get_title_style(font_name)
    heading_style = _get_heading_style(font_name)
    normal_style = _get_normal_style(font_name)

    # 标题
    story.append(Paragraph(title_text, title_style))
    story.append(Paragraph(f"生成时间：{now_local().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
    story.append(Spacer(1, 15))

    records = list(records)
    if not records:
        story.append(Paragraph("暂无比对记录", normal_style))
        doc.build(story)
        buffer.seek(0)
        response = HttpResponse(buffer, content_type="application/pdf")
        response["Content-Disposition"] = f'attachment;filename="{filename}"'
        return response

    # 汇总表
    story.append(Paragraph("一、查重结果汇总", heading_style))
    table_data = [["序号", "文档1", "文档2", "相似度", "相似度等级", "检测时间"]]
    for idx, item in enumerate(records):
        table_data.append([
            str(idx + 1),
            item.doc1.filename,
            item.doc2.filename,
            f"{item.similarity*100:.2f}%",
            item.level,
            local_str(item.detect_time, "%Y-%m-%d %H:%M"),
        ])
    table = Table(table_data, colWidths=[1.2*cm, 3.5*cm, 3.5*cm, 2*cm, 2.2*cm, 3*cm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e5bb8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 15))

    # 每条记录的详细报告
    story.append(Paragraph("二、详细查重报告", heading_style))
    for idx, item in enumerate(records):
        story.append(Paragraph(f"报告 {idx+1}：{item.doc1.filename} vs {item.doc2.filename}", heading_style))

        # 基本信息
        info_data = [
            ["相似度", f"{item.similarity*100:.2f}%", "相似度等级", item.level],
            ["检测时间", local_str(item.detect_time), "重复片段数", str(len(get_repeat_segments(item.doc1, item.doc2, True, request.user.id)))],
        ]
        info_table = Table(info_data, colWidths=[2.5*cm, 4*cm, 2.5*cm, 4*cm])
        info_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), font_name),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f0fe")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#e8f0fe")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 10))

        # 重复片段列表
        segments = get_repeat_segments(item.doc1, item.doc2, True, request.user.id)
        if segments:
            story.append(Paragraph("重复片段：", ParagraphStyle("seg_title", fontName=font_name, fontSize=11, leading=16, spaceAfter=6)))
            for seg_idx, seg in enumerate(seg_texts(segments)[:15]):
                seg_style = ParagraphStyle(
                    "seg_item",
                    fontName=font_name,
                    fontSize=9,
                    leading=14,
                    leftIndent=10,
                    backColor=colors.HexColor("#fff3cd"),
                    borderPadding=4,
                    spaceAfter=3,
                )
                story.append(Paragraph(f"{seg_idx+1}. {seg}", seg_style))
            if len(segments) > 15:
                story.append(Paragraph(f"...共{len(segments)}处重复片段", normal_style))
            story.append(Spacer(1, 10))

        # 原文对照（高亮）
        story.append(Paragraph(f"原文对照 - {item.doc1.filename}：", ParagraphStyle("doc_title", fontName=font_name, fontSize=11, leading=16, spaceAfter=6, textColor=colors.HexColor("#333"))))
        story.extend(_highlight_text(item.doc1.raw_content, seg_texts(segments), font_name))
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"原文对照 - {item.doc2.filename}：", ParagraphStyle("doc_title", fontName=font_name, fontSize=11, leading=16, spaceAfter=6, textColor=colors.HexColor("#333"))))
        story.extend(_highlight_text(item.doc2.raw_content, seg_texts(segments), font_name))

        if idx < len(records) - 1:
            story.append(PageBreak())

    doc.build(story)
    buffer.seek(0)
    response = HttpResponse(buffer, content_type="application/pdf")
    response["Content-Disposition"] = f'attachment;filename="{filename}"'
    return response


@login_required
def export_pdf_report(request):
    """导出PDF查重报告（含原文对照和重复片段高亮）：全部记录或按选中ID导出"""
    records = filter_by_user(request, DetectRecord.objects.all())
    ids = extract_record_ids(request)
    if ids:
        records = records.filter(id__in=ids)
    records = records.order_by("-detect_time")
    return _render_pdf_report(records, request,
                              "课程作业文本相似度检测报告",
                              "课程作业文本相似度检测报告.pdf")


# ── 三、Word 查重报告 ───────────────────────────────────────────────────
#    用途：用途：用 python-docx 生成 Word 版查重报告
#    包含：包含：export_word
@login_required
def export_word_report(request):
    """导出查重报告为Word格式"""
    from docx import Document as DocxDocument
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    records = filter_by_user(request, DetectRecord.objects.all())
    ids = extract_record_ids(request)
    if ids:
        records = records.filter(id__in=ids)
    records = records.order_by("-detect_time")
    if not records.exists():
        return HttpResponse("暂无比对记录", status=400)

    doc = DocxDocument()
    # 标题
    title = doc.add_heading("课程作业文本相似度检测报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 统计信息
    total = records.count()
    avg_sim = records.aggregate(avg=models.Avg("similarity"))["avg"] or 0
    high_count = records.filter(level="高度相似").count()
    doc.add_paragraph(f"报告生成时间：{now_local().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph(f"检测记录总数：{total} 条")
    doc.add_paragraph(f"平均相似度：{avg_sim*100:.2f}%")
    doc.add_paragraph(f"高度相似：{high_count} 条")
    doc.add_paragraph("-" * 50)

    for idx, item in enumerate(records):
        doc.add_heading(f"记录 {idx+1}：{item.doc1.filename} VS {item.doc2.filename}", level=2)
        # 信息表格
        table = doc.add_table(rows=4, cols=2)
        table.style = "Table Grid"
        table.cell(0, 0).text = "相似度"
        table.cell(0, 1).text = f"{item.similarity*100:.2f}%"
        table.cell(1, 0).text = "相似度等级"
        table.cell(1, 1).text = item.level
        table.cell(2, 0).text = "检测时间"
        table.cell(2, 1).text = local_str(item.detect_time)
        table.cell(3, 0).text = "备注"
        table.cell(3, 1).text = item.remark or "无"

        # 重复片段
        segments = get_repeat_segments(item.doc1, item.doc2, True, request.user.id)
        if segments:
            doc.add_paragraph("重复片段：", style="Heading 3")
            for seg_idx, seg in enumerate(seg_texts(segments)[:10]):
                p = doc.add_paragraph()
                run = p.add_run(f"{seg_idx+1}. {seg}")
                run.font.highlight_color = 7  # 黄色高亮
            if len(segments) > 10:
                doc.add_paragraph(f"...共{len(segments)}处重复片段")

        if idx < len(records) - 1:
            doc.add_page_break()

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    response = HttpResponse(buffer, content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    response["Content-Disposition"] = 'attachment;filename="课程作业文本相似度检测报告.docx"'
    return response


# ── 四、批量导出选中记录 PDF ────────────────────────────────────────────────
#    用途：用途：按勾选的记录 ID 列表批量导出 PDF 报告
#    包含：包含：export_selected_pdf
@login_required
def export_selected_pdf(request):
    """批量导出选中记录的PDF查重报告

    版式与「导出全部记录」共用 _render_pdf_report，避免两套渲染逻辑各自演化。
    """
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        data = _load_json_body(request)
        ids = data.get("ids", [])
    except Exception:
        # _load_json_body 内部已做容错，此处仅兜底非预期异常；不用裸 except
        ids = request.POST.getlist("ids[]")
    if not ids:
        return JsonResponse({"code": 400, "msg": "请选择要导出的记录"})

    records = filter_by_user(request, DetectRecord.objects.filter(id__in=ids)).order_by("-detect_time")
    return _render_pdf_report(records, request,
                              "课程作业文本相似度检测报告（选中记录）",
                              "选中记录查重报告.pdf")
