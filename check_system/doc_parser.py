# -*- coding: utf-8 -*-
"""
模块：doc_parser.py
功能：文档解析模块，支持从 .doc / .docx / .pdf / .txt 文件中提取纯文本内容
 依赖库：
   - python-docx  — 解析Word文档（.docx）
   - PyMuPDF(fitz) — 解析PDF文档（.pdf）
   - doc2txt       — 内置 antiword 二进制，解析老版 .doc（不依赖本机Word，可随系统打包分发）
   - pywin32(win32com) — 回退方案：调用本机Word解析 .doc（doc2txt失败时使用）
 主要函数：
   extract_file_text(file_path) — 根据文件扩展名自动选择解析器，返回纯文本
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       .doc 解析方案 A：内置 antiword（doc2txt，免装 Word）
#  二       .doc 解析方案 B：调用本机 Word COM（win32com 回退）
#  三       .docx 解析（python-docx，含表格文本）
#  四       统一解析入口（按扩展名自动选择解析器）
# ═════════════════════════════════════════════════════════════
import os
from docx import Document
import fitz  # PyMuPDF，用于解析 PDF 文件

import logging

logger = logging.getLogger(__name__)


# ── 一、.doc 解析方案A：内置 antiword（doc2txt，免装Word） ──────────────────────
#    用途：用途：用内置 doc2txt（antiword）提取老式 .doc 文本，无需安装 Word
#    包含：包含：doc2txt 调用封装
def _extract_doc_by_doc2txt(file_path):
    """
    用 doc2txt（内置 antiword）解析 .doc 文件。

    优点：antiword 二进制随 doc2txt 包一起安装，不依赖本机 Microsoft Word，
    因此把系统打包发给别人时，对方无需安装 Word 即可解析 .doc。

    参数：
        file_path (str): .doc 文件路径

    返回：
        str: 提取到的纯文本

    异常：
        doc2txt 解析失败时抛出异常（由上层捕获后回退到 Word COM）
    """
    import doc2txt  # 延迟导入
    return doc2txt.extract_text(file_path)


# ── 二、.doc 解析方案B：调用本机 Word（win32com 回退） ───────────────────────────
#    用途：用途：方案 A 失败时调用本机 Word COM（win32com）转换提取，需已安装 Microsoft Word
#    包含：包含：win32com 回退封装
def _extract_doc_by_word(file_path):
    """
    回退方案：用本机 Microsoft Word（COM接口）解析 .doc 文件。

    当 doc2txt/antiword 无法处理某些特殊 .doc 文件时使用。
    要求本机安装有 Microsoft Word。全程 try/finally 保证 Word 进程正常退出。

    参数：
        file_path (str): .doc 文件的绝对路径

    返回：
        str: 提取到的纯文本

    异常：
        ValueError: 本机未安装 Word 或文件打开失败时抛出
    """
    try:
        import win32com.client  # 延迟导入
    except ImportError:
        raise ValueError("本机未安装 pywin32，无法使用 Word 回退解析")

    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0  # 抑制所有弹窗
        abs_path = os.path.abspath(file_path)
        doc = word.Documents.Open(abs_path, False, True, False)  # 只读打开
        text = doc.Content.Text
        return text
    except Exception as e:
        logger.warning("Word COM 回退解析失败 fpath=%s: %s", file_path, e)
        raise ValueError(f"Word 回退解析失败：{str(e)}")
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception as exc:
                logger.debug("关闭 Word 文档失败（不影响解析结果）: %s", exc)
        if word is not None:
            try:
                word.Quit()
            except Exception as exc:
                logger.debug("退出 Word 进程失败（可能残留后台进程）: %s", exc)


# ── 三、.docx 解析（python-docx，含表格文本） ─────────────────────────────────
#    用途：用途：python-docx 提取段落与表格文本
#    包含：包含：docx 提取封装
def extract_doc_text(file_path):
    """
    解析老版 Word 文档（.doc），自动选择最佳解析方案。

    策略：
        1. 优先用 doc2txt（内置 antiword）—— 不依赖本机 Word，可随系统打包分发；
        2. doc2txt 失败时，回退到本机 Word COM 解析（如果本机装了 Word）；
        3. 两种方案都失败时，抛出合并的错误信息。

    参数：
        file_path (str): .doc 文件路径

    返回：
        str: 提取到的纯文本内容

    异常：
        ValueError: 两种方案都失败时抛出
    """
    errors = []

    # 方案1：doc2txt（首选，不依赖 Word）
    try:
        text = _extract_doc_by_doc2txt(file_path)
        if text and len(text.strip()) > 0:
            return text
        errors.append("doc2txt 返回空文本")
    except Exception as e:
        logger.warning("doc2txt 解析失败，将回退 Word COM fpath=%s: %s", file_path, e)
        errors.append(f"doc2txt: {str(e)}")

    # 方案2：回退到本机 Word COM
    try:
        text = _extract_doc_by_word(file_path)
        if text and len(text.strip()) > 0:
            return text
        errors.append("Word COM 返回空文本")
    except Exception as e:
        logger.warning("Word COM 解析失败 fpath=%s: %s", file_path, e)
        errors.append(f"Word COM: {str(e)}")

    # 两种方案都失败
    raise ValueError(f".doc 文件解析失败（已尝试 doc2txt 和 Word 两种方案）：{'; '.join(errors)}")


# ── 四、统一解析入口：按扩展名自动选择解析器 ──────────────────────────────────────────
#    用途：用途：按扩展名分发到对应解析器，返回纯文本；PDF 走 PyMuPDF、txt 自动判断 UTF-8/GBK
#    包含：包含：extract_file_text
def extract_file_text(file_path):
    """
    从 .doc / .docx / .pdf / .txt 文件中提取纯文本内容。
    系统上传文档时自动调用此函数，提取的文本用于后续的查重计算。

    参数：
        file_path (str): 文件的绝对路径或相对路径

    返回：
        str: 提取到的纯文本内容（多段用换行符连接）

    异常：
        ValueError: 文件格式不支持，或PDF解析失败时抛出

    用法示例：
        >>> text = extract_file_text("uploads/homework.docx")
        >>> print(text[:100])
    """
    # 获取文件扩展名并转为小写
    ext = os.path.splitext(file_path)[1].lower()

    # ---- 老版Word文档（.doc）解析 ----
    if ext == ".doc":
        return extract_doc_text(file_path)

    # ---- Word文档（.docx）解析 ----
    elif ext == ".docx":
        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        # 表格内容必须单独提取：python-docx 的 doc.paragraphs 不含表格单元格，
        # 若不遍历 doc.tables，作业中的参数表/配置表将完全丢失参与查重（漏检）
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    full_text.append(" ".join(cells))
        return "\n".join(full_text)

    # ---- PDF文档（.pdf）解析 ----
    elif ext == ".pdf":
        try:
            doc = fitz.open(file_path)
            full_text = []
            for page in doc:
                full_text.append(page.get_text())
            return "\n".join(full_text)
        except Exception as e:
            logger.warning("PDF 解析失败 fpath=%s: %s", file_path, e)
            raise ValueError(f"PDF 文件解析失败：{str(e)}")

    # ---- 纯文本文件（.txt）解析 ----
    elif ext == ".txt":
        try:
            # 优先使用UTF-8编码
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except UnicodeDecodeError:
            # UTF-8失败则尝试GBK编码（Windows中文环境常见）
            with open(file_path, "r", encoding="gbk") as f:
                return f.read()

    # ---- 不支持的格式 ----
    else:
        raise ValueError("不支持的文件格式，请上传 .doc、.docx、.pdf 或 .txt 文件")
