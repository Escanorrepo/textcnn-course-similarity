"""
模块：views/common.py（公共基础层）
功能：公共基础模块：全局状态、模型加载与推理、阈值、训练、题库文本处理、查重片段、通用权限工具
说明：集中放置被各业务视图复用的底层能力与全局状态；
      其他业务模块统一 from .common import * 调用。
"""

# ── 依赖导入：第三方库与 Django 内置组件 ─────────────────────────────────────
import os
import sys
import csv
import json
import re
import io
import torch
import torch.nn as nn
from django.db import models
from collections import Counter
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.utils import timezone
import subprocess
import traceback
from difflib import SequenceMatcher
from threading import Thread
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ── 依赖导入：本项目内部模块（模型 / 解析 / 预处理 / 相似度 / 网络） ─────────────────────
from ..models import Document, DetectRecord, UserProfile, OperationLog, Folder, Announcement, LoginLog
from ..doc_parser import extract_file_text
from ..text_preprocess import seg_text, filter_stopwords, clean_text
from ..similarity import calc_cosine_similarity, calc_tfidf_similarity, find_common_segments_with_pos
from ..textcnn_model import TextCNN

# ── 全局状态：训练标记 / 阈值 / 模型变量 / 路径常量 ─────────────────────────────────
TRAIN_FINISHED = True

# 相似度四档阈值（可在前端“比对阈值”中自定义并持久化到 config）
SIM_THRESHOLD = {
    "high": 0.7,    # >= 此值为高度相似
    "mid": 0.4,     # >= 此值且 < high 为轻度相似
    "basic": 0.2,   # >= 此值且 < mid 为基本相似
                    # < basic 为低相似
}


# 模型与训练脚本路径（全部基于 BASE_DIR，避免硬编码）
BASE_DIR = settings.BASE_DIR
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "model_save")
VOCAB_PATH = os.path.join(MODEL_SAVE_DIR, "vocab.json")
# 默认加载卷积核[2,3,4]的最佳模型
DEFAULT_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "textcnn_best_2_3_4.pth")
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train", "train_textcnn_v2.py")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
word2id = None
model_config = {}
MAX_SEQ_LEN = 32


# ── 题库大全：存储路径与题目归一化正则 ─────────────────────────────────────
QUESTION_BANK_DIR = os.path.join(settings.BASE_DIR, "media", "question_bank")
QUESTION_BANK_FILE = os.path.join(settings.BASE_DIR, "config", "question_bank.json")


# 行首题号编号（1. / 1、 / （1） / 一、 等）
_QB_NUM_PREFIX = re.compile(r"^[\s]*(?:[0-9]{1,2}[\.、](?![0-9])|[0-9]{1,2}\s+(?![0-9.])|[一二三四五六七八九十]+[\.、])\s*")
# 题目开头常见发语词（学生可能多写"请/试/简述"等）
_QB_FILLER = re.compile(r"^(?:请|试|简述|分析|论述|计算|证明|说明|阐述|回答|简答|概述|描述|解释)+")
# 归一化时要删除的所有标点和空白
_QB_PUNCT = re.compile(r"[\.。，,、；;：:！!？?\s（）()\[\]【】\"'“”‘’\-/\\_]")


# ── import * 导出清单：业务模块通过 from .common import * 获得下列全部名字 ─────────────
__all__ = [
    "A4",
    "Announcement",
    "BASE_DIR",
    "Counter",
    "DEFAULT_MODEL_PATH",
    "DetectRecord",
    "Document",
    "Folder",
    "HttpResponse",
    "JsonResponse",
    "LoginLog",
    "MAX_SEQ_LEN",
    "MODEL_SAVE_DIR",
    "OperationLog",
    "PageBreak",
    "Paragraph",
    "ParagraphStyle",
    "QUESTION_BANK_DIR",
    "QUESTION_BANK_FILE",
    "SIM_THRESHOLD",
    "SequenceMatcher",
    "SimpleDocTemplate",
    "Spacer",
    "TRAIN_FINISHED",
    "TRAIN_SCRIPT",
    "TTFont",
    "Table",
    "TableStyle",
    "TextCNN",
    "Thread",
    "User",
    "UserProfile",
    "VOCAB_PATH",
    "_QB_FILLER",
    "_QB_NUM_PREFIX",
    "_QB_PUNCT",
    "_build_qb_norm_lines",
    "_get_qb_file",
    "_get_question_bank_dir",
    "_load_json_body",
    "_load_question_bank",
    "_normalize_match_line",
    "_normalize_qb_text",
    "_qb_line_norm",
    "_qb_norm_list",
    "_save_question_bank",
    "authenticate",
    "calc_cosine_similarity",
    "calc_tfidf_similarity",
    "clean_text",
    "cm",
    "colors",
    "csrf_exempt",
    "csv",
    "datetime",
    "device",
    "ensure_model",
    "extract_feature",
    "extract_file_text",
    "filter_by_user",
    "filter_stopwords",
    "find_common_segments_with_pos",
    "get_level_by_threshold",
    "get_model_info",
    "get_repeat_segments",
    "get_threshold",
    "get_train_log",
    "get_view_mode",
    "io",
    "json",
    "load_model",
    "load_vocab",
    "login",
    "login_required",
    "logout",
    "manage_documents",
    "mask_question_lines",
    "model",
    "model_config",
    "models",
    "nn",
    "os",
    "pdfmetrics",
    "re",
    "redirect",
    "render",
    "seg_text",
    "seg_texts",
    "set_threshold",
    "settings",
    "start_train_api",
    "subprocess",
    "sys",
    "text_to_ids",
    "timezone",
    "torch",
    "traceback",
    "train_status",
    "train_task",
    "visible_documents",
    "word2id",
    "local_str",
    "now_local",
]



# ========================================================================
# 公共函数区（按功能分为十个分区）
# ========================================================================


# ── 〇、北京时间工具（USE_TZ=True 时数据库按 UTC 存储，统一在输出层转北京时间） ─────────────
def local_str(dt, fmt="%Y-%m-%d %H:%M:%S"):
    """把数据库时间字段（USE_TZ=True 时为 UTC）格式化为北京时间字符串；空值返回空串。"""
    if not dt:
        return ""
    try:
        if timezone.is_aware(dt):
            dt = timezone.localtime(dt)  # 按 settings.TIME_ZONE=Asia/Shanghai 转为北京时间
    except Exception:
        pass
    return dt.strftime(fmt)


def now_local():
    """返回当前北京时间（naive datetime），用于“今天/本月”边界、文件名与报告生成时间。"""
    return timezone.localtime(timezone.now()).replace(tzinfo=None)


# ── 一、视图模式与读权限工具 ────────────────────────────────────────────────────


def get_view_mode(request):
    """获取当前视图模式：'self'只看自己，'all'管理员看全部"""
    if request.user.is_staff and request.session.get("view_mode") == "all":
        return "all"
    return "self"


def filter_by_user(request, queryset, user_field="user"):
    """根据视图模式过滤查询集"""
    if get_view_mode(request) == "all":
        return queryset
    return queryset.filter(**{user_field: request.user})


def manage_documents(request, queryset):
    """
    【文档写权限】删除 / 重命名 / 移动 / 打标签 / 编辑 / 排序时统一调用：
      - 教师（is_staff，管理员）拥有所有权限，可管理任意用户上传的文档；
      - 普通用户（学生）只能管理自己上传的文档（账号文件隔离）。
    不依赖“全局视图”开关：教师在任何视图下都能管理文件。
    """
    if request.user.is_staff:
        return queryset
    return queryset.filter(user=request.user)


def visible_documents(request, queryset=None):
    """
    【读权限】当前用户可见的文档：
      - 管理员全局视图(all)：全部文档；
      - 其余情况：自己上传的文档 + 所有公开文件夹内的文档（公开文件夹只读）。
    仅用于列表/下拉/预览/比对等读取场景；删除、改名、移动、编辑等写操作
    仍使用 filter_by_user，只能操作本人文档。
    """
    qs = queryset if queryset is not None else Document.objects.all()
    if get_view_mode(request) == "all":
        return qs
    return qs.filter(models.Q(user=request.user) | models.Q(folder__is_public=True))


def _load_json_body(request):
    """安全解析请求体JSON：非JSON/空体时回退到POST表单，再否则空dict，避免直接抛500"""
    try:
        if request.body:
            return json.loads(request.body) or {}
    except Exception:
        pass
    return request.POST.dict() if request.POST else {}


# ── 二、相似度等级判定 ───────────────────────────────────────────────────────


def get_level_by_threshold(sim_score, user_id=None):
    """根据该用户的阈值判断相似度等级（用户隔离：每个账号独立阈值文件）"""
    th = _load_threshold(user_id)
    if sim_score >= th["high"]:
        return "高度相似", "#dc3545"
    elif sim_score >= th["mid"]:
        return "轻度相似", "#ffc107"
    elif sim_score >= th["basic"]:
        return "基本相似", "#17a2b8"
    else:
        return "低相似", "#28a745"


# ── 三、词表加载与文本编码 ─────────────────────────────────────────────────────


def load_vocab():
    """加载词表文件（vocab.json），返回词到ID的映射字典"""
    global word2id
    if not os.path.exists(VOCAB_PATH):
        word2id = None
        return None
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        word2id = json.load(f)
    return word2id


def text_to_ids(text, max_len=32):
    """文本转token id，用词表映射"""
    if word2id is None:
        load_vocab()
    if word2id is None:
        return [0] * max_len
    words = filter_stopwords(seg_text(text))
    ids = [word2id.get(w, 1) for w in words]
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids += [0] * (max_len - len(ids))
    return ids


# ── 四、TextCNN 模型加载与特征推理 ─────────────────────────────────────────────


def load_model():
    """加载训练好的TextCNN模型权重到内存，支持CPU/GPU自动选择"""
    global model, model_config, MAX_SEQ_LEN
    load_vocab()

    model_path = DEFAULT_MODEL_PATH
    if not os.path.exists(model_path):
        # 兼容旧模型文件名
        old_path = os.path.join(MODEL_SAVE_DIR, "textcnn_best.pth")
        if os.path.exists(old_path):
            model_path = old_path
        else:
            model = None
            return None

    try:
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            # 新格式：包含配置信息
            model_config = {
                "vocab_size": checkpoint.get("vocab_size", 10000),
                "embed_dim": checkpoint.get("embed_dim", 128),
                "filter_sizes": checkpoint.get("filter_sizes", [2, 3, 4]),
                "num_filters": checkpoint.get("num_filters", 64),
                "dropout": checkpoint.get("dropout", 0.3),
            }
            MAX_SEQ_LEN = checkpoint.get("max_seq_len", 32)
            net = TextCNN(**model_config).to(device)
            net.load_state_dict(checkpoint["model_state_dict"])
        else:
            # 旧格式：直接是state_dict（二分类模型，无法用于特征提取）
            model = None
            return None
        net.eval()
        model = net
        return model
    except Exception as e:
        print(f"[Model] 加载失败: {e}")
        traceback.print_exc()
        model = None
        return None


def ensure_model():
    """确保TextCNN模型已加载到内存；返回True=模型可用，False=未训练/加载失败。
    供各查重接口统一调用，避免业务代码直接操作全局model变量。"""
    if model is None:
        load_model()
    return model is not None


def extract_feature(text):
    """用TextCNN提取文本语义特征向量"""
    if model is None:
        load_model()
    if model is None:
        return None
    ids = text_to_ids(text, MAX_SEQ_LEN)
    input_tensor = torch.tensor([ids], dtype=torch.long).to(device)
    with torch.no_grad():
        feat = model(input_tensor)
    return feat.squeeze(0).cpu().numpy()


# ── 五、模型信息查看 ────────────────────────────────────────────────────────


@login_required
def get_model_info(request):
    """获取当前模型信息"""
    model_path = DEFAULT_MODEL_PATH
    model_exists = os.path.exists(model_path)
    model_loaded = model is not None
    file_size = 0
    modify_time = ""
    if model_exists:
        file_size = os.path.getsize(model_path)
        modify_time = datetime.fromtimestamp(os.path.getmtime(model_path)).strftime("%Y-%m-%d %H:%M:%S")
    # 扫描model_save目录下所有模型文件
    all_models = []
    if os.path.exists(MODEL_SAVE_DIR):
        for f in os.listdir(MODEL_SAVE_DIR):
            if f.endswith(".pth"):
                fp = os.path.join(MODEL_SAVE_DIR, f)
                all_models.append({
                    "name": f,
                    "size": os.path.getsize(fp),
                    "modify_time": datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%Y-%m-%d %H:%M:%S"),
                    "is_current": (fp == model_path)
                })
    return JsonResponse({
        "code": 200,
        "model_exists": model_exists,
        "model_loaded": model_loaded,
        "model_name": os.path.basename(model_path) if model_exists else "无",
        "model_path": model_path,
        "file_size": file_size,
        "modify_time": modify_time,
        "device": "GPU (CUDA)" if torch.cuda.is_available() else "CPU",
        "vocab_exists": os.path.exists(VOCAB_PATH),
        "vocab_size": len(word2id) if word2id else 0,
        "all_models": all_models,
        "config": model_config if model_config else {}
    })


# ── 六、比对阈值读写 ────────────────────────────────────────────────────────


# 阈值按用户隔离：config/threshold_<user_id>.json（不传 user_id 用全局阈值文件）
def _get_threshold_file(user_id=None):
    """返回阈值 JSON 文件路径：传入 user_id 用该用户独立文件，否则用全局文件"""
    if user_id:
        return os.path.join(settings.BASE_DIR, "config", f"threshold_{user_id}.json")
    return os.path.join(settings.BASE_DIR, "config", "threshold.json")


def _load_threshold(user_id=None):
    """读取某用户阈值字典（high/mid/basic）；文件不存在返回默认 SIM_THRESHOLD"""
    tfile = _get_threshold_file(user_id)
    if os.path.exists(tfile):
        try:
            with open(tfile, "r", encoding="utf-8") as f:
                d = json.load(f)
            return {
                "high": float(d.get("high", SIM_THRESHOLD["high"])),
                "mid": float(d.get("mid", SIM_THRESHOLD["mid"])),
                "basic": float(d.get("basic", SIM_THRESHOLD["basic"])),
            }
        except Exception:
            pass
    return dict(SIM_THRESHOLD)


def _save_threshold(user_id, high, mid, basic):
    """把某用户的阈值写入独立 JSON 文件"""
    tfile = _get_threshold_file(user_id)
    os.makedirs(os.path.dirname(tfile), exist_ok=True)
    with open(tfile, "w", encoding="utf-8") as f:
        json.dump({"high": high, "mid": mid, "basic": basic}, f, ensure_ascii=False, indent=2)


@login_required
def get_threshold(request):
    """获取当前用户自己的相似度阈值配置"""
    th = _load_threshold(request.user.id)
    return JsonResponse({
        "code": 200,
        "high": th["high"] * 100,
        "mid": th["mid"] * 100,
        "basic": th["basic"] * 100,
    })


@csrf_exempt
@login_required
def set_threshold(request):
    """设置相似度阈值"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        high = float(request.POST.get("high", 70)) / 100.0
        mid = float(request.POST.get("mid", 40)) / 100.0
        basic = float(request.POST.get("basic", 20)) / 100.0
        if high <= mid or mid <= basic or high <= 0 or high > 100 or basic < 0 or basic >= 100:
            return JsonResponse({"code": 400, "msg": "阈值不合法，需满足：高度相似>轻度相似>基本相似"})
        _save_threshold(request.user.id, high, mid, basic)
        OperationLog.objects.create(user=request.user, action="修改阈值", detail=f"高度相似:{high*100}%, 轻度相似:{mid*100}%, 基本相似:{basic*100}%")
        return JsonResponse({"code": 200, "msg": "阈值更新成功"})
    except Exception as e:
        return JsonResponse({"code": 500, "msg": str(e)})


# ── 七、题库读写与文本归一化 ────────────────────────────────────────────────────


def _get_qb_file(user_id=None):
    """返回题库 JSON 文件路径：传入 user_id 用该用户独立文件，否则用全局旧文件（兼容旧数据）"""
    if user_id:
        return os.path.join(settings.BASE_DIR, "config", f"question_bank_{user_id}.json")
    return QUESTION_BANK_FILE


def _get_question_bank_dir(user_id=None):
    """返回题库上传文件目录：传入 user_id 用该用户独立子目录，否则用全局目录（兼容旧数据）"""
    if user_id:
        return os.path.join(settings.BASE_DIR, "media", "question_bank", f"user_{user_id}")
    return QUESTION_BANK_DIR


def _load_question_bank(user_id=None):
    """读取题库列表（JSON文件），返回题库条目列表；user_id 指定则读该用户独立题库文件"""
    qbfile = _get_qb_file(user_id)
    if not os.path.exists(qbfile):
        return []
    try:
        with open(qbfile, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_question_bank(items, user_id=None):
    """保存题库列表到JSON文件；user_id 指定则写入该用户独立题库文件"""
    qbfile = _get_qb_file(user_id)
    os.makedirs(os.path.dirname(qbfile), exist_ok=True)
    with open(qbfile, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _normalize_qb_text(text):
    """标准化题库/文档文本：去编号、去标点、去空格、字符归一化，用于模糊匹配题目"""
    if not text:
        return ""
    t = text.strip()
    # 去掉行首编号（如 "1." "1、" "1 " "（1）" "一、" 等）
    t = re.sub(r"^[\(（]?[0-9一二三四五六七八九十]+[\.、\)）]\s*", "", t)
    # 去掉常见标点和空格
    t = re.sub(r"[\.。，,、；;：:！!？?\s]", "", t)
    return t


def _qb_line_norm(line):
    """
    归一化"一整行"文本，用于题目行识别：
      去行首题号 → 去开头发语词(请/简述等) → 去所有标点空白 → 小写 → l/i统一
    这样"4.请简述OpenStack中的…"和题库"4.简述OpenStack中…"归一化后基本一致。
    """
    t = _QB_NUM_PREFIX.sub("", line)
    t = _QB_FILLER.sub("", t)
    t = _QB_PUNCT.sub("", t)
    return t.lower().replace("l", "i")


def _qb_norm_list(user_id=None):
    """读取题库并归一化为 (原文行, 归一化行) 列表，供行级识别使用；user_id 指定则读该用户题库"""
    out = []
    for item in _load_question_bank(user_id):
        for line in item.get("content", "").split("\n"):
            line = line.strip()
            if len(line) >= 3:
                n = _qb_line_norm(line)
                if len(n) >= 3:
                    out.append((line, n))
    return out


def _normalize_match_line(line):
    """
    归一化"一行"文本，用于题库行与文档行的题目匹配。
    处理：去行首编号、去行首发语词(请/试)、去所有标点空格括号、转小写、l/i视觉统一。
    这样学生在题目里加"请"、改标点、大小写不同、l/i混淆都能匹配上。
    """
    if not line:
        return ""
    t = line.strip()
    # 去行首编号（1. / 1、 / （1） / 一、 等）
    t = re.sub(r"^[\(（]?[0-9一二三四五六七八九十]+[\.、\)）]\s*", "", t)
    # 去行首发语词（学生可能加"请/请问/试/试问"）
    t = re.sub(r"^(请问一下|请问|请你|请|试问一下|试问|试一下|试)\s*", "", t)
    # 去所有标点、空格、括号、引号、斜杠等
    t = re.sub(r"[\.。，,、；;：:！!？?\s（）()\[\]【】\"'“”‘’\-_/\\~～*#]", "", t)
    # 转小写 + l/i 视觉统一（laaS 与 IaaS）
    t = t.lower().replace("l", "i")
    return t


def _build_qb_norm_lines(user_id=None):
    """构建题库归一化题目行列表：[(归一化文本, 是否头部信息行, 原始行)]；user_id 指定则读该用户题库"""
    result = []
    bank = _load_question_bank(user_id)
    for item in bank:
        for line in item.get("content", "").split("\n"):
            line = line.strip()
            if len(line) < 2:
                continue
            is_head = any(kw in line for kw in ["班级", "姓名", "序号", "学号", "专业", "课程"])
            norm = _normalize_match_line(line)
            if len(norm) >= 2:
                result.append((norm, is_head, line))
    return result


# ── 八、题目遮蔽与定位（查重时排除题目） ──────────────────────────────────────────────


def mask_question_lines(content, user_id=None):
    """
    【题库排除核心】按"行"识别题目行，并把题目行替换成等长空格（保留换行符）。

    设计思路（借鉴知网/Turnitin 按结构排除题干的做法）：
      - 题库一行 = 一道题；学生文档也按行切分，逐行判断是不是题目行；
      - 题目行整体变空格，于是这一行不会产生任何公共子串（题目不标黄、不计相似度）；
      - 答案行原样保留，答案之间相同的内容照常标黄；
      - 替换成"等长空格"而非删除，保证字符位置和原文完全对齐，前端在原文里高亮不串位。

    题目行判定：
      1. 头部行（标题、"班级…姓名…序号…"）直接算题目行；
      2. 以题号开头、且与某道题库题相似度达标 → 题目行（可容忍"请"字、拼写小差异）；
      3. 跨行题目延续：上一行题目被行宽截断（结尾对不上题库结尾）时，
         紧跟的非答案、非新题号短行视为题目的后半句，一并掩码。
    返回：掩码后的文本（长度与原文一致，题目行位置为空格）
    """
    if not content:
        return content
    qb_list = _qb_norm_list(user_id)
    if not qb_list:
        return content

    from difflib import SequenceMatcher
    lines = content.splitlines(keepends=True)
    chars = list(content)
    pos = 0
    pending_qn = None  # 正在等待补全的那道题库题（归一化）

    for raw_line in lines:
        plain = raw_line.strip()
        line_len = len(raw_line)
        start, end = pos, pos + line_len
        pos = end
        if not plain:
            pending_qn = None
            continue

        has_num = bool(_QB_NUM_PREFIX.match(raw_line))
        is_answer = plain.startswith("答") or plain.startswith("解")
        n = _qb_line_norm(plain)
        is_header = ("班级" in plain and "姓名" in plain) or ("云计算技术作业" in plain and len(plain) < 15)

        # 与全部题库题比对，取最相似的一道
        best_qn, best_ratio, best_cover = None, 0.0, 0.0
        if len(n) >= 3:
            for _, qn in qb_list:
                ratio = SequenceMatcher(None, n, qn).ratio()
                m = SequenceMatcher(None, qn, n).find_longest_match(0, len(qn), 0, len(n))
                cover = m.size / len(qn)
                if ratio > best_ratio:
                    best_qn, best_ratio, best_cover = qn, ratio, cover

        is_question = False
        if is_header:
            is_question = True
        elif best_ratio >= 0.80:
            is_question = True                                   # 整行高度匹配题库（无编号题目/语序小差异）
        elif best_cover >= 0.90:
            is_question = True                                   # 近乎完整覆盖题目（被行宽截断的题）
        elif has_num and not is_answer and (best_ratio >= 0.5 or best_cover >= 0.6):
            is_question = True                                   # 有标准题号且匹配题库（阈值放宽）
        elif pending_qn is not None and not is_answer and not has_num:
            pr = SequenceMatcher(None, n, pending_qn).ratio()    # 跨行延续只和上一道题比
            if len(n) <= 22 or plain.rstrip().endswith(("？", "?")) or pr >= 0.45:
                is_question = True

        if is_question:
            # 题目行：内容替换为空格，保留 \r \n 换行符
            for k in range(start, end):
                if chars[k] not in "\r\n":
                    chars[k] = " "
            # 判断题目是否被行宽截断：文档行结尾对不上题库结尾 → 等待下一行延续
            if best_qn is not None and not plain.rstrip().endswith(("？", "?", "。", "！", "!")):
                complete = best_qn[-6:] in n[-10:]
                pending_qn = None if complete else best_qn
            else:
                pending_qn = None
        else:
            pending_qn = None

    return "".join(chars)


# ── 九、分词与重复片段提取 ─────────────────────────────────────────────────────


def seg_texts(segments):
    """从带位置的片段结构中取出纯文本列表（供 CSV/PDF 等不需要位置的地方使用）"""
    return [x["text"] if isinstance(x, dict) else x for x in segments]


def get_repeat_segments(doc1, doc2, exclude_qb=True, user_id=None):
    """
    【统一入口·位置感知】计算两份文档用于展示的重复片段，全系统共用。
    流程：
      1. 先按行掩码题库题目（题目行变等长空格，位置与原文一一对应）；
      2. 在掩码文本上求"带字符位置"的公共子串（片段只会落在答案区）；
      3. 用原始原文校验每个区间——只有 raw[起:止] 与片段文本完全一致才保留，
         这样横跨题目掩码区、或题目里的同名词都不会被纳入；
      4. 剔除有效字符(中英数)不足4个的纯标点/空白片段。
    返回 list[dict]：{"text":片段文本, "pos1":[(起,止)...在文档1], "pos2":[...文档2]}
    前端按 pos1/pos2 精确高亮答案区，题目区同名词不会被误标黄。
    """
    c1 = mask_question_lines(doc1.raw_content, user_id) if exclude_qb else doc1.raw_content
    c2 = mask_question_lines(doc2.raw_content, user_id) if exclude_qb else doc2.raw_content
    r1, r2 = doc1.raw_content, doc2.raw_content

    # _valid：二次校验片段是否为有效重复（去首尾空白、剔除过短碎片）
    def _valid(clean, raw, a, b, text):
        seg = clean[a:b]
        lead = len(seg) - len(seg.lstrip())      # 去掉片段前导空白
        trail = len(seg) - len(seg.rstrip())     # 去掉片段尾部空白
        na, nb = a + lead, b - trail
        if na >= nb:
            return None
        if raw[na:nb].casefold() != text.casefold():  # 忽略大小写校验（OpenStack/openstack视为相同）
            return None
        if len(re.findall(r"[一-龥a-zA-Z0-9]", text)) < 4:
            return None
        return (na, nb)

    out = []
    for item in find_common_segments_with_pos(c1, c2):
        text = item["text"].strip()
        if len(re.findall(r"[一-龥a-zA-Z0-9]", text)) < 4:
            continue
        p1, p2 = [], []
        for (a, b) in item["pos1"]:
            pos = _valid(c1, r1, a, b, text)
            if pos:
                p1.append(pos)
        for (a, b) in item["pos2"]:
            pos = _valid(c2, r2, a, b, text)
            if pos:
                p2.append(pos)
        if p1 and p2:
            out.append({"text": text, "pos1": p1, "pos2": p2})
    return out


# ── 十、模型训练（异步子进程） ───────────────────────────────────────────────────


def train_status(request):
    """获取训练状态API（训练中/已完成）"""
    return JsonResponse({"finished": TRAIN_FINISHED})


# train_task：在独立子进程中运行训练脚本，完成后重载模型
def train_task(epochs=10, lr=0.001, filter_sizes="2,3,4"):
    global TRAIN_FINISHED
    python_path = sys.executable
    subprocess.run(
        [python_path, TRAIN_SCRIPT, str(epochs), str(lr), filter_sizes],
        cwd=BASE_DIR,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
    )
    # 训练完成后重新加载模型
    load_model()
    TRAIN_FINISHED = True


@csrf_exempt
def start_train_api(request):
    """启动模型训练API：异步子进程执行训练脚本"""
    global TRAIN_FINISHED
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    if not TRAIN_FINISHED:
        return JsonResponse({"code": 400, "msg": "当前模型正在训练，请勿重复发起！"})
    data = _load_json_body(request)
    epochs = data.get("epochs", 10)
    lr = data.get("lr", 0.001)
    filter_sizes = data.get("filter_sizes", "2,3,4")
    TRAIN_FINISHED = False
    t = Thread(target=train_task, args=(epochs, lr, filter_sizes))
    t.daemon = True
    t.start()
    return JsonResponse({
        "code": 200,
        "msg": "模型训练已在后台启动",
        "model_path": DEFAULT_MODEL_PATH,
    })


@csrf_exempt
def get_train_log(request):
    """获取训练日志API：读取训练输出和曲线图"""
    log_file = os.path.join(BASE_DIR, "train", "train_log.json")
    if not os.path.exists(log_file):
        return JsonResponse({"loss": [], "acc": [], "val_loss": [], "val_acc": []})
    try:
        with open(log_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return JsonResponse(data)
    except:
        return JsonResponse({"loss": [], "acc": [], "val_loss": [], "val_acc": []})
