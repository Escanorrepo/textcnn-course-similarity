"""
模块：views/common.py（公共基础层）
功能：公共基础模块：全局状态、模型加载与推理、阈值、训练、题库文本处理、查重片段、通用权限工具
说明：集中放置被各业务视图复用的底层能力与全局状态；
      其他业务模块统一 from .common import * 调用。
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  前置区   依赖导入（第三方 / 项目内部）/ 全局状态与路径常量 /
#           运行指标采集 / 题库路径与归一化正则 / __all__ 导出清单
#  〇       北京时间工具（数据库 UTC → 界面北京时间）
#  一       视图模式与读权限工具（教师全局 / 学生本人可见性）
#  二       相似度等级判定（按用户阈值分四档）
#  三       词表加载与文本编码
#  四       TextCNN 模型加载与特征推理（核心引擎）
#  五       模型信息查看
#  六       比对阈值读写（按用户隔离 JSON）
#  七       题库读写与文本归一化
#  八       题目遮蔽与定位（查重时排除题干，保留字符位置）
#  九       分词与重复片段提取
#  十       模型训练（异步子进程 + 择优热切换）
# ═════════════════════════════════════════════════════════════

# ── 依赖导入：第三方库与 Django 内置组件 ─────────────────────────────────────
#    用途：集中导入 PyTorch / Django / ReportLab 等外部依赖，供全部业务模块共用
#    包含：import 区（无可执行业务逻辑）
import os
import sys
import csv
import json
import re
import io
import torch
import torch.nn as nn
from django.db import models
from collections import Counter, OrderedDict
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.utils import timezone
import subprocess
import threading
import traceback
import time
import functools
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
#    用途：导入模型网络定义、文档解析、文本预处理与相似度算法等项目内部模块
#    包含：textcnn_model / doc_parser / text_preprocess / similarity
from ..models import Document, DetectRecord, UserProfile, OperationLog, Folder, Announcement, LoginLog
from ..doc_parser import extract_file_text
from ..text_preprocess import seg_text, filter_stopwords, clean_text, seg_text_full
from ..similarity import (calc_cosine_similarity, calc_tfidf_similarity,
                          find_common_segments_vectorized)
from ..textcnn_model import TextCNN
from ..textcnn_model_v3 import TextCNNv3

import logging

logger = logging.getLogger(__name__)

# ── 全局状态：训练标记 / 阈值 / 模型变量 / 路径常量 ─────────────────────────────────
#    用途：定义模型与词向量路径、训练状态标记、融合阈值、推理常量等模块级全局变量
#    包含：SIM_THRESHOLD / MODEL_SAVE_DIR / ACTIVE_MODEL_FILE / MAX_SEQ_LEN / TRAIN_FINISHED / TRAIN_RESULT
TRAIN_FINISHED = True
# 最近一次训练的结论：是否上线、新/旧验证准确率、上线权重文件名（供前端展示）
TRAIN_RESULT = {}

# 相似度四档阈值（可在前端“比对阈值”中自定义并持久化到 config）
SIM_THRESHOLD = {
    "high": 0.82,   # >= 此值为高度相似
    "mid": 0.72,    # >= 此值且 < high 为轻度相似
    "basic": 0.58,  # >= 此值且 < mid 为基本相似
                    # < basic 为低相似
}
# 说明：该默认值随融合权重同步标定。语义分支输出集中在 0.90~0.97，权重取 0.45 时
# 综合分整体上移，若沿用 0.70/0.40/0.20 会使 63% 的样本落入「高度相似」，四档退化为两档。
# 上表按域内标注集的分位分布确定（高度≈P85、轻度≈P50、基本≈P25）。
# 用户自定义阈值存于各自配置文件，不受此默认值影响。


# 模型与训练脚本路径（全部基于 BASE_DIR，避免硬编码）
BASE_DIR = settings.BASE_DIR
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "model_save")
DEFAULT_VOCAB_PATH = os.path.join(MODEL_SAVE_DIR, "vocab.json")
VOCAB_PATH = DEFAULT_VOCAB_PATH
DEFAULT_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "textcnn_v31_best.pth")
# 训练上线指针：记录“当前对外提供推理服务”的权重。存在且文件有效时优先于默认权重，
# 便于训练后择优上线，同时保留 textcnn_v31_best.pth 作为论文/回退基线，不被覆盖。
ACTIVE_MODEL_FILE = os.path.join(MODEL_SAVE_DIR, "active_model.json")
# 训练脚本改用 v3.1（与线上权重同架构；--filter 支持 [2]/[2,3]/[2,3,4]）
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train", "train_v31.py")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
word2id = None
model_config = {}
MAX_SEQ_LEN = 32
# 语义分支分词模式：v3 架构=True（保留单字与停用词），v2 架构=False（沿用旧逻辑）
SEMANTIC_FULL_CUT = False
# 长文本分块参数：语义特征在超过 MAX_SEQ_LEN 时按窗口切分，最多取 CHUNK_MAX 块后取均值。
# 取 12 的依据：1800 字作业约 700 词，12 块可覆盖约 55% 文本，批量前向耗时与单块相当（实测 3ms）。
CHUNK_MAX = 12

# ── 运行指标（供 /api/metrics/ 暴露，进程内累计，重启清零） ────────────────────
#    用途：进程内累计查重次数与响应耗时分布（重启清零），供 /api/metrics/ 与健康检查读取
#    包含：record_detect_time / metrics_snapshot / _METRICS_LOCK
# 目的：性能优化不能只靠"感觉快了"，需要一个可查询的客观口径。
# 只记录两两/全库查重的耗时分位与次数，不记录任何文档内容。
_START_TS = time.time()
_METRICS_LOCK = threading.Lock()
_METRICS = {
    "detect_count": 0,        # 累计查重次数
    "detect_total_ms": 0.0,   # 累计耗时
    "detect_max_ms": 0.0,     # 单次最大耗时
    "detect_last_ms": 0.0,    # 最近一次耗时
    "detect_samples": [],     # 最近 200 次耗时样本（用于分位）
}


def record_detect_time(elapsed_ms):
    """记录一次查重耗时（毫秒）。由 detect 视图在业务完成后调用。"""
    with _METRICS_LOCK:
        _METRICS["detect_count"] += 1
        _METRICS["detect_total_ms"] += elapsed_ms
        _METRICS["detect_max_ms"] = max(_METRICS["detect_max_ms"], elapsed_ms)
        _METRICS["detect_last_ms"] = elapsed_ms
        samples = _METRICS["detect_samples"]
        samples.append(elapsed_ms)
        if len(samples) > 200:
            del samples[:-200]


def metrics_snapshot():
    """返回运行指标快照：查重次数/平均/最大值/P95 + 题库缓存命中率。"""
    with _METRICS_LOCK:
        n = _METRICS["detect_count"]
        total = _METRICS["detect_total_ms"]
        mx = _METRICS["detect_max_ms"]
        last = _METRICS["detect_last_ms"]
        samples = sorted(_METRICS["detect_samples"])

    def pct(p):
        if not samples:
            return None
        idx = min(len(samples) - 1, int(round((len(samples) - 1) * p)))
        return round(samples[idx], 1)

    cache = _qb_norm_list_cached.cache_info()
    hits, misses = cache.hits, cache.misses
    hit_rate = round(hits / (hits + misses), 4) if (hits + misses) else None

    return {
        "uptime_seconds": round(time.time() - _START_TS, 1),
        "detect": {
            "count": n,
            "avg_ms": round(total / n, 1) if n else None,
            "max_ms": round(mx, 1) if n else None,
            "last_ms": round(last, 1) if n else None,
            "p50_ms": pct(0.50),
            "p95_ms": pct(0.95),
            "sample_size": len(samples),
        },
        "question_bank_cache": {
            "hits": hits, "misses": misses,
            "hit_rate": hit_rate,
            "entries": cache.currsize, "capacity": cache.maxsize,
        },
        "model": {
            "loaded": model is not None,
            "arch": (model_config or {}).get("arch", "unknown"),
            "vocab_size": (model_config or {}).get("vocab_size"),
            "max_seq_len": MAX_SEQ_LEN,
            "semantic_cut_full": SEMANTIC_FULL_CUT,
            "device": str(device),
        },
    }


# ── 题库大全：存储路径与题目归一化正则 ─────────────────────────────────────
#    用途：定义题库文件与上传目录路径，及题目行的编号/引导词/标点归一化正则
#    包含：QUESTION_BANK_FILE / QUESTION_BANK_DIR / _QB_NUM_PREFIX / _QB_FILLER / _QB_PUNCT
QUESTION_BANK_DIR = os.path.join(settings.BASE_DIR, "media", "question_bank")
QUESTION_BANK_FILE = os.path.join(settings.BASE_DIR, "config", "question_bank", "question_bank.json")


# 行首题号编号（1. / 1、 / （1） / 一、 等）
_QB_NUM_PREFIX = re.compile(r"^[\s]*(?:[0-9]{1,2}[\.、](?![0-9])|[0-9]{1,2}\s+(?![0-9.])|[一二三四五六七八九十]+[\.、])\s*")
# 题目开头常见发语词（学生可能多写"请/试/简述"等）
_QB_FILLER = re.compile(r"^(?:请|试|简述|分析|论述|计算|证明|说明|阐述|回答|简答|概述|描述|解释)+")
# 归一化时要删除的所有标点和空白
_QB_PUNCT = re.compile(r"[\.。，,、；;：:！!？?\s（）()\[\]【】\"'“”‘’\-/\\_]")


# ── import * 导出清单：业务模块通过 from .common import * 获得下列全部名字 ─────────────
#    用途：声明 from .common import * 可见的全部符号（业务模块统一从公共层取依赖）
#    包含：__all__（约 104 项）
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
    "extract_record_ids",
    "_QB_FILLER",
    "_QB_NUM_PREFIX",
    "_QB_PUNCT",
    "_get_qb_file",
    "_get_question_bank_dir",
    "_get_threshold_file",
    "_load_json_body",
    "_load_question_bank",
    "_normalize_match_line",
    "_qb_line_norm",
    "_qb_norm_list",
    "_qb_norm_list_cached",
    "_save_question_bank",
    "authenticate",
    "calc_char_ngram_similarity",
    "calc_cosine_similarity",
    "calc_tfidf_similarity",
    "clean_text",
    "cm",
    "colors",
    "csrf_exempt",
    "csv",
    "datetime",
    "device",
    "DOC_FEATURE_CACHE",
    "doc_features",
    "ensure_model",
    "extract_feature",
    "extract_file_text",
    "filter_by_user",
    "filter_stopwords",
    "find_common_segments_vectorized",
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
    "metrics_snapshot",
    "model",
    "model_config",
    "models",
    "nn",
    "os",
    "pdfmetrics",
    "re",
    "redirect",
    "render",
    "record_detect_time",
    "seg_text",
    "seg_texts",
    "set_threshold",
    "settings",
    "start_train_api",
    "subprocess",
    "sys",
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
#    用途：数据库按 UTC 存储，输出层统一转换为北京时间字符串
#    包含：local_str / now_local
def local_str(dt, fmt="%Y-%m-%d %H:%M:%S"):
    """把数据库时间字段（USE_TZ=True 时为 UTC）格式化为北京时间字符串；空值返回空串。"""
    if not dt:
        return ""
    try:
        if timezone.is_aware(dt):
            dt = timezone.localtime(dt)  # 按 settings.TIME_ZONE=Asia/Shanghai 转为北京时间
    except Exception as exc:
        # 非预期的时间类型（如自定义对象）在展示层降级为原值，留痕便于排查数据来源
        logger.debug("local_str 时间转换失败，按原值输出: %s", exc)
    return dt.strftime(fmt)


def now_local():
    """返回当前北京时间（naive datetime），用于“今天/本月”边界、文件名与报告生成时间。"""
    return timezone.localtime(timezone.now()).replace(tzinfo=None)


# ── 一、视图模式与读权限工具 ────────────────────────────────────────────────────
#    用途：区分"全部/我的"视图模式，为各查询集叠加教师全局可见 / 学生仅本人可见的权限过滤，并解析 JSON 请求体与记录 ID 列表
#    包含：get_view_mode / filter_by_user / manage_documents / visible_documents / _load_json_body / extract_record_ids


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
    except Exception as exc:
        # 合法但不规范的请求体（非 JSON）：回退表单解析。DEBUG 级留痕，避免刷屏
        logger.debug("请求体非合法 JSON，回退表单解析: %s", exc)
    return request.POST.dict() if request.POST else {}


def extract_record_ids(request):
    """从请求中提取记录ID列表：支持 JSON {ids:[...]}、表单 ids/ids[]、GET ?ids=1,2"""
    raw = []
    try:
        if request.method == "POST":
            if "application/json" in (request.content_type or ""):
                raw = _load_json_body(request).get("ids") or []
            else:
                raw = request.POST.getlist("ids[]") or request.POST.getlist("ids")
        else:
            raw = request.GET.get("ids", "").split(",")
    except Exception as exc:
        # 参数格式异常时按空列表处理，避免影响后续批量操作的整体响应
        logger.warning("批量操作 ID 解析失败，按空列表处理: %s", exc)
        raw = []
    ids = []
    for item in raw:
        s = str(item).strip()
        if s.isdigit():
            ids.append(int(s))
    return ids


# ── 二、相似度等级判定 ───────────────────────────────────────────────────────
#    用途：按当前用户的阈值配置把 0~1 融合相似度转换为高度/轻度/基本/低相似四档等级
#    包含：get_level_by_threshold


def get_level_by_threshold(sim_score, user_id=None, regime_high=None):
    """根据该用户的阈值判断相似度等级（用户隔离：每个账号独立阈值文件）。

    参数：
        sim_score (float)   — 综合相似度（0~1）
        user_id (int)       — 用户 ID，用于读取其自定义阈值
        regime_high (float, 可选) — 按文档粒度标定的高相似阈值。仅当该用户
                              未自定义阈值（其 high 等于系统默认值）时才采用，
                              避免覆盖用户自己的设置。

    说明：融合权重按文档粒度分档，阈值须与之配套——实测同一批数据换一套权重，
         最优阈值可从 0.810 漂到 0.945，用错阈值会使 F1 大幅下滑。
         因此调用方应把 pick_regime_threshold(avg_len) 传入本参数。
    """
    th = _load_threshold(user_id)
    high = th["high"]
    if regime_high is not None and abs(float(high) - SIM_THRESHOLD["high"]) < 1e-9:
        high = float(regime_high)
    if sim_score >= high:
        return "高度相似", "#dc3545"
    elif sim_score >= th["mid"]:
        return "轻度相似", "#ffc107"
    elif sim_score >= th["basic"]:
        return "基本相似", "#17a2b8"
    else:
        return "低相似", "#28a745"


# ── 三、词表加载与文本编码 ─────────────────────────────────────────────────────
#    用途：加载 word2id 词表 JSON，为推理与训练提供文本到词索引序列的编码能力
#    包含：load_vocab


def load_vocab(path=None):
    """加载词表文件，返回词到ID的映射字典。
    path 缺省时使用 VOCAB_PATH；加载 v3 模型时会传入权重中记录的词表文件，
    以保证词表与模型严格对应（v2 架构不含单字，v3 架构含单字；词表规模以权重
    内记录的 vocab_size 为准，当前训练脚本与线上权重均为 30000，旧 v2 权重为 10000）。"""
    global word2id, VOCAB_PATH
    use_path = path or VOCAB_PATH
    if not os.path.exists(use_path):
        word2id = None
        return None
    with open(use_path, "r", encoding="utf-8") as f:
        word2id = json.load(f)
    if path:
        VOCAB_PATH = path
    return word2id


# 说明：论文第3章引用的 text_to_ids 为训练链路的编码函数，
# 位于 train/train_textcnn_v2.py 的 PairDataset 类（真实被训练流程调用）。
# 系统侧此前的同名副本（无人调用）已移除；线上推理编码由 extract_feature
# 内部的 to_padded 完成，二者逻辑同源（分词→查词表→UNK→截断/补零）。

# ── 四、TextCNN 模型加载与特征推理 ─────────────────────────────────────────────
#    用途：按 active_model.json 指针加载线上权重与匹配词表，把文本批量编码为语义特征向量；含双重检查锁的线程安全模型装载与失败回落机制
#    包含：_load_vocab_for_checkpoint / get_active_model_path / load_model / ensure_model / extract_feature


def _load_vocab_for_checkpoint(checkpoint):
    """加载与权重严格对应的词表。

    优先使用权重内记录的 vocab_file（训练时一并产出），保证「模型结构」与
    「词表规模」同源；权重未记录词表文件名时回落默认 vocab.json。
    回落时先清空全局 word2id，避免沿用上一个已加载模型的词表——
    词表规模与嵌入层不匹配会导致词ID越界，在 GPU 上表现为 CUDA 断言失败。
    """
    global word2id
    word2id = None
    vf = checkpoint.get("vocab_file")
    target = os.path.join(MODEL_SAVE_DIR, vf) if vf else DEFAULT_VOCAB_PATH
    if vf and not os.path.exists(target):
        print(f"[Model] 权重指定的词表不存在（{vf}），回落默认词表")
        target = DEFAULT_VOCAB_PATH
    load_vocab(target)
    return word2id


def get_active_model_path():
    """返回当前应加载的权重路径：优先上线指针，其次默认权重。

    指针文件只允许写 model_save 下的文件名（basename），避免被写成任意路径；
    指针存在但文件缺失/损坏时回落默认权重，保证服务不会因指针失效起不来。
    """
    if os.path.exists(ACTIVE_MODEL_FILE):
        try:
            with open(ACTIVE_MODEL_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)
            name = os.path.basename(str(meta.get("path", "")))
            candidate = os.path.join(MODEL_SAVE_DIR, name)
            if name and os.path.exists(candidate):
                return candidate
            logger.warning("上线指针指向的权重不存在（%s），回落默认权重", name)
        except Exception as e:
            logger.exception("读取上线指针失败，回落默认权重: %s", e)
    return DEFAULT_MODEL_PATH


def load_model():
    """加载训练好的 TextCNN 权重到内存，支持 CPU/GPU 自动选择。

    加载流程：
        1. 定位权重文件（默认模型优先，兼容旧文件名 textcnn_best.pth）；
        2. 读取 checkpoint 并判断格式（需含 model_state_dict 元数据）；
        3. 依据 checkpoint 记录的词表文件加载词表，并校验词表规模；
        4. 按 checkpoint 声明的架构（v2 / v3）构建网络并载入权重；
        5. 设置语义分支分词模式（v3 保留单字与停用词，v2 沿用旧逻辑）。

    返回：
        torch.nn.Module | None：加载成功返回模型实例；文件缺失、格式不兼容或
        加载异常时返回 None，由调用方（ensure_model）决定降级行为。
    """
    global model, model_config, MAX_SEQ_LEN, SEMANTIC_FULL_CUT, word2id

    model_path = get_active_model_path()
    if not os.path.exists(model_path):
        old_path = os.path.join(MODEL_SAVE_DIR, "textcnn_best.pth")
        if not os.path.exists(old_path):
            model = None
            return None
        model_path = old_path

    try:
        checkpoint = torch.load(model_path, map_location=device)
        if not (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint):
            # 旧格式权重直接是 state_dict，不含词表与结构元数据，无法用于特征抽取
            print("[Model] 权重为旧格式（缺少元数据），无法用于特征抽取")
            model = None
            return None

        model_config = {
            # 兜底值与当前训练脚本/线上权重一致（30000）；旧权重均在 checkpoint 内自带 vocab_size，不依赖此值
            "vocab_size": checkpoint.get("vocab_size", 30000),
            "embed_dim": checkpoint.get("embed_dim", 128),
            "filter_sizes": checkpoint.get("filter_sizes", [2, 3, 4]),
            "num_filters": checkpoint.get("num_filters", 64),
            "dropout": checkpoint.get("dropout", 0.3),
        }
        MAX_SEQ_LEN = checkpoint.get("max_seq_len", 32)
        arch = checkpoint.get("arch", "v2")

        # 词表先行：v3 的嵌入层规模以实际词表为准
        vocab = _load_vocab_for_checkpoint(checkpoint)
        vocab = vocab or {}
        if arch == "v3":
            if len(vocab) != model_config["vocab_size"]:
                raise ValueError(
                    f"词表规模与权重不一致：词表 {len(vocab)} 项，权重声明 "
                    f"{model_config['vocab_size']} 项；请确认 vocab_file 与 .pth 同源")
            net = TextCNNv3.from_checkpoint(checkpoint, len(vocab))
        else:
            net = TextCNN(**model_config)
            if len(vocab) and len(vocab) != model_config["vocab_size"]:
                print(f"[Model] 警告：v2 词表 {len(vocab)} 项与权重声明 "
                      f"{model_config['vocab_size']} 项不一致，可能出现未登录词")

        # 统一迁移到目标设备：CPU/GPU 混用会在 embedding 索引时触发
        # "Expected all tensors to be on the same device"
        net = net.to(device)
        net.load_state_dict(checkpoint["model_state_dict"])
        net.eval()

        model = net
        SEMANTIC_FULL_CUT = (arch == "v3")
        model_config["arch"] = arch          # 供模型信息页与运行指标展示
        model_config["model_file"] = os.path.basename(model_path)
        model_config["best_acc"] = checkpoint.get("best_acc")

        # 预热：首次 CUDA 前向需初始化上下文并编译 kernel（实测约 170ms）。
        # 若不在此预热，服务的第一个查重请求将独自承担这段初始化开销，
        # 表现为"第一次查重很慢、之后很快"。
        try:
            _warm = torch.zeros((2, MAX_SEQ_LEN), dtype=torch.long, device=device)
            with torch.no_grad():
                net(_warm)
            if getattr(device, "type", "") == "cuda":
                torch.cuda.synchronize()
        except Exception as _warm_err:
            logger.warning("模型预热失败（不影响功能）: %s", _warm_err)

        print(f"[Model] 已加载 {os.path.basename(model_path)}  arch={arch}  "
              f"词表={len(vocab)}  设备={device}")
        return model
    except Exception as e:
        # 模型加载失败会使语义分支静默降级，须留痕以便排查
        logger.exception("[Model] 加载失败: %s", e)
        traceback.print_exc()
        model = None
        return None


_MODEL_LOCK = threading.Lock()


def ensure_model():
    """确保 TextCNN 模型已加载到内存；返回 True=可用，False=未训练或加载失败。

    供各查重接口统一调用，避免业务代码直接操作全局 model 变量。
    采用双重检查加锁：Django 以多线程方式处理请求，若多个请求同时发现模型未加载，
    会对同一份权重文件重复读取与构建（单次约 15MB），既浪费内存也可能造成显存抖动。
    首次检查避免加锁开销，加锁后的二次检查保证只加载一次。
    """
    global model
    if model is not None:
        return True
    with _MODEL_LOCK:
        if model is None:
            load_model()
    return model is not None


def extract_feature(text):
    """用TextCNN提取文本语义特征向量（支持长文本分块池化）。

    背景：TextCNN 输入长度固定为 MAX_SEQ_LEN（32 词）。课程作业正文通常数百至
    数千词，若仅取前 32 词，实际只用到全文的百分之几，且开头多为"班级/姓名/题目"
    等格式模板，导致不同文档的特征向量高度雷同、余弦接近 1，语义分支失去判别力。
    实测 1800 字的作业，前 32 词仅占 4.5%，10 组真实作业对的语义相似度全部大于 0.998。

    处理：将全文按 MAX_SEQ_LEN 等间隔切分为至多 CHUNK_MAX 个窗口，覆盖全文，
    批量前向后对各块特征取平均，得到文档级向量。批量前向使耗时与单窗口基本持平。
    """
    if model is None:
        load_model()
    if model is None:
        return None

    words = seg_text_full(text) if SEMANTIC_FULL_CUT else filter_stopwords(seg_text(text))
    if not words:
        return None

    def to_padded(ws):
        ids = [word2id.get(w, 1) if word2id else 1 for w in ws][:MAX_SEQ_LEN]
        return ids + [0] * (MAX_SEQ_LEN - len(ids))

    n = len(words)
    if n <= MAX_SEQ_LEN:
        chunks = [to_padded(words)]
    else:
        k = min(CHUNK_MAX, max(2, (n + MAX_SEQ_LEN - 1) // MAX_SEQ_LEN))
        step = max(1, (n - MAX_SEQ_LEN) // (k - 1))
        starts = [min(i * step, n - MAX_SEQ_LEN) for i in range(k)]
        chunks = [to_padded(words[s:s + MAX_SEQ_LEN]) for s in starts]

    input_tensor = torch.tensor(chunks, dtype=torch.long).to(device)
    with torch.no_grad():
        feats = model(input_tensor)          # [K, dim]
    return feats.mean(dim=0).cpu().numpy()   # 块级平均池化


# ── 五、模型信息查看 ────────────────────────────────────────────────────────
#    用途：汇总当前模型文件名、大小、运行设备（GPU/CPU）、词表规模与架构等展示信息
#    包含：get_model_info


@login_required
def get_model_info(request):
    """获取当前模型信息（以实际上线权重为准，而非固定默认文件）"""
    model_path = get_active_model_path()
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
        "vocab_exists": bool(word2id),
        "vocab_size": len(word2id) if word2id else 0,
        "all_models": all_models,
        "config": model_config if model_config else {}
    })


# ── 六、比对阈值读写 ────────────────────────────────────────────────────────
#    用途：按用户隔离读写相似度阈值 JSON（config/threshold/），保存后查重即时按新阈值分级
#    包含：_get_threshold_file / _load_threshold / _save_threshold / get_threshold / set_threshold


# 阈值按用户隔离：config/threshold_<user_id>.json（不传 user_id 用全局阈值文件）
def _get_threshold_file(user_id=None):
    """返回阈值 JSON 文件路径：传入 user_id 用该用户独立文件，否则用全局文件"""
    if user_id:
        return os.path.join(settings.BASE_DIR, "config", "threshold", f"threshold_{user_id}.json")
    return os.path.join(settings.BASE_DIR, "config", "threshold", "threshold.json")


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
        except Exception as exc:
            # 阈值文件损坏/格式异常：降级为默认阈值，同时留痕说明实际使用口径
            logger.warning("阈值文件读取失败，回退默认阈值（用户=%s 文件=%s）: %s",
                           user_id, tfile, exc)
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
    # 内部以 0~1 存储，前端按百分数展示；round 避免 0.58*100 产生 57.99999999999999
    def pct(v):
        return round(float(v) * 100, 1)

    return JsonResponse({
        "code": 200,
        "high": pct(th["high"]),
        "mid": pct(th["mid"]),
        "basic": pct(th["basic"]),
    })


@login_required
def set_threshold(request):
    """设置相似度阈值"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        # 缺省值必须与系统默认阈值一致（历史版本曾硬编码 70/40/20，
        # 会导致 JSON 方式请求在参数缺失时静默写入旧口径，与 SIM_THRESHOLD 脱节）
        high = float(request.POST.get("high", SIM_THRESHOLD["high"] * 100)) / 100.0
        mid = float(request.POST.get("mid", SIM_THRESHOLD["mid"] * 100)) / 100.0
        basic = float(request.POST.get("basic", SIM_THRESHOLD["basic"] * 100)) / 100.0
        if high <= mid or mid <= basic or high <= 0 or high > 1 or mid > 1 or basic < 0 or basic >= 1:
            return JsonResponse({"code": 400, "msg": "阈值不合法，各项应为0~100的数值且满足：高度相似>轻度相似>基本相似"})
        _save_threshold(request.user.id, high, mid, basic)
        OperationLog.objects.create(user=request.user, action="修改阈值", detail=f"高度相似:{high*100}%, 轻度相似:{mid*100}%, 基本相似:{basic*100}%")
        logger.info("修改阈值 用户=%s 高度=%.0f%% 轻度=%.0f%% 基本=%.0f%%",
                    request.user.username, high * 100, mid * 100, basic * 100)
        return JsonResponse({"code": 200, "msg": "阈值更新成功"})
    except ValueError:
        return JsonResponse({"code": 400, "msg": "阈值必须为数字"})
    except Exception as e:
        # 写文件失败（权限/磁盘）等非预期异常：留堆栈，同时告知前端具体原因
        logger.exception("保存阈值失败 用户=%s: %s", getattr(request.user, "username", "?"), e)
        return JsonResponse({"code": 500, "msg": str(e)})


# ── 七、题库读写与文本归一化 ────────────────────────────────────────────────────
#    用途：题库 JSON 的按用户读写（config/question_bank/），以及题目行的归一化与向量化缓存
#    包含：_get_qb_file / _load_question_bank / _save_question_bank / _qb_line_norm / _qb_norm_list


def _get_qb_file(user_id=None):
    """返回题库 JSON 文件路径：传入 user_id 用该用户独立文件，否则用全局旧文件（兼容旧数据）"""
    if user_id:
        return os.path.join(settings.BASE_DIR, "config", "question_bank", f"question_bank_{user_id}.json")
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
    except Exception as exc:
        # 题库文件损坏：按空题库处理（不掩码任何行），并明确记录以免"题目突然不屏蔽"无法定位
        logger.warning("题库文件读取失败，本轮按空题库处理（用户=%s 文件=%s）: %s",
                       user_id, qbfile, exc)
        return []


def _save_question_bank(items, user_id=None):
    """保存题库列表到JSON文件；user_id 指定则写入该用户独立题库文件"""
    qbfile = _get_qb_file(user_id)
    os.makedirs(os.path.dirname(qbfile), exist_ok=True)
    with open(qbfile, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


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


@functools.lru_cache(maxsize=32)
def _qb_norm_list_cached(user_id, mtime, size):
    """题库归一化结果的内存缓存（内部实现）。

    缓存键包含 user_id 与题库文件的 (mtime, size)：题库一改，键即变化，
    旧缓存自然失效，无需手工清理，也不会读到过期题库。
    返回 tuple 而非 list：lru_cache 需要不可变键值语义，避免调用方误改缓存内容。
    """
    out = []
    for item in _load_question_bank(user_id):
        for line in item.get("content", "").split("\n"):
            line = line.strip()
            if len(line) >= 3:
                n = _qb_line_norm(line)
                if len(n) >= 3:
                    out.append((line, n))
    return tuple(out)


def _qb_norm_list(user_id=None):
    """读取题库并归一化为 (原文行, 归一化行) 列表，供行级识别使用；user_id 指定则读该用户题库。

    性能说明：题库归一化每次都要遍历全部题库行并跑正则，原实现每份文档查重都重算一遍
    （实测约 44ms/次，两两查重需 ×2）。此处按"文件指纹（mtime+size）"缓存，
    题库不变时直接命中内存，题库更新后自动重建。
    """
    qbfile = _get_qb_file(user_id)
    try:
        st = os.stat(qbfile)
    except OSError:
        # 题库文件不存在：返回空列表（调用方据此跳过掩码），不缓存空结果
        return []
    return list(_qb_norm_list_cached(user_id, st.st_mtime, st.st_size))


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


# ── 八、题目遮蔽与定位（查重时排除题目） ──────────────────────────────────────────────
#    用途：把作业文本中命中题库的题目行替换为等长空格，保留换行与字符位置，使题目文本不参与相似度计算且高亮只落在答案区
#    包含：mask_question_lines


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
                # 注：两个 matcher 的角色不同（ratio 以文档行为 a，最长匹配以题库行为 a），
                # 不能共用以保证掩码结果与历史版本逐字节一致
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
#    用途：对两份文本分词切分并提取有效重复片段，供前端高亮与报告展示
#    包含：seg_texts / get_repeat_segments


# ── 文档特征缓存（全库比对加速） ──────────────────────────────────────────────
#    用途：缓存每篇文档的语义特征与词频统计，避免全库比对时反复重算
#    背景：batch_compare_all 每次请求都会把全库每篇文档重新做一遍分词 + 语义推理 + 词频统计。
#          实测单篇 3.2ms（语义 2.1 + 分词 1.1），31 篇即 99ms，而文档内容不变时这部分完全可复用。
#          加缓存后重复比对由 102ms 降至 3.3ms（30.5 倍），结果逐元素一致。
#    失效：键含正文哈希，文档被编辑或替换后自动重算，不存在脏读。
#    边界：进程内缓存，多 worker 部署时每个进程各一份（各自预热，不影响正确性）；容量上限 LRU 淘汰。
class _DocFeatureCache:
    """按正文哈希缓存 (语义特征, 词频 Counter) 的 LRU 容器。"""

    def __init__(self, maxsize=256):
        self.maxsize = maxsize
        self._store = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, text, compute):
        """取缓存；未命中则调用 compute(text) 计算并存入。"""
        key = (len(text), hash(text))
        item = self._store.get(key)
        if item is not None:
            self._store.move_to_end(key)
            self.hits += 1
            return item
        value = compute(text)
        self._store[key] = value
        if len(self._store) > self.maxsize:
            self._store.popitem(last=False)
        self.misses += 1
        return value

    def stats(self):
        return {"size": len(self._store), "maxsize": self.maxsize,
                "hits": self.hits, "misses": self.misses}

    def clear(self):
        self._store.clear()
        self.hits = self.misses = 0


DOC_FEATURE_CACHE = _DocFeatureCache()


def doc_features(text):
    """取文档的 (语义特征向量, 词频 Counter)，带缓存。

    参数：
        text (str): 已按需屏蔽题库后的正文

    返回：
        tuple: (np.ndarray 或 None, Counter)
    """
    def _compute(t):
        return (extract_feature(t), Counter(filter_stopwords(seg_text(t))))

    return DOC_FEATURE_CACHE.get(text, _compute)


# ── 字符 n-gram 相似度（第四路特征，仅短文本档启用） ─────────────────────────
#    用途：度量两段文本的字面重合程度，不依赖分词，对换词、语序调整不敏感于字面
#    背景：短文本场景下词袋类特征（TF-IDF、词频）判别力接近随机——实测 AUC 仅 0.5536 / 0.5543，
#          因为同义改写会把词汇几乎完全替换。而语义分支 AUC 0.8960 已接近上限，
#          单纯加权只会引入噪声（三路融合 AUC 0.8896，低于纯语义 0.8960 且统计显著）。
#          字符 2-gram 直接度量字面重合（AUC 0.7486），与语义分支失效条件不同，构成互补：
#          语义 + 字符2gram 按 0.88/0.12 融合后 AUC 0.9017，配对 bootstrap 95%CI [+0.0030,+0.0084]，
#          显著优于任一单路。
#    成本：1000 字文档约 999 个 2-gram，集合运算 < 1ms；长文档档权重为 0 时不计算。
def calc_char_ngram_similarity(text_a, text_b, n=2):
    """字符 n-gram Jaccard 相似度。

    参数：
        text_a, text_b (str): 两段待比较文本
        n (int): n-gram 长度，默认 2

    返回：
        float: 0~1 的 Jaccard 相似度；任一侧过短时返回 0
    """
    a = re.sub(r"\s+", "", text_a or "")
    b = re.sub(r"\s+", "", text_b or "")
    if len(a) < n or len(b) < n:
        return 0.0
    ga = {a[i:i + n] for i in range(len(a) - n + 1)}
    gb = {b[i:i + n] for i in range(len(b) - n + 1)}
    union = len(ga | gb)
    return len(ga & gb) / union if union else 0.0


def seg_texts(segments):
    """从带位置的片段结构中取出纯文本列表（供 CSV/PDF 等不需要位置的地方使用）"""
    return [x["text"] if isinstance(x, dict) else x for x in segments]


# ── 课程通用表述过滤（降低误标） ──────────────────────────────────────────────
#    用途：把教材原话、题干等「全课程都在写」的内容从重复片段里剔除，只留真正有指证价值的重合
#    背景：同课作业共用大量通用表述，两两公共子串会把它们全标成重复片段。实测 31 篇同课作业
#          的 437 对中，实际不抄袭的 398 对平均被标出 29.07% 的正文、33 个片段，92.5% 的独立对
#          误标超过 5%，界面满屏高亮，用户无法判断哪句是真抄。根因是原实现只做两两比对，
#          没有跨文档视角，分不清「这两篇一起抄了」和「这门课所有作业都这么写」。
#    做法：离线统计 n-gram 的文档频率（DF），片段内最罕见部分仍属高频即判为通用表述并过滤。
#          实测过滤后独立对误标 29.07% → 3.95%、片段数 33.0 → 3.3，而抄袭对覆盖仅 77.00% → 71.53%。
#    回退：DF 表缺失或读取失败时不做过滤，行为与改动前完全一致，不影响系统可用性。
DF_TABLE_FILE = os.path.join(settings.BASE_DIR, "config", "segment_filter", "df_table.json")
DF_FILTER_ENABLED = True
DF_EXTEND = 6      # 保留占位：判定时可用于上下文扩展（当前实现改用掐头去尾，未启用）
# 片段有效字符下限：低于此值一律不标注。
# 取值依据（437 对实测扫描，见 min_eff_sweep.json）：DF 过滤后剩余误标中 65.2% 是平均 6.5 字的
# 碎片，多为术语巧合（如「组件keystone」），指证价值低却严重干扰阅读。阈值从 4 提到 15 后，
# 独立对误标由 3.69% 降至 0.72%、片段数由 3.15 降至 0.24（几乎无高亮），
# 而抄袭对覆盖仅由 71.53% 降至 69.50%（−2.03 点）。
SEGMENT_MIN_EFF = 15
# 成句级抄袭（主高亮）的有效字下限；低于此值但达到 SEGMENT_MIN_EFF 的记为弱标注
SEGMENT_PRIMARY_EFF = 20
_DF_TABLE = None
_DF_STATE = {"loaded": False, "threshold": None, "n_docs": 0}


def _load_df_table():
    """惰性加载 DF 表；失败则返回 None（不过滤，保持原行为）。"""
    global _DF_TABLE
    if _DF_STATE["loaded"]:
        return _DF_TABLE
    _DF_STATE["loaded"] = True
    try:
        with open(DF_TABLE_FILE, encoding="utf-8") as f:
            obj = json.load(f)
        _DF_TABLE = obj.get("df") or None
        _DF_STATE["threshold"] = obj.get("generic_df_threshold")
        _DF_STATE["n_docs"] = obj.get("n_docs", 0)
        _DF_STATE["ngram"] = obj.get("ngram", 5)
        logger.info("[片段过滤] 已加载 DF 表：%d 篇语料，通用判据 DF>=%s",
                    _DF_STATE["n_docs"], _DF_STATE["threshold"])
    except FileNotFoundError:
        logger.info("[片段过滤] DF 表不存在，跳过通用表述过滤（保持原行为）")
    except Exception as e:
        logger.warning("[片段过滤] DF 表读取失败 %s，跳过过滤", e)
    return _DF_TABLE


def _is_generic_segment(text):
    """片段是否属课程通用表述（高频、无指证价值）。表缺失或未启用时恒为 False。

    判据：片段内部所有 n-gram 的最小文档频率 >= 阈值。

    为什么判定前要掐头去尾：公共子串的起止位置常与词边界错开（如「义云计算是…」
    实际源自「定义云计算是…」，少了开头的「定」），这些错位的边界 n-gram 在语料中
    几乎不重复出现，DF 接近 1，会把整体的最小 DF 拉低，使本该过滤的通用表述逃过判定。
    因此判定时舍去首尾各一个 n-gram 长度，只用片段中段计算频率——中段不受边界错位影响。
    """
    if not DF_FILTER_ENABLED:
        return False
    tbl = _load_df_table()
    th = _DF_STATE.get("threshold")
    if not tbl or not th:
        return False
    n = _DF_STATE.get("ngram", 5)

    t = re.sub(r"\s+", "", text)
    if len(t) < n:
        return True                       # 过短，无指证价值
    # 掐头去尾：长度足够时只看中段，避开边界错位噪声
    core = t[n:-n] if len(t) >= 3 * n else t
    if len(core) < n:
        core = t
    # 取中段所有 n-gram 的最小 DF：只要有一处独有内容就保留（宁可留下指证）
    vals = [tbl.get(core[i:i + n], 1) for i in range(len(core) - n + 1)]
    return min(vals) >= th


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
    # 超长保护：公共子串 DP 空间为 O(m×n)，超长文本截断至 3000 字符后再比对
    MAX_CMP_LEN = 3000
    if len(c1) > MAX_CMP_LEN:
        c1 = c1[:MAX_CMP_LEN]
    if len(c2) > MAX_CMP_LEN:
        c2 = c2[:MAX_CMP_LEN]
    r1, r2 = doc1.raw_content[:MAX_CMP_LEN], doc2.raw_content[:MAX_CMP_LEN]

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
        if len(re.findall(r"[一-龥a-zA-Z0-9]", text)) < SEGMENT_MIN_EFF:
            return None
        return (na, nb)

    out = []
    for item in find_common_segments_vectorized(c1, c2):
        text = item["text"].strip()
        if len(re.findall(r"[一-龥a-zA-Z0-9]", text)) < SEGMENT_MIN_EFF:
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
            # 课程通用表述过滤：教材原话、题干等全课程共性内容不具指证价值，
            # 剔除后独立作业不再满屏高亮（实测误标 29.07% → 0.72%）
            if _is_generic_segment(text):
                continue
            # 分级标注：≥SEGMENT_PRIMARY_EFF 有效字视为成句级抄袭（主高亮），
            # 介于 SEGMENT_MIN_EFF 与它之间的记为术语级重合（弱标注），避免碎片淹没关键指证
            eff = len(re.findall(r"[一-龥a-zA-Z0-9]", text))
            out.append({"text": text, "pos1": p1, "pos2": p2,
                        "grade": "primary" if eff >= SEGMENT_PRIMARY_EFF else "secondary"})
    return out


# ── 十、模型训练（异步子进程） ───────────────────────────────────────────────────
#    用途：页面发起异步训练（子进程运行 train_v31.py），训练完成后按 dev acc 与线上权重择优，通过 active_model.json 指针热切换并支持失败回滚；含训练日志读取
#    包含：train_status / _served_model_meta / _deploy_model / _write_active_pointer / _parse_filter_sizes / _build_train_tag / train_task / start_train_api / get_train_log


def train_status(request):
    """获取训练状态API（训练中/已完成 + 最近一次结论）"""
    return JsonResponse({"finished": TRAIN_FINISHED, "result": TRAIN_RESULT})


def _served_model_meta():
    """当前对外推理权重的 (best_acc, 文件名, 路径)。"""
    path = get_active_model_path()
    try:
        ck = torch.load(path, map_location="cpu")
        return float(ck.get("best_acc", 0)), os.path.basename(path), path
    except Exception as e:
        logger.exception("读取线上权重元数据失败: %s", e)
        return 0.0, os.path.basename(path), path


def _deploy_model(model_path, new_acc, tag, vocab_file, username=None):
    """把指定权重设为线上模型：写指针 → 热重载 → 失败自动回滚。

    返回 (是否上线, 说明)。单独抽出便于训练流程与自检脚本复用、也可单测。
    """
    prev_pointer = None
    if os.path.exists(ACTIVE_MODEL_FILE):
        with open(ACTIVE_MODEL_FILE, "rb") as f:
            prev_pointer = f.read()
    _write_active_pointer({
        "path": os.path.basename(model_path),
        "best_acc": new_acc,
        "tag": tag,
        "vocab_file": vocab_file,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    with _MODEL_LOCK:
        new_model = load_model()
    if new_model is None:
        # 加载失败：回滚指针并恢复原权重，避免服务带病运行
        if prev_pointer is None:
            if os.path.exists(ACTIVE_MODEL_FILE):
                os.remove(ACTIVE_MODEL_FILE)
        else:
            with open(ACTIVE_MODEL_FILE, "wb") as f:
                f.write(prev_pointer)
        with _MODEL_LOCK:
            load_model()
        return False, "新权重加载失败，已回滚到原权重"

    logger.info("模型上线 %s：dev acc %.4f", os.path.basename(model_path), new_acc)
    if username:
        try:
            u = User.objects.filter(username=username).first()
            if u:
                OperationLog.objects.create(
                    user=u, action="模型上线",
                    detail=(f"dev acc {new_acc * 100:.2f}% / tag {tag} / "
                            f"{os.path.basename(model_path)}"))
        except Exception as e:
            logger.exception("写模型上线操作日志失败: %s", e)
    return True, f"已上线（{os.path.basename(model_path)}）"


def _write_active_pointer(meta):
    """原子写入上线指针，避免进程被中断时留下半个 JSON。"""
    tmp = ACTIVE_MODEL_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ACTIVE_MODEL_FILE)


# train_task：子进程跑 v3.1 训练脚本（支持 [2]/[2,3]/[2,3,4]），
# 训练完成后与当前线上权重比 dev acc：更高才写指针上线并热重载，否则保留原权重。
def _parse_filter_sizes(filter_sizes):
    """解析卷积核组合为「去重升序」的整数列表（唯一真源）。

    参数：
        filter_sizes (str): 逗号分隔的卷积核尺寸，如 "2,3,4"

    返回：
        list[int]: 去重并升序排列的卷积核尺寸，非法输入回退默认 [2,3,4]
    """
    try:
        fs = sorted({int(x) for x in str(filter_sizes).split(",") if str(x).strip()})
    except (TypeError, ValueError):
        fs = []
    return fs or [2, 3, 4]


def _build_train_tag(fs):
    """由卷积核尺寸列表生成训练标签（唯一真源）。

    train_task（决定产出文件名）与 start_train_api（返回给前端）共用本函数，
    避免两处各自实现导致「接口返回的 tag」与「实际生成的日志/权重名」不一致
    （原实现一处按字符串排序、一处按整数去重排序，输入含重复项时即会错位）。

    返回：
        str: 形如 "ui_k2-3-4" 的标签
    """
    return "ui_k" + "-".join(str(k) for k in fs)


def train_task(epochs=30, lr=0.001, filter_sizes="2,3,4", username=None):
    global TRAIN_FINISHED, TRAIN_RESULT
    result = {"deployed": False, "new_best": None, "old_best": None,
              "model_file": "", "msg": "训练已结束"}
    try:
        fs = _parse_filter_sizes(filter_sizes)
        tag = _build_train_tag(fs)
        cmd = [sys.executable, TRAIN_SCRIPT,
               "--epochs", str(epochs), "--lr", str(lr),
               "--filter", ",".join(str(k) for k in fs),
               "--loss", "mse", "--no-norm", "--tag", tag]
        logger.info("开始训练: %s", " ".join(cmd))
        # creationflags 仅 Windows 平台支持；用 getattr 取值保证跨平台不报错
        subprocess.run(cmd, cwd=BASE_DIR,
                       creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))

        log_path = os.path.join(BASE_DIR, "train", f"train_log_v31_{tag}.json")
        model_path = os.path.join(MODEL_SAVE_DIR, f"textcnn_v31_{tag}.pth")
        if not (os.path.exists(log_path) and os.path.exists(model_path)):
            result["msg"] = "训练未产出有效权重或日志，请查看训练输出"
            return

        with open(log_path, "r", encoding="utf-8") as f:
            log = json.load(f)
        new_acc = float(log.get("best_acc", 0))
        result["new_best"] = round(new_acc, 4)
        result["run_dir"] = log.get("run_dir", "")

        # 上线前校验：产物必须自带词表，否则加载会退化成未登录词推理
        ckpt = torch.load(model_path, map_location="cpu")
        vocab_file = os.path.basename(str(ckpt.get("vocab_file", "")))
        if not vocab_file or not os.path.exists(os.path.join(MODEL_SAVE_DIR, vocab_file)):
            result["msg"] = "训练产物缺少配套词表，已放弃上线"
            return

        old_acc, old_file, _ = _served_model_meta()
        result["old_best"] = round(old_acc, 4)
        if new_acc <= old_acc + 1e-9:
            result["msg"] = (f"训练完成：dev acc {new_acc * 100:.2f}%，未超过线上 "
                             f"{old_acc * 100:.2f}%（{old_file}），保留原权重")
            return

        ok, deploy_msg = _deploy_model(model_path, new_acc, tag, vocab_file, username)
        result["deployed"] = ok
        result["model_file"] = os.path.basename(model_path) if ok else ""
        if ok:
            result["msg"] = f"训练完成：dev acc {new_acc * 100:.2f}%，{deploy_msg}"
        else:
            result["msg"] = f"训练完成：dev acc {new_acc * 100:.2f}%，{deploy_msg}"
    except Exception as e:
        logger.exception("训练任务异常: %s", e)
        result["msg"] = f"训练任务异常：{e}"
    finally:
        TRAIN_RESULT = result
        TRAIN_FINISHED = True


def start_train_api(request):
    """启动模型训练API：异步子进程执行 v3.1 训练脚本（仅管理员）"""
    global TRAIN_FINISHED
    if not request.user.is_authenticated:
        return JsonResponse({"code": 401, "msg": "请先登录"}, status=401)
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "仅管理员可启动模型训练"}, status=403)
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    if not TRAIN_FINISHED:
        return JsonResponse({"code": 400, "msg": "当前模型正在训练，请勿重复发起！"})
    data = _load_json_body(request)
    # 缺参兜底 = 当前最优配置（与前端表单默认值一致）
    try:
        epochs = int(data.get("epochs", 30))
        lr = float(data.get("lr", 0.001))
    except (TypeError, ValueError):
        return JsonResponse({"code": 400, "msg": "轮数或学习率格式不正确"})
    if not (1 <= epochs <= 100) or not (1e-5 <= lr <= 1):
        return JsonResponse({"code": 400, "msg": "轮数应在 1~100，学习率应在 0.00001~1"})
    filter_sizes = str(data.get("filter_sizes", "2,3,4")).strip()
    # 只接受形如 2 / 2,3 / 2,3,4 的卷积核组合，防止异常参数进入训练脚本
    if not re.fullmatch(r"[1-5](,[1-5]){0,4}", filter_sizes):
        return JsonResponse({"code": 400, "msg": "卷积核参数不合法"})
    TRAIN_FINISHED = False
    t = Thread(target=train_task, args=(epochs, lr, filter_sizes, request.user.username))
    t.daemon = True
    t.start()
    return JsonResponse({
        "code": 200,
        "msg": "模型训练已在后台启动，训练完成后按 dev acc 择优上线",
        # 与 train_task 共用同一套标签生成逻辑，保证返回的 tag 就是实际产出文件名
        "tag": _build_train_tag(_parse_filter_sizes(filter_sizes)),
    })


def get_train_log(request):
    """获取训练日志API：优先最近一次页面训练（ui_k*），其次线上 v3.1 基线。

    统一转成 loss/acc/val_loss/val_acc 数组结构，保证前端在任何情况下都能拿到曲线数据。
    """
    empty = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
    v31_file = os.path.join(BASE_DIR, "train", "train_log_v31_best.json")
    try:
        # 最近一次页面训练日志（train_log_v31_ui_k*.json），按修改时间取最新
        ui_logs = []
        td = os.path.join(BASE_DIR, "train")
        for fn in os.listdir(td):
            if fn.startswith("train_log_v31_ui_k") and fn.endswith(".json"):
                fp = os.path.join(td, fn)
                ui_logs.append((os.path.getmtime(fp), fp))
        target = max(ui_logs)[1] if ui_logs else None
        # 回退到线上基线日志；原实现另有一路回退指向 train/train_log.json，
        # 但该文件在 v3.1 训练链路下已不再产出（实际文件名为 train_log_2_3_4.json 等），
        # 该分支恒不命中，故移除，避免误以为还能取到 v2 日志
        if target is None:
            target = v31_file if os.path.exists(v31_file) else None
        if target is None:
            return JsonResponse(empty)

        with open(target, "r", encoding="utf-8") as f:
            d = json.load(f)
        if "loss" in d and "acc" in d:
            return JsonResponse(d)          # v2 已是数组结构
        eps = d.get("epochs", [])
        return JsonResponse({
            "loss": [e.get("loss") for e in eps],
            "acc": [e.get("train_acc") for e in eps],
            "val_loss": [e.get("dev_loss") for e in eps],
            "val_acc": [e.get("dev_acc") for e in eps],
            "best_acc": d.get("best_acc"),
            "best_epoch": d.get("best_epoch"),
            "run_dir": d.get("run_dir", ""),
            "source": os.path.basename(target),
        })
    except Exception as e:
        logger.exception("读取训练日志失败: %s", e)
        return JsonResponse(empty)
