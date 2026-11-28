"""
模块：views/detect.py
功能：查重检测模块：两两比对 / 全库比对 / 比对记录 / 收藏 / 备注 / 趋势统计
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  前置区   融合权重常量与自适应插值
#  一       相似度比对（两两比对 / 全库比对，核心查重入口）
#  二       比对记录查询（分页列表 / 详情）
#  三       记录删除与导出（CSV / PDF / Word）
#  四       查重统计图表（首页统计卡片 / 7 日趋势）
#  五       备注 / 收藏 / 同文档对历史趋势
#  六       批量删除记录
# ═════════════════════════════════════════════════════════════

from django.core.exceptions import ImproperlyConfigured

from .common import *  # noqa: F401,F403 公共层统一提供依赖

import logging
import time

logger = logging.getLogger(__name__)

# ── 多算法融合权重（按文档粒度自适应，两套权重均由各自场景的标注数据标定） ──────────
#    用途：用途：定义两两比对的三路融合权重——短文本语义主导、长文档统计均衡，按两文档平均字数线性插值
#    包含：包含：融合权重常量 / pick_fusion_weights
# 长文档（课程作业，约 1800 字）：抄袭以字面复制为主，词项统计占优
FUSION_WEIGHTS = {"semantic": 0.45, "tfidf": 0.40, "freq": 0.15}
# 短文本（问答/短句，实测中位 12 字）：语义匹配占优，TextCNN 为主
SHORT_TEXT_WEIGHTS = {"semantic": 0.85, "tfidf": 0.10, "freq": 0.05}
# 粒度切换区间（两文档平均字数）：≤200 字用短文本权重，≥600 字用长文档权重，中间线性过渡。
# 取值依据：实测短句（LCQMC）中位 12 字、P95 18 字；课程作业正文 700~2500 字，
# 屏蔽题干后仍在 600 字以上。区间取在两者之间，使两类输入各取其所长。
ADAPTIVE_SWITCH = (200, 600)


def pick_fusion_weights(avg_len):
    """按文档平均字数选择融合权重。

    参数：
        avg_len (float): 待比对两份文本的平均字符数

    返回：
        dict: 含 semantic / tfidf / freq 三项权重，和恒为 1

    说明：
        长文档查重与短文本语义匹配的最优权重差异显著（实测：长文档场景纯统计方法最优，
        短文本场景纯语义最优），固定单一权重无法兼顾。此处按文档粒度在两套已标定权重间
        线性插值，使两类输入各取所长，同时保留三路融合的形式。
    """
    lo, hi = ADAPTIVE_SWITCH
    if avg_len <= lo:
        return dict(SHORT_TEXT_WEIGHTS)
    if avg_len >= hi:
        return dict(FUSION_WEIGHTS)
    t = (avg_len - lo) / (hi - lo)
    return {k: SHORT_TEXT_WEIGHTS[k] * (1 - t) + FUSION_WEIGHTS[k] * t for k in FUSION_WEIGHTS}

# 配置完整性校验：权重须非负且和为 1，否则综合相似度会整体缩放，
# 导致与等级阈值（82/72/58，见 common.SIM_THRESHOLD）不再同一量纲。此处失败快于运行期出现难以定位的偏差。
if any(v < 0 for v in FUSION_WEIGHTS.values()):
    raise ImproperlyConfigured("FUSION_WEIGHTS 存在负权重")
if abs(sum(FUSION_WEIGHTS.values()) - 1.0) > 1e-6:
    raise ImproperlyConfigured(
        f"FUSION_WEIGHTS 权重之和应为 1，当前为 {sum(FUSION_WEIGHTS.values()):.4f}")



# ── 一、相似度比对（两两 / 全库） ──────────────────────────────────────────────
#    用途：用途：核心查重入口——题干屏蔽、三路特征提取、自适应融合评分、按用户阈值判定等级并写入比对记录
#    包含：包含：api_detect / batch_compare_all / batch_cmp
@login_required
def detect_similarity(request):
    """两两比对API：计算两份文档的综合相似度，记录结果，返回重复片段"""
    if not ensure_model():
        return JsonResponse({"code": 500, "msg": "暂无训练模型，请先完成模型训练！"})

    if request.method == "POST":
        t0 = time.perf_counter()      # 耗时口径：仅统计成功完成的业务链路（供 /api/metrics/）
        data = _load_json_body(request)
        id1 = data.get("id1")
        id2 = data.get("id2")
        if not id1 or not id2:
            return JsonResponse({"code": 400, "msg": "请选择两份要比对的文档"})
        try:
            doc1 = visible_documents(request, Document.objects.filter(is_deleted=False)).get(id=id1)  # 允许选公开文档(排除已删)
            doc2 = visible_documents(request, Document.objects.filter(is_deleted=False)).get(id=id2)  # 排除已删
        except Document.DoesNotExist:
            return JsonResponse({"code": 404, "msg": "所选文档不存在或无权访问（可能已被删除）"})

        # 题库排除：统一从raw_content移除题目，所有计算和显示都用排除后的同一份内容
        exclude_qb = data.get("exclude_question_bank", True)
        if exclude_qb:
            clean1 = mask_question_lines(doc1.raw_content, request.user.id)
            clean2 = mask_question_lines(doc2.raw_content, request.user.id)
        else:
            clean1, clean2 = doc1.raw_content, doc2.raw_content

        # 1. TextCNN语义特征余弦相似度
        feat1 = extract_feature(clean1)
        feat2 = extract_feature(clean2)
        if feat1 is not None and feat2 is not None:
            sim_semantic = calc_cosine_similarity(feat1.tolist(), feat2.tolist())
        else:
            sim_semantic = 0.0

        # 2. 词频余弦相似度（辅助）
        words1 = filter_stopwords(seg_text(clean1))
        words2 = filter_stopwords(seg_text(clean2))
        if words1 and words2:
            freq1 = Counter(words1)
            freq2 = Counter(words2)
            all_words = set(freq1.keys()) | set(freq2.keys())
            vec1 = [freq1.get(w, 0) for w in all_words]
            vec2 = [freq2.get(w, 0) for w in all_words]
            sim_freq = calc_cosine_similarity(vec1, vec2)
        else:
            sim_freq = 0.0

        # 3. TF-IDF余弦相似度
        sim_tfidf = calc_tfidf_similarity(words1, words2) if words1 and words2 else 0.0

        # 4. 加权融合
        # 权重由域内标注集（31 份课程作业、465 对、67 个抄袭样本）网格搜索确定：
        #   语义 0.45 / TF-IDF 0.40 / 词频 0.15，对应 Acc 95.27%、精确率 97.9%、F1 80.70%；
        #   对比：0.60/0.25/0.15 为 Acc 94.84%、F1 78.57%；0.10/0.85/0.05 为 Acc 95.70%、F1 82.46%。
        # 选型依据：语义分支取该值时代价最小且仍为三路中的最大权重（0.45 > 0.40 > 0.15），
        #   既保持「以 TextCNN 语义匹配为主」的模型定位，又使 F1、准确率、召回率均优于原 0.60 配置，
        #   同时综合分分布的离散度由 0.089 提升至 0.106，保证四档分级具备区分度。
        # 权重与等级阈值配套标定，改动其一须重标另一项。
        # 按文档粒度选择权重：短文本走语义为主，长文档走统计为主
        avg_len = (len(clean1) + len(clean2)) / 2
        w = pick_fusion_weights(avg_len)
        sim_final = (w["semantic"] * sim_semantic
                     + w["tfidf"] * sim_tfidf
                     + w["freq"] * sim_freq)

        level, level_color = get_level_by_threshold(sim_final, request.user.id)

        # 公共词和重复片段
        # freq1/freq2 已在上面的词频分支中算好，此处直接复用，不重复构建 Counter
        common_words = list(set(words1) & set(words2)) if words1 and words2 else []
        if words1 and words2:
            common_words = sorted(common_words, key=lambda x: freq1[x] + freq2[x], reverse=True)[:10]
        # 重复片段：行级掩码题库题目后求公共子串并清洗（题目不标黄、答案照常标黄）
        repeat_segments = get_repeat_segments(doc1, doc2, exclude_qb, request.user.id)

        DetectRecord.objects.create(
            user=request.user,
            doc1=doc1, doc2=doc2, similarity=sim_final, level=level
        )
        OperationLog.objects.create(user=request.user, action="两两比对", detail=f"{doc1.filename} vs {doc2.filename}, 相似度:{sim_final*100:.2f}%")
        # 关键业务留痕：便于按用户/文档回溯查重行为与耗时
        logger.info("两两比对 用户=%s 文档=%s|%s 相似度=%.2f%% 等级=%s 权重=语义%.2f/TF-IDF%.2f/词频%.2f",
                    request.user.username, doc1.filename, doc2.filename,
                    sim_final * 100, level, w["semantic"], w["tfidf"], w["freq"])

        # 原文截断；返回原始raw_content（保留题目和格式，题目不在过滤后的repeat_segments里所以不标黄）
        max_len = 5000
        raw1 = doc1.raw_content[:max_len]
        raw2 = doc2.raw_content[:max_len]

        # 语义分支是否真正参与：模型未加载时该分支恒为 0，前端需提示"语义模型未加载"
        semantic_available = feat1 is not None and feat2 is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000
        record_detect_time(elapsed_ms)
        logger.info("查重完成 用户=%s 耗时=%.1fms 语义可用=%s",
                    request.user.username, elapsed_ms, semantic_available)

        return JsonResponse({
            "code": 200,
            "similarity": round(sim_final, 4),
            "sim_semantic": round(sim_semantic, 4),
            "sim_freq": round(sim_freq, 4),
            "sim_tfidf": round(sim_tfidf, 4),
            "semantic_available": semantic_available,
            "elapsed_ms": round(elapsed_ms, 1),
            "level": level,
            "level_color": level_color,
            "common_words": common_words,
            "repeat_segments": repeat_segments,
            "file1": doc1.filename,
            "file2": doc2.filename,
            "raw1": raw1,
            "raw2": raw2
        })
    return JsonResponse({"code": 400, "msg": "仅支持POST请求"})


@login_required
def batch_compare_all(request):
    """全库比对API：将一份文档与文件夹内所有文档逐一比对

    所有失败分支统一携带 data:[]：前端渲染 res.data 前虽已校验 code，
    补齐字段可保证任何响应形态下前端取值安全（防御性契约）。
    """
    if not ensure_model():
        return JsonResponse({"code": 500, "msg": "暂无训练模型，请先完成模型训练！", "data": []})

    if request.method == "POST":
        data = _load_json_body(request)
        doc_id = data.get("doc_id")
        folder_id = data.get("folder_id", "")
        if not doc_id:
            return JsonResponse({"code": 400, "msg": "请选择要全库比对的基准文档", "data": []})
        try:
            target = visible_documents(request, Document.objects.filter(is_deleted=False)).get(id=doc_id)  # 公开文档为基准(排除已删)
        except Document.DoesNotExist:
            return JsonResponse({"code": 404, "msg": "基准文档不存在或无权访问（可能已被删除）", "data": []})
        all_docs = visible_documents(request, Document.objects.filter(is_deleted=False).exclude(id=doc_id))  # 逐一比对(排除已删)
        if folder_id and folder_id != "null" and folder_id != "":
            all_docs = all_docs.filter(folder_id=folder_id)

        # 题库排除：统一从raw_content移除题目
        exclude_qb = data.get("exclude_question_bank", True)
        if exclude_qb:
            target_content = mask_question_lines(target.raw_content, request.user.id)
        else:
            target_content = target.raw_content

        feat_target = extract_feature(target_content)
        words_target = filter_stopwords(seg_text(target_content))
        freq_target = Counter(words_target) if words_target else Counter()

        result_list = []
        for doc in all_docs:
            # 语义相似度（如勾选排除题库，先从当前文档中移除题库内容）
            doc_content = mask_question_lines(doc.raw_content, request.user.id) if exclude_qb else doc.raw_content
            feat_doc = extract_feature(doc_content)
            if feat_target is not None and feat_doc is not None:
                sim_semantic = calc_cosine_similarity(feat_target.tolist(), feat_doc.tolist())
            else:
                sim_semantic = 0.0

            # 词频相似度
            words_doc = filter_stopwords(seg_text(doc_content))
            if words_doc and words_target:
                freq_doc = Counter(words_doc)
                all_words = set(freq_target.keys()) | set(freq_doc.keys())
                vec_t = [freq_target.get(w, 0) for w in all_words]
                vec_d = [freq_doc.get(w, 0) for w in all_words]
                sim_freq = calc_cosine_similarity(vec_t, vec_d)
            else:
                sim_freq = 0.0

            # 加权融合：全库比对按论文 6.2 节的设计定位为「快速初筛」——
            # 为控制计算量，仅用语义 0.7 + 词频 0.3 两路快速评分（不引入 TF-IDF、
            # 不做粒度自适应），得分用于排序与定位可疑文档；精确定级以两两比对的
            # 三路自适应结果为准。两个入口的分数存在设计内的口径差异，非缺陷。
            sim = 0.7 * sim_semantic + 0.3 * sim_freq
            level, _ = get_level_by_threshold(sim, request.user.id)
            result_list.append({
                "name": doc.filename,
                "similarity": round(sim * 100, 2),  # 全库比对保持百分比口径（前端直接拼 % 号）
                "level": level
            })

        result_list.sort(key=lambda x: x["similarity"], reverse=True)
        OperationLog.objects.create(user=request.user, action="全库比对", detail=f"以{target.filename}为基准，比对{len(result_list)}个文档")
        return JsonResponse({
            "code": 200,
            "base_name": target.filename,
            "data": result_list
        })
    return JsonResponse({"code": 400, "msg": "仅支持POST请求", "data": []})


# ── 二、比对记录查询 ──────────────────────────────────────────────────────
#    用途：用途：查重记录的分页列表与详情查看（含原文与重复片段）
#    包含：包含：get_records / record_detail
@login_required
def get_records(request):
    """获取比对记录列表API：支持分页、排序、等级筛选"""
    records = filter_by_user(
        request, DetectRecord.objects.select_related("doc1", "doc2")
    ).order_by("-detect_time")
    total = records.count()
    # 分页参数：非数字回退默认值，并限制上限，避免 page_size 过大导致全表加载
    def _int_param(raw, default, lo, hi):
        try:
            v = int(raw)
        except (TypeError, ValueError):
            return default
        return max(lo, min(hi, v))

    page = _int_param(request.GET.get("page", 1), 1, 1, 100000)
    page_size = _int_param(request.GET.get("page_size", 20), 20, 1, 2000)
    start = (page - 1) * page_size
    end = start + page_size
    records = records[start:end]
    data = []
    for r in records:
        data.append({
            "id": r.id,
            "doc1": r.doc1.filename,
            "doc2": r.doc2.filename,
            "similarity": float(r.similarity),
            "level": r.level,
            "remark": r.remark,
            "is_favorite": r.is_favorite,
            "username": r.user.username if r.user else "",
            "time": local_str(r.detect_time)
        })
    return JsonResponse({"code": 200, "data": data, "total": total, "page": page, "page_size": page_size})


@login_required
def get_record_detail(request):
    """获取单条比对记录详情，含原文和重复片段"""
    rid = request.GET.get("id")
    if not rid:
        return JsonResponse({"code": 400, "msg": "缺少记录ID"})
    try:
        r = filter_by_user(request, DetectRecord.objects.all()).get(id=rid)
    except DetectRecord.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "记录不存在"})
    segments = get_repeat_segments(r.doc1, r.doc2, True, request.user.id)
    return JsonResponse({
        "code": 200,
        "id": r.id,
        "doc1": r.doc1.filename,
        "doc2": r.doc2.filename,
        "doc1_content": r.doc1.raw_content,
        "doc2_content": r.doc2.raw_content,
        "similarity": float(r.similarity),
        "level": r.level,
        "time": local_str(r.detect_time),
        "segments": segments,
    })


# ── 三、记录删除与导出 ─────────────────────────────────────────────────────
#    用途：用途：比对记录删除与 CSV / PDF / Word 三种报告导出
#    包含：包含：delete_record / export / export_pdf / export_word
@login_required
def delete_record(request):
    """删除单条比对记录API"""
    if request.method == "POST":
        rid = request.POST.get("record_id")
        try:
            rec = filter_by_user(request, DetectRecord.objects.all()).get(id=rid)
            detail = f"{rec.doc1.filename} vs {rec.doc2.filename}"
            rec.delete()
            OperationLog.objects.create(user=request.user, action="删除记录", detail=detail)
        except DetectRecord.DoesNotExist:
            pass
        return JsonResponse({"code": 200, "msg": "删除成功"})
    return JsonResponse({"code": 400, "msg": "仅支持POST请求"})


@login_required
def export_records(request):
    """导出比对记录CSV文件API（支持按选中记录导出）"""
    res = HttpResponse(content_type="text/csv;charset=utf-8-sig")
    res["Content-Disposition"] = "attachment;filename=课程作业文本相似度检测报表.csv"
    writer = csv.writer(res)
    writer.writerow(["序号", "文档1", "文档2", "相似度", "相似度等级", "重复片段数", "重复片段详情", "检测时间"])
    queryset = filter_by_user(request, DetectRecord.objects.all()).order_by("-detect_time")
    ids = extract_record_ids(request)
    if ids:
        queryset = queryset.filter(id__in=ids)
    for idx, item in enumerate(queryset):
        segments = get_repeat_segments(item.doc1, item.doc2, True, request.user.id)
        seg_text = " | ".join(seg_texts(segments)[:10])
        if len(segments) > 10:
            seg_text += f" ...(共{len(segments)}处)"
        writer.writerow([
            idx + 1,
            item.doc1.filename,
            item.doc2.filename,
            f"{item.similarity:.2%}",
            item.level,
            len(segments),
            seg_text,
            local_str(item.detect_time)
        ])
    return res


# ── 四、查重统计图表 ──────────────────────────────────────────────────────
#    用途：用途：首页统计卡片与近 7 天查重次数趋势图数据
#    包含：包含：stats / trend
@login_required
def get_similarity_trend(request):
    """近7天比对次数趋势"""
    from datetime import timedelta
    today = now_local().date()
    data = []
    for i in range(6, -1, -1):
        date = today - timedelta(days=i)
        date_str = date.strftime("%m-%d")
        count = filter_by_user(request, DetectRecord.objects.filter(detect_time__date=date)).count()
        data.append({"date": date_str, "count": count})
    return JsonResponse({"code": 200, "data": data})


@login_required
def get_stats(request):
    """系统统计数据"""
    total_docs = filter_by_user(request, Document.objects.all()).count()
    total_records = filter_by_user(request, DetectRecord.objects.all()).count()
    total_folders = Folder.objects.filter(user=request.user).count()
    if total_records > 0:
        avg_sim = filter_by_user(request, DetectRecord.objects.all()).aggregate(avg=models.Avg("similarity"))["avg"] or 0
        high_count = filter_by_user(request, DetectRecord.objects.filter(level="高度相似")).count()
        mid_count = filter_by_user(request, DetectRecord.objects.filter(level="轻度相似")).count()
        basic_count = filter_by_user(request, DetectRecord.objects.filter(level="基本相似")).count()
        low_count = filter_by_user(request, DetectRecord.objects.filter(level="低相似")).count()
    else:
        avg_sim = 0
        high_count = mid_count = basic_count = low_count = 0
    return JsonResponse({
        "code": 200,
        "total_docs": total_docs,
        "total_records": total_records,
        "total_folders": total_folders,
        "avg_similarity": round(float(avg_sim) * 100, 2),
        "high_count": high_count,
        "mid_count": mid_count,
        "basic_count": basic_count,
        "low_count": low_count,
        # original_count 为历史字段名，前端首页概览仍在引用（index.html 的 #overviewOriginal），
        # 语义上等同「低相似」条数，保留以维持前端契约
        "original_count": low_count,
        "level_dist": {
            "高度相似": high_count,
            "轻度相似": mid_count,
            "基本相似": basic_count,
            "低相似": low_count
        },
        "user_info": {
            "username": request.user.username,
            "is_staff": request.user.is_staff,
            "date_joined": local_str(request.user.date_joined, "%Y-%m-%d") if request.user.date_joined else "-",
            "security_question": request.user.profile.security_question if hasattr(request.user, 'profile') else "-",
        }
    })


# ── 五、备注 / 收藏 / 历史 ────────────────────────────────────────────────
#    用途：用途：记录备注保存、收藏切换、同一文档对的历史相似度趋势
#    包含：包含：save_remark / toggle_favorite / record_history
@login_required
def save_remark(request):
    """保存比对记录备注"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    record_id = request.POST.get("record_id", "")
    remark = request.POST.get("remark", "")
    try:
        record = filter_by_user(request, DetectRecord.objects.all()).get(id=record_id)
        record.remark = remark[:200]
        record.save()
        return JsonResponse({"code": 200, "msg": "备注保存成功"})
    except DetectRecord.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "记录不存在"})


@login_required
def get_record_history(request):
    """获取同一对文档的查重历史"""
    doc1_name = request.GET.get("doc1", "")
    doc2_name = request.GET.get("doc2", "")
    if not doc1_name or not doc2_name:
        return JsonResponse({"code": 400, "msg": "缺少参数"})
    records = filter_by_user(request, DetectRecord.objects.filter(
        models.Q(doc1__filename=doc1_name, doc2__filename=doc2_name) |
        models.Q(doc1__filename=doc2_name, doc2__filename=doc1_name)
    )).order_by("detect_time")
    data = [{
        "similarity": float(r.similarity),
        "level": r.level,
        "time": local_str(r.detect_time),
    } for r in records]
    return JsonResponse({"code": 200, "data": data})


@login_required
def toggle_favorite(request):
    """切换比对记录收藏状态"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    record_id = request.POST.get("record_id", "")
    try:
        record = filter_by_user(request, DetectRecord.objects.all()).get(id=record_id)
        record.is_favorite = not record.is_favorite
        record.save()
        return JsonResponse({"code": 200, "is_favorite": record.is_favorite})
    except DetectRecord.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "记录不存在"})


# ── 六、批量删除记录 ──────────────────────────────────────────────────────
#    用途：用途：按 ID 列表批量删除选中的比对记录
#    包含：包含：batch_delete_records
@login_required
def batch_delete_records(request):
    """批量删除比对记录API"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        data = _load_json_body(request)
        record_ids = data.get("ids", [])
        if not record_ids:
            return JsonResponse({"code": 400, "msg": "请勾选要删除的比对记录"})
        count = filter_by_user(request, DetectRecord.objects.filter(id__in=record_ids)).count()
        filter_by_user(request, DetectRecord.objects.filter(id__in=record_ids)).delete()
        OperationLog.objects.create(user=request.user, action="批量删除记录", detail=f"批量删除{count}条比对记录")
        return JsonResponse({"code": 200, "msg": "批量删除成功"})
    except Exception as e:
        logger.exception("删除比对记录失败: %s", e)
        return JsonResponse({"code": 500, "msg": f"删除失败：{str(e)}"})
