"""
模块：views/detect.py
功能：查重检测模块：两两比对 / 全库比对 / 比对记录 / 收藏 / 备注 / 趋势统计
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

from .common import *  # noqa: F401,F403 公共层统一提供依赖


# ── 一、相似度比对（两两 / 全库） ──────────────────────────────────────────────
@csrf_exempt
@login_required
def detect_similarity(request):
    """两两比对API：计算两份文档的综合相似度，记录结果，返回重复片段"""
    if not ensure_model():
        return JsonResponse({"code": 500, "msg": "暂无训练模型，请先完成模型训练！"})

    if request.method == "POST":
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

        # 4. 加权融合：语义特征为主(0.6)，TF-IDF为辅(0.25)，词频(0.15)
        sim_final = 0.6 * sim_semantic + 0.25 * sim_tfidf + 0.15 * sim_freq

        level, level_color = get_level_by_threshold(sim_final, request.user.id)

        # 公共词和重复片段
        common_words = list(set(words1) & set(words2)) if words1 and words2 else []
        if words1 and words2:
            freq1 = Counter(words1)
            freq2 = Counter(words2)
            common_words = sorted(common_words, key=lambda x: freq1[x] + freq2[x], reverse=True)[:10]
        # 重复片段：行级掩码题库题目后求公共子串并清洗（题目不标黄、答案照常标黄）
        repeat_segments = get_repeat_segments(doc1, doc2, exclude_qb, request.user.id)

        DetectRecord.objects.create(
            user=request.user,
            doc1=doc1, doc2=doc2, similarity=sim_final, level=level
        )
        OperationLog.objects.create(user=request.user, action="两两比对", detail=f"{doc1.filename} vs {doc2.filename}, 相似度:{sim_final*100:.2f}%")

        # 原文截断；返回原始raw_content（保留题目和格式，题目不在过滤后的repeat_segments里所以不标黄）
        max_len = 5000
        raw1 = doc1.raw_content[:max_len]
        raw2 = doc2.raw_content[:max_len]

        return JsonResponse({
            "code": 200,
            "similarity": round(sim_final, 4),
            "sim_semantic": round(sim_semantic, 4),
            "sim_freq": round(sim_freq, 4),
            "sim_tfidf": round(sim_tfidf, 4),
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


@csrf_exempt
@login_required
def batch_compare_all(request):
    """全库比对API：将一份文档与文件夹内所有文档逐一比对"""
    if not ensure_model():
        return JsonResponse({"code": 500, "msg": "暂无训练模型，请先完成模型训练！"})

    if request.method == "POST":
        data = _load_json_body(request)
        doc_id = data.get("doc_id")
        folder_id = data.get("folder_id", "")
        if not doc_id:
            return JsonResponse({"code": 400, "msg": "请选择要全库比对的基准文档"})
        try:
            target = visible_documents(request, Document.objects.filter(is_deleted=False)).get(id=doc_id)  # 公开文档为基准(排除已删)
        except Document.DoesNotExist:
            return JsonResponse({"code": 404, "msg": "基准文档不存在或无权访问（可能已被删除）"})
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

            sim = 0.7 * sim_semantic + 0.3 * sim_freq
            level, _ = get_level_by_threshold(sim, request.user.id)
            result_list.append({
                "name": doc.filename,
                "similarity": round(sim * 100, 2),
                "level": level
            })

        result_list.sort(key=lambda x: x["similarity"], reverse=True)
        OperationLog.objects.create(user=request.user, action="全库比对", detail=f"以{target.filename}为基准，比对{len(result_list)}个文档")
        return JsonResponse({
            "code": 200,
            "base_name": target.filename,
            "data": result_list
        })
    return JsonResponse({"code": 400, "msg": "仅支持POST请求"})


# ── 二、比对记录查询 ──────────────────────────────────────────────────────
@login_required
def get_records(request):
    """获取比对记录列表API：支持分页、排序、等级筛选"""
    records = filter_by_user(request, DetectRecord.objects.all()).order_by("-detect_time")
    total = records.count()
    page = int(request.GET.get("page", 1))
    page_size = int(request.GET.get("page_size", 20))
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
@csrf_exempt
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
    """导出比对记录CSV文件API"""
    res = HttpResponse(content_type="text/csv;charset=utf-8-sig")
    res["Content-Disposition"] = "attachment;filename=课程作业文本相似度检测报表.csv"
    writer = csv.writer(res)
    writer.writerow(["序号", "文档1", "文档2", "相似度", "相似度等级", "重复片段数", "重复片段详情", "检测时间"])
    for idx, item in enumerate(filter_by_user(request, DetectRecord.objects.all())):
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
@csrf_exempt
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


@csrf_exempt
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
@csrf_exempt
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
        return JsonResponse({"code": 500, "msg": f"删除失败：{str(e)}"})
