"""
模块：views/question_bank.py
功能：题库模块：题库上传 / 手动录入 / 预览 / 编辑 / 删除
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       题库列表（含作者列与字数统计）
#  二       上传题库文件（解析为题目行，同名不覆盖）
#  三       手动录入题库
#  四       删除题库（含物理文件清理）
#  五       编辑题库（名称与题目内容）
#  六       预览题库内容
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖

import logging

logger = logging.getLogger(__name__)


# ── 一、题库列表 ────────────────────────────────────────────────────────
#    用途：用途：返回当前教师的题库列表，含作者（上传账号名）、来源、字数、时间
#    包含：包含：get_question_bank
@login_required
def get_question_bank(request):
    """获取题库列表API"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "题库仅对教师（管理员）开放"})
    items = _load_question_bank(request.user.id)
    data = []
    for item in items:
        data.append({
            "id": item.get("id"),
            "name": item.get("name"),
            "source": item.get("source", "upload"),  # upload=文件上传, manual=手动录入
            # 作者：新条目写入时记录上传账号；老条目无该字段时回退当前账号名
            # （题库按用户独立文件存储，条目本就属于当前登录账号）
            "author": item.get("author") or request.user.username,
            "char_count": len(item.get("content", "")),
            "created_at": item.get("created_at", ""),
        })
    return JsonResponse({"code": 200, "data": data, "total": len(data)})


# ── 二、上传题库文件 ──────────────────────────────────────────────────────
#    用途：用途：上传题库文档并解析为题目行入库；同名源文件不覆盖（自动加序号），解析失败清理残留
#    包含：包含：upload_question_bank
@login_required
def upload_question_bank(request):
    """上传题库文档API：接收文件，提取文本，加入题库"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "题库仅对教师（管理员）开放"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    file = request.FILES.get("file")
    if not file:
        return JsonResponse({"code": 400, "msg": "未选择文件"})
    ext = os.path.splitext(file.name)[1].lower()
    if ext not in [".doc", ".docx", ".pdf", ".txt"]:
        return JsonResponse({"code": 400, "msg": "仅支持doc/docx/pdf/txt格式"})
    try:
        qb_dir = _get_question_bank_dir(request.user.id)
        os.makedirs(qb_dir, exist_ok=True)
        # 同名题库文件不覆盖：自动追加 _1/_2 序号，避免后传的题库覆盖先传的源文件
        # （条目名同步使用最终文件名，删除条目时才能正确定位到物理文件）
        base_name, base_ext = os.path.splitext(file.name)
        save_name = file.name
        seq = 1
        while os.path.exists(os.path.join(qb_dir, save_name)):
            save_name = f"{base_name}_{seq}{base_ext}"
            seq += 1
        save_path = os.path.join(qb_dir, save_name)
        with open(save_path, "wb+") as f:
            for chunk in file.chunks():
                f.write(chunk)
        text = extract_file_text(save_path)
        if not text or len(text.strip()) < 1:
            os.remove(save_path)
            return JsonResponse({"code": 400, "msg": "文件内容为空或无法解析"})
        items = _load_question_bank(request.user.id)
        new_id = max([it.get("id", 0) for it in items], default=0) + 1
        items.append({
            "id": new_id,
            "name": save_name,
            "source": "upload",
            "author": request.user.username,
            "content": text,
            "created_at": now_local().strftime("%Y-%m-%d %H:%M:%S"),
        })
        _save_question_bank(items, request.user.id)
        OperationLog.objects.create(user=request.user, action="上传题库", detail=f"上传题库文档：{save_name}（{len(text)}字）")
        return JsonResponse({"code": 200, "msg": "题库上传成功", "id": new_id, "char_count": len(text)})
    except Exception as e:
        logger.exception("题库上传失败 用户=%s: %s", getattr(request.user, "username", "?"), e)
        return JsonResponse({"code": 500, "msg": f"上传失败：{str(e)}"})


# ── 三、手动录入题库 ──────────────────────────────────────────────────────
#    用途：用途：手工粘贴题目内容（一行一题）建立题库条目
#    包含：包含：add_question_bank
@login_required
def add_question_bank_text(request):
    """手动录入题库API：文本框输入题目内容，直接加入题库"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "题库仅对教师（管理员）开放"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    name = request.POST.get("name", "").strip()
    content = request.POST.get("content", "").strip()
    if not content:
        return JsonResponse({"code": 400, "msg": "题库内容不能为空"})
    if not name:
        name = f"手动录入_{now_local().strftime('%Y%m%d_%H%M%S')}"
    items = _load_question_bank(request.user.id)
    new_id = max([it.get("id", 0) for it in items], default=0) + 1
    items.append({
        "id": new_id,
        "name": name,
        "source": "manual",
        "author": request.user.username,
        "content": content,
        "created_at": now_local().strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save_question_bank(items, request.user.id)
    OperationLog.objects.create(user=request.user, action="录入题库", detail=f"手动录入题库：{name}（{len(content)}字）")
    return JsonResponse({"code": 200, "msg": "题库录入成功", "id": new_id, "char_count": len(content)})


# ── 四、删除题库 ────────────────────────────────────────────────────────
#    用途：用途：删除题库条目并清理对应的物理源文件
#    包含：包含：delete_question_bank
@login_required
def delete_question_bank(request):
    """删除题库条目API"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "题库仅对教师（管理员）开放"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        data = _load_json_body(request)
        qid = data.get("id")
    except Exception as exc:
        # JSON 体解析失败时回退表单参数（正常兼容路径，DEBUG 级留痕）
        logger.debug("删除题库：JSON 解析失败，回退表单参数: %s", exc)
        qid = request.POST.get("id")
    if not qid:
        return JsonResponse({"code": 400, "msg": "缺少题库ID"})
    # 题库 ID 必须为数字：直接 int(qid) 遇非数字会抛 ValueError 导致 500
    try:
        qid = int(qid)
    except (TypeError, ValueError):
        return JsonResponse({"code": 400, "msg": "题库ID非法，应为数字"})
    items = _load_question_bank(request.user.id)
    new_items = [it for it in items if it.get("id") != qid]
    if len(new_items) == len(items):
        return JsonResponse({"code": 404, "msg": "题库不存在"})
    # 如果是文件上传的，同时删除文件
    for it in items:
        if it.get("id") == qid and it.get("source") == "upload":
            qdir = _get_question_bank_dir(request.user.id)
            fpath = os.path.join(qdir, it.get("name", ""))
            if not os.path.exists(fpath):
                fpath = os.path.join(QUESTION_BANK_DIR, it.get("name", ""))
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception as exc:
                    # 文件删除失败不阻断题库条目删除，但必须留痕（残留文件会占空间）
                    logger.warning("题库条目已删除，但文件删除失败 fpath=%s: %s", fpath, exc)
    _save_question_bank(new_items, request.user.id)
    OperationLog.objects.create(user=request.user, action="删除题库", detail=f"删除题库ID：{qid}")
    return JsonResponse({"code": 200, "msg": "题库已删除"})


# ── 五、编辑题库 ────────────────────────────────────────────────────────
#    用途：用途：修改题库名称与题目内容
#    包含：包含：update_question_bank
@login_required
def update_question_bank(request):
    """编辑题库API：修改题库名称和内容"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "题库仅对教师（管理员）开放"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        data = _load_json_body(request)
        qid = data.get("id")
        name = data.get("name", "").strip()
        content = data.get("content", "")
    except Exception as exc:
        logger.debug("编辑题库：JSON 解析失败，回退表单参数: %s", exc)
        qid = request.POST.get("id")
        name = request.POST.get("name", "").strip()
        content = request.POST.get("content", "")
    if not qid:
        return JsonResponse({"code": 400, "msg": "缺少题库ID"})
    try:
        qid = int(qid)
    except (TypeError, ValueError):
        return JsonResponse({"code": 400, "msg": "题库ID非法，应为数字"})
    if not name:
        return JsonResponse({"code": 400, "msg": "题库名称不能为空"})
    items = _load_question_bank(request.user.id)
    found = False
    for it in items:
        if it.get("id") == qid:
            it["name"] = name
            it["content"] = content
            it["updated_at"] = now_local().strftime("%Y-%m-%d %H:%M:%S")
            found = True
            break
    if not found:
        return JsonResponse({"code": 404, "msg": "题库不存在"})
    _save_question_bank(items, request.user.id)
    try:
        OperationLog.objects.create(user=request.user, action="编辑题库", detail=f"编辑题库ID：{qid}，名称：{name}")
    except Exception as exc:
        # 操作日志写入失败不影响业务结果，但需留痕以便审计缺口可查
        logger.warning("编辑题库成功，但操作日志写入失败 qid=%s: %s", qid, exc)
    return JsonResponse({"code": 200, "msg": "修改成功", "char_count": len(content)})


# ── 六、预览题库 ────────────────────────────────────────────────────────
#    用途：用途：查看题库条目的完整题目内容
#    包含：包含：preview_question_bank
@login_required
def preview_question_bank(request):
    """预览题库内容API"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "题库仅对教师（管理员）开放"})
    qid = request.GET.get("id")
    if not qid:
        return JsonResponse({"code": 400, "msg": "缺少题库ID"})
    try:
        qid = int(qid)
    except (TypeError, ValueError):
        return JsonResponse({"code": 400, "msg": "题库ID非法，应为数字"})
    items = _load_question_bank(request.user.id)
    for it in items:
        if it.get("id") == qid:
            return JsonResponse({"code": 200, "name": it.get("name"), "content": it.get("content", ""), "source": it.get("source")})
    return JsonResponse({"code": 404, "msg": "题库不存在"})
