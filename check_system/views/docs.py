"""
模块：views/docs.py
功能：文档管理模块：上传 / 列表 / 预览 / 删除 / 重命名 / 批量删除 / 排序 / 编辑 / 标签
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       文档上传（四格式解析 / 同名升版本 / 失败回滚）
#  二       文档列表与预览（文件夹聚合视图）
#  三       文档删除 / 重命名 / 批量删除（含物理文件清理）
#  四       文档标签 / 拖拽排序 / 在线编辑
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖

import logging

logger = logging.getLogger(__name__)


# ── 一、文档上传 ────────────────────────────────────────────────────────
#    用途：用途：接收 doc/docx/pdf/txt 上传（限 50MB），解析纯文本入库，同名文件自动升版本，解析失败回滚物理文件
#    包含：包含：upload_file
@login_required
def upload_file(request):
    """上传文档API：支持docx/pdf/txt，解析文本后保存到数据库"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})

    file = request.FILES.get("file")
    if not file:
        return JsonResponse({"code": 400, "msg": "未选择文件"})

    if file.size > 50 * 1024 * 1024:
        return JsonResponse({"code": 400, "msg": "文件过大，限制50MB以内"})
    if file.size == 0:
        # 空文件不进入后续流程：空文档无法提取文本，查重时语义分支会静默归零，
        # 且在列表中与正常文档无法区分，故在上传阶段直接拒绝。
        return JsonResponse({"code": 400, "msg": "文件内容为空，请上传有效文档"})

    name_part, ext = os.path.splitext(file.name)
    ext = ext.lower()
    if ext not in [".doc", ".docx", ".pdf", ".txt"]:
        return JsonResponse({"code": 400, "msg": "仅支持doc/docx/pdf/txt格式文件"})

    # 检查同名文档
    # 注意：同名检查只在「当前用户自己上传的文档」中进行。版本组（group_id）本就是
    # 按上传者维度组织的，若沿用 filter_by_user（教师全局视图下不过滤），
    # 教师上传同名文件时会命中他人文档，导致版本号跨用户串组、
    # 甚至把他人文档移入自己文件夹（见下方"移动到文件夹"分支）。
    existing = Document.objects.filter(filename=file.name, user=request.user).first()
    folder_id = request.POST.get("folder_id", "")
    target_folder = None
    if folder_id and folder_id != "null" and folder_id != "":
        # 可上传到【自己的文件夹】或【公开文件夹】
        target_folder = Folder.objects.filter(id=folder_id).filter(
            models.Q(user=request.user) | models.Q(is_public=True)
        ).first()
    # 普通用户（学生）只能上传到“公开文件夹”或“自己创建的文件夹”，不能传到他人私有空间
    if not request.user.is_staff:
        if not target_folder:
            return JsonResponse({"code": 403, "msg": "请先在左侧选择一个文件夹后再上传"})
        if (not target_folder.is_public) and target_folder.user_id != request.user.id:
            return JsonResponse({"code": 403, "msg": "只能上传到公开文件夹或自己创建的文件夹"})

    # 如果指定了文件夹，且存在同名未分类文档，则移动到文件夹，不重复创建
    if target_folder and existing and existing.folder is None:
        existing.folder = target_folder
        existing.save()
        OperationLog.objects.create(user=request.user, action="移动文档", detail=f"移动文档 {file.name} 到文件夹 {target_folder.name}")
        return JsonResponse({"code": 200, "msg": "文档已移动到文件夹"})

    version = 1
    group_id = ""
    save_name = file.name
    if existing:
        # 找到同组最大版本号
        group_id = existing.group_id or str(existing.id)
        max_ver = filter_by_user(request, Document.objects.filter(group_id=group_id)).aggregate(max_v=models.Max("version"))["max_v"] or 1
        version = max_ver + 1
        save_name = f"{name_part}_v{version}{ext}"

    save_dir = settings.MEDIA_ROOT
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_name)

    try:
        with open(save_path, "wb+") as f:
            for chunk in file.chunks():
                f.write(chunk)

        raw_text = extract_file_text(save_path)
        cleaned_text = clean_text(raw_text)

        Document.objects.create(
            user=request.user,
            filename=save_name,
            filepath=save_path,
            content=cleaned_text,
            raw_content=raw_text,
            version=version,
            group_id=group_id or "",
            folder=target_folder,
        )
        OperationLog.objects.create(user=request.user, action="上传文档", detail=f"上传文档: {file.name}")
        logger.info("上传文档 用户=%s 文件=%s 大小=%.1fKB", request.user.username, save_name, file.size / 1024)
        return JsonResponse({"code": 200, "msg": "上传成功"})
    except Exception as e:
        # 上传失败可能来自格式解析、落盘或入库，记录堆栈以定位具体环节
        logger.exception("上传失败: %s", e)
        print("上传失败:", traceback.format_exc())
        if os.path.exists(save_path):
            os.remove(save_path)
        return JsonResponse({"code": 500, "msg": f"上传失败：{str(e)}"})


# ── 二、文档列表与预览 ─────────────────────────────────────────────────────
#    用途：用途：按文件夹聚合视图返回文档列表；预览返回原始文本（超 5 万字截断并标记）
#    包含：包含：get_docs / preview_doc
@login_required
def get_docs(request):
    """获取文档列表API：支持文件夹筛选、关键词搜索、排序"""
    folder_id = request.GET.get("folder_id")  # 不传(None)=“全部文档”聚合视图
    # 预取 folder 外键：列表项需展示所属文件夹名称，避免逐行查询
    base_qs = Document.objects.select_related("folder").filter(is_deleted=False)
    if folder_id is None:
        # 全部文档：教师按全局/本人视图，普通用户只看自己上传的 → 账号文件隔离
        docs = filter_by_user(request, base_qs)
    else:
        # 进入某个文件夹/未分类：可见“自己的 + 公开文件夹内他人的”
        docs = visible_documents(request, base_qs)
        if folder_id == "null" or folder_id == "":
            docs = docs.filter(folder__isnull=True)
        elif not str(folder_id).isdigit():
            return JsonResponse({"code": 400, "msg": "folder_id 非法，应为数字"})
        else:
            docs = docs.filter(folder_id=int(folder_id))
    docs = docs.order_by("-upload_time")
    data = []
    for doc in docs:
        text = doc.raw_content or ""
        word_count = len([c for c in text if c.strip()])
        file_size = os.path.getsize(doc.filepath) if os.path.exists(doc.filepath) else 0
        data.append({
            "id": doc.id,
            "name": doc.filename,
            "content": doc.raw_content,
            "word_count": word_count,
            "tag": doc.tag,
            "version": doc.version,
            "upload_time": local_str(doc.upload_time, "%Y-%m-%d %H:%M"),
            "file_size": file_size,
            "folder_id": doc.folder_id if doc.folder_id else None,
            "folder_name": doc.folder.name if doc.folder else None,
            "owner": doc.user.username if doc.user else "",
            "is_owner": (doc.user_id == request.user.id),  # 是否为当前用户上传，前端据此控制操作权限
        })
    return JsonResponse({"code": 200, "data": data})


@login_required
def preview_doc(request):
    """预览文档内容API：返回文档原始文本

    超长文档（>5 万字）截断返回并附 truncated 标记，避免前端一次性渲染
    数十万字导致卡顿；正常课程作业（数千字）返回全文，行为不变。
    """
    PREVIEW_MAX_CHARS = 50000
    if request.method == "POST":
        doc_id = request.POST.get("doc_id")
        try:
            doc = visible_documents(request, Document.objects.filter(is_deleted=False)).get(id=doc_id)  # 允许预览公开文档(排除已删)
            raw = doc.raw_content or ""
            if len(raw) > PREVIEW_MAX_CHARS:
                return JsonResponse({"code": 200, "text": raw[:PREVIEW_MAX_CHARS],
                                     "truncated": True, "total_chars": len(raw)})
            return JsonResponse({"code": 200, "text": raw})
        except Document.DoesNotExist:
            return JsonResponse({"code": 400, "msg": "文档不存在"})
        except Exception as e:
            logger.exception("预览文档失败 doc_id=%s: %s", doc_id, e)
            return JsonResponse({"code": 500, "msg": f"预览失败：{str(e)}"})
    return JsonResponse({"code": 400, "msg": "仅支持POST请求"})


# ── 三、文档删除 / 重命名 / 批量删除 ───────────────────────────────────────────
#    用途：用途：文档删除（同步删除物理文件）、重命名（自动补扩展名）、批量删除
#    包含：包含：delete_doc / rename_doc / batch_delete_docs
@login_required
def delete_doc(request):
    """删除文档API：删除数据库记录，并同时删除服务器上的物理文件"""
    if request.method == "POST":
        doc_id = request.POST.get("doc_id")
        try:
            doc = manage_documents(request, Document.objects.filter(is_deleted=False)).get(id=doc_id)
            doc_name = doc.filename
            if os.path.exists(doc.filepath):
                os.remove(doc.filepath)
            doc.delete()
            OperationLog.objects.create(user=request.user, action="删除文档", detail=f"删除文档: {doc_name}")
            return JsonResponse({"code": 200, "msg": "删除成功"})
        except Document.DoesNotExist:
            return JsonResponse({"code": 400, "msg": "文档不存在"})
    return JsonResponse({"code": 400, "msg": "仅支持POST请求"})


@login_required
def rename_doc(request):
    """重命名文档API"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    doc_id = request.POST.get("doc_id")
    new_name = request.POST.get("new_name", "").strip()
    # 防路径穿越：与 Django 对上传文件名的处理保持一致（只取 basename）。
    # new_name 来自用户输入，若直接参与 os.path.join + os.rename，
    # 含 "../" 的名字可把文件写出到 media 目录之外（如覆盖项目根下的配置文件）
    new_name = os.path.basename(new_name.replace("\\", "/")).strip()
    if not doc_id or not new_name:
        return JsonResponse({"code": 400, "msg": "参数不完整"})
    try:
        doc = manage_documents(request, Document.objects.all()).get(id=doc_id)
        old_path = doc.filepath
        ext = os.path.splitext(doc.filename)[1]
        if not new_name.lower().endswith(ext.lower()):
            new_name = new_name + ext
        new_path = os.path.join(os.path.dirname(old_path), new_name)
        if os.path.exists(old_path):
            os.rename(old_path, new_path)
        doc.filename = new_name
        doc.filepath = new_path
        doc.save()
        OperationLog.objects.create(user=request.user, action="重命名文档", detail=f"文档重命名为: {new_name}")
        return JsonResponse({"code": 200, "msg": "重命名成功", "filename": new_name})
    except Document.DoesNotExist:
        return JsonResponse({"code": 400, "msg": "文档不存在"})
    except Exception as e:
        logger.exception("重命名文档失败 doc_id=%s 新名=%s: %s", doc_id, new_name, e)
        return JsonResponse({"code": 500, "msg": str(e)})


@login_required
def batch_delete_docs(request):
    """批量删除文档API"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    try:
        data = _load_json_body(request)
        ids = data.get("ids", [])
        if not ids:
            return JsonResponse({"code": 400, "msg": "请选择要删除的文档"})
        docs_to_delete = manage_documents(request, Document.objects.filter(id__in=ids, is_deleted=False))
        count = docs_to_delete.count()
        for doc in docs_to_delete:
            if os.path.exists(doc.filepath):
                os.remove(doc.filepath)
        docs_to_delete.delete()
        OperationLog.objects.create(user=request.user, action="批量删除文档", detail=f"批量删除{count}个文档")
        return JsonResponse({"code": 200, "msg": "批量删除成功"})
    except Exception as e:
        logger.exception("批量删除文档失败: %s", e)
        return JsonResponse({"code": 500, "msg": f"删除失败：{str(e)}"})


# ── 四、文档标签 / 排序 / 内容编辑 ────────────────────────────────────────────
#    用途：用途：文档标签设置、拖拽排序持久化、在线编辑内容保存
#    包含：包含：set_doc_tag / update_doc_order / update_doc_content
@login_required
def set_doc_tag(request):
    """设置文档标签"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    doc_id = request.POST.get("doc_id", "")
    tag = request.POST.get("tag", "").strip()[:50]
    try:
        doc = manage_documents(request, Document.objects.all()).get(id=doc_id)
        doc.tag = tag
        doc.save()
        OperationLog.objects.create(user=request.user, action="设置标签", detail=f"文档{doc.filename}标签设为:{tag}")
        return JsonResponse({"code": 200, "msg": "标签保存成功"})
    except Document.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "文档不存在"})
    except ValueError:
        return JsonResponse({"code": 400, "msg": "doc_id 非法，应为数字"})


@login_required
def update_doc_order(request):
    """更新文档排序"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    data = _load_json_body(request)
    ids = data.get("ids", [])
    for idx, doc_id in enumerate(ids):
        manage_documents(request, Document.objects.filter(id=doc_id)).update(sort_order=idx)
    return JsonResponse({"code": 200, "msg": "排序已保存"})


@login_required
def update_doc_content(request):
    """保存文档编辑内容"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    doc_id = request.POST.get("doc_id")
    content = request.POST.get("content", "")
    doc = manage_documents(request, Document.objects.filter(id=doc_id)).first()
    if not doc:
        return JsonResponse({"code": 404, "msg": "文档不存在"})
    doc.raw_content = content
    doc.content = clean_text(content)
    # 说明：Document 模型无 word_count 字段（列表与备份中的字数均为实时统计），
    # 此处原有一行 doc.word_count = ... 赋值不会落库，属无效代码，已移除
    doc.save()
    OperationLog.objects.create(user=request.user, action="编辑文档", detail=f"编辑文档: {doc.filename}")
    return JsonResponse({"code": 200, "msg": "保存成功"})
