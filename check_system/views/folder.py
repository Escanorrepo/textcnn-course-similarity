"""
模块：views/folder.py
功能：文件夹模块：文件夹增删改 / 移动文档 / 公开切换
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

from .common import *  # noqa: F401,F403 公共层统一提供依赖

import logging

logger = logging.getLogger(__name__)


# ── 一、文件夹查询 ───────────────────────────────────────────────────────
@login_required
def get_folders(request):
    """获取文件夹列表（包含自己的和公开的）"""
    try:
        # 自己的文件夹
        my_folders = Folder.objects.filter(user=request.user).order_by("sort_order", "-create_time")
        # 公开文件夹（别人创建的）
        public_folders = Folder.objects.filter(is_public=True).exclude(user=request.user).order_by("sort_order", "-create_time")
        data = []
        for f in my_folders:
            data.append({"id": f.id, "name": f.name, "count": f.documents.count(), "is_public": f.is_public, "is_owner": True, "owner": f.user.username if f.user else ""})
        for f in public_folders:
            data.append({"id": f.id, "name": f.name, "count": f.documents.count(), "is_public": True, "is_owner": False, "owner": f.user.username if f.user else ""})
        return JsonResponse({"code": 200, "data": data})
    except Exception as e:
        # 堆栈只进服务端日志，不再随响应返回给浏览器（避免暴露内部路径与代码结构）
        logger.exception("获取文件夹列表失败 用户=%s: %s", getattr(request.user, "username", "?"), e)
        return JsonResponse({"code": 500, "msg": str(e), "data": []})


# ── 二、文件夹创建 / 重命名 / 删除 ────────────────────────────────────────────
@login_required
def create_folder(request):
    """创建文件夹"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    name = request.POST.get("name", "").strip()
    is_public = request.POST.get("is_public", "false") == "true"
    if not name:
        return JsonResponse({"code": 400, "msg": "文件夹名称不能为空"})
    if not request.user.is_staff:
        is_public = False  # 学生只能创建私有文件夹，不能建公开文件夹
    folder = Folder.objects.create(user=request.user, name=name, is_public=is_public)
    OperationLog.objects.create(user=request.user, action="创建文件夹", detail=f"创建文件夹：{name}" + ("（公开）" if is_public else ""))
    return JsonResponse({"code": 200, "data": {"id": folder.id, "name": folder.name, "is_public": is_public}})


@login_required
def rename_folder(request):
    """重命名文件夹"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    folder_id = request.POST.get("folder_id")
    name = request.POST.get("name", "").strip()
    folder = Folder.objects.filter(id=folder_id, user=request.user).first()
    if not folder:
        return JsonResponse({"code": 404, "msg": "文件夹不存在"})
    old_name = folder.name
    folder.name = name
    folder.save()
    OperationLog.objects.create(user=request.user, action="重命名文件夹", detail=f"{old_name} → {name}")
    return JsonResponse({"code": 200, "msg": "重命名成功"})


@login_required
def delete_folder(request):
    """删除文件夹（文档移到未分类）"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    folder_id = request.POST.get("folder_id")
    folder = Folder.objects.filter(id=folder_id, user=request.user).first()
    if not folder:
        return JsonResponse({"code": 404, "msg": "文件夹不存在"})
    name = folder.name
    # 文档移到未分类（folder设为null）
    folder.documents.update(folder=None)
    folder.delete()
    OperationLog.objects.create(user=request.user, action="删除文件夹", detail=f"删除文件夹：{name}")
    return JsonResponse({"code": 200, "msg": "删除成功"})


# ── 三、文档移动与公开切换 ───────────────────────────────────────────────────
@login_required
def move_doc_to_folder(request):
    """移动文档到文件夹（支持公开文件夹）"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    doc_id = request.POST.get("doc_id")
    folder_id = request.POST.get("folder_id")  # 空字符串或null表示移到未分类
    doc = manage_documents(request, Document.objects.filter(id=doc_id)).first()
    if not doc:
        return JsonResponse({"code": 404, "msg": "文档不存在"})
    if folder_id and folder_id != "null" and folder_id != "":
        # 允许移动到自己的文件夹或公开文件夹
        folder = Folder.objects.filter(id=folder_id).filter(
            models.Q(user=request.user) | models.Q(is_public=True)
        ).first()
        if not folder:
            return JsonResponse({"code": 404, "msg": "文件夹不存在"})
        doc.folder = folder
    else:
        doc.folder = None
    doc.save()
    return JsonResponse({"code": 200, "msg": "移动成功"})


@login_required
def toggle_folder_public(request):
    """切换文件夹公开状态"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    folder_id = request.POST.get("folder_id")
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "仅教师可设置文件夹公开/私有"})
    folder = Folder.objects.filter(id=folder_id, user=request.user).first()
    if not folder:
        return JsonResponse({"code": 404, "msg": "文件夹不存在"})
    folder.is_public = not folder.is_public
    folder.save()
    OperationLog.objects.create(user=request.user, action="切换文件夹公开状态", detail=f"{folder.name} → {'公开' if folder.is_public else '私有'}")
    return JsonResponse({"code": 200, "msg": "操作成功", "is_public": folder.is_public})
