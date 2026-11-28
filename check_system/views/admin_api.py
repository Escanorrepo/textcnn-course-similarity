"""
模块：views/admin_api.py
功能：管理员模块：用户管理 / 公告 / 全局文档 / 备份 / 操作与登录日志 / 系统统计
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       操作日志（查询 / CSV 导出）
#  二       系统公告管理
#  三       视图切换与数据备份
#  四       用户账号管理（教师授权 / 注销联动文件清理）
#  五       全局文档管理（教师跨用户管理）
#  六       登录日志与系统统计
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖

import logging

logger = logging.getLogger(__name__)


# ── 一、操作日志（查询 / 导出） ───────────────────────────────────────────────
#    用途：用途：全站关键操作审计日志的查询与 CSV 导出
#    包含：包含：operation_logs / export_operation_logs
@login_required
def get_operation_logs(request):
    """获取操作日志"""
    logs = OperationLog.objects.filter(user=request.user).order_by("-create_time")[:50]
    data = [{
        "action": log.action,
        "detail": log.detail,
        "time": local_str(log.create_time),
    } for log in logs]
    return JsonResponse({"code": 200, "data": data})


@login_required
def export_operation_logs(request):
    """导出操作日志为CSV

    使用 csv.writer 而非手工字符串拼接：操作详情中常含逗号、顿号与换行
    （如「文档A.docx, 文档B.docx」），手工拼接会导致列错位、Excel 打开即乱。
    """
    logs = OperationLog.objects.filter(user=request.user).order_by("-create_time")
    response = HttpResponse(content_type="text/csv;charset=utf-8-sig")
    response["Content-Disposition"] = f'attachment;filename="操作日志_{request.user.username}.csv"'
    writer = csv.writer(response)
    writer.writerow(["操作类型", "操作详情", "操作时间"])
    for log in logs:
        writer.writerow([log.action, log.detail, local_str(log.create_time)])
    return response


# ── 二、系统公告管理 ──────────────────────────────────────────────────────
#    用途：用途：管理员发布、查看与删除系统公告
#    包含：包含：announcements 系列
@login_required
def get_announcements(request):
    """获取当前生效的公告"""
    announcements = Announcement.objects.filter(is_active=True).order_by("-create_time")[:5]
    data = [{
        "id": a.id,
        "title": a.title,
        "content": a.content,
        "created_by": a.created_by.username,
        "time": local_str(a.create_time, "%Y-%m-%d %H:%M"),
    } for a in announcements]
    return JsonResponse({"code": 200, "data": data})


@login_required
def create_announcement(request):
    """管理员发布公告"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "无权限"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    if request.content_type and "application/json" in request.content_type:
        data = _load_json_body(request)
    else:
        data = request.POST
    title = data.get("title", "").strip()
    content = data.get("content", "").strip()
    if not title or not content:
        return JsonResponse({"code": 400, "msg": "标题和内容不能为空"})
    Announcement.objects.create(title=title, content=content, created_by=request.user)
    OperationLog.objects.create(user=request.user, action="发布公告", detail=f"发布公告：{title}")
    return JsonResponse({"code": 200, "msg": "发布成功"})


@login_required
def delete_announcement(request):
    """管理员删除公告"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "无权限"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    ann_id = request.POST.get("id")
    try:
        ann = Announcement.objects.get(id=ann_id)
        ann.is_active = False
        ann.save()
        OperationLog.objects.create(user=request.user, action="删除公告", detail=f"删除公告：{ann.title}")
        return JsonResponse({"code": 200, "msg": "删除成功"})
    except Announcement.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "公告不存在"})


# ── 三、视图切换与数据备份 ───────────────────────────────────────────────────
#    用途：用途：管理端视图状态与数据备份导出
#    包含：包含：view_status / backup
@login_required
def get_view_status(request):
    """获取当前视图模式和是否管理员"""
    return JsonResponse({
        "code": 200,
        "is_staff": request.user.is_staff,
        "view_mode": get_view_mode(request),
        "username": request.user.username,
    })


@login_required
def backup_data(request):
    """一键备份当前用户数据"""
    docs = filter_by_user(request, Document.objects.all())
    records = filter_by_user(request, DetectRecord.objects.all())
    doc_data = [{
        "filename": d.filename,
        "word_count": len([c for c in (d.raw_content or "") if c.strip()]),
        "tag": d.tag,
        "version": d.version,
        "upload_time": local_str(d.upload_time),
    } for d in docs]
    record_data = [{
        "doc1": r.doc1.filename,
        "doc2": r.doc2.filename,
        "similarity": f"{r.similarity*100:.2f}%",
        "level": r.level,
        "remark": r.remark,
        "detect_time": local_str(r.detect_time),
    } for r in records]
    backup = {
        "backup_time": now_local().strftime("%Y-%m-%d %H:%M:%S"),
        "username": request.user.username,
        "documents": doc_data,
        "records": record_data,
        "summary": {
            "doc_count": len(doc_data),
            "record_count": len(record_data),
        }
    }
    response = HttpResponse(json.dumps(backup, ensure_ascii=False, indent=2), content_type="application/json")
    response["Content-Disposition"] = f'attachment;filename="文本相似度检测系统备份_{request.user.username}_{now_local().strftime("%Y%m%d_%H%M%S")}.json"'
    OperationLog.objects.create(user=request.user, action="数据备份", detail=f"备份{len(doc_data)}个文档，{len(record_data)}条记录")
    return response


# ── 四、用户账号管理 ──────────────────────────────────────────────────────
#    用途：用途：用户列表（含文档/记录计数）、教师授权、账号启用停用、注销——注销时 pre_delete 信号联动清理其磁盘文件（阈值/题库/文档原件）
#    包含：包含：admin_users / set_teacher / create_teacher / delete_user / toggle_user_active
@login_required
def admin_users(request):
    """最高权限（admin）查看所有用户"""
    if not request.user.is_superuser:
        return JsonResponse({"code": 403, "msg": "仅最高权限账号可管理用户"})
    users = User.objects.all().order_by("-date_joined")
    data = [{
        "username": u.username,
        "date_joined": local_str(u.date_joined, "%Y-%m-%d %H:%M"),
        "is_staff": u.is_staff,
        "is_superuser": u.is_superuser,
        "is_active": u.is_active,
        "doc_count": Document.objects.filter(user=u).count(),
        "record_count": DetectRecord.objects.filter(user=u).count(),
    } for u in users]
    return JsonResponse({"code": 200, "data": data})


@login_required
def toggle_user_active(request):
    """最高权限（admin）禁用/启用用户"""
    if not request.user.is_superuser:
        return JsonResponse({"code": 403, "msg": "仅最高权限账号可管理用户"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    data = _load_json_body(request)
    username = data.get("username")
    if not username or username == request.user.username:
        return JsonResponse({"code": 400, "msg": "不能操作自己"})
    try:
        u = User.objects.get(username=username)
        if u.is_superuser:
            return JsonResponse({"code": 400, "msg": "不能操作最高权限账号"})
        u.is_active = not u.is_active
        u.save()
        OperationLog.objects.create(user=request.user, action="用户管理", detail=f"{'启用' if u.is_active else '禁用'}用户：{username}")
        return JsonResponse({"code": 200, "msg": "操作成功", "is_active": u.is_active})
    except User.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "用户不存在"})

@login_required
def delete_user(request):
    """最高权限（admin）注销（删除）用户账号及其全部关联数据。

    数据库侧：User.delete() 借 ORM 外键 CASCADE 级联删除个人资料、文件夹、
    文档记录、比对记录、登录日志与公告；操作日志用 admin 身份单独记录。
    磁盘侧：pre_delete(User) 信号自动备份并清理该用户的文档原件、阈值 JSON、
    题库 JSON 与题库目录——无论从本页面、运维脚本还是 Django admin 删除账号，
    信号都会触发，无需本视图显式调用。
    """
    if not request.user.is_superuser:
        return JsonResponse({"code": 403, "msg": "仅最高权限账号可管理用户"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    data = _load_json_body(request)
    username = data.get("username")
    if not username or username == request.user.username:
        return JsonResponse({"code": 400, "msg": "不能删除自己"})
    try:
        u = User.objects.get(username=username)
        if u.is_superuser:
            return JsonResponse({"code": 400, "msg": "不能删除最高权限账号"})
        doc_count = Document.objects.filter(user=u).count()
        rec_count = DetectRecord.objects.filter(user=u).count()
        # 删除用户：外键 CASCADE 自动级联清理其全部关联数据库记录
        u.delete()
        op_detail = "注销用户：%s（其文档%d个、比对记录%d条及附属文件已一并删除）" % (username, doc_count, rec_count)
        OperationLog.objects.create(user=request.user, action="用户管理", detail=op_detail)
        return JsonResponse({"code": 200, "msg": "用户「%s」已注销" % username})
    except User.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "用户不存在"})




@login_required
def set_teacher(request):
    """最高权限（admin）将某用户设为/取消教师（切换 is_staff）"""
    if not request.user.is_superuser:
        return JsonResponse({"code": 403, "msg": "仅最高权限账号可管理用户"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    data = _load_json_body(request)
    username = data.get("username")
    if not username:
        return JsonResponse({"code": 400, "msg": "缺少用户名"})
    try:
        u = User.objects.get(username=username)
        if u.is_superuser:
            return JsonResponse({"code": 400, "msg": "不能操作最高权限账号"})
        u.is_staff = not u.is_staff
        u.save()
        OperationLog.objects.create(user=request.user, action="用户管理",
                                    detail=f"{'设为教师' if u.is_staff else '取消教师'}：{username}")
        return JsonResponse({"code": 200, "msg": "操作成功", "is_staff": u.is_staff})
    except User.DoesNotExist:
        return JsonResponse({"code": 404, "msg": "用户不存在"})


@login_required
def create_teacher(request):
    """最高权限（admin）直接创建教师账号（is_staff=True，带默认密保占位）"""
    if not request.user.is_superuser:
        return JsonResponse({"code": 403, "msg": "仅最高权限账号可管理用户"})
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST"})
    data = _load_json_body(request)
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if len(username) < 3:
        return JsonResponse({"code": 400, "msg": "用户名至少3个字符"})
    if len(password) < 6:
        return JsonResponse({"code": 400, "msg": "密码至少6个字符"})
    if User.objects.filter(username=username).exists():
        return JsonResponse({"code": 400, "msg": "用户名已存在"})
    try:
        u = User.objects.create_user(username=username, password=password, is_staff=True)
        UserProfile.objects.get_or_create(
            user=u,
            defaults={"security_question": "暂无", "security_answer": "暂无"}
        )
        OperationLog.objects.create(user=request.user, action="用户管理", detail=f"创建教师账号：{username}")
        return JsonResponse({"code": 200, "msg": "教师账号创建成功"})
    except Exception as e:
        logger.exception("创建教师账号失败 username=%s: %s", username, e)
        return JsonResponse({"code": 500, "msg": f"创建失败：{str(e)}"})



# ── 五、全局文档管理 ──────────────────────────────────────────────────────
#    用途：用途：教师查看并管理全部用户的文档
#    包含：包含：admin_all_docs
@login_required
def admin_all_docs(request):
    """管理员获取所有用户文档"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "无权限"})
    try:
        # 预取 folder 与 user：循环内读取 d.folder.name / 归属人，避免 N+1
        docs = Document.objects.select_related("folder", "user").filter(
            is_deleted=False).order_by("-upload_time")
        data = []
        for d in docs:
            data.append({
                "id": d.id,
                "filename": d.filename,
                "upload_time": local_str(d.upload_time, "%Y-%m-%d %H:%M") if d.upload_time else "",
                "owner": d.user.username if d.user else "未知",
                "folder": d.folder.name if d.folder else "未分类",
                "tag": d.tag or "",
                "word_count": len(d.content) if d.content else 0
            })
        return JsonResponse({"code": 200, "data": data})
    except Exception as e:
        logger.exception("管理员获取全部文档失败: %s", e)
        return JsonResponse({"code": 500, "msg": str(e), "data": []})


# ── 六、登录日志与系统统计 ───────────────────────────────────────────────────
#    用途：用途：登录日志查询与系统级全局统计
#    包含：包含：login_logs / system_stats
@login_required
def get_login_logs(request):
    """获取登录日志"""
    if request.user.is_staff:
        logs = LoginLog.objects.all().order_by("-login_time")[:100]
    else:
        logs = LoginLog.objects.filter(user=request.user).order_by("-login_time")[:50]
    data = [{
        "id": log.id,
        "username": log.user.username,
        "ip": log.ip_address or "未知",
        "user_agent": log.user_agent[:100] if log.user_agent else "",
        "login_time": local_str(log.login_time),
    } for log in logs]
    return JsonResponse({"code": 200, "data": data})


@login_required
def get_system_stats(request):
    """系统使用统计（仅管理员）"""
    if not request.user.is_staff:
        return JsonResponse({"code": 403, "msg": "无权限"})
    total_users = User.objects.count()
    active_users = User.objects.filter(is_active=True).count()
    total_docs = Document.objects.filter(is_deleted=False).count()
    total_records = DetectRecord.objects.count()
    today = now_local().date()
    today_records = DetectRecord.objects.filter(detect_time__date=today).count()
    today_logins = LoginLog.objects.filter(login_time__date=today).count()
    total_folders = Folder.objects.count()
    total_announcements = Announcement.objects.filter(is_active=True).count()
    # 最近7天查重趋势
    trend = []
    for i in range(6, -1, -1):
        day = today - timezone.timedelta(days=i)
        cnt = DetectRecord.objects.filter(detect_time__date=day).count()
        trend.append({"date": day.strftime("%m-%d"), "count": cnt})
    return JsonResponse({
        "code": 200,
        "data": {
            "total_users": total_users,
            "active_users": active_users,
            "total_docs": total_docs,
            "total_records": total_records,
            "today_records": today_records,
            "today_logins": today_logins,
            "total_folders": total_folders,
            "total_announcements": total_announcements,
            "trend": trend,
        }
    })
