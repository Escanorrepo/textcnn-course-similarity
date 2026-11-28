"""
模块：views/profile_api.py
功能：个人中心模块：改密 / 资料 / 密保 / 个人统计
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       账号安全（修改密码 / 密保问答）
#  二       个人资料与个人查重统计
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖


# ── 一、账号安全（修改密码 / 密保） ─────────────────────────────────────────────
#    用途：用途：登录用户修改密码与密保问答
#    包含：包含：change_password / update_security
@login_required
def change_password(request):
    """修改密码"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    old_password = request.POST.get("old_password", "")
    new_password = request.POST.get("new_password", "")
    confirm = request.POST.get("confirm", "")
    if not old_password or not new_password:
        return JsonResponse({"code": 400, "msg": "密码不能为空"})
    if len(new_password) < 6:
        return JsonResponse({"code": 400, "msg": "新密码至少6个字符"})
    if new_password != confirm:
        return JsonResponse({"code": 400, "msg": "两次新密码不一致"})
    if not request.user.check_password(old_password):
        return JsonResponse({"code": 400, "msg": "原密码错误"})
    request.user.set_password(new_password)
    request.user.save()
    OperationLog.objects.create(user=request.user, action="修改密码", detail="用户修改了登录密码")
    return JsonResponse({"code": 200, "msg": "密码修改成功，请重新登录"})


# ── 二、个人资料与个人统计 ───────────────────────────────────────────────────
#    用途：用途：更新个人资料（昵称等）与个人查重统计
#    包含：包含：update_profile / personal_stats
@login_required
def update_profile(request):
    """更新个人资料"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    username = request.POST.get("username", "").strip()
    email = request.POST.get("email", "").strip()
    if not username:
        return JsonResponse({"code": 400, "msg": "用户名不能为空"})
    # 检查用户名是否已被其他用户使用
    if User.objects.filter(username=username).exclude(id=request.user.id).exists():
        return JsonResponse({"code": 400, "msg": "用户名已存在"})
    old_name = request.user.username
    request.user.username = username
    if email:
        request.user.email = email
    request.user.save()
    OperationLog.objects.create(user=request.user, action="修改个人资料", detail=f"用户名：{old_name} → {username}")
    return JsonResponse({"code": 200, "msg": "保存成功"})


@login_required
def update_security(request):
    """修改密保问题"""
    if request.method != "POST":
        return JsonResponse({"code": 400, "msg": "仅支持POST请求"})
    question = request.POST.get("security_question", "").strip()
    answer = request.POST.get("security_answer", "").strip()
    if not question or not answer:
        return JsonResponse({"code": 400, "msg": "密保问题和答案不能为空"})
    profile, created = UserProfile.objects.get_or_create(user=request.user)
    profile.security_question = question
    profile.security_answer = answer
    profile.save()
    OperationLog.objects.create(user=request.user, action="修改密保", detail=f"密保问题：{question}")
    return JsonResponse({"code": 200, "msg": "密保修改成功"})


@login_required
def get_personal_stats(request):
    """个人查重统计"""
    records = filter_by_user(request, DetectRecord.objects.all())
    total = records.count()
    avg_sim = records.aggregate(avg=models.Avg("similarity"))["avg"] or 0
    max_sim = records.aggregate(max=models.Max("similarity"))["max"] or 0
    # 本月统计
    month_start = now_local().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    month_records = records.filter(detect_time__gte=month_start)
    month_count = month_records.count()
    month_avg = month_records.aggregate(avg=models.Avg("similarity"))["avg"] or 0
    return JsonResponse({
        "code": 200,
        "total": total,
        "avg_similarity": round(avg_sim * 100, 2),
        "max_similarity": round(max_sim * 100, 2),
        "month_count": month_count,
        "month_avg": round(month_avg * 100, 2),
    })
