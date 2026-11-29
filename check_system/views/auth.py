"""
模块：views/auth.py
功能：认证模块：登录 / 登出 / 注册 / 忘记密码
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       登录与登出（失败计数提示）
#  二       注册（含密保）与两步式找回密码
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖
from django.conf import settings


# ── 一、登录与登出 ───────────────────────────────────────────────────────
#    用途：用途：会话登录（连续失败 3 次给出提示）与登出；登录写登录日志
#    包含：包含：login_view / logout_view
def login_view(request):
    """用户登录：验证用户名密码、记录登录日志；会话关闭浏览器即失效，每次重新打开先回登录页"""
    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")
        user = authenticate(request, username=username, password=password)
        if user:
            if not user.is_active:
                return render(request, "login.html", {"error": "账号已被禁用，请联系管理员"})
            login(request, user)
            # 会话仅在当前浏览器期间有效：关闭浏览器即失效，每次重新打开都先回到登录页
            request.session.set_expiry(0)
            request.session["login_fail_count"] = 0
            # 记录登录日志
            ip = request.META.get("HTTP_X_FORWARDED_FOR", request.META.get("REMOTE_ADDR", ""))
            if "," in ip:
                ip = ip.split(",")[0].strip()
            user_agent = request.META.get("HTTP_USER_AGENT", "")[:500]
            LoginLog.objects.create(user=user, ip_address=ip or None, user_agent=user_agent)
            return redirect("index")
        # 检查是否是被禁用的用户
        try:
            u = User.objects.get(username=username)
            if not u.is_active:
                return render(request, "login.html", {"error": "账号已被禁用，请联系管理员"})
        except User.DoesNotExist:
            pass
        fail_count = request.session.get("login_fail_count", 0) + 1
        request.session["login_fail_count"] = fail_count
        msg = "用户名或密码错误"
        if fail_count >= 3:
            msg = f"用户名或密码错误，已连续失败{fail_count}次，请确认账号信息"
        return render(request, "login.html", {"error": msg})
    return render(request, "login.html")


def logout_view(request):
    """用户登出：清除会话，跳转登录页"""
    logout(request)
    return redirect("login")


# ── 二、注册与找回密码 ─────────────────────────────────────────────────────
#    用途：用途：注册新账号（用户名/密码/密保问答）；两步式密保找回——先验密保答案再重置密码
#    包含：包含：register_view / forgot_password_view
def register_view(request):
    """用户注册"""
    if not getattr(settings, "ALLOW_PUBLIC_REGISTRATION", True):
        return render(
            request,
            "login.html",
            {"error": "公开注册已关闭，请联系管理员开通账号"},
            status=403,
        )
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        confirm = request.POST.get("confirm", "")
        security_question = request.POST.get("security_question", "").strip()
        security_answer = request.POST.get("security_answer", "").strip()
        if not username or not password:
            return render(request, "register.html", {"error": "用户名和密码不能为空"})
        if len(username) < 3:
            return render(request, "register.html", {"error": "用户名至少3个字符"})
        if len(password) < 6:
            return render(request, "register.html", {"error": "密码至少6个字符"})
        if password != confirm:
            return render(request, "register.html", {"error": "两次密码不一致"})
        if not security_question or not security_answer:
            return render(request, "register.html", {"error": "密保问题和答案不能为空"})
        if User.objects.filter(username=username).exists():
            return render(request, "register.html", {"error": "用户名已存在"})
        user = User.objects.create_user(username=username, password=password)
        UserProfile.objects.create(user=user, security_question=security_question, security_answer=security_answer)
        return render(request, "login.html", {"error": "注册成功，请登录"})
    return render(request, "register.html")


def forgot_password_view(request):
    """忘记密码/重置密码（需验证密保）"""
    if request.method == "POST":
        step = request.POST.get("step", "1")
        username = request.POST.get("username", "").strip()
        if step == "1":
            # 第一步：输入用户名，获取密保问题
            if not username:
                return render(request, "forgot_password.html", {"error": "请输入用户名", "step": "1"})
            try:
                user = User.objects.get(username=username)
                profile = UserProfile.objects.get(user=user)
                return render(request, "forgot_password.html", {
                    "step": "2",
                    "username": username,
                    "security_question": profile.security_question,
                })
            except User.DoesNotExist:
                return render(request, "forgot_password.html", {"error": "用户名不存在", "step": "1"})
            except UserProfile.DoesNotExist:
                return render(request, "forgot_password.html", {"error": "该用户未设置密保", "step": "1"})
        else:
            # 第二步：验证密保答案，重置密码
            security_answer = request.POST.get("security_answer", "").strip()
            new_password = request.POST.get("new_password", "")
            confirm = request.POST.get("confirm", "")
            if not security_answer:
                return render(request, "forgot_password.html", {"error": "请输入密保答案", "step": "2", "username": username, "security_question": request.POST.get("security_question", "")})
            if len(new_password) < 6:
                return render(request, "forgot_password.html", {"error": "新密码至少6个字符", "step": "2", "username": username, "security_question": request.POST.get("security_question", "")})
            if new_password != confirm:
                return render(request, "forgot_password.html", {"error": "两次密码不一致", "step": "2", "username": username, "security_question": request.POST.get("security_question", "")})
            try:
                user = User.objects.get(username=username)
                profile = UserProfile.objects.get(user=user)
                if profile.security_answer != security_answer:
                    return render(request, "forgot_password.html", {"error": "密保答案错误", "step": "2", "username": username, "security_question": profile.security_question})
                user.set_password(new_password)
                user.save()
                return render(request, "login.html", {"error": "密码重置成功，请用新密码登录"})
            except User.DoesNotExist:
                return render(request, "forgot_password.html", {"error": "用户名不存在", "step": "1"})
    return render(request, "forgot_password.html", {"step": "1"})
