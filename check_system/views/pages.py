"""
模块：views/pages.py
功能：页面模块：首页页面渲染
依赖：from .common import *（模型、工具函数、第三方库均由公共层提供）
"""

from .common import *  # noqa: F401,F403 公共层统一提供依赖


# ── 页面渲染 ──────────────────────────────────────────────────────
@login_required
def index(request):
    """渲染系统主页面（index.html），需登录"""
    return render(request, "index.html")
