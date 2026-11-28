"""
views 包：原单文件 views.py 按功能拆分为 10 个模块。
按依赖顺序聚合导出，对 urls.py 透明（views.函数名 照常可用）。
"""
from .common import *  # noqa: F401,F403
from .auth import *  # noqa: F401,F403
from .pages import *  # noqa: F401,F403
from .docs import *  # noqa: F401,F403
from .detect import *  # noqa: F401,F403
from .reports import *  # noqa: F401,F403
from .question_bank import *  # noqa: F401,F403
from .folder import *  # noqa: F401,F403
from .profile_api import *  # noqa: F401,F403
from .admin_api import *  # noqa: F401,F403
from .health import *  # noqa: F401,F403
