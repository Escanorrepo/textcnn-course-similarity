"""
模块：views/health.py
功能：系统健康检查与运行指标暴露
  - GET /api/health/   探活端点（部署/答辩前自检，无需登录，不返回任何业务数据）
  - GET /api/metrics/  运行指标（模型状态、题库缓存命中率、查重耗时分布、数据库日志模式）
依赖：from .common import *（全局模型状态、运行指标、日志等由公共层提供）
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       健康检查（数据库 + 模型加载状态）
#  二       运行指标（进程内聚合，登录可读）
# ═════════════════════════════════════════════════════════════

from .common import *  # noqa: F401,F403 公共层统一提供依赖
from . import common as _common   # 读取运行期全局状态（模型是否已加载不能在 import 时快照）

from django.db import connection

import logging

logger = logging.getLogger(__name__)

APP_VERSION = "1.0"



# ── 健康检查 ────────────────────────────────────────────────────────
#    用途：用途：无认证探活端点，返回数据库可用性与模型加载状态（供运维脚本）
#    包含：包含：health
def health(request):
    """健康检查：数据库可用性 + 模型加载状态。

    设计说明：
      - 不要求登录：部署探活（Nginx/运维脚本）无法携带会话；返回体不含用户名、
        文档、阈值等任何业务数据，仅有状态位，泄露风险为零；
      - 用 `Document.objects.exists()` 做一次真实查询，能同时验证连接、权限与
        表结构，比单纯返回 "ok" 更有意义；
      - HTTP 状态固定 200（探活脚本按 status 字段判断），避免把"模型未加载"
        这种可降级状态误判为服务不可用。
    """
    db_ok = True
    db_error = ""
    try:
        Document.objects.exists()
    except Exception as e:
        db_ok = False
        db_error = str(e)
        logger.exception("健康检查：数据库不可用: %s", e)

    model_ok = _common.model is not None
    status = "ok" if (db_ok and model_ok) else "degraded"

    return JsonResponse({
        "code": 200,
        "status": status,
        "version": APP_VERSION,
        "time": now_local().strftime("%Y-%m-%d %H:%M:%S"),
        "checks": {
            "database": "ok" if db_ok else "failed",
            "database_error": db_error,
            # 模型缺失属于可降级状态：查重的语义分支会置零，仍可用统计分支出分
            "model": "loaded" if model_ok else "not_loaded",
        },
    })


@login_required

# ── 运行指标 ────────────────────────────────────────────────────────
#    用途：用途：登录用户可读的进程内性能聚合（次数/均值/P95/缓存命中率）
#    包含：包含：metrics
def metrics(request):
    """运行指标：为性能优化提供客观口径（次数、均值、P95、缓存命中率）。

    仅登录用户可读；返回的是进程内聚合值，不含任何文档内容或用户标识。
    """
    snap = metrics_snapshot()

    # 数据库日志模式：验证 WAL 是否真的生效（而不是只写在配置里）
    journal_mode = None
    try:
        with connection.cursor() as cursor:
            cursor.execute("PRAGMA journal_mode;")
            journal_mode = (cursor.fetchone() or [None])[0]
    except Exception as e:
        logger.warning("读取 SQLite journal_mode 失败: %s", e)

    snap["database"] = {"engine": "sqlite3", "journal_mode": journal_mode}
    snap["code"] = 200
    return JsonResponse(snap)
