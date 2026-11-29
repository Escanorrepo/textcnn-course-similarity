# -*- coding: utf-8 -*-
"""
模块：settings.py（txtcnn项目配置）
功能：Django项目的全局配置文件
 配置分组：
   1. 基础配置（密钥/调试/主机）
   2. 应用注册
   3. 中间件
   4. 模板配置
   5. 数据库配置（SQLite）
   6. 密码验证
   7. 国际化（中文/上海时区）
   8. 静态文件与媒体文件
   9. 登录与会话配置
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       全局密钥（.secret_key 文件 / 环境变量）
#  二       调试模式与主机白名单
#  三       应用注册与中间件（含 WhiteNoise、X-Frame）
#  四       数据库（SQLite + WAL）
#  五       密码校验与会话
#  六       静态文件与媒体（WhiteNoise / collectstatic）
#  七       日志（RotatingFileHandler）
# ═════════════════════════════════════════════════════════════
import os
from pathlib import Path

# 项目根目录（manage.py所在目录）
BASE_DIR = Path(__file__).resolve().parent.parent

# ── 安全相关配置 ───────────────────────────────────────────────────────────
# Django 密钥：优先读取环境变量 DJANGO_SECRET_KEY；未设置时从项目根目录的
# .secret_key 文件读取，文件不存在则随机生成并持久化。
# 说明：密钥用于签名会话 cookie 与 CSRF token，硬编码的固定值可被用于伪造会话，
# 因此不允许直接写在代码中；持久化到文件是为了保证服务重启后已有会话不失效。
def _load_secret_key():
    key = os.environ.get("DJANGO_SECRET_KEY")
    if key:
        return key
    key_file = BASE_DIR / ".secret_key"
    if key_file.exists():
        saved = key_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    from django.core.management.utils import get_random_secret_key
    key = get_random_secret_key()
    try:
        key_file.write_text(key, encoding="utf-8")
    except OSError:
        pass          # 只读文件系统下退化为进程内临时密钥
    return key


# ── 全局密钥 ────────────────────────────────────────────────────────
#    用途：加载 Django SECRET_KEY：优先环境变量 DJANGO_SECRET_KEY，否则读根目录 .secret_key 文件
#    包含：密钥加载逻辑
SECRET_KEY = _load_secret_key()

# 是否开放公开注册：默认开启；对外部署可设环境变量 ALLOW_PUBLIC_REGISTRATION=0 关闭
ALLOW_PUBLIC_REGISTRATION = os.environ.get(
    "ALLOW_PUBLIC_REGISTRATION", "1"
).strip().lower() in ("1", "true", "yes", "on")

# 调试模式：由环境变量 DJANGO_DEBUG 控制，缺省为开启（便于本机演示与排错）。
# 部署到对外环境前须设为 0，并同步配置静态文件服务（DEBUG=False 时 Django
# 不再自动代理 /static/，需由 Nginx 或 WhiteNoise 提供），以及自定义 404/500 页面。
# ── 调试模式与主机白名单 ────────────────────────────────────────────────────────
#    用途：DEBUG 开关与 ALLOWED_HOSTS 白名单（环境变量 DJANGO_ALLOWED_HOSTS 可覆盖默认 4 主机）
#    包含：DEBUG / ALLOWED_HOSTS
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"

# 允许访问的主机（含本机与内网地址；对外部署时应改为具体域名）
ALLOWED_HOSTS = os.environ.get(
    "DJANGO_ALLOWED_HOSTS",
    "127.0.0.1,localhost,10.221.81.7,100.95.135.150"
).split(",")

# 已安装应用
# ── 应用注册与中间件 ────────────────────────────────────────────────────────
#    用途：注册 Django 应用与中间件链（含 WhiteNoise 静态压缩、X-Frame 点击劫持防护）
#    包含：INSTALLED_APPS / MIDDLEWARE
INSTALLED_APPS = [
    'django.contrib.admin',       # Django管理后台
    'django.contrib.auth',        # 用户认证系统
    'django.contrib.contenttypes',  # 内容类型框架
    'django.contrib.sessions',    # 会话框架
    'django.contrib.messages',    # 消息框架
    'django.contrib.staticfiles', # 静态文件管理
    'check_system',               # 本项目的文本相似度检测应用
]

# 中间件（请求/响应处理管道）
MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',          # 安全相关
    # 静态文件服务：DEBUG=False 时 Django 不再代理 /static/，由 WhiteNoise 直接托管，
    # 部署（含答辩现场关 DEBUG）时样式与脚本不会 404。
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',   # 会话支持
    'django.middleware.common.CommonMiddleware',              # 通用处理
    'django.middleware.csrf.CsrfViewMiddleware',              # CSRF防护
    'django.contrib.auth.middleware.AuthenticationMiddleware', # 用户认证
    'django.contrib.messages.middleware.MessageMiddleware',   # 消息框架
    'django.middleware.clickjacking.XFrameOptionsMiddleware', # 点击劫持防护
]

# 根URL配置模块
ROOT_URLCONF = 'txtcnn.urls'

# 模板配置
TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [os.path.join(BASE_DIR, 'templates')],  # 模板目录
        'APP_DIRS': True,  # 允许在各应用目录下查找模板
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'check_system.context_processors.registration_flags',
            ],
        },
    },
]

# WSGI应用入口（用于部署）
WSGI_APPLICATION = 'txtcnn.wsgi.application'

# 数据库配置：使用SQLite（轻量级文件数据库，无需额外安装）
# ── 数据库 ────────────────────────────────────────────────────────
#    用途：SQLite 单文件数据库（db.sqlite3）；WAL 并行读写由 apps.py 信号启用
#    包含：DATABASES
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',  # 数据库文件路径
        # 写并发时避免立即报 "database is locked"，等待最多 20 秒
        'OPTIONS': {'timeout': 20},
    }
}

# 密码验证规则
# ── 密码校验与会话 ────────────────────────────────────────────────────────
#    用途：Django 密码强度校验器与浏览器关闭即失效的会话策略
#    包含：AUTH_PASSWORD_VALIDATORS / SESSION_*
AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},  # 不能与用户信息太相似
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},            # 最小长度
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},           # 不能是常见密码
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},          # 不能纯数字
]

# 国际化配置
LANGUAGE_CODE = 'zh-hans'    # 简体中文
TIME_ZONE = 'Asia/Shanghai'  # 中国时区
USE_I18N = True              # 启用国际化
USE_TZ = True                # 启用时区感知

# 静态文件配置（CSS/JS/图片等）
# ── 静态文件与媒体 ────────────────────────────────────────────────────────
#    用途：静态文件目录（含训练曲线 train/train_logs）、collectstatic 输出目录与 WhiteNoise 存储
#    包含：STATIC_* / MEDIA_*
STATIC_URL = '/static/'
# 说明：只把训练曲线图所在的 train_logs 子目录暴露为静态资源。
# 此前误将整个 train/ 目录注册进来，导致 collectstatic 把训练脚本与训练日志
# 一并复制进 staticfiles_collected（并可经 /static/ 下载），此处已修正。
STATICFILES_DIRS = [
    BASE_DIR / "static",
    BASE_DIR / "train" / "train_logs",
]
# collectstatic 的输出目录（DEBUG=False 时由 WhiteNoise 从这里读取并压缩分发）
STATIC_ROOT = BASE_DIR / "staticfiles_collected"

# 上传文件配置（用户上传的文档存储目录）
MEDIA_URL = '/media/'
MEDIA_ROOT = os.path.join(BASE_DIR, "media")
os.makedirs(MEDIA_ROOT, exist_ok=True)  # 确保目录存在

# 静态文件存储后端：WhiteNoise 压缩存储（无需 manifest，避免模板中硬编码路径失效）。
# 仅在 DEBUG=False 时生效；开发模式下 Django 仍按 STATICFILES_DIRS 实时读取文件。
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
}

# 默认主键字段类型
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
# 登录页面URL（未登录时自动跳转）
LOGIN_URL = '/login/'
# 登录成功后跳转的URL
LOGIN_REDIRECT_URL = '/'

# 会话配置：关闭浏览器后登录状态失效，重新打开需重新登录
SESSION_EXPIRE_AT_BROWSER_CLOSE = True

# ── 日志配置 ───────────────────────────────────────────────────────────────
# 目的：异常不再只靠 print 输出到控制台，而是落盘留存，便于问题回溯。
# 目录 logs/ 与数据库、媒体文件同级，随项目迁移。
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "verbose": {
            "format": "[{asctime}] {levelname} {name} {message}",
            "style": "{",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "verbose",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(LOG_DIR / "app.log"),
            "maxBytes": 5 * 1024 * 1024,     # 单文件 5MB
            "backupCount": 3,                # 保留 3 个历史文件
            "encoding": "utf-8",
            "formatter": "verbose",
        },
    },
    "root": {"handlers": ["console", "file"], "level": "INFO"},
    "loggers": {
        # 业务代码统一使用 check_system.* 命名空间，便于按模块过滤
        "check_system": {"handlers": ["console", "file"], "level": "INFO", "propagate": False},
        # 第三方库降噪：jieba 初始化会输出大量 DEBUG 日志，污染应用日志
        "jieba": {"level": "WARNING", "propagate": False},
    },
}
