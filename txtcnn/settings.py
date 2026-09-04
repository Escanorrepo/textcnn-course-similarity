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
import os
from pathlib import Path

# 项目根目录（manage.py所在目录）
BASE_DIR = Path(__file__).resolve().parent.parent

# Django密钥（开发环境使用，生产环境应更换）
SECRET_KEY = 'django-insecure-test-key'
# 调试模式（开发时为True，生产环境应设为False）
DEBUG = True
# 允许访问的主机（空列表表示仅本机访问，局域网部署时添加内网IP）
ALLOWED_HOSTS = ['127.0.0.1','10.221.81.7']

# 已安装应用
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
            ],
        },
    },
]

# WSGI应用入口（用于部署）
WSGI_APPLICATION = 'txtcnn.wsgi.application'

# 数据库配置：使用SQLite（轻量级文件数据库，无需额外安装）
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',  # 数据库文件路径
    }
}

# 密码验证规则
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
STATIC_URL = '/static/'
STATICFILES_DIRS = [
    os.path.join(BASE_DIR, 'static'),
    BASE_DIR / "static",
    BASE_DIR / "train"  # 训练日志和曲线图目录
]

# 上传文件配置（用户上传的文档存储目录）
MEDIA_URL = '/media/'
MEDIA_ROOT = os.path.join(BASE_DIR, "media")
os.makedirs(MEDIA_ROOT, exist_ok=True)  # 确保目录存在

# 默认主键字段类型
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
# 登录页面URL（未登录时自动跳转）
LOGIN_URL = '/login/'
# 登录成功后跳转的URL
LOGIN_REDIRECT_URL = '/'

# 会话配置：关闭浏览器后登录状态失效，重新打开需重新登录
SESSION_EXPIRE_AT_BROWSER_CLOSE = True
