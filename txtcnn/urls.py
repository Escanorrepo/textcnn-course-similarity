# -*- coding: utf-8 -*-
"""
模块：urls.py（txtcnn项目根路由）
功能：项目根URL配置，将请求分发给各应用和静态文件服务
 路由说明：
   /admin/       — Django自带管理后台
   /             — check_system应用的所有路由（登录/查重/文档管理等）
   /train_logs/  — 训练日志和曲线图（开发与生产环境均可用）
   /media/       — 用户上传文件静态服务（开发环境）
"""
from django.contrib import admin
from django.urls import path, re_path, include
from django.conf import settings
from django.conf.urls.static import static
from django.views.static import serve as static_serve

urlpatterns = [
    path('admin/', admin.site.urls),       # Django管理后台
    path('', include('check_system.urls')),  # 文本相似度检测应用路由
]

# 训练曲线图：开发与生产环境均需可用。
# 前端"模型训练"页固定引用 /train_logs/train_curve.png（index.html），路径不可变更；
# 原 static() 辅助函数在 DEBUG=False 时返回空列表（Django 官方行为），
# 导致生产部署（关 DEBUG + WhiteNoise）下训练曲线 404，故改用 serve 视图无条件挂载。
urlpatterns += [
    re_path(r'^train_logs/(?P<path>.*)$', static_serve,
            {'document_root': str(settings.BASE_DIR / 'train' / 'train_logs')}),
]

# 开发环境下挂载媒体文件（用户上传文件）；
# 生产部署时应由 Web 服务器（Nginx 等）直接托管 MEDIA_ROOT
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
