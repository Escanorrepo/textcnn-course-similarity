# -*- coding: utf-8 -*-
"""
模块：urls.py（txtcnn项目根路由）
功能：项目根URL配置，将请求分发给各应用和静态文件服务
 路由说明：
   /admin/       — Django自带管理后台
   /             — check_system应用的所有路由（登录/查重/文档管理等）
   /train_logs/  — 训练日志和曲线图静态文件（开发环境）
   /media/       — 用户上传文件静态服务（开发环境）
"""
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),       # Django管理后台
    path('', include('check_system.urls')),  # 文本相似度检测应用路由
]

# 开发环境下挂载静态文件和媒体文件
if settings.DEBUG:
    # 训练日志和曲线图访问路径
    urlpatterns += static('/train_logs/', document_root=settings.BASE_DIR / 'train' / 'train_logs')
    # 用户上传文件访问路径
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
