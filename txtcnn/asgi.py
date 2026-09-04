# -*- coding: utf-8 -*-
"""
模块：asgi.py（项目部署入口 —— 异步方式）
功能：ASGI 是新一代异步 Web 标准，除了普通网页还能支持 WebSocket、长连接等。
      本文件同样暴露 application 可调用对象，供 ASGI 服务器（如 Daphne/Uvicorn）加载。
说明：本项目为传统同步请求，实际主要使用 wsgi.py；保留 asgi.py 是 Django 项目的标准结构。
"""
import os

from django.core.asgi import get_asgi_application

# 指定项目配置模块
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'txtcnn.settings')

# 生成全局 ASGI 应用对象
application = get_asgi_application()
