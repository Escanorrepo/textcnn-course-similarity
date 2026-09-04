# -*- coding: utf-8 -*-
"""
模块：wsgi.py（项目部署入口 —— 同步方式）
功能：WSGI 是传统的 Python Web 部署标准，本文件暴露一个名为 application 的可调用对象，
      供 uWSGI / Gunicorn 等生产服务器加载本项目。
说明：平时用 `python manage.py runserver` 本地调试时不会直接用到它；只有正式部署才需要。
"""
import os

from django.core.wsgi import get_wsgi_application

# 指定项目的配置模块为 txtcnn/settings.py
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'txtcnn.settings')

# 生成全局 WSGI 应用对象（部署服务器就是调用它来处理每个请求）
application = get_wsgi_application()
