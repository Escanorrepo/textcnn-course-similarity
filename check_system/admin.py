# -*- coding: utf-8 -*-
"""
模块：admin.py
功能：注册哪些数据表可以在 Django 自带的 /admin/ 后台中管理。
说明：本系统所有管理功能（用户管理、公告、文档等）都在自研前端页面中实现，
      因此这里不再向 Django 原生后台注册模型，文件保持为空即可（不导入 admin）。
"""
# 如需启用原生后台，可写 from django.contrib import admin 并 admin.site.register(模型类)。
