#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模块：manage.py
功能：Django项目的命令行管理工具
 常用命令：
   python manage.py runserver              — 启动开发服务器（默认127.0.0.1:8000）
   python manage.py runserver 0.0.0.0:8000 — 启动服务器并允许局域网访问
   python manage.py makemigrations         — 生成数据库迁移文件
   python manage.py migrate                — 执行数据库迁移
   python manage.py createsuperuser        — 创建超级管理员
   python manage.py collectstatic          — 收集静态文件（部署时使用）
"""
import os
import sys


def main():
    """
    主函数：设置Django配置模块并执行命令行指令。
    用法：python manage.py <command> [options]
    """
    # 指定Django配置文件
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'txtcnn.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    # 执行命令行指令
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()
