# -*- coding: utf-8 -*-
"""
模块：urls.py（check_system应用）
功能：定义check_system应用的所有URL路由，将HTTP请求映射到对应的视图函数
路由分组（编号与下方行内注释一一对应）：
   一、认证相关      — 登录/登出/注册/忘记密码/协议页
   二、页面入口      — 首页
   三、文档管理API   — 上传/列表/预览/删除/重命名/批量删除/编辑/排序/标签
   四、查重检测API   — 两两比对/全库比对/记录/详情/删除/导出报告
   五、统计图表API   — 趋势/统计/模型信息/个人与系统统计
   六、阈值设置API   — 获取/设置比对阈值
   七、题库大全API   — 题库上传/录入/预览/编辑/删除
   八、个人中心API   — 修改密码/更新资料/修改密保
   九、文件夹管理API — 列表/创建/重命名/删除/移动/公开切换
   十、管理员API     — 全局文档/用户管理/公告/视图/备份
   十一、模型训练API — 启动训练/训练日志/训练状态
   十二、日志API     — 操作日志/登录日志
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  全站 64 组业务 API 的路由表，按 13 组划分：
#  一 认证 / 二 页面入口 / 三 文档管理 / 四 查重检测 / 五 统计图表 /
#  六 阈值设置 / 七 题库大全 / 八 个人中心 / 九 文件夹 / 十 管理员 /
#  十一 模型训练 / 十二 日志 / 十三 运维
# ═════════════════════════════════════════════════════════════
from django.urls import path
from django.shortcuts import render
from . import views


urlpatterns = [
    #  一、认证相关路由
    path("login/", views.login_view, name="login"),                   # 用户登录
    path("logout/", views.logout_view, name="logout"),                # 用户登出
    path("register/", views.register_view, name="register"),          # 用户注册
    path("forgot_password/", views.forgot_password_view, name="forgot_password"),  # 忘记密码（密保找回）
    path("agreement/", lambda request: render(request, "agreement.html"), name="agreement"),  # 服务协议
    path("privacy/", lambda request: render(request, "privacy.html"), name="privacy"),        # 隐私政策


    #  二、页面入口路由
    path("", views.index, name="index"),                              # 系统首页（主界面）

    #  三、文档管理API
    path('api/upload/', views.upload_file, name='upload_file'),       # 上传文档（支持docx/pdf/txt）
    path('api/docs/', views.get_docs, name='get_docs'),               # 获取文档列表（支持文件夹筛选）
    path('api/preview_doc/', views.preview_doc, name='preview_doc'),  # 预览文档内容
    path('api/delete_doc/', views.delete_doc, name='delete_doc'),     # 删除文档（删除记录并删除物理文件）
    path('api/rename_doc/', views.rename_doc, name='rename_doc'),     # 重命名文档
    path('api/batch_delete_docs/', views.batch_delete_docs, name='batch_delete_docs'),  # 批量删除文档
    path('api/update_doc_order/', views.update_doc_order, name='update_doc_order'),    # 更新文档拖拽排序
    path('api/update_doc_content/', views.update_doc_content, name='update_doc_content'),  # 在线编辑保存文档内容
    path('api/set_doc_tag/', views.set_doc_tag, name='set_doc_tag'),  # 设置文档标签


    #  四、查重检测API
    path('api/detect/', views.detect_similarity, name='detect_similarity'),        # 两两比对
    path('api/batch_cmp/', views.batch_compare_all, name='batch_cmp'),             # 全库比对
    path('api/records/', views.get_records, name='get_records'),                   # 比对记录列表（分页/排序）
    path('api/record_detail/', views.get_record_detail, name='record_detail'),     # 比对记录详情（重复片段）
    path('api/delete_record/', views.delete_record, name='delete_record'),         # 删除单条比对记录
    path('api/batch_delete_records/', views.batch_delete_records, name='batch_delete_records'),  # 批量删除记录
    path('api/export/', views.export_records, name='export_records'),              # 导出比对记录（CSV）
    path('api/export_pdf/', views.export_pdf_report, name='export_pdf'),           # 导出PDF查重报告
    path('api/export_word/', views.export_word_report, name='export_word'),        # 导出Word查重报告
    path('api/export_selected_pdf/', views.export_selected_pdf, name='export_selected_pdf'), # 批量导出选中记录PDF
    path('api/save_remark/', views.save_remark, name='save_remark'),               # 保存比对记录备注
    path('api/toggle_favorite/', views.toggle_favorite, name='toggle_favorite'),   # 收藏/取消收藏记录
    path('api/record_history/', views.get_record_history, name='record_history'),  # 文档查重历史

    #  五、统计图表API
    path('api/trend/', views.get_similarity_trend, name='similarity_trend'),       # 相似度趋势数据
    path('api/stats/', views.get_stats, name='get_stats'),                         # 首页统计数据
    path('api/model_info/', views.get_model_info, name='get_model_info'),          # 当前模型信息
    path('api/personal_stats/', views.get_personal_stats, name='personal_stats'),  # 个人统计数据
    path('api/system_stats/', views.get_system_stats, name='system_stats'),        # 系统全局统计（管理员）

    #  六、阈值设置API
    path('api/threshold/', views.get_threshold, name='get_threshold'),             # 获取比对阈值
    path('api/set_threshold/', views.set_threshold, name='set_threshold'),         # 设置比对阈值

    #  七、题库大全API
    path('api/question_bank/', views.get_question_bank, name='get_question_bank'),           # 获取题库列表
    path('api/question_bank/upload/', views.upload_question_bank, name='upload_question_bank'),  # 上传题库文档
    path('api/question_bank/add/', views.add_question_bank_text, name='add_question_bank'),    # 手动录入题库
    path('api/question_bank/delete/', views.delete_question_bank, name='delete_question_bank'),
    path('api/question_bank/update/', views.update_question_bank, name='update_question_bank'), # 编辑题库
    path('api/question_bank/preview/', views.preview_question_bank, name='preview_question_bank'), # 预览题库内容

    #  八、个人中心API
    path('api/change_password/', views.change_password, name='change_password'),   # 修改密码
    path('api/update_profile/', views.update_profile, name='update_profile'),      # 更新个人资料
    path('api/update_security/', views.update_security, name='update_security'),   # 修改密保问题

    #  九、文件夹管理API
    path('api/folders/', views.get_folders, name='get_folders'),                   # 文件夹列表（含公开文件夹）
    path('api/create_folder/', views.create_folder, name='create_folder'),         # 创建文件夹
    path('api/rename_folder/', views.rename_folder, name='rename_folder'),         # 重命名文件夹
    path('api/delete_folder/', views.delete_folder, name='delete_folder'),         # 删除文件夹
    path('api/move_doc_to_folder/', views.move_doc_to_folder, name='move_doc_to_folder'),     # 移动文档到文件夹
    path('api/toggle_folder_public/', views.toggle_folder_public, name='toggle_folder_public'),  # 切换文件夹公开/私有

    #  十、管理员API
    path('api/admin_all_docs/', views.admin_all_docs, name='admin_all_docs'),      # 管理员查看所有用户文档
    path('api/admin_users/', views.admin_users, name='admin_users'),               # 用户管理列表
    path('api/toggle_user_active/', views.toggle_user_active, name='toggle_user_active'),  # 启用/禁用用户
    path('api/set_teacher/', views.set_teacher, name='set_teacher'),  # 设置/取消教师
    path('api/create_teacher/', views.create_teacher, name='create_teacher'),  # 创建教师账号
    path('api/delete_user/', views.delete_user, name='delete_user'),  # 注销用户（管理员）
    path('api/announcements/', views.get_announcements, name='get_announcements'),  # 获取公告列表
    path('api/create_announcement/', views.create_announcement, name='create_announcement'),  # 发布公告
    path('api/delete_announcement/', views.delete_announcement, name='delete_announcement'),  # 删除公告
    path('api/view_status/', views.get_view_status, name='view_status'),           # 获取当前视图模式
    path('api/backup/', views.backup_data, name='backup_data'),                    # 数据备份下载

    #  十一、模型训练API
    # 说明：api/train/ 为兼容保留的别名（前端调用 api/train/start/，
    # 而 evaluation/tests/08_系统增强功能测试/test_enhancement.py 直接调用 api/train/
    # 做非法参数校验），两个入口指向同一视图，不可随意删除
    path('api/train/', views.start_train_api, name='train_api'),                   # 启动模型训练（别名，供测试套件调用）
    path('api/train/start/', views.start_train_api, name='start_train'),           # 启动模型训练（前端入口）
    path('api/train_log/', views.get_train_log, name='train_log'),                 # 获取训练日志
    path('api/train/status', views.train_status, name='train_status'),             # 获取训练状态

    #  十二、日志API
    path('api/operation_logs/', views.get_operation_logs, name='operation_logs'),  # 操作日志列表
    path('api/export_operation_logs/', views.export_operation_logs, name='export_operation_logs'),  # 导出操作日志
    path('api/login_logs/', views.get_login_logs, name='login_logs'),              # 登录日志列表

    #  十三、运维API
    path('api/health/', views.health, name='health'),                              # 健康检查（探活，无需登录）
    path('api/metrics/', views.metrics, name='metrics'),                            # 运行指标（模型/缓存/耗时）
]
