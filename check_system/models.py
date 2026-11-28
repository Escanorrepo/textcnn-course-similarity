# -*- coding: utf-8 -*-
"""
模块：models.py
功能：定义系统所有数据库模型（表结构）
所属应用：check_system
模型清单：
   1. UserProfile   — 用户扩展信息（密保问题）
   2. Folder        — 文档文件夹（支持公开/私有）
   3. Document      — 上传的文档
   4. DetectRecord  — 比对记录
   5. OperationLog  — 操作日志
   6. Announcement  — 系统公告
   7. LoginLog      — 登录日志
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       用户扩展模型 UserProfile（角色与密保）
#  二       文件夹模型 Folder（可公开共享）
#  三       文档模型 Document（版本管理 / 软删除 / 排序）
#  四       比对记录模型 DetectRecord（相似度 / 等级留痕）
#  五       操作日志模型 OperationLog（关键操作审计）
#  六       公告模型 Announcement（管理员发布）
#  七       登录日志模型 LoginLog（IP / UA 审计）
# ═════════════════════════════════════════════════════════════
from django.db import models
from django.contrib.auth.models import User


# ── 一、用户扩展模型 ────────────────────────────────────────────────────
#    用途：用途：一对一扩展 Django User，存密保问题与答案（找回密码用）
#    包含：包含：UserProfile
class UserProfile(models.Model):
    """
    用户扩展信息表
    与Django内置User模型一对一关联，存储密保问题和答案，用于找回密码。

    字段说明：
      user             — 关联的Django用户（一对一）
      security_question — 密保问题文本
      security_answer   — 密保答案（明文存储，仅用于简单校验）
    """
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="profile")
    security_question = models.CharField(max_length=200, verbose_name="密保问题")
    security_answer = models.CharField(max_length=200, verbose_name="密保答案")

    def __str__(self):
        """返回对象的字符串表示，用于Django Admin显示"""
        return f"{self.user.username}的密保"


# ── 二、文件夹模型 ─────────────────────────────────────────────────────
#    用途：用途：文档分组容器，支持公开共享（他人可见可上传）
#    包含：包含：Folder
class Folder(models.Model):
    """
    文档文件夹表
    用户可创建文件夹对文档进行分类管理，支持公开/私有设置。
    公开文件夹其他用户可见并可上传文档（教师端/学生端协同功能）。

    字段说明：
      user        — 创建者用户（外键）
      name        — 文件夹名称
      sort_order  — 排序序号（越小越靠前）
      is_public   — 是否公开（True=其他用户可见，False=仅自己可见）
      create_time — 创建时间（自动生成）
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="folders", null=True)
    name = models.CharField(max_length=100, verbose_name="文件夹名称")
    sort_order = models.IntegerField(verbose_name="排序", default=0)
    is_public = models.BooleanField(verbose_name="是否公开", default=False)
    create_time = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")

    class Meta:
        """元数据：默认按排序序号升序、创建时间降序排列"""
        ordering = ["sort_order", "-create_time"]

    # __str__：后台/下拉框里显示这条文件夹的文字
    def __str__(self):
        return self.name


# ── 三、文档模型 ──────────────────────────────────────────────────────
#    用途：用途：上传文档的元数据与原文，含版本管理（group_id/version）、软删除、拖拽排序
#    包含：包含：Document
class Document(models.Model):
    """
    文档表
    存储用户上传的文档信息，包括文件路径、文本内容、标签、版本等。

    字段说明：
      user        — 上传者用户（外键）
      folder      — 所属文件夹（外键，可为空=未分类）
      filename    — 文件名
      filepath    — 文件在服务器上的存储路径
      content     — 清洗后的纯文本（用于查重计算）
      raw_content — 原始全文（保留格式，用于预览和报告）
      tag         — 文档标签（用户自定义）
      version     — 版本号（同名文件重新上传时递增）
      group_id    — 版本组ID（同一文件的不同版本共享group_id）
      sort_order  — 拖拽排序序号
      is_deleted  — 软删除标记（True=在回收站中）
      delete_time — 删除时间
      upload_time — 上传时间（自动生成）
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="documents", null=True)
    folder = models.ForeignKey(Folder, on_delete=models.SET_NULL, related_name="documents", null=True, blank=True)
    filename = models.CharField(max_length=200, verbose_name="文件名")
    filepath = models.CharField(max_length=300, verbose_name="存储路径")
    content = models.TextField(verbose_name="清洗后文本")
    raw_content = models.TextField(verbose_name="原始全文", default="")
    tag = models.CharField(max_length=50, verbose_name="标签", default="", blank=True)
    version = models.IntegerField(verbose_name="版本号", default=1)
    group_id = models.CharField(max_length=50, verbose_name="版本组ID", default="", blank=True)
    sort_order = models.IntegerField(verbose_name="排序", default=0)
    is_deleted = models.BooleanField(verbose_name="是否删除", default=False)
    delete_time = models.DateTimeField(verbose_name="删除时间", null=True, blank=True)
    upload_time = models.DateTimeField(auto_now_add=True, verbose_name="上传时间")

    class Meta:
        """元数据：默认按排序序号升序、上传时间降序排列"""
        ordering = ["sort_order", "-upload_time"]
        # 上传时的同名检查按 filename 精确查询，加索引避免数据量增长后全表扫描
        indexes = [models.Index(fields=["filename"], name="idx_document_filename")]

    # __str__：显示文档的文件名
    def __str__(self):
        return self.filename


# ── 四、比对记录模型 ────────────────────────────────────────────────────
#    用途：用途：每次查重的留痕——文档对、融合相似度、等级；支持收藏与备注
#    包含：包含：DetectRecord
class DetectRecord(models.Model):
    """
    比对记录表
    存储两两比对和全库比对的结果，包括相似度分数、相似度等级、备注等。

    字段说明：
      user        — 执行查重的用户（外键）
      doc1        — 比对文档A（外键）
      doc2        — 比对文档B（外键）
      similarity  — 综合相似度分数（0~1，已融合多算法）
      level       — 相似等级（低相似/轻度相似/高度相似）
      remark      — 用户备注（如"已修改"、"待确认"）
      is_favorite — 是否收藏
      detect_time — 检测时间（自动生成）
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="records", null=True)
    doc1 = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="cmp1")
    doc2 = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="cmp2")
    similarity = models.FloatField(verbose_name="相似度")
    level = models.CharField(max_length=20, verbose_name="相似度等级")
    remark = models.CharField(max_length=200, verbose_name="备注", default="", blank=True)
    is_favorite = models.BooleanField(verbose_name="是否收藏", default=False)
    detect_time = models.DateTimeField(auto_now_add=True, verbose_name="检测时间")

    class Meta:
        """元数据：默认按检测时间降序排列"""
        ordering = ["-detect_time"]
        # 趋势图按 detect_time 做日期范围查询，加索引避免数据量增长后全表扫描
        indexes = [models.Index(fields=["detect_time"], name="idx_detect_time")]

    # __str__：显示“文档1 VS 文档2”
    def __str__(self):
        return f"{self.doc1.filename} VS {self.doc2.filename}"


# ── 五、操作日志模型 ────────────────────────────────────────────────────
#    用途：用途：上传/查重/删除/导出等关键操作的审计留痕
#    包含：包含：OperationLog
class OperationLog(models.Model):
    """
    操作日志表
    记录用户的关键操作（上传、删除、查重、登录等），用于审计和追溯。

    字段说明：
      user        — 操作用户（外键）
      action      — 操作类型（如upload/delete/detect/login）
      detail      — 操作详情描述
      create_time — 操作时间（自动生成）
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE, verbose_name="操作用户")
    action = models.CharField(max_length=50, verbose_name="操作类型")
    detail = models.CharField(max_length=300, verbose_name="操作详情", default="")
    create_time = models.DateTimeField(auto_now_add=True, verbose_name="操作时间")

    # Meta：元配置（排序方式等）
    class Meta:
        ordering = ["-create_time"]

    # __str__：显示“用户名 - 操作”
    def __str__(self):
        return f"{self.user.username} - {self.action}"


# ── 六、公告模型 ──────────────────────────────────────────────────────
#    用途：用途：管理员发布的系统公告
#    包含：包含：Announcement
class Announcement(models.Model):
    """
    系统公告表
    管理员发布的系统公告，在首页轮播展示。

    字段说明：
      title       — 公告标题
      content     — 公告内容
      created_by  — 发布人（外键，管理员）
      is_active   — 是否显示（True=当前展示，False=已下线）
      create_time — 发布时间（自动生成）
    """
    title = models.CharField(max_length=200, verbose_name="公告标题")
    content = models.TextField(verbose_name="公告内容")
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, verbose_name="发布人")
    is_active = models.BooleanField(verbose_name="是否显示", default=True)
    create_time = models.DateTimeField(auto_now_add=True, verbose_name="发布时间")

    # Meta：元配置（排序方式等）
    class Meta:
        ordering = ["-create_time"]

    # __str__：显示公告标题
    def __str__(self):
        return self.title


# ── 七、登录日志模型 ────────────────────────────────────────────────────
#    用途：用途：登录时间、IP、User-Agent 审计
#    包含：包含：LoginLog
class LoginLog(models.Model):
    """
    登录日志表
    记录每次登录的IP地址和浏览器信息，用于安全审计。

    字段说明：
      user        — 登录用户（外键）
      ip_address  — 登录IP地址
      user_agent  — 浏览器User-Agent信息
      login_time  — 登录时间（自动生成）
    """
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="login_logs", verbose_name="用户")
    ip_address = models.GenericIPAddressField(verbose_name="登录IP", null=True, blank=True)
    user_agent = models.CharField(max_length=500, verbose_name="浏览器信息", default="", blank=True)
    login_time = models.DateTimeField(auto_now_add=True, verbose_name="登录时间")

    # Meta：元配置（排序方式等）
    class Meta:
        ordering = ["-login_time"]

    # __str__：显示“用户名 - 登录时间”
    def __str__(self):
        return f"{self.user.username} - {self.login_time}"
