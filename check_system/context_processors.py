"""模板全局变量：向所有模板暴露公开注册开关，用于隐藏注册入口。"""

from django.conf import settings


def registration_flags(request):
    """返回注册相关开关；由 settings.ALLOW_PUBLIC_REGISTRATION 控制。"""
    return {
        "allow_public_registration": getattr(
            settings, "ALLOW_PUBLIC_REGISTRATION", True
        )
    }
