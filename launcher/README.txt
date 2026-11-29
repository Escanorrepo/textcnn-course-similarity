TxtCNN 一键启动脚本说明
========================================

文件夹位置：D:\TxtCNN\launcher
本文件夹只包含启动脚本，不包含、也不修改项目任何源码。

脚本列表
--------

1. Start_TxtCNN.bat   —— 主启动脚本（推荐，答辩演示用）
   双击运行。会自动：
   - 切换到项目根目录，使用 .venv 里的 Python，不依赖系统全局 Python
   - 检查 8000 端口是否被旧进程占用，可一键结束旧进程
   - 执行 python manage.py migrate（幂等，可重复执行）
   - 启动 runserver，并延迟 5 秒自动打开浏览器 http://127.0.0.1:8000
   - 出错时窗口停住并显示原因，不会一闪而过
   关闭：在窗口按 Ctrl+C，或直接关闭窗口。

2. Start_TxtCNN.bat lan —— 局域网模式（手机/其他电脑访问）
   在该脚本所在目录打开 cmd，执行：
       Start_TxtCNN.bat lan
   服务监听 0.0.0.0:8000，浏览器仍自动打开本机 127.0.0.1。
   其他设备访问 http://本机局域网IP:8000 。
   本机 IP 可用 ipconfig 查看，注意 Windows 防火墙需放行 8000 端口。

3. Start_Silent.vbs   —— 静默启动（日常自用）
   双击运行，无黑窗口：后台启动服务并自动打开浏览器。
   端口被占用时会弹窗询问是否结束旧进程。
   停止服务请运行 Stop_TxtCNN.bat。

4. Stop_TxtCNN.bat    —— 停止服务
   结束占用 8000 端口的 python 进程，解决“端口被占用”或“服务关不掉”。
   双击运行即可，窗口 3 秒后自动关闭。

常见问题
--------

Q: 会不会改我的项目代码？
A: 不会。启动脚本只读取并运行现有代码，不改动 manage.py、settings、
   views、templates、static、train 等任何源码文件。
   运行期唯一的写入是数据库 migrate（数据库结构已是最终版时不会做任何
   变更）和 logs/ 下的运行日志，属于运行数据，不是代码。

Q: 双击后提示 “Port 8000 is already occupied”？
A: Start_TxtCNN.bat 会询问是否结束旧进程，选 Y 即可；
   也可以先运行 Stop_TxtCNN.bat。

Q: 浏览器打开显示 “无法访问此网站”？
A: 服务启动需要几秒，稍等后刷新页面；若仍失败，查看黑窗口里的报错信息。

Q: 不想用 .venv，想用系统 Python？
A: 修改 Start_TxtCNN.bat 里 PYTHON 一行指向你的 python.exe 即可。
