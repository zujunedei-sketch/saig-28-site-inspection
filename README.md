# SAIG 28 · 施工进度和现场验收打卡

师傅按点位拍照，主管集中复核有疑问的照片。错装可以退回重拍，整改前后的处理记录可追溯。负责人可以导出不含照片的进度表。

**[下载 Windows x64 完整工程 ZIP（243 MB）](https://github.com/zujunedei-sketch/saig-28-site-inspection/releases/download/v3.2.1-ai28/SAIG-28-win-x64.zip)** · [版本说明](https://github.com/zujunedei-sketch/saig-28-site-inspection/releases/tag/v3.2.1-ai28) · [在线交互演示](https://hmb28-inspection-7points.driedpoppy1.chatgpt.site) · [下载演示录像（MP4）](https://github.com/zujunedei-sketch/saig-28-site-inspection/releases/download/demo-20261219/SAIG-28-demo.mp4)

## 选择使用方式

| 入口 | 可以做什么 | 数据与运行条件 |
| --- | --- | --- |
| [完整工程](https://github.com/zujunedei-sketch/saig-28-site-inspection/releases/download/v3.2.1-ai28/SAIG-28-win-x64.zip) | 账号与项目权限、本机 AI 初检、退回与重拍、主管签认、报表与备份 | Windows x64。随包提供源码、Node.js、嵌入式 Python、模型和合成样本。SQLite 在首次启动时建立。 |
| [在线演示](https://hmb28-inspection-7points.driedpoppy1.chatgpt.site) 或 解压完整工程后打开 `HMB28.html` | 用七处合成样本体验师傅打卡、主管复核及进度报表 | 只在当前浏览器操作，不运行完整 CLIP 模型，也不连接工作台数据库。请勿上传真实现场照片。 |
| [应用源码 ZIP](SAIG-28-source.zip) | 阅读代码和查看实现 | 不含全部运行依赖。运行项目请下载上方完整工程。GitHub 自带的 Source code 压缩包也不含完整运行环境。 |

只想下载离线演示时，打开 [HMB28.html 文件页](HMB28.html)，在文件工具栏选择 **Download raw file**，将下载的 `.html` 文件用 Chrome 或 Edge 打开。源码包中的 `prepare.py` 面向早期拆分版本，本页完整工程已包含对应运行依赖。

## 在 Windows 上启动

1. 下载 `SAIG-28-win-x64.zip`，完整解压到本机短路径，打开 `SAIG28` 文件夹。无需运行 `prepare.py`，无需另行下载模型。
2. 双击 `01_啟動工作台.cmd`，浏览器会打开 [本机工作台](http://127.0.0.1:18338/)。首次启动时自行创建管理员。仅限当前电脑，不能将此地址发送给异地设备。
3. 在项目库选择「试用 AI 初检」，确认建立独立的合成项目。项目包含一个签到牌和六个展板。仅有管理员时，可在页首切换工作视角。
4. 结束时双击 `02_停止工作台.cmd`。检查服务可运行 `05_檢查服務.cmd`。独立合成数据自测可运行 `06_初檢自測.cmd`。

## 复核一次错装与整改

1. 在验收师傅视角选择 `A02-01`，从解压目录选择 `对照样本/02_A02-01_错装.png`，初检完成后上传给主管。
2. 切换至验收主管，核对箭头方向，填写原因并退回。回到师傅视角，在同一处选择 `对照样本/03_A02-01_整改.png` 重新提交。
3. 查看处理记录和进度表。自动通过与人工签认分开记录。缺少参考图、多个点位同款或证据不足时，交由主管判断。安装牢固度、实际尺寸和施工安全仍须现场核实。

## 数据与模型

- 照片只限项目内部使用。工作台服务只监听本机回环地址，项目库存放在 `%LOCALAPPDATA%\HMB-Office28AI\workspace`。不要公开工作库、日志或备份。公开包只含合成样本，不含客户数据和预设账号。
- [图像初检](inspect28.py) 使用 [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) 的 [Xenova 量化 ONNX 模型](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/main/onnx)、[ONNX Runtime](https://onnxruntime.ai/) 和 [OpenCV](https://opencv.org/)。[判定流程](triage.mjs) 结合图像质量、版面匹配与项目状态决定是否转交主管。模型只在本机运行。
- 关联流程的离线听写使用 [Vosk small cn 0.22](https://alphacephei.com/vosk/models)。详细版本、模型限制、组件许可及五分钟演示步骤见完整包内的 `README.md` 和 `說明` 目录。

## 校验完整工程

版本 `3.2.1-ai28`，文件大小 243,162,393 字节。在下载目录打开 PowerShell，运行以下命令。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\SAIG-28-win-x64.zip
```

预期 SHA-256 为 `2d751ab81f9d0751335fc9240a2a2ba9a84ef7047f3b9a28b209f037c9d7b868`。

