# 训练集工作台 | 接手说明

**T7 已在本地功能分支完成合成验收。** 见 [T1 启动方法](T1.md)、[T2 净化与对齐](T2.md)、[T3 原语处理与角色复核](T3.md)、[T4 字幕识别与降噪](T4.md)、[T5 联调、检测优化与连续复核](T5.md)、[T6 间歇噪声与短句复算](T6.md) 和 [T7 窄带干扰、气声与自适应复算](T7.md)。源码基线为 `6d51ffc`，初始文档提交为 `2b559fb`，T1 至 T6 依次为 `8e5aaac`、`cfd2b41`、`1ca708b`、`e63da7b`、`1920b9a`、`9756a4d`，分支为 `feature/dataset-workbench`。用 `git log -1 --oneline -- docs/dataset-workbench/T7.md` 核对 T7 提交。以下保留最初的跨设备交接流程，以后接手时请同时核对最新提交和 [任务表](TASKS.md)。

T7 沿用现有依赖。新台词的 900–1500 Hz 间歇干扰 54/54 句收到提示，279 处事件中 183 处定位匹配。两种气声代理误报 0/36。自适应复算仍保留原判和人工决定。优先复听密集谐波、混合参考下的临界结果和 0.6 秒左右的变速短句。

工作台从有权使用的视频或录音生成可人工复核、按采样点切割的 GPT-SoVITS 训练集。保留原部署，不升级、不迁移其运行环境。当前仅做了合成样例验证。下一项建议在获得样例授权后，盲听优先组和常规组，记录真人用时、误报和漏报，校准声纹阈值并试听串音及降噪疑点。T3 语音覆盖普通话、日语和英语。T4 OCR 验证中英文横排硬字幕和 PGS。未验证韩语、粤语、GPU 或真实节目。

## 先确认移交成功

1. 两端将同一个 Fork 的仓库根目录分别保存为 Codex 项目。不要选旧整合包、仓库的父目录或内部的 `GPT_SoVITS` 子目录。
2. 从源端**新版 Git 项目内的对话**发起 Hand off。选择目标主机，确认分支与当前本地提交；如果目标有改动，先停下核对，不重置、不强推。
3. 目标可能是另一个工作树。执行以下只读检查，用源端提供的提交号核对历史、文件和工作区状态。若目标 HEAD 不同，确认文档提交是否在其历史中，不能只凭目录名认定成功。

```powershell
hostname
git rev-parse --show-toplevel
git remote get-url origin
git status --short --branch
git log -1 --format="%h %s"
git log -1 --format="%h %s" -- docs/dataset-workbench/HANDOFF.md
git ls-files -- AGENTS.md docs/dataset-workbench
```

预期 `origin` 为用户的 GPT-SoVITS Fork。初始交接清单为根目录的 `AGENTS.md` 和本目录五个 Markdown 文件，后续阶段另增 `T1.md` 至 `T7.md`。若只有上游基线、文件不齐或仓库不匹配，先报告差异，勿直接在 `main` 重建或覆盖文件。不要用推送公开仓库的方式补救。

## 接手后的第一条指令

> 只读检查新版工作区，先读 AGENTS.md 和 docs/dataset-workbench/HANDOFF.md。报告主机名、仓库根目录、分支、文档提交、设备和可用依赖。按 MODELS.md 区分已验证、缺失和未测试。列出可直接做的第一项及阻塞项，先不要改文件、装依赖、下载权重、启动 WebUI、训练或推送。不要操作 20250604 部署。

## 环境与进度

- [PLAN.md](PLAN.md)：五模块流程、用户审核与交付边界。
- [ARCHITECTURE.md](ARCHITECTURE.md)：样本坐标、工程格式、输出契约和测试样例。
- [MODELS.md](MODELS.md)：本地可复用能力、可选权重与降级策略。
- [TASKS.md](TASKS.md)：分期任务、验收数据和接手记录模板。

源端在旧包上用自带样例跑过媒体读取、HP2、去混响、切片和中文识别；这不是对新版或目标机的验证。新版只核对过源码。Git 不负责分发运行时、GPU 驱动、模型、私有语料或缓存。目标机请单独检查可用磁盘、显卡与显存、Git、Python、FFmpeg、FFprobe、独立环境及权重。严禁为了探测而启动旧包。

后续阶段需要额外依赖时，请保留 [T1](TASKS.md#t1) 的无模型路径和合成回归测试。
