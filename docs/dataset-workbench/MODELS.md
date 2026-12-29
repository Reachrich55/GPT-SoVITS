# 复用与依赖检查

**目标端实测记录**见 [T2 合成验收](T2.md#合成验收) 和 [T3 合成验收](T3.md#合成验收)。本地 CPU 已验证 MDX Voc_FT 人声分离、WPE 去混响、RMS 静音分段、普通话 Paraformer int8、多语种 SenseVoiceSmall、强制对齐、ERes2NetV2 和重叠语音分割。权重来源、使用限制、安装和校验步骤见 [T3 模型说明](T3.md#模型和运行边界)。韩语、粤语、FSMN-VAD、自动加标点、OCR 与 GPU 推理未实测。

**五模块的第一版均无需训练新模型。** “已有”仅指此前在源机独立整合包中看到，不表示权重在 Git 内或目标机已具备。所有模型都应在新的隔离环境中验证，不能直接引用、启动或改写旧部署。缺少依赖时显示原因和替代路径。

| 环节 | 优先实施 | 可选增强或缺失时处理 |
| --- | --- | --- |
| 导入与导出 | FFmpeg、FFprobe、现有字幕解析库、NumPy、SoundFile；无需神经网络 | 内封图形字幕和硬字幕转文字可另配 OCR。无法解字时用外挂字幕或 ASR |
| 人声净化 | HP2、HP5、BS-RoFormer 分离；VR-DeEchoDeReverb 或 MDX-Net 按需去混响 | 无权重时允许直接用干声。只开启用户选择的步骤，不串行叠加所有效果 |
| 初稿与基础对齐 | RMS 静音分析；FSMN-VAD 定语音区间；普通话 Paraformer + CT-Transformer 输出文本 | 无 ASR 时可导入字幕或手工编辑；没有逐字时间戳就保留区间级结果 |
| 多语种与精对齐 | T3 共用 SenseVoiceSmall int8，按语言分组推理，用同语训练文本做 CTC 强制对齐 | 已实测日、英、普通话。不同语种翻译文本不能替代原文对齐，时间点为近似位置 |
| 规则质检 | 电平、削波、空白、时长、重复、时间冲突、有效语速，不需新权重 | 有 VAD 和 ASR 再比较语音占比、文字差异 |
| 角色筛选 | T3 采用 ERes2NetV2，用多条已授权独白临时注册和逐句比对 | 校准阈值后按分数筛选。低分只提示复核，无参考音不判断目标身份 |
| 串音 | T3 采用 sherpa-onnx 发布的 pyannote segmentation 3.0，按全轨区间与句子求交 | 只提示窗口内可能换人，不追踪跨窗身份。缺检测器标为未运行，残余音乐单独人工听审 |
| 后续可选 | PaddleOCR、专用降噪和质量评分 | 先验证误报、时延和内存成本，再决定是否引入；不属于首版前置条件 |

## 复用入口与限制

- [UVR5](../../tools/uvr5/webui.py) 的模型选择逻辑可供参考，底层见 [VR](../../tools/uvr5/vr.py)、[MDX-Net](../../tools/uvr5/mdxnet.py) 和 [RoFormer](../../tools/uvr5/bsroformer.py)。校验权重、配置、声道与采样率约定，试听确认选中的是人声输出。
- [ASR 配置](../../tools/asr/config.py)、[FunASR](../../tools/asr/funasr_asr.py)、[Faster Whisper](../../tools/asr/fasterwhisper_asr.py) 的现有导出是一文件一行，缺少逐句时间轴。不要仅解析其最终 `.list` 来推断边界。检查自动下载逻辑，离线缺权重时先报告。
- [说话人特征准备](../../GPT_SoVITS/prepare_datasets/2-get-sv.py) 服务于训练特征；[ERes2NetV2](../../GPT_SoVITS/eres2net/ERes2NetV2.py) 的 `forward3` 与标准验证向量 `forward` 不同。优先验证后者与权重是否匹配，用同角色和不同角色样例标定，不能直接沿用训练特征阈值。

## 目标机验收

按“可发现、可加载、样例通过、未测试、不可用”分别记录每一项，注明版本、设备、耗时和失败原因。先只读检查 Git、FFmpeg 和独立 Python 环境；运行模型样例属于后续验证。不要假设目标显存与源机相同。单卡优先逐阶段加载和释放，长音频分块，模型缺失时仍允许人工路径。
