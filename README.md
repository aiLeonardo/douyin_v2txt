# Qwen3-ASR 本地转写（MLX-Audio）

在 Apple Silicon Mac 上通过 [MLX-Audio](https://github.com/Blaizzy/mlx-audio)
离线运行 Qwen3-ASR。首次转写会下载锁定的 MLX 模型权重。

## 方案与决策

### 目标与本机条件

目标是在本机离线转写中文、英文和中英混说的音视频，优先保证中文及英文术语质量，并充分利用 Apple Silicon 硬件。

- 设备：MacBook Pro，Apple M5 Max，128 GB 统一内存。
- 系统：macOS 26.5.2。
- 可用工具：`uv`、`ffmpeg`。
- 结论：不使用 CUDA 路径，使用 Apple MLX / Metal 路径。

### 最终锁定

- 推理框架：[`Blaizzy/mlx-audio`](https://github.com/Blaizzy/mlx-audio)。它支持 Qwen3-ASR、Apple Silicon、量化模型和时间戳，并以 MLX / Metal 在 GPU 上执行。
- 模型：`mlx-community/Qwen3-ASR-1.7B-bf16`。
- 精度：BF16，不使用 8-bit 量化；这是本机的质量优先默认选择。
- 用途：中英混说、本地视频与长音频转写；模型文件约 4.08 GB。

模型、框架与权重的关系如下：

```text
Qwen 官方 Qwen3-ASR-1.7B
        ↓
mlx-community 转换为 MLX BF16 权重
        ↓
mlx-audio 加载并执行
        ↓
Apple MLX / Metal
        ↓
M5 Max GPU
```

没有重新训练模型，Qwen3-ASR 的参数语义和能力保持不变；变化的是推理实现，从 PyTorch/CUDA 取向改为 MLX/Metal。`mlx-community` 是 Hugging Face 社区权重组织，不是 Apple 或 Qwen 官方；Apple 官方维护 MLX 框架（`ml-explore/mlx`）。

原始 PyTorch 权重与 MLX BF16 权重不是同一组二进制文件：前者用于 PyTorch 的张量布局与加载流程，后者为 MLX / Metal 的加载和布局适配而转换。因此 Hugging Face 缓存不能在两者之间直接复用，首次使用 MLX 版本需要单独下载。

未采用的方案：官方 Qwen3-ASR PyTorch + MPS（可运行但不是最佳 Metal 路径）、8-bit MLX 权重（更省内存和更快，但非质量优先默认值）、以及 CUDA/vLLM（本机没有 CUDA 环境）。

### PaddleOCR-VL 性能结论

烧录字幕 OCR 的唯一路径是 `PaddleOCR-VL-1.5`（`mlx-community/PaddleOCR-VL-1.5-bf16` 权重，
`mlx-vlm-server` 后端，MLX-VLM 在 Metal 上执行）；原生 PaddlePaddle 仅作兼容性回退。
M5 Max（128 GB 统一内存）上，以 `videos/08-09.png` 为同一输入、同一版面模型、预热后
连续 30 次完整管线实测：

| VLM 后端 | 平均每张耗时 | 中位数 | 结论 |
| --- | ---: | ---: | --- |
| 原生 PaddlePaddle | 8.065 秒 | 8.023 秒 | 兼容性回退 |
| MLX-VLM BF16 | 1.604 秒 | 1.604 秒 | 默认路径，约快 5.03 倍 |

原生路径实测约占 9.4 GB 内存并持续满 CPU；MLX-VLM BF16 服务约占 2.1 GB，
连同管线客户端约为 3.3 GB 级别的统一内存。该结论只适用于本机、上述模型版本
和输入条件；重复测试时不得因网络下载速度而降低模型精度或更换量化版本。

**为何不用 PP-OCRv6 + PaddleOCR-VL 双引擎**：最初计划里 PP-OCRv6 medium 作常规识别、
PaddleOCR-VL 只在低置信度时升级。用两张真实业务截图（IDE 代码编辑器画面、字幕+大段文字
面板画面）实测两者单独表现后发现结论相反：PP-OCRv6 逐行检测识别，文字密集画面（上百个
文本框）耗时约 16 秒/张；PaddleOCR-VL 经 mlx-vlm-server 只需约 2.6 秒/张（热），文字较少
的画面上也仍更快。因此改为 PaddleOCR-VL 单引擎，细节见 `.specs/PLAN.md`。

### 画面字幕 OCR 校正（已接入 transcribe.py）

`subtitle_ocr.py` 用 `ffmpeg` 按固定间隔（默认 1 秒）抽帧，用整帧灰度均值差判定画面是否
变化，只保留变化帧送 OCR；为避免"人脸/背景晃动掩盖真实字幕变化"（实测曾在真实带字幕视频
上出现 12 秒连续未采样的漏检），额外设了最大跳帧数上限（默认连续 3 帧不变也强制重采样一
次），把两次采样的最大间隔限制在几秒内。候选帧交给 PaddleOCR-VL-1.5（`mlx-vlm-server` 后
端，`temperature=0` 确定性解码），按版面模型返回的区域类型判定字幕候选——**实测发现**完整
视频帧会被判成一个 `image` 区域，其下方/上方的烧录字幕对应 `figure_title` 区域（不是最初
假设的 `text`/`paragraph_title`），已据此更新候选标签集合；同一 (区域类型, 文本) 在相邻
候选帧间持续出现的次数记为 `frame_count`，作为置信度的可观测替代信号——VLM 识别路径没有
逐字置信度可用，不编造一个。

`transcribe.py` 在 ASR 完成后，对每个 ASR 分段找与之重叠时长占比最大的 OCR 片段（避免
跨分段边界的字幕被重复计入两侧）；ASR 文本为空（无语音）时保留原样，不把画面文字当台词
硬塞进去；否则文本一致直接沿用 ASR，冲突时若 OCR 文本覆盖了该分段多数时长则采信 OCR，
判断不了则保留 ASR（确定性回退）。默认对视频输入自动开启，OCR
链路本身失败（缺 ffmpeg、服务启动失败等）会打印提示后自动退化为纯 ASR 结果，不中断转写。
`--diagnostics` 会把每段的判定过程（ASR/OCR 原文、覆盖率、命中的规则）写到
`.cache/diagnostics/<stem>.json`，仅供调优核查，不是最终产物。

## Requirements

- Apple Silicon Mac with macOS and Metal support.
- `uv`, which creates an isolated CPython 3.13 environment automatically.
- `ffmpeg` for video input (already installed on this Mac). The script extracts
  video audio to a temporary 16 kHz mono WAV automatically, then removes it.
- Around 5 GB of free disk space for the 1.7B model and its cache.

`./project_env.sh sync` installs `mlx-audio` and MLX. No CUDA, PyTorch, or vLLM is used for Qwen3-ASR inference.

## 本地依赖与缓存位置

除模型权重外，所有由本项目安装、下载或运行时生成的依赖文件都保留在项目
目录内：受管 CPython 位于 `.python/`，Python 包位于 `.venv/`，下载与字节码
缓存位于 `.cache/`。使用统一入口可自动设置 `uv` 的本地 Python 与缓存目录：

```bash
./project_env.sh sync
./project_env.sh run transcribe.py /path/to/audio-or-video.mp4
```

模型权重是例外：Qwen/MLX-VLM 继续使用 Hugging Face 的默认缓存目录，PP-OCR
继续使用 PaddleX 的默认缓存目录。首次调用 OCR 时才会下载 PP-OCR 或视觉模型
权重；这些权重不提交到版本库。

```bash
./project_env.sh run transcribe.py /path/to/audio-or-video.mp4
```

Each transcription produces exactly one sidecar file beside the source:

- `.txt`: plain UTF-8 transcription text.

The TXT file is the sole transcription artifact.

## 批量下载与转写编排（fetch_transcript.py）

`download_douyin.py`（下载）、`list_douyin_user_videos.py`（列出博主主页视频）与
`transcribe.py`（转写）各自可独立运行，`fetch_transcript.py` 将三者编排为一条批量流水线：
读取一个每行一个链接的 URL 列表文件，**每一行先判断是博主主页还是视频播放页**——主页
（`douyin.com/user/<sec_uid>`）会先用 `list_douyin_user_videos` 的纯 HTTP 逻辑展开成该博主
最近的视频链接（默认最多 10 个，`--user-videos-limit 0` 展开全部）；视频播放页直接透传。
展开后的每个视频链接再走"先探测平台字幕"的既有逻辑：有字幕（人工优先于自动，中文优先于
英文/其他）则只下载该字幕轨并转成纯文本，跳过 ASR 与视频下载；无字幕则下载视频并调用
Qwen3-ASR 转写。两种来源最终都只落地同名 `douyin<id>.txt`。ASR 模型仅在真正需要时才加载
一次，供本次批量运行中的多个视频复用。

无平台字幕时走 `transcribe.transcribe_source()`，其中默认自动开启画面烧录字幕 OCR 校正
（见上文"画面字幕 OCR 校正"一节）；画面本身没有清晰烧录字幕、或 OCR 判断不了时，退化为纯
Qwen3-ASR 结果。

```bash
./project_env.sh run fetch_transcript.py urls.txt
```

`urls.txt` 每行一个抖音链接（博主主页或视频播放页均可），`#` 开头的行视为注释。也支持
`--replace`、`--chunk-duration`、`--overwrite`、`--no-ocr`、
`--ocr-frame-interval`、`--ocr-diff-threshold`、`--ocr-server-port`、`--ocr-model`、
`--diagnostics` 等与 `transcribe.py` 相同的选项，仅在需要 ASR 时生效；`--user-videos-limit`
与 `--proxy` 控制主页展开行为，见 `list_douyin_user_videos.py` 一节。

## 列出博主主页的视频（list_douyin_user_videos.py）

抖音博主主页是纯客户端渲染（靠一段做了字节码 VM 混淆的反爬 JS），静态抓取拿不到数据；但
视频列表接口 `aweme/v1/web/aweme/post/` 的请求签名参数（`a_bogus`、`x-secsdk-web-signature`）
经真实浏览器取证 + 对照实验证实：**只在参数存在但校验不通过时才会被拦（403 "Blocked by
ArgusSecurityPlugin Sign Invalid"）；完全不发送这两个参数，服务端会退回到只按 cookie 校验**，
且此结论已验证翻页与重复请求均稳定成立（取证记录见 `request-nodriver/douyin_user_probe7.json`）。
这与 yt-dlp 自带的 `DouyinIE`（只调无签名的 detail 接口、只要求"新鲜 cookie"）是同一套思路。

因此列表页不需要浏览器或逆向签名算法，纯 HTTP（`curl_cffi` 模拟 Chrome TLS 指纹）+ 登录态
cookie 即可：

```bash
./project_env.sh run list_douyin_user_videos.py 'https://www.douyin.com/user/<sec_uid>' --limit 10
```

`--output urls.txt` 直接生成 `douyin.com/video/<id>` 链接列表，可作为 `fetch_transcript.py`
的输入，串成"列出主页视频 → 批量下载转写"的完整流程。`--proxy` 默认指向本机代理
`http://127.0.0.1:10792`；本机无该代理时需要显式传 `--proxy ""` 关闭或指定实际可用地址，
`fetch_transcript.py` 展开博主主页时走的是同一个 `--proxy` 参数。

主页列表接口会把视频和图集帖子（图片轮播）混在一起返回；图集没有可播放视频，`aweme
detail` 接口对它们统一返回空并标注 `filter_reason=images_base`，`list_douyin_user_videos.py`
已按 `images` 字段自动过滤掉图集，只返回真正的视频。

## Common commands

Transcribe the bundled example video:

```bash
./project_env.sh run transcribe.py videos/douyin7670348934493374577.mp4
```

Write the TXT transcript to a separate output directory:

```bash
./project_env.sh run transcribe.py /path/to/input.mp4 --output-dir ./transcripts
```

Transcribe every supported media file in a directory (including subdirectories):

```bash
./project_env.sh run transcribe.py /path/to/media --recursive --output-dir ./transcripts
```

Existing output is never replaced unless explicitly requested:

```bash
./project_env.sh run transcribe.py /path/to/input.mp4 --overwrite
```

Use a smaller processing chunk when shorter recognition chunks are needed (this
may affect recognition context and throughput):

```bash
./project_env.sh run transcribe.py /path/to/input.mp4 --chunk-duration 60
```

If the Hugging Face accelerated-transfer route stalls, disable it while retaining resumable caching:

```bash
HF_HUB_DISABLE_XET=1 ./project_env.sh run transcribe.py /path/to/audio-or-video.mp4
```

Use automatic language detection for Chinese-English mixed speech (the default). The locked default is the MLX-Audio Qwen3-ASR 1.7B BF16 model. Select a smaller model when needed:

```bash
./project_env.sh run transcribe.py --model mlx-community/Qwen3-ASR-0.6B-bf16 /path/to/input.mp4
```

If a known recognition error must be corrected deterministically, apply an
exact replacement rule. This changes every matching occurrence, so use it only
when the source term is unambiguous:

```bash
./project_env.sh run transcribe.py /path/to/input.mp4 --replace CPU=CPO
```

Video inputs run burned-in subtitle OCR correction automatically; disable it (audio-only
correction, faster, no `mlx-vlm-server`) or inspect its per-segment decisions:

```bash
./project_env.sh run transcribe.py /path/to/input.mp4 --no-ocr
./project_env.sh run transcribe.py /path/to/input.mp4 --diagnostics
```

## 项目结构

```text
qwen3-asr-local/
├── README.md                      # 方案、安装与使用说明
├── pyproject.toml                 # 项目及依赖定义
├── uv.lock                        # 已解析的依赖锁定文件
├── download_douyin.py             # 单个抖音链接下载（含字幕探测）
├── transcribe.py                  # 本地批量转写脚本（含 ASR/OCR 融合）
├── subtitle_ocr.py                # 画面烧录字幕 OCR：抽帧/变化检测/PaddleOCR-VL/片段合并
├── fetch_transcript.py            # 下载 + 转写编排：批量 URL → 同名 .txt
├── list_douyin_user_videos.py     # 纯 HTTP 列出博主主页视频（无需浏览器/签名）
├── video_index.py                 # 维护 videos/index.json，并据此重新生成 videos/index.md
└── videos/                        # 示例或待转写的媒体文件 + index.json/index.md
```

- `pyproject.toml` 声明 `mlx-audio`（ASR）、`mlx-vlm`/`paddleocr`/`paddlepaddle`（画面字幕 OCR，见 `.specs/PLAN.md` 与 `subtitle_ocr.py`）、`curl-cffi`（纯 HTTP 模拟浏览器指纹）、`httpx[socks]`（SOCKS 代理支持）、`yt-dlp`（下载）及 Python 版本范围。
- `uv.lock` 固定已解析版本，保障环境可复现。
- `download_douyin.py` 下载单个抖音链接，下载前先探测平台字幕；cookie 读取 `credentials/douyin_cookie.json`（Cookie-Editor 导出格式）。
- `transcribe.py` 默认使用 `mlx-community/Qwen3-ASR-1.7B-bf16`，支持目录批量转写、视频音频提取、术语提示与精确替换；对视频输入默认自动叠加 `subtitle_ocr.py` 的画面字幕校正（`--no-ocr` 关闭）。
- `subtitle_ocr.py` 抽取候选帧、调用 PaddleOCR-VL-1.5（`mlx-vlm-server` 后端）并把逐帧识别结果合并为带时间范围的字幕片段；被 `transcribe.py` 的 `transcribe_source()` 调用，也可独立导入复用。
- `list_douyin_user_videos.py` 纯 HTTP 列出博主主页视频，无需浏览器或签名算法，同样读取 `credentials/douyin_cookie.json`。
- `fetch_transcript.py` 复用以上三个脚本的函数，批量编排"博主主页/视频链接 → 有字幕直接用 → 无字幕转 ASR"的完整流程；每成功转写一条就调用 `video_index.upsert_entry()` 更新索引。
- `video_index.py` 维护 `videos/index.json`（数据源）并据此整体重新生成 `videos/index.md`（渲染视图）。**`index.md` 是生成产物，不要手工编辑**——下一次转写成功会整体覆盖；需要改历史记录时改 `index.json`。
- `videos/` 可直接作为批量输入目录。

## 本地源码参考

排查实现逻辑时，可直接查看本机已克隆的上游源码，无需再到网上搜索：

- MLX-Audio：`/mycodes/opensourcecodes/mlx-audio`。用于查看 `mlx_audio` 的模型加载、Qwen3-ASR 推理、音频解码与输出实现。
- yt-dlp：`/mycodes/opensourcecodes/yt-dlp`。用于查看媒体站点下载、格式选择及与 `ffmpeg` 的集成逻辑；它不是本项目本地转写流程的运行时依赖。

```bash
cd /mycodes/opensourcecodes/mlx-audio
rg -n "def generate|def load|qwen3_asr" mlx_audio

cd /mycodes/opensourcecodes/yt-dlp
rg -n "ffmpeg|format selection" yt_dlp
```
