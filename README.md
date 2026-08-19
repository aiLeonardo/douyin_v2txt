# Qwen3-ASR 本地转写（MLX-Audio）

在 Apple Silicon Mac 上通过 [MLX-Audio](https://github.com/Blaizzy/mlx-audio)
离线运行 Qwen3-ASR。首次转写会下载锁定的 MLX 模型权重。

## 方案与决策

### 目标与本机条件

目标是在本机离线转写中文、英文和中英混说的音视频，优先保证中文及英文术语质量，并充分利用 Apple Silicon 硬件。

- 设备：Apple Silicon Mac（Apple 芯片）。
- 系统：macOS。
- 最低要求：统一内存建议 16 GB 以上（OCR 服务与 ASR 模型常驻内存合计约数 GB 级别，详见下文实测数据）；GPU 需支持 Metal（Apple Silicon 芯片自带）。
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
Apple GPU
```

没有重新训练模型，Qwen3-ASR 的参数语义和能力保持不变；变化的是推理实现，从 PyTorch/CUDA 取向改为 MLX/Metal。`mlx-community` 是 Hugging Face 社区权重组织，不是 Apple 或 Qwen 官方；Apple 官方维护 MLX 框架（`ml-explore/mlx`）。

原始 PyTorch 权重与 MLX BF16 权重不是同一组二进制文件：前者用于 PyTorch 的张量布局与加载流程，后者为 MLX / Metal 的加载和布局适配而转换。因此 Hugging Face 缓存不能在两者之间直接复用，首次使用 MLX 版本需要单独下载。

未采用的方案：官方 Qwen3-ASR PyTorch + MPS（可运行但不是最佳 Metal 路径）、8-bit MLX 权重（更省内存和更快，但非质量优先默认值）、以及 CUDA/vLLM（本机没有 CUDA 环境）。

### PaddleOCR-VL 性能结论

烧录字幕 OCR 的唯一路径是 `PaddleOCR-VL-1.5`（`mlx-community/PaddleOCR-VL-1.5-bf16` 权重，
`mlx-vlm-server` 后端，MLX-VLM 在 Metal 上执行）；原生 PaddlePaddle 仅作兼容性回退。
Apple Silicon Mac 上，以 `videos/08-09.png` 为同一输入、同一版面模型、预热后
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
判断不了则保留 ASR（确定性回退）。判定 OCR 片段在 ASR 文本中的预期落点时，优先用独立的
字级强制对齐模型（`mlx-community/Qwen3-ForcedAligner-0.6B-bf16`，与 ASR 模型分开加载，
只要 ASR 检测到语音就提前加载，不等 OCR 先找到字幕——它的字符->时间映射同时决定 OCR
该在哪些时间窗口抽帧，不只是事后用来定位匹配点）实测出的字符位置——比按时长比例估算的落点更准，长分段
里语速并非匀速，比例估算会漂移；对齐失败（模型/加载出错）才退回比例估算。默认对视频输入
自动开启，OCR 与强制对齐各自独立失败时都会打印提示并优雅降级（对齐失败退回比例估算，
OCR 失败退回纯 ASR 结果），不中断转写。转写函数还有一个 `diagnostics_dir` 参数（非 CLI
开关，当前流水线未启用）——传入时会把每段的判定过程（ASR/OCR 原文、覆盖率、命中的规则）
写到 `.cache/diagnostics/<stem>.json`，仅供调优核查，不是最终产物。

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
./project_env.sh run qwen3-asr --help
```

模型权重是例外：Qwen/MLX-VLM 继续使用 Hugging Face 的默认缓存目录，PP-OCR
继续使用 PaddleX 的默认缓存目录。首次调用 OCR 时才会下载 PP-OCR 或视觉模型
权重；这些权重不提交到版本库。

Each transcription produces exactly one sidecar file beside the source:

- `.txt`: plain UTF-8 transcription text.

The TXT file is the sole transcription artifact.

## 下载、转写与主页列表：实现细节

以下能力都不是独立命令，是 `daily_scan.py` 流水线内部直接调用的纯函数，仅在这里记录
其技术细节供排查参考：

- **单视频下载/转写**（`douyin/download.py` + `asr/transcribe.py`）：先探测平台字幕
  （人工优先于自动，中文优先于英文/其他）；有字幕只下载该字幕轨转成纯文本，跳过
  ASR 与视频下载；无字幕才下载视频并调用 Qwen3-ASR 转写，默认自动叠加画面烧录字幕
  OCR 校正（见上文"画面字幕 OCR 校正"一节）。两种来源最终都只落地同名 `douyin<id>.txt`。
- **博主主页视频列表**（`douyin/list_user_videos.py`）：抖音博主主页是纯客户端渲染
  （靠一段做了字节码 VM 混淆的反爬 JS），静态抓取拿不到数据；但视频列表接口
  `aweme/v1/web/aweme/post/` 的请求签名参数（`a_bogus`、`x-secsdk-web-signature`）经真实
  浏览器取证 + 对照实验证实：**只在参数存在但校验不通过时才会被拦（403 "Blocked by
  ArgusSecurityPlugin Sign Invalid"）；完全不发送这两个参数，服务端会退回到只按 cookie
  校验**，且此结论已验证翻页与重复请求均稳定成立（取证记录见
  `request-nodriver/douyin_user_probe7.json`）。这与 yt-dlp 自带的 `DouyinIE`（只调无签名
  的 detail 接口、只要求"新鲜 cookie"）是同一套思路，因此不需要浏览器或逆向签名算法，纯
  HTTP（`curl_cffi` 模拟 Chrome TLS 指纹）+ 登录态 cookie 即可。主页列表接口会把视频和
  图集帖子（图片轮播）混在一起返回；图集没有可播放视频，`aweme detail` 接口对它们统一
  返回空并标注 `filter_reason=images_base`，`list_user_videos.py` 已按 `images` 字段自动
  过滤掉图集，只返回真正的视频。

## 每日博主监控与提炼（qwen3-asr）

项目是单一入口：**一条命令 `qwen3-asr` 跑完全程**（`watchlist/daily_scan.py`），没有任何
参数可以跳过某个环节——全流程五个阶段每次都按规则完整跑一遍：

0. **接入**：把当前抖音账号**实时关注列表**里的所有博主（排除
   `config/watchlist_exclude.yaml` 里列出的 sec_uid——个人维护的排除名单，每条
   `{ id, nickname }`，YAML 格式，未提交到仓库）同步进本机 MySQL `video_digest` 库的
   `bloggers` 表——每次运行都会自动重新同步一遍（幂等 upsert，开销很小），不需要单独
   先手动跑一次。监控名单不再手工维护：某博主取关后，下一次运行会自动把它排除出扫描
   范围，不需要去改配置文件；反过来新关注的博主也会在下一次运行自动被纳入监控。这一步
   还会把当前完整的实时关注列表（不过滤排除名单）整份重写到 `config/watchlist_all.yaml`
   ——纯人工查阅用，代码自己从不读这个文件，作用是给你在维护 `watchlist_exclude.yaml`
   时提供一个能查到 sec_uid 的地方。
1. **扫描**：对上一步返回的每一位当前活跃博主，按最新到最旧翻页
   `list_user_videos.iter_user_videos()`，遇到以下任一条件即停止翻页：已入库的视频、
   发布时间早于本周起点（`db.start_of_week()`）的视频——反正也进不了下面第 4 步按
   `published_at` 过滤的摘要范围，翻到这里下载/转写纯属浪费——或达到单博主上限
   `DEFAULT_PER_BLOGGER_LIMIT`（20）；新视频写入 `video_digest.videos`
   （`status=discovered`）。
2. **转写**：对每条 `discovered` 视频复用 `fetch_transcript.process_url()` 下载/转写
   逻辑，产出 `videos/douyin<id>.txt`（`status=transcribed`）。
3. **提炼**：把转写文本发给本机 OpenAI 兼容大模型服务（`watchlist/summarize.py`）——
   没有预设分类/提炼模板，由大模型自己根据转写内容判断视频性质（财经、医疗、时政、
   科技工具等）并相应调整提炼重点，涉及投资观点不做背书、涉及医学知识补充"仅供参考"
   提示、涉及时政只转述不夹带立场，摘要同时写入数据库列和
   `videos/douyin<id>.summary.txt` 文件（`status=summarized`）。
4. **推送**：摘要文件范围是"本周（`db.start_of_week()`，周一 0 点起）**发布**的视频"——
   按 `published_at`（抖音真实发布时间，非我方发现时间）判断，不按 `discovered_at`，否则
   博主首次接入监控时翻出来的历史存量视频会被误判成"本周更新"。全部 `status=summarized`
   的视频，不分是否已推送——每次运行都整份重写同一个
   `videos/digest/<本周周一日期>.md`（一周一个文件，不是按天），所以文件内容永远是
   当周最新完整状态，不会因为分几天跑就散成互不更新的多份快照。真正要推的只是其中
   `pushed_at IS NULL`（`videos` 表字段，记录该视频是否已确认成功推送过）的子集，
   逐条通过 `wechat_push.push_video()` 推到微信——每条视频独立推送、独立标记，推送的
   是该视频的完整摘要内容（不是一句话简报，也不引用回 digest 文件：微信/手机端和
   digest 文件/PC 端是两个独立入口），单条内容超过 `MAX_MESSAGE_CHARS` 才拆成多条
   消息依次发送，绝不截断。依赖另一个项目 `gowechat_bot` 已经常驻跑着的
   `weixinbot goapi -d`（`POST 127.0.0.1:8765/api/send`），本仓库不负责启动/管理那个
   进程；只有确认发送成功才写 `pushed_at`，某条视频推送失败只记日志、`pushed_at` 保持
   `NULL`，不影响其他视频，也不会导致整次运行失败——下次运行会自动重试。推送进度精确到
   消息条数（`videos.pushed_batches`）：一条视频被拆成多条消息时，若发到一半失败，
   下次重试只续发已确认送达之后的部分，不会把前面已经送达的消息重发一遍造成微信里
   重复消息。

这条流水线只走命令行，想更新就手动跑一次 `uv run qwen3-asr`，仓库里没有定时/
自动化机制。每次运行都会强制把完整输出另存一份到 `logs/scan_<时间戳>.log`（无开关可关闭——
这是手动跑、无调度器兜底场景下唯一的事后排查手段），一旦某次运行没跑完就整体中断，日志里
会带 `[FATAL]` 标记和完整报错堆栈。开发期间需要清空这条流水线的状态重新测试时，用
`./scripts/reset_daily_scan.sh`（只能人工手动执行，AI 不会代跑）。

## Common commands

跑一次完整流水线：

```bash
./project_env.sh run qwen3-asr
```

`qwen3-asr` 不接受任何参数（`--help` 之外），全流程按规则跑，不允许跳过任一环节——
原来的 `--skip` 是按阶段整体跳过（该阶段这一批视频全部不处理，不是按视频挑选），
实用场景有限，已移除；每个阶段本身的查询只处理该阶段真正待处理的状态
（如转写只查 `status=discovered`），失败重跑天然从正确的位置继续，不需要额外告诉它
跳过哪个阶段。转写/提炼阶段也不再有数量上限（原 `--max-videos` 已移除）——推送范围
本身已经收敛到"本周内、还没确认推送成功的视频"，不需要再额外用一个数量上限去控制
单次运行的规模。OCR 校正开关也从 CLI flag（原
`--no-ocr`）迁到了 `config.py` 的 `ASR_OCR_ENABLED`（默认开启，`export
ASR_OCR_ENABLED=false` 临时关闭）——它是 `config.py` 里唯一保留环境变量覆盖的设置，
因为这是会按 shell 会话临时切换的调试开关，不是"单用户本机长期不变"的机器级默认值。
cookie 路径、输出目录、代理地址、每博主限量、请求节流秒数、ASR 模型、chunk 时长、
LLM 提炼模型等其余机器级默认值不开 CLI flag：cookie/输出目录/代理是 `config.py` 里的
固定常量（`DOUYIN_COOKIE_FILE`、`DOUYIN_OUTPUT_DIR`、`DOUYIN_PROXY`，无环境变量覆盖），
其余落在 `daily_scan.py` 模块常量（`DEFAULT_PER_BLOGGER_LIMIT`、`DEFAULT_REQUEST_DELAY`、
`DEFAULT_CHUNK_DURATION`）或各自模块自带的 `DEFAULT_*`（如 `transcribe.DEFAULT_MODEL`、
`summarize.pick_default_model()`、`seed_bloggers.DEFAULT_EXCLUDE_FILE`），
需要改就直接改常量。

## 项目结构

```text
qwen3-asr-local/
├── README.md                          # 方案、安装与使用说明
├── pyproject.toml                     # 项目定义，[project.scripts] 只注册 qwen3-asr 一个命令
├── uv.lock                            # 已解析的依赖锁定文件
├── src/qwen3_asr_local/
│   ├── config.py                      # 唯一配置源（代理/cookie路径/MySQL/本地大模型/微信推送/OCR开关，均为固定常量）
│   ├── asr/
│   │   ├── transcribe.py              # ASR/OCR 融合转写，供 fetch_transcript.py 调用（无独立 CLI）
│   │   └── subtitle_ocr.py            # 画面烧录字幕 OCR：抽帧/变化检测/PaddleOCR-VL/片段合并
│   ├── douyin/
│   │   ├── cookies.py                 # 共用 Cookie-Editor JSON 加载
│   │   ├── download.py                # 单个抖音链接下载，供 fetch_transcript.py 调用（无独立 CLI）
│   │   ├── list_user_videos.py        # 纯 HTTP 列出博主主页视频，供 daily_scan.py 调用（无独立 CLI）
│   │   ├── list_following.py          # 纯 HTTP 列出关注列表，供 seed_bloggers.py 调用（无独立 CLI）
│   │   └── fetch_transcript.py        # process_url()：下载 + 转写编排，供 daily_scan.py 调用
│   └── watchlist/                     # 每日博主监控流水线（见下文一节）
│       ├── db.py                      # MySQL video_digest 存储
│       ├── seed_bloggers.py           # 监控名单刷新，供 daily_scan.py 调用（无独立 CLI）
│       ├── summarize.py               # 本地大模型提炼
│       ├── wechat_push.py             # 逐视频全文推送到微信（gowechat_bot goapi）
│       └── daily_scan.py              # → qwen3-asr（唯一入口）
├── scripts/                           # 开发期工具；reset_daily_scan.sh 仅限人工手动执行
├── logs/                              # qwen3-asr 每次运行的日志文件（gitignore）
├── config/                            # YAML 配置（gitignore）：watchlist_exclude.yaml（人工维护）/ watchlist_all.yaml（代码生成，人工查阅）
└── videos/                            # 示例或待转写的媒体文件、监控流水线产物
```

- `pyproject.toml` 声明 `mlx-audio`（ASR）、`mlx-vlm`/`paddleocr`/`paddlepaddle`（画面字幕 OCR，见 `.specs/PLAN.md` 与 `subtitle_ocr.py`）、`curl-cffi`（纯 HTTP 模拟浏览器指纹）、`httpx[socks]`（SOCKS 代理支持）、`pymysql`（MySQL）、`pyyaml`（配置文件）、`yt-dlp`（下载）及 Python 版本范围；`[project.scripts]` 只注册唯一入口 `qwen3-asr = "qwen3_asr_local.watchlist.daily_scan:main"`，其余模块都是纯函数，被这一个入口的流水线直接调用，不再各自注册命令。
- `uv.lock` 固定已解析版本，保障环境可复现。
- `config.py` 是所有机器级默认值（抖音代理、cookie 路径、MySQL 连接、本地大模型地址、微信推送目标）的唯一来源，纯字面量常量，无环境变量覆盖（单用户本机长期不变，改就直接改这里）；唯一例外是 `ASR_OCR_ENABLED`（OCR 校正开关，默认开启），保留 `os.environ.get()` 读取，因为这是按 shell 会话临时切换的调试开关，不是长期不变的机器级默认值。新增某类默认值时改这里，不要在具体模块里再开一份。个人维护的排除名单不进 `config.py`，走 `config/` 目录下的 YAML 文件，见下一节。
- `douyin/download.py` 下载单个抖音链接，下载前先探测平台字幕；cookie 读取 `credentials/douyin_cookie.json`（Cookie-Editor 导出格式，唯一保留 JSON 的配置文件——这是浏览器插件定死的导出格式，不是本项目编写的配置）。
- `asr/transcribe.py` 默认使用 `mlx-community/Qwen3-ASR-1.7B-bf16`；对视频输入默认自动叠加 `subtitle_ocr.py` 的画面字幕校正。
- `asr/subtitle_ocr.py` 抽取候选帧、调用 PaddleOCR-VL-1.5（`mlx-vlm-server` 后端）并把逐帧识别结果合并为带时间范围的字幕片段；被 `transcribe.py` 的 `transcribe_source()` 调用。
- `douyin/list_user_videos.py` 纯 HTTP 列出博主主页视频，无需浏览器或签名算法，同样读取 `credentials/douyin_cookie.json`。
- `douyin/fetch_transcript.py` 的 `process_url()` 复用以上模块的函数，处理单条视频链接的"有字幕直接用 → 无字幕转 ASR"完整流程；被 `watchlist/daily_scan.py` 直接复用。
- `videos/` 是监控流水线转写/摘要/日报的输出目录。
- `config/` 存放两份 YAML（均 gitignore），读写方向相反：`watchlist_exclude.yaml`（人工维护、代码每次运行读取的排除名单，每条 `{ id, nickname }`）与 `watchlist_all.yaml`（代码每次运行整份重写、只供人工查阅的实时关注列表快照，代码从不读取）。监控名单本身不在这里手工维护，而是每次运行时从抖音账号实时关注列表现取。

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
