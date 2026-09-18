# VideoKB 视频知识库

把视频（口播/教程类）转成可检索、可溯源的本地知识库。双目标：
1. **工具**：个人日常使用（导入→处理→检索问答→Obsidian 导出）
2. **论文试验台**：为「时间对齐多证据分块检索」方法实验提供数据与基线（目标 Applied Intelligence，中科院 3 区）

参考项目：`../抖音视频解析/TokBrain-reference/`（只抄数据模型骨架思路，不抄其合规/配额层）

## 命令

```bash
cd "D:/Work_Project/ZCodeProject/视频知识库"
# 软件入口（用户日常用这个）：双击 启动知识库.bat，或：
./.venv/Scripts/python.exe -m videokb.server        # 起本地服务 127.0.0.1:8765 并自动开浏览器
# CLI（脚本/调试用）
./.venv/Scripts/python.exe -m videokb add <文件或目录或URL>
./.venv/Scripts/python.exe -m videokb ask "问题"
./.venv/Scripts/python.exe -m videokb export --out <输出目录>    # --out 必填
./.venv/Scripts/python.exe -m videokb status
```

- `run_server.bat`（项目根）：带崩溃自动重启循环的服务启动器（AI/计划任务用；退出=关窗口或杀进程树）。**注意**：AI 会话内起的服务进程会随会话回收——用户使用时双击桌面快捷方式或 bat 启动即可

## 软件形态与日志

- 用户入口 = 本地网页（`videokb/static/index.html`）：提交链接、处理 inbox、提问、看队列、看实时日志；后台队列串行处理，**双优先级**：新提交/用户重试走高优先，自愈补洞走低优先（补洞可能长达小时级，不挡新收录——nitpick 一轮"新作品饿死 25 分钟"教训）。单 worker 不可抢占：正在处理的补洞任务会跑完（分钟级），新提交最坏等当前任务结束
- **界面 v4 = 深蓝黑侧边栏 + 浅暖灰工作区 + 钴蓝强调（#2563EB）+ 等宽时间戳/编号**，已过 taste-skill 规范审计；此前 AI 深色仪表盘、档案馆纸面风、generic shadcn 三版均被否
- **UI 审计规则装在** `~/.zcode/skills/{taste-skill,stitch-skill,redesign-skill}/`（来自 GitHub Leonxlnx/taste-skill 83k star）。硬规则：正文零 em-dash、中文小标签不加字距、按钮要有 `active:` 下压态、加载态用骨架屏不用转圈、状态文案用白话（已转写 not 转写讫）、状态圆点仅限语义色。注意 taste-skill 自我声明**不适用 dashboard/数据表**，本工具只取其通用规范；dark mode 是它的硬要求但本地工具明确不做
- Tailwind Play CDN 已下载为 `videokb/static/tailwind.js`，经 `/static/{name}` 路由本地引用；改 UI 只需改 index.html 存盘刷新，无需重启服务；界面改动用浏览器截图 + judge 子代理验收（fold1 曾抓出标题缺【、卡片密度失衡、字距误读三处）
- **日志**：`data/videokb.log`（RotatingFileHandler 5MB×3），用户出问题时报"看日志"，读这个文件定位；429 限流重试、下载失败等都在里面
- B 站/直链/inbox 在软件里全自动；**抖音链接在界面提交后进入 `pending_link` 状态**，需 AI 解析（见下）

## 抖音队列解析 SOP（AI 执行，用户只说"解析抖音队列"）

0. **前置：内置浏览器（iab）必须有抖音登录态**。未登录时：部分视频播放器走 blob/MSE 加密流（currentSrc 是 `blob:`，重载无用）、页面标题渲染为空、还可能弹登录层挡内容。解析前可先开一个抖音页确认 `document.title` 正常；**抓不到直链/标题空 → 先让用户在侧边栏浏览器里扫码登录**（说"你先登录一下抖音，好了叫我"），登录态存在 iab 自己的配置里，ZCode 重启后可能丢失需重登
0.5 **bytedance:// 唤端弹窗**：抖音页面会反复尝试唤起 bytedance:// 协议，Windows 无处理程序 → 反复弹"获取打开此链接的应用"对话框。三件套：①`scripts/close_bytedance_popup.ps1` 后台看门狗（枚举标题含 bytedance 的窗口发 WM_CLOSE，**必须 CRLF 保存**否则 PS5.1 解析失败）②页面注入拦截钩子（click 捕获阶段拦 a[href^=bytedance]、window.open 过滤、MutationObserver 清 iframe）③采集完导航离开抖音页断根源。用户已明确拒绝改注册表，勿再提
1. `SELECT id, source_ref FROM works WHERE status='pending_link'` 读队列
2. 解析直链（**优先 b，通用**）：
   - a. 读 `document.querySelector('video')` 的 `currentSrc`——看播放器心情，可能给直链也可能 blob
   - b. **DASH 分轨捕获法**：页面加载后 evaluate 装 fetch/XHR 钩子（把含 `douyinvod`/`media-video`/`media-audio` 的 URL 推入 `window.__caps`）→ `v.muted=true; v.play()` + **每 2-2.5s 自动 seek+20s 触发分片** → 等 9-14s → 取 `media-video-*` 与 `media-audio-*` 两条 URL。注意 **evaluate 的内核每次调用都是新的，globalThis 也不共享**，捕获结果必须当场返回；约 1/4 视频页面加载慢或播放器行为特殊捕获不到，重试一次（预载 6s、等待 14s）仍空就换候选，别死磕
3. 下载：分轨 URL 直接 curl/httpx（带 UA+Referer），**不带 Range 头拿到的就是完整轨道文件** → `ffmpeg -i v.mp4 -i a.mp4 -c copy -movflags +faststart out.mp4` 合流。超长视频（24min+）视频轨可达 70-100MB
4. 批量扩语料（"再薅一批"）：打开任一相关视频页 → 滚两屏 → 收集 `a[href*="/video/"]` 的 id 和时长文本（推荐卡片文案是"MM:SS播放中"格式）→ 按 4-15 分钟过滤 → 逐条走 b 法。跳过推荐列表里明显跑题的泛推荐
4. 回填该行：`source_type='url', source_ref=canonical, file_path=下载路径, status='new'`。**标题**：提交时已从分享文案自动提取（`_title_from_context`），为空才从页面补——先 `document.title`（经常为空/未渲染），再挖 DOM `h1, [data-e2e="video-desc"]` 的文案取首句。然后 `POST /api/retry/<id>` 入队
4.5 **批量自采语料**（"你自己找视频灌进去"）：B站走 `scripts/harvest_bilibili.py`（三领域关键词搜索，注意 B站搜索风控随机吞词——code=0 但 n=0，脚本已带换 buvid3 重试；输出候选后人工筛掉娱乐向再提交）。抖音走搜索页 `douyin.com/search/<kw>?type=video` 收 `a[href*="/video/"]` 候选（aria-label 里带时长），同域关键词换着搜；下载注册用 data/sources 下 ffmpeg 合流 + sqlite INSERT status='new' + POST /api/retry/<id>
5. **已知限制**：部分视频播放器走 blob/MSE 加密流，`currentSrc` 是 `blob:` 且页面脚本挖不到直链（3 次重载确认）→ 该行保留 pending_link、error 注明"blob 加密流"，后续可试 F2（需 Python 3.12）或网络拦截方案
6. 服务器没启动时（无 `/api/retry`）：直接改状态为 new 即可，用户下次启动会看到；或提示用户启动软件

## 处理状态机

`pending_link（抖音待解析）→ new → transcribed → keyed → visioned → chunked → done`，任意阶段失败进 `error`，重跑时从库内容推断真实进度续跑。

## 结构约定

- `videokb/` 包源码；`data/` 运行产物（SQLite + 资产），**不进 git**
- 每个处理阶段独立模块：transcribe（ASR）/ keyframes（抽帧）/ vision（OCR+画面描述）/ chunking（分块）/ embedder（向量化）/ summarize（总结）/ retrieve（检索）
- 处理状态记在 `works.processing_state`：`new → transcribed → keyed → visioned → chunked → done`，断点续跑按此推进
- 密钥只从环境变量 / `.env` / `~/.claude/skills/vision-support/config.json` 读取，不进代码不进日志

## 技术决策（已定，勿反复）

- **FFmpeg 用 imageio-ffmpeg 自带二进制**，不装系统版（免改 PATH）
- **ASR 用 faster-whisper**：优先 GPU（CTranslate2 + nvidia pip 轮子），DLL 加载失败自动降级 CPU int8
- **向量化用 bge-small-zh-v1.5 本地模型**（CPU 即可，small 模型秒级；torch 是 CPU 版，不值得为它装 2.5G CUDA 轮子）
- **视觉理解/总结用智谱 GLM-4.6V-Flash**（免费 key）。**429 code 1305 = 服务端拥堵（"访问量过大"），不是配额尽**，策略 = 全局限速器（基础 2.5s 间隔 AIMD 自适应）+ 串行单并发 + 512px/q70 图 + 4 次退避重试，磨过去就行；并发只会加重 429（202 空帧教训）
- **存储 stdlib sqlite3**，不上 ORM（4 张表不值得）
- 分块策略（论文核心变量）集中在 `chunking.py`，**方法名 = 证据增强分块（evidence-enriched chunking，09-15 定稿）**，因子化策略：`asr`（纯语音基线）/ `asr+ocr` / `asr+visual` / `asr+ts` / `full`（=asr+ocr+visual+ts，默认，旧名 aligned 兼容）/ `uniform`（均匀切分对照）。审稿人代理证伪了旧"时间对齐"叙事（aligned 与 asr_only 边界仅差 0.8%），因子化把"拼入哪些证据"变成真正可测的变量
- **两层检索架构（09-15 定稿）**：`notes` 表 = 知识卡片层（`notes.py` 用 glm-4-flash 把转写浓缩成 3-8 条带时间锚的要点卡，管线 chunked→done 时生成；旧作品由自愈扫描 `done AND NOT EXISTS notes` 补齐）；检索 = 卡片优先作答 + 片段溯源引用（`retrieve.search_notes` / `retrieve.ask` 两层）
- **回声降权**（`retrieve.search` 的 `echo_prior`）：开场段（start ≤ max(30s, 10%时长)）和正文复述标题 ≥70% 的段 ×0.85——"像问题的开场白"和"回答问题的内容"得分区分开，A/B 验证开场白不再霸榜；论文消融可加 `--no-echo` 维度

## 自愈机制（已上线，勿删）

- **done 作品可 retry 补空帧**：vision 阶段对 `done` 也生效，补完级联重建分块→重嵌入→重总结；无空帧的 done 直接返回不动
- **启动自愈**：`_resume_pending` 除中间态外也扫 `done 且有空帧` 的作品入队，重启即收敛
- **源视频只在早期阶段必需**（new/transcribed 转写抽帧）；补空帧只用已抽好的帧图，源文件被清理的 done/error 作品照样能补洞自愈（work 1 教训）
- 直链下载写 `.part` 再改名，中断不留半截成品
- B站下载读 info.json 回填真实标题（BV 号标题对词法检索零贡献）
- 删除作品连带清 chunks/segments/keyframes 行 + assets 关键帧目录（只删 sources/ 内本软件下载的源文件）

## 论文实验约定（Phase 3，工具已就绪 09-08；09-15 审稿人代理挑刺后加固）

- 评测集 `data/eval/queries.jsonl`，**标注页 = `/static/annotate.html`**（侧边栏「标注」进入）：写真实问题 → 类型（单源/跨视频/库外）→ 检索点「标记」加金标时间段 → 保存；可从提问日志导入真实 query。目标 150 条：单源 100 + 跨视频 30 + 库外 20
- **金标循环论证缓解**：标注页有「盲标模式」= 按转写原文直查（`GET /api/eval/textsearch`，不经检索排序）。**正式标注一律开盲标**——系统检索不到的内容才可能进金标
- 消融跑批：`python scripts/run_eval.py --include-pilot`（默认只跑 human 标注）。三策略 × 三检索自动重建分块库；**eval 库带主库指纹（done 作品数+块数），不匹配自动重建**，run JSON 记录 corpus_actual 实际口径。指标按标准定义：**MRR 未命中计 0**（不从分母剔除）、success@k（原 recall@k 改名，实为 success@k）、gold_coverage@10
- **卡片时间锚已校验**：LLM 给的 t 越界时吸附到关键词最匹配的转写句起点，吸附失败丢卡（`notes._validate_anchors`）
- 已决（09-15 用户拍板）：原 P0-1 走 B 方案——改名"证据增强分块"+因子化消融，chunking.py 已实现（旧策略名自动兼容映射）
- `POST /api/search` 是纯检索接口（不烧 LLM），标注和跑批共用；`GET /api/media/{id}` 带 Range 视频流 + `GET /api/eval/context/{id}` 时间戳前后转写/画面文字，标注核对出处用（试看黑屏 = HEVC 源，读上下文文字核对）
- pilot 数据（source=pilot）的分数虚高（金标来自 aligned 块边界），只作管线验证，论文不用；审稿人代理报告全文见对话 09-15
