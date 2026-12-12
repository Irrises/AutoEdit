# AutoEdit

AutoEdit 把剪辑要求和原始视频转成可回查的时间线，再用 FFmpeg 渲染成片。Director、Retrieval、Editor 和 Reviewer 通过有类型的产物协作。SQLite 保存时间线的权威版本，LangGraph 管理阶段顺序、返修次数和暂停恢复。

## 安装

需要 Python 3.11+、带 FTS5 的 SQLite，以及 PATH 上支持 libx264、AAC 的 FFmpeg 和 FFprobe。从项目根目录执行下列命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
autoedit doctor
```

## 本地工作台

```bash
python -m pip install -e '.[studio]'
autoedit studio --profile api --port 8778
```

浏览器打开 `http://127.0.0.1:8778/`。从电脑上传视频，或用 `--media-dir /path/to/videos` 选择服务器已有素材。默认列出工作区 `raw/`。

1. 点击顶部模型配置，核对各角色实际加载的模型名。此处只检查配置，不调用模型。服务器从环境变量或 `.env` 读取密钥。
2. 选择自动识别、自由剪辑、整段排序、分镜组接或清理重复帧。分镜组接时每行填写一个分镜。时长和静音按需设置，省略时长时自由剪辑默认目标为 60 秒，范围为 30–90 秒。
3. 任务进度按实际经过的阶段显示。最近任务列出工作台最近提交的 30 个任务。复用会复制要求和素材引用，确认后再提交为独立任务。旧任务缺少素材引用时只能查看。
4. 点击时间线镜头或审片问题跳转到成片对应位置。左侧时间是成片位置，右侧是原片区间。`needs_review` 有匹配的已审预览时会显示“待复核”标记。只有 `complete` 且视频校验通过的任务提供成片下载。

模型配置与 CLI 共用。可先复制 `.env.example` 为 `.env` 并填写，或在启动时传入 `--env-file /path/to/.env`。服务只监听本机，远程使用时从自己的电脑执行 `ssh -N -L 8778:127.0.0.1:8778 用户名@服务器`。这是单用户工作台，一次处理一个任务。上传文件保存在 `runs/.studio/uploads/`，供后续恢复和反查使用。

## 两分钟验证时间线与渲染

以下示例在本机生成 2 秒测试素材，按“后一秒、前一秒”的顺序拼接。可用它验证安装和时间映射，全程无模型请求。

```bash
mkdir -p raw
ffmpeg -n -v error -f lavfi -i 'testsrc2=size=320x180:rate=30:duration=2' \
  -c:v libx264 -pix_fmt yuv420p raw/pattern.mp4
autoedit replay --plan examples/replay.json --asset-map examples/assets.json --project demo
```

成片在 `runs/demo/render_v001/preview_v001.mp4`。旁边的 `technical_report.json` 记录视频帧数、解码和音轨检查。用同一个项目数据库反查切点两边的帧：

```python
from autoedit.config import Config
from autoedit.project import ProjectService, source_at_frame
from autoedit.store import Store

store = Store(Config().path_for("project_database"))
timeline = ProjectService(store).current("demo")
for frame in (29, 30):
    print(source_at_frame(timeline, store, frame))
store.close()
```

应分别返回第一镜的源时间约 1.967 秒和第二镜的 0 秒。源区间采用半开 PTS 区间，输出位置采用从 0 起算的帧编号。

## 用素材和 prompt 自动剪辑

把原片放在自己的素材目录，在 [brief 示例](examples/brief.json) 的 `theme` 填写剪辑要求，设置 `target_seconds` 和可接受的时长范围。多素材时重复使用 `--source`。

```bash
cp .env.example .env
# 在 .env 中填写端点、协议、模型名和对应凭据
autoedit run --profile api --run-id first-edit \
  --brief examples/brief.json --source raw/footage.mp4
```

- `api` 接收兼容 Responses 或 Chat Completions 的多模态模型。通用模型名由 `AUTOEDIT_API_MODEL` 指定，五个角色覆盖项见 [.env.example](.env.example)。模型需支持所请求的结构化 JSON 输出。
- `local` 使用回环地址的本地模型服务；`hybrid` 的默认配置将推理请求发往 API，将观察与建库交给本地模型。路由见 [配置](configs/experiment.yaml)。
- 查看 `runs/first-edit/run_report.json`。通过审片时产出 `final.mp4`；`needs_review` 时查看 `feedback`、对应的时间线、预览和审片记录。
- 可在第一次运行添加 `--stop-after commit`，随后执行 `autoedit resume --run first-edit`。恢复时沿用原工作区、配置与模型路由。新任务的 `config.json` 保存各角色的实际模型和协议，检索决策与候选复查分别记录。旧检查点只能核对当时记录过的字段。切换模型进行对照时请使用新的运行 ID。定点修改使用 `autoedit revise`，历史版本渲染和回滚分别使用 `export`、`rollback`。
- 默认读取当前工作区的 `configs/experiment.yaml`。安装为 wheel 后，也可以在其他工作目录使用内置默认配置。指定 `--config <工作区>/configs/<名称>.yaml` 时，路径及 .env 相对于该工作区解析。

当前入口接收 1–20 个内容不同的恒定帧率视频，总素材时长上限为 15 分钟。每种操作都提交版本化时间线、渲染预览并检查交付。音频检查覆盖解码等工程指标，语音理解、ASR 与听感评估尚未接入。

### 选择剪辑操作

`EditingBrief.operation` 默认是 `auto`。预处理读取素材数量和中英文剪辑要求。多份素材且明确要求“把所有素材完整使用一次，按动作发生的顺序拼接”时，选用 `order_sources`。单份素材且明确要求“删除连续重复帧，其余保持原顺序”时，选用 `remove_freezes`。其他要求走 `free_edit`。需要固定执行方式时，可直接在传给 `--brief` 的 JSON 中设置 `operation`。

| operation | 阶段和模型 | 适用范围 |
| --- | --- | --- |
| `free_edit` | 建库、导演规划、检索并复查候选、编辑提案、提交、渲染、审片。各角色使用所选 profile 的模型。 | 可以选子集、裁短、调整叙事节奏或按目标时长组织素材。 |
| `order_sources` | 建库时由 `caption` 描述源窗口。在 `editor` 节点，`director` 模型读取窗口描述、首尾证据和按 brief 选出的帧，返回素材排列。渲染后先校验完整覆盖，再由 `reviewer` 抽查成片。 | 每个文件整段且恰好使用一次，不支持 `--start` 或 `--end`。排列由可见内容和用户要求决定，画面不足以区分先后时仍需核对。 |
| `assemble_storyboard` | 导演在同一批原片证据上为每个分镜选一份素材。编辑器使用素材的完整源 PTS，审片和交付时逐项检查数量、区间和唯一性。 | 用 `storyboard` 按顺序传入分镜描述，或在 brief 中明确要求每段素材完整、互不重复，并用 `Shot 1`、`Slot 1` 或“分镜1”逐项描述。素材数至少为分镜数。 |
| `remove_freezes` | 预处理后直接进入 `editor`。FFmpeg 检测持续至少 0.5 秒的近静止区间，OpenCV 复核起点。审片时按时间线反算删除区间并核对帧数。CLI 和工作台均可离线执行，各个 profile 下均无需配置模型或 API 密钥。 | 仅接收一份恒定帧率源视频，保留每处冻结的第一帧，按原顺序和源帧率输出。自然静止与故意定格也可能命中，短于检测阈值的卡顿可能遗漏。 |

例如，两段素材合计约 30 秒时，可以把下面的内容保存为 `order.json`，再运行命令。

```json
{
  "operation": "order_sources",
  "theme": "把两段素材各完整使用一次，按动作发生的顺序拼接。",
  "target_seconds": 30,
  "min_seconds": 29,
  "max_seconds": 31
}
```

```bash
autoedit run --profile api --run-id ordered --brief order.json \
  --source raw/first.mp4 --source raw/second.mp4
```

整段排序、按分镜选择完整素材和冻结修复都可以省略三个时长字段。`order_sources` 的时长由全部原片决定，各片换算到输出帧率后分别取整。`remove_freezes` 的时长由保留帧数决定。显式指定 `min_seconds` 和 `max_seconds` 时，系统在提交前检查成片长度是否满足约束。

分镜组接省略时长时，系统按分镜数 K 分别计算 K 条最短和最长素材能组成的时长范围，参考时长取按长度排序后居中的 K 条之和。实际长度由入选素材决定。审片人查看按镜头排列的首帧、中间帧和末帧，极短片段会合并相同帧。程序检查镜头数量、唯一性和整段区间。每条审片意见须覆盖至少一张采样画面。系统将阻断问题的输出帧区间映射到分镜，自动返修时只允许替换涉及的分镜。素材已用完且仅有一处分镜被标记时，允许与另一处分镜交换。自由剪辑和整段排序仍可重新规划。

例如 `{"theme":"产品展示","storyboard":["展台全景","演示者手部特写"]}` 会选择两份不同的完整素材并按给定顺序拼接。显式要求剪除语气词等必须听辨的编辑，在当前没有语音时间定位能力时返回 `needs_review`。

当输出没有固定尺寸要求时，可以在 YAML 配置中设置 `output.canvas_policy: match_selected_sources`。已选片段共用同一偶数尺寸时沿用该尺寸，混合尺寸时使用配置的画布。默认 `fixed` 按指定宽高输出。

### 对照成片和时间线

以下路径相对于 `runs/<run_id>/`。区间均为左闭右开 `[start, end)`，秒、帧号和源 PTS 各有独立含义。

| 文件 | 何时生成及如何解读 |
| --- | --- |
| `segments.json` | 所有操作在通过审片后从最终提交的时间线导出。按成片顺序逐项记录源文件、`asset_id`、`source_range`（相对该原片起点的秒数）和 `output`（相对成片起点的秒数）。`timeline_version` 和 `video_sha256` 对应同次交付的 `final.mp4`。 |
| `ordering_vNNN/source_order.json` | 完整排序提案。`decision.order` 使用从 1 开始的输入文件序号，`decision.rationale` 记录排序依据。`sources` 提供序号、文件名和源 PTS，`sheets` 指向送给模型的证据图。返修会产生新的提案目录。 |
| `review_vNNN.json` | 对应版本的画面抽查结果。`sample_locations` 将预览帧号关联到镜头位置、节拍和预览 PTS。每条问题只关联落在其范围内的证据帧。冻结修复使用独立的信号检查。 |
| `repair_stop_vNNN.json` | 自动返修再次提出已驳回的剪法时，记录拟用片段、重复的版本和保留的预览版本。系统在提交前停止，状态为 `needs_review`。 |
| `freeze_ranges.json`、`cuts.json` | 去冻结时，前者保存检测区间和阈值，后者在交付时从已提交时间线反算实际删除区间。`cuts.json` 的 `glitches[].start_frame/end_frame` 是从 0 起算的原片帧号。例如 `[100, 115)` 删除原片第 100 至 114 帧，共 15 帧。 |

### 素材选取前的镜头检测

采用素材库的操作在 `local`、`api` 和 `hybrid` 下共用同一套镜头检测和窗口建库。模型路由由 profile 决定。默认使用 PySceneDetect 的 AdaptiveDetector 在原片帧率下检测切点，按切点划分可选片段，再把长镜头分成约 16 秒的窗口。`free_edit` 的导演按 brief 安排叙事段落，剪辑器在已复查的窗口内决定入点和出点。

在 YAML 的 `understanding` 中配置所有 profile 共用的 `detector` 和 `max_window_seconds`。三种检测设置如下。

| detector | 使用条件 |
| --- | --- |
| `adaptive`（默认） | 使用项目已有的 CPU 依赖，可直接运行。 |
| `transnetv2` | 安装上游的 TensorFlow 版 Python 包 `transnetv2`、TensorFlow 和 `ffmpeg-python`。将 `transnetv2_weights` 指向含 `saved_model.pb` 和 `variables/` 的本地权重目录，可填写相对于工作区的路径。见 [官方推理说明](https://github.com/soCzech/TransNetV2/tree/master/inference)。 |
| `none` | 使用相同窗长和后续流程，适合做关闭镜头检测的消融。 |

每次运行的 `library/segmentation.json` 记录源时间戳切点和窗口区间。镜头边界按素材内容与检测器身份缓存，神经检测器的身份包含权重摘要。不同模型可以复用同一组边界，各自生成视觉描述。再次建库时会校验证据图，缺失或损坏时从原片补抽。如果恢复出的图片和时间戳与原证据一致，就复用原描述。

### 用同一批素材剪多版

在同一个工作区用新的 run ID 提交下一版。默认工作区以 `runs/visual_bank/` 保存原片探测记录和抽帧，以项目 SQLite 保存描述和检索索引。任务保留自己的输入顺序、文件名、选帧记录和拼图。预览帧、导演计划、剪辑决策和完整审片报告按任务保存。相同输入可以复用已校验的模型审片意见。需要冷启动对照或隔离不同用户的素材时，请用独立的工作区和项目数据库。

系统按原片内容、PTS、尺寸和采样版本复用帧。素材库按单条原片的分析区间和完整描述页复用，每页最多 5 个窗口。换序可复用旧页，追加素材只需分析新增部分。检测设置、窗口、拼图内容、描述模型、提示或服务身份变化时，相关页会重新生成。首次使用新版会重新建库，旧任务记录仍可读取。

默认区分服务端点。只有确认同一台本机代理仅变更临时端口且上游服务和模型版本一致时，才建议在 `understanding` 下设置固定的 `caption_service_id`。该设置仅对回环地址忽略端口，切换上游版本时应更换标识。

### 重复审片与返修

默认在项目 SQLite 内复用 `reviewer` 的结构化意见。系统核对整份预览的 SHA-256、实际请求（含 brief、时间线、技术检查、图片及顺序）、审片规则、模型和服务身份。更换工作目录或版本号不影响相同请求。每次仍校验技术报告、当前时间线和问题对应的抽样帧，并用本次证据生成报告。已有的阻断问题继续阻止交付。

`review_vNNN.json` 的 `review_cache.status` 记录 `miss`（首次写入）、`hit`（直接复用）、`disabled`（关闭复用）或 `concurrent`（并发时另一请求先写入）。多个进程同时首次审片可能各自消耗一次推理，最终采用先写入的有效意见。命中时不增加模型调用数。冻结修复沿用独立的信号检查。

要测模型自身波动，在新实验配置的顶层设置 `review_cache: {enabled: false}`。若多个独立工作区需要对同一预览采用同一判断，可显式指定同一份可信的 SQLite 文件。相对路径以各自项目根目录为基准。

```yaml
review_cache:
  enabled: true
  database: /path/to/experiment/reviews.sqlite
  # service_id: local-relay-v1
```

只有在确认同一个本机代理仅变更临时端口时，才设置 `service_id`。切换上游服务、模型权重或推理设置而模型名不变时，请更换标识或使用新的缓存库。独立复现时应分开记录冷启动和复用结果。

自动返修会比较原片标识、片段顺序、源 PTS、增益、音频淡化和输出设置。如果方案重复了本轮已驳回的版本，系统保留最近一次已审预览，不重复提交或渲染。普通断点续跑保留历史，显式指定 `--from-stage` 则重新开始这一轮判重，原有预算限制仍生效。

## 按叙事需求选择检索证据帧

Retrieval 默认在待核验的源区间内均匀取最多 8 帧。可在配置文件已有的 `retrieval` 节点下增加以下配置。每个 beat 使用自己的 `query` 给候选帧排序。检索目录中的 `selection_*.json` 记录候选 PTS 和实际送审的 PTS。

```yaml
  frame_selection:
    strategy: tspo        # uniform、clip_topk 或 tspo
    candidate_count: 32
    endpoint: http://127.0.0.1:18319/select
```

CLIP Top-K 和 TSPO 可以共用一个本地服务。在装有 TSPO 推理依赖的环境中，指定包含 `model/temporal_agent.py` 的源码目录和合并后的 checkpoint 目录。两者使用同一套 CLIP 编码器。TSPO 额外执行时间策略网络。

```bash
python examples/frame_selector_server.py --source /path/to/TSPO --weights /path/to/TSPO-0.4B
```

更新后需重启正在运行的选帧服务。短查询在一个 CLIP 上下文内直接编码。长查询按分镜边界拆分，超长段落再按 tokenizer 的实际容量分成重叠窗口。每个窗口都预留起止 token。编码器按段汇总窗口向量，分别计算 CLIP 或 TSPO 分数。每段减去该段在候选帧中的平均分，再对每帧取最高分，按固定预算选出 Top-K 并恢复时间顺序。各段共享同一批视觉特征。没有分镜的长查询按一段处理。

`selection_*.json` 的 `query_coverage` 记录含起止符的 `input_tokens`、正文的 `content_tokens`、去重覆盖量 `covered_tokens` 和正文 token 的半开区间 `windows`。`windows_per_section` 和 `section_best_indices` 可以核对每段的窗口数与最佳候选帧。各段最佳帧可能重合，也可能没有进入全局 Top-K。排序和分镜组装默认每条素材选 4 帧，另外保留素材库的首尾证据。单次超过 256 个文本窗口会明确报错。旧服务无法报告覆盖情况时，客户端只兼容不超过 75 个 UTF-8 字节的短查询。

`free_edit` 中，素材员按候选窗口的抽样编号 `#0–#7` 指定 1–3 张必保帧。剪辑师每个候选最多看 4 张图，优先保留全部必保帧，再补时间上离已选帧最远的画面。每行标注当前段落、候选 ID、原抽样编号和相对候选起点的秒数。`KEEP` 标记必保帧，`editor_sheets/*.json` 可反查 `asset_id` 和原片 `actual_pts`。选用该候选时，裁切和按帧取整都要保留这些 PTS。

### 查看复用效果和模型用量

以下路径相对于 `runs/<run_id>/`。本地复用能减少工作量，服务端的缓存命中只统计实际发出的请求。

| 记录 | 如何读取 |
| --- | --- |
| `library/asset_summaries.json` | `caption_pages` 统计新建和复用的描述页，`source_frames` 统计建库实际抽帧和复用量。 |
| 排序及检索目录下的 `frames/selection_*.json` | `source_frames` 统计该次选帧的候选池，`candidate_pts` 和 `selected_pts` 记录选取前后的原片时间戳。排序还会追加镜头边界帧。 |
| `run_report.json` | `usage.tokens` 汇总本任务及重试的请求数和可核对的 `input`、`output`、`cached_input`。分别对照 `requests`、`metered_requests`、`cache_reporting_requests` 检查覆盖范围。缺少全部对应字段时记为 `null`，只报告部分请求时仅对报告值求和。 |

## 按模块开发

下表的路径相对于 [src/autoedit](src/autoedit)。工作流节点接收每次运行的 `RunContext` 和可持久化的 `State`，返回本次更新的状态字段。改算法时可从对应实现入手；改阶段之间的依赖或返修方向时再改 [graph.py](src/autoedit/workflow/graph.py)。

| 环节 | 实现 | 可用于对照的产物 |
| --- | --- | --- |
| 素材预处理 | `media/ingest.py` 注册素材和源时基，保存用户的 EditingBrief | assets.json、brief.json |
| 视觉理解与建库 | `library/shots.py` 检测切点并划定窗口，`media/sampling.py` 选择证据帧，`library/windows.py` 建库 | segmentation.json、SQLite 内的 ClipMemory、证据图、asset_summaries.json |
| 叙事规划与检索 | `agents/director.py` 分配叙事段落和时长，`agents/window_retrieval.py` 检索和复查窗口 | story_plan.json、candidates.json |
| 剪辑决策与提交 | `agents/editor.py` 提案；`editing.py` 校验候选范围和时长；`project.py` 提交版本 | editor_proposal.json、edit_plan.json、timeline_vNNN.json |
| 视频执行 | `media/render.py` 编译并运行 FFmpeg；`project.source_at_frame` 将输出帧反查到原片 | 预览 MP4、render_manifest.json |
| 质量检查与返修 | `media/quality.py` 检查编码产物；`agents/reviewer.py` 检查内容；`workflow/stages/review.py` 选择返修或交付 | technical_report.json、review.json、final.mp4 |

导演的时长建议与 brief 冲突时，系统按输出帧率和可用窗口重新分配时长，保留段落意图、顺序和检索词。调整前后的计划保存在 `director_timing_NN.json`。候选复查后的再次分配记录在对应检索目录的 `verified_timing.json`。素材覆盖不足时，运行报告记录可用帧数。

`free_edit` 的每个计划最多十个段落，每次提案最多三十个镜头，单段落也可提交。镜头须在已复查的候选区间内，自动草稿会校验时长和源区间重叠。成片采用直接切换，音频可保留原声或静音。

Python 入口是 `autoedit.pipeline.execute`。新版另起 run ID。恢复旧实验时，按 profile 分流的 v2 检查点使用提交 `ce1e01c`，带专项任务路由的更早版本使用 `e9fd4bb`。完整素材排序实现在 `agents/ordering.py`，冻结检测在 `media/freezes.py`，两类操作的交付校验在 `workflow/operations.py`。历史接力实验位于 `experiments/`。

`schemas.py` 定义 EditingBrief、SourceSpan、Evidence、StoryPlan、CandidatePackage 和 TimelinePatch。替换模型协议时改 `protocols.py`；切换供应商和角色模型改 `config.py` 或 YAML；`models.py` 负责调用预算、重试、缓存与原始回复记录。比较 token 时可以读取 `runs/<run_id>/model_calls/` 下的 response.usage，并保留失败回复中的已消耗用量。

## 回归检查

```bash
ruff check .
ruff format --check .
python -m pytest -q
```

工程测试使用临时生成的媒体。模型契约测试使用受控回复，覆盖角色路由、检索、单段落多素材剪辑、版本提交、切点映射、恢复与渲染。浏览器接口测试使用临时工作区。运行日志可能含素材路径、提示词和模型回复，均放在运行工作区。
