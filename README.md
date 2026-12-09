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
- 可在第一次运行添加 `--stop-after commit`，随后执行 `autoedit resume --run first-edit`。恢复时沿用原工作区、配置与模型路由。定点修改使用 `autoedit revise`，历史版本渲染和回滚分别使用 `export`、`rollback`。
- 默认读取当前工作区的 `configs/experiment.yaml`。安装为 wheel 后，也可以在其他工作目录使用内置默认配置。指定 `--config <工作区>/configs/<名称>.yaml` 时，路径及 .env 相对于该工作区解析。

当前通用入口接收 1–20 个恒定帧率视频，总素材时长上限为 15 分钟。实现包含叙事重剪、全素材排序、分镜匹配和单源冻结片段移除。视觉审片抽查成片画面，音轨通过工程检查；语音理解、ASR 与听感评估尚未接入。

## 按模块开发

下表的路径相对于 [src/autoedit](src/autoedit)。工作流节点接收每次运行的 `RunContext` 和可持久化的 `State`，返回本次更新的状态字段。改算法时可从对应实现入手；改阶段之间的依赖或返修方向时再改 [graph.py](src/autoedit/workflow/graph.py)。

| 环节 | 实现 | 可用于对照的产物 |
| --- | --- | --- |
| 素材预处理 | `media/ingest.py` 注册素材和源时基；`task_edits.interpret` 识别任务约束 | assets.json、edit_intent.json |
| 视觉理解与建库 | `media/sampling.py` 选择证据帧；`library/windows.py` 建窗口库；`library/scenes.py` 建镜头库 | SQLite 内的 ClipMemory、证据图、asset_summaries.json |
| 叙事规划与检索 | `agents/director.py` 分配叙事段落和时长；`agents/window_retrieval.py` 按窗口复查；`agents/retrieval.py` 实现主动检索子图 | story_plan.json、candidates.json |
| 剪辑决策与提交 | `agents/editor.py` 提案；`task_edits.py` 处理整段选片与冻结修复；`editing.py` 校验候选范围和时长；`project.py` 提交版本 | editor_proposal.json、edit_plan.json、timeline_vNNN.json |
| 视频执行 | `media/render.py` 编译并运行 FFmpeg；`project.source_at_frame` 将输出帧反查到原片 | 预览 MP4、render_manifest.json |
| 质量检查与返修 | `media/quality.py` 检查编码产物；`agents/reviewer.py` 检查内容；`workflow/stages/review.py` 选择返修或交付 | technical_report.json、review.json、final.mp4 |

API 叙事路径默认使用窗口库；本地叙事路径默认使用镜头库和主动检索；整段排序和分镜匹配直接比较带标签的源镜头。基准实验沿用 `from autoedit.config import Config` 与 `from autoedit.pipeline import execute` 两个 Python 入口。接力专项返修代码隔离在 `experiments/relay.py`，保留原有 `relay-trial` 命令。

`schemas.py` 定义 EditingBrief、SourceSpan、Evidence、StoryPlan、CandidatePackage 和 TimelinePatch。替换模型协议时改 `protocols.py`；切换供应商和角色模型改 `config.py` 或 YAML；`models.py` 负责调用预算、重试、缓存与原始回复记录。比较 token 时可以读取 `runs/<run_id>/model_calls/` 下的 response.usage，并保留失败回复中的已消耗用量。

## 回归检查

```bash
ruff check .
ruff format --check .
python -m pytest -q
```

工程测试使用临时生成的媒体。模型契约测试使用受控回复，覆盖角色路由、检索、整段选片约束、版本提交、切点映射、恢复与渲染。运行日志可能含素材路径、提示词和模型回复，均放在运行工作区。
