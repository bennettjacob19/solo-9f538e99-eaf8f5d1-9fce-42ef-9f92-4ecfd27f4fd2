# 训练批次加载服务（Training Batch Loader）—— 含目标检测模式

图像训练在检查点写完前中断后，续训必须拿回**同一批增强图**。本服务用
FastAPI + Pillow 提供确定性的批次加载：训练端提交随机种子和批大小，服务
按种子打乱图序并随机裁切；批次按批号确认，确认状态写入 SQLite，重启后从
首个未确认批继续，且重取的图序、裁切坐标和图像字节完全一致。

在原有**纯裁切模式**（`mode="crop"`，默认，行为与旧版完全兼容）之上，新增
**目标检测模式**（`mode="detection"`）：标注员按样本文件名提交整套标注并
发布为不可变的**标注版本**；检测会话创建时固定当前已发布版，取批时在返回
224×224 裁切 PNG 的同时，把每个原图标注框与实际裁窗重叠且有面积的部分
换算成裁后坐标，随图返回类别与框，批次携带 `annotation_version`。

## 目录结构

```
.
├── app/
│   ├── batching.py       # 确定性引擎：种子→图序/裁切框/PNG；标注框→裁后坐标投影
│   ├── annotations.py    # 整套标注解析、校验（清单/越界/宽高）、规范化与指纹
│   ├── db.py             # SQLite：会话/确认 + annotation_versions（含旧库迁移）
│   ├── prefetch.py       # 2 线程池 + 每会话两槽预取 + 顺序交付门 + 版本固定
│   └── main.py           # FastAPI 路由（/docs 可直接试，含中文接口说明与示例）
├── samples/              # 固定样例图（10 张，确定性生成，尺寸 256~512）
├── scripts/
│   ├── generate_samples.py          # 重新生成样例图（带种子，可复现）
│   ├── smoke_e2e.py                 # 原有真实 uvicorn 端到端冒烟（回归）
│   ├── smoke_detection.py           # 检测模式端到端冒烟（换版/续取/退回无效标注）
│   └── example_annotations.json     # 可直接 POST 的整套标注示例（/docs 示例同源）
├── tests/
│   ├── test_api.py                  # HTTP 层：原流程 5 项
│   ├── test_engine_and_manager.py  # 引擎/管理器 9 项
│   └── test_detection.py            # 检测模式 14 项（投影/校验/版本/重启）
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开交互文档并在页面上直接发请求：
#   http://localhost:8000/docs
# 存活探针：
curl http://localhost:8000/health
```

Compose 把 `./samples` 只读挂载到 `/data/samples`，SQLite 放在命名卷
`batch-db`（`/data/db/progress.db`）；标注版本与训练会话都持久化在该库中，
`docker compose restart` / 重建容器不丢版本与进度。

不使用 Docker 时：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest httpx
IMAGE_DIR=./samples DB_PATH=./data/progress.db \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
# 自测：
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -I scripts/smoke_e2e.py
.venv/bin/python -I scripts/smoke_detection.py
```

## 目标检测模式：标注格式与校验

标注员**按样本文件名提交整套标注**（一次包含 `samples/` 里的全部图片；
负样本对应空列表 `[]`）。标准请求体：

```json
{
  "note": "可选备注",
  "annotations": {
    "sample_00.png": [
      {"category": "cat", "x": 24, "y": 24, "width": 96, "height": 96}
    ],
    "sample_02.png": []
  }
}
```

* 框坐标是**原图像素边界**：`(x, y)` 为左上角，`width/height` 为正宽高，
  矩形覆盖半开区间 `[x, x+width) × [y, y+height)`。
* `category` 接受非空字符串类别名（如 `"cat"`）或整数类别 id（如 `3`），
  并在裁后响应中原样保留类型；也兼容常见写法：裸映射
  `{"sample_00.png": [...]}`、类别别名 `label`/`class`/`class_name`/
  `category_id`/`class_id`、`bbox: [x,y,w,h]`、绝对角点
  `x1,y1,x2,y2`（含 `x1/y1` 原点）。存储时坐标与结构一律规范化为标准形式，
  类别值本身不改写。

**校验规则**（任一不满足即拒绝，`422`，并在 `errors` 中按文件名列出问题；
`missing`/`extra` 单独给出清单差异）：

1. 标注键集合与 `IMAGE_DIR` 中的图片文件名**完全一致**：少交的文件列入
   `missing`（提示“负样本也要交空列表”），多交的文件名列入 `extra`；
2. 每个框的 `category` 为非空字符串；
3. `x/y/width/height` 为整数像素（`10.0` 这类整数值可接受）；
4. `width > 0` 且 `height > 0`；`x >= 0`、`y >= 0`；
5. 框不越界：`x + width <= 原图宽`、`y + height <= 原图高`
   （图片无法解码时该文件名也会报错）。

失败响应示例（节选）：

```json
{
  "detail": "annotation validation failed; the current published version was retained",
  "valid": false,
  "errors": [
    {"filename": "sample_00.png", "issues": ["box 0: width must be > 0 (got 0)"]},
    {"filename": "sample_04.png", "issues": ["box 1 ('bad'): x+width=9999 exceeds image width 448"]}
  ],
  "missing": ["sample_01.png"],
  "extra": ["missing.png"],
  "current_version": 1
}
```

**校验与发布是原子的**：`POST /annotations/validate` 只校验不落库；
`POST /annotation-versions` 校验通过才写入下一个不可变版本（版本号单调
递增，含内容 sha256、文件数、框数）。校验/退回无效标注期间，训练端始终
可以按**现行版**创建检测会话、取批和确认——失败的提交不会改动现行版。

## 在 /docs 演示“发布 → 建会话 → 取批”（Docker Compose）

启动后打开 <http://localhost:8000/docs>，按下面顺序操作（也可直接用
`scripts/example_annotations.json` 作为请求体）：

```bash
BASE=http://localhost:8000

# 0) 健康检查里能看到 current_annotation_version（初始为 null）
curl -s $BASE/health

# 1) 还没有任何已发布版时创建检测会话 -> 409 no_published_annotations
curl -s -X POST $BASE/sessions -H 'Content-Type: application/json' \
  -d '{"seed":42,"batch_size":3,"mode":"detection"}'

# 2) 发布整套标注（/docs 里打开 POST /annotation-versions，
#    点示例 canonical 或粘贴 scripts/example_annotations.json）
curl -s -X POST $BASE/annotation-versions -H 'Content-Type: application/json' \
  -d @scripts/example_annotations.json
# -> 201 {"version":1,"file_count":10,"box_count":9,"annotations":{...}}

# 3) 创建检测会话：省略 annotation_version 即固定“当前最新版 v1”
curl -s -X POST $BASE/sessions -H 'Content-Type: application/json' \
  -d '{"seed":42,"batch_size":3,"mode":"detection"}'
# -> {"session_id":"407bafa311d70fc4","mode":"detection","annotation_version":1,...}
SID=上一步返回的 session_id

# 4) 取批：每张图返回 224x224 PNG(base64) 与裁后框；批次标注版本
curl -s $BASE/sessions/$SID/batches/next | python -m json.tool

# 5) 退回无效标注：422 报涉及文件名，现行版仍是 v1
curl -s -X POST $BASE/annotation-versions -H 'Content-Type: application/json' \
  -d '{"annotations":{"sample_00.png":[{"category":"x","x":0,"y":0,"width":0,"height":10}]}}'

# 6) 发布换版（改类别/框后再次 POST 即得到 v2）；同参数新建会话从首批开始，
#    旧会话仍固定 v1（见下文“版本固定语义”与 smoke_detection）
curl -s $BASE/annotation-versions -H 'Content-Type: application/json' \
  -d @scripts/example_annotations.json
curl -s -X POST $BASE/sessions -H 'Content-Type: application/json' \
  -d '{"seed":42,"batch_size":3,"mode":"detection"}'   # -> 新 session_id, v2, next_batch=0
```

也可以用脚本对已启动的 Compose 服务跑完整检测验收（含独立重算投影、
无效退回、换版隔离）：

```bash
.venv/bin/python -I scripts/smoke_detection.py --base-url http://localhost:8000
```

## API 总表（均在 /docs 可见可试）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/annotations/validate` | 校验整套标注，返回 `{valid, errors, missing, extra,...}`，不存储 |
| POST | `/annotation-versions` | 校验通过则发布新不可变版本；失败 `422` 带文件名，现行版保留 |
| GET | `/annotation-versions` | 版本列表与 `current_version` |
| GET | `/annotation-versions/{version}` | 指定版本元数据 + 完整标注文档（未知版本 404） |
| GET | `/annotations/current` | 现行发布版完整标注（无版本时 404） |
| POST | `/sessions` | 建会话：`seed`、`batch_size`、`mode`（`crop`/`detection`，默认 crop）、`annotation_version?`（detection 省略=当前版） |
| GET | `/sessions` | 列出所有会话及进度（含 mode/annotation_version） |
| GET | `/sessions/{id}` | 会话详情（`next_batch` 即首个未确认批） |
| GET | `/sessions/{id}/batches/next` | 取当前批（阻塞到备好；后批先备好也不提前交付） |
| POST | `/sessions/{id}/confirm` | 检查点写完后确认 `{"batch_idx": n}` |
| GET | `/sessions/{id}/debug` | 两个工作槽的 queued/running/ready/error 状态 |
| GET | `/health` | 存活探针（含 `current_annotation_version`，Compose HEALTHCHECK 用） |

另有 `POST /annotations`（= 发布）与 `GET /annotations`（= 版本列表）
两个便捷别名。建会话还接受 `{"detection": true}`、`{"task":"detection"}`
以及 `version` 作为 `annotation_version` 的别名。

### 批次响应中的检测字段

`GET .../batches/next` 在原有字段上增加：

```json
{
  "mode": "detection",
  "annotation_version": 1,
  "annotations_sha256": "本批全部裁后框的确定性摘要",
  "batch_sha256": "仅由裁切 PNG 字节派生（与旧版口径一致）",
  "items": [
    {
      "filename": "sample_07.png",
      "width": 512, "height": 288,
      "crop_left": 264, "crop_top": 42, "crop_size": 224,
      "sha256": "...", "png_base64": "...",
      "annotations": [
        {"category": "block", "x": 0, "y": 78, "width": 96, "height": 120}
      ]
    }
  ]
}
```

`annotations` 是**裁后坐标**：框与裁窗
`[crop_left, crop_left+224) × [crop_top, crop_top+224)` 的交集，
裁剪到裁窗内，且宽、高均严格为正；完全不重叠或仅边相切（面积为 0）的框
不返回。例如原图框 `(200,120,160,120)` 与裁窗 `(264,42,224,224)` 的交集
为原图像素 `[264,360)×[120,240)`，换算后即 `(x=0,y=78,width=96,height=120)`。
负样本或框全部落在裁窗外时 `annotations` 为 `[]`；crop 模式下该字段恒为
`[]` 且 `annotation_version=null`。

### 标注版本固定语义（重点）

* 检测会话的 `session_id` 由
  `detection|seed|batch_size|图像清单哈希|ann-v{版本}` 派生——**版本参与
  身份**。
* 创建时：省略 `annotation_version` → 固定当时的最新发布版；显式指定 →
  必须存在，否则 `404 unknown_annotation_version`；**一个已发布版都没有时
  拒绝创建**（`409 no_published_annotations`）。
* **同版 + 同 seed + 同 batch_size 重试** → 命中同一会话，返回原
  `session_id` 与现有游标（`created=false`），不会从头开始。
* **换版后用相同参数新建**（无论省略版本取新当前版，还是显式给新版本）
  → 新 `session_id`，`next_batch=0`，从首批开始。
* 会话状态持有该版本的标注快照：建会话时立即预取的当前批与后一批、确认后
  补的后续批、以及**重启后按 SQLite 中固定版本重新加载并重建的续取批**，
  全部使用会话固定的版本；之后发布新版本对旧会话毫无影响。
* 标注版本只增不改（不可变行）；图像清单校验/重启 `ManifestMismatchError`
  保护与旧版一致。旧数据库启动时自动 `ALTER TABLE` 补 `mode`、
  `annotation_version` 两列，原有会话与确认进度保留。

### 确认语义（不可跳批，两种模式相同）

* 只允许确认 `next_batch` 指向的批号；确认未来批号返回 `409 gap`，游标不动。
* 重复确认已确认批号返回 `409 duplicate`，游标保持不变——**重复确认不会跳批**。
* 全部批确认后再取批返回 `409`。

### 坏图处理

* 批次内任何图像无法解码（或短于 224px），返回 `422`，`bad_images` 列出
  全部问题文件名（basename），**游标不推进、不返回半成品**。
* 修好文件后再次调用 `.../batches/next` 即重试同一批（构建任务自动重新入队）。
* 会话基于建会话时的图像清单（文件名+大小的哈希）；修复坏图请**原地替换
  同名文件**；需要换数据集时请新建会话。

## 确定性是怎么保证的

1. 文件名按字典序排序，消除目录读取顺序的不确定性；
2. 打乱顺序 = `random.Random(seed).shuffle(indices)`，只依赖种子与文件数；
3. 每张图的裁切流独立派生：`Random("crop:{seed}:{batch_idx}:{index}")`，
   其他批次增删不影响本批裁切框；检测框投影只依赖该裁切框与会话固定的
   标注文档，不引入任何随机数；
4. Pillow 固定 `convert("RGB")`、固定 224×224、固定 PNG 保存参数
   （`compress_level=6`），输出字节跨进程/重启一致；
5. 增强字节与投影结果不入库：SQLite 只存会话/确认/标注版本，重启后按同样
   参数与固定版本重建即得同样的 PNG 字节与裁后框（测试对“重启前后逐字节
   sha256 与框列表一致”做了实测）。

## 并发模型（2 线程 + 预取 + 顺序门）

* 进程级 `ThreadPoolExecutor(max_workers=2)`，全局限流，任何时刻最多两个
  批次在构建；构建函数新增的标注投影是纯内存计算，不改变并发结构。
* 每个会话最多占两个槽：当前批 `next_batch` 与紧接的 `next_batch+1`，
  建会话/确认后立即补槽。
* **交付门**：取批接口只交付 `next_batch` 对应 future；后批即使先 ready
  也留在槽里等待，当前批确认、游标前进后才交付。
* 构建失败的 future 会被摘除并在下次请求时重新提交（同一确定性批次）。

## SQLite 与重启

* `sessions(next_batch, mode, annotation_version, ...)` + `confirmations`
  + `annotation_versions(version PK, content_sha256, document, ...)` 三表，
  WAL 模式、`synchronous=FULL`；确认在 `BEGIN IMMEDIATE` 短事务内同时写
  确认记录和推进游标；发布版本同样在短事务内分配单调版本号。
* 启动时 `restore()` 读取所有会话，校验图像清单；检测会话按
  `annotation_version` 重新加载不可变标注文档，再按各自 `next_batch`
  重新预取两槽。
* 数据库与样例挂载于独立路径（Compose：`/data/db/progress.db`、
  `/data/samples`），避免卷嵌套遮蔽。

## 交付前自测结果（本环境实跑）

### 单元/集成测试：pytest 28 项全部通过

```
.venv/bin/python -m pytest tests/ -q
# 28 passed in ~2.6s
```

其中 `tests/test_detection.py` 14 项覆盖：裁框投影数学（完整包含/部分裁剪/
完全在外/四边零面积相切丢弃）、整套清单缺失与多余文件上报、越界与
`width/height<=0`、空类别、负坐标、字符串/整数类别与多种标注写法兼容；
无版本时检测会话 409、validate 不落库、无效发布 422 且现行版保留；检测批框
与直接引擎构建逐框一致且全部落在 224 裁窗内；整数类别经 HTTP 原样回传；
无效新标注退回期间 v1 会话仍可取批确认；v1→v2 换版后同参数新会话从 0
开始、显式 v1 重试返回旧会话且预取批仍为 v1；**重启后 v1 续取批的 PNG
sha、裁切坐标、裁后框、annotations 摘要全部一致**而新当前版会话固定 v2；
crop 默认模式响应不含标注；OpenAPI 含全部新路径且 `/` 跳转 `/docs`。
原有 14 项（引擎/管理器/HTTP）零修改通过。

### 端到端冒烟（真实 uvicorn 子进程）

* `.venv/bin/python -I scripts/smoke_e2e.py` → **ALL SMOKE CHECKS PASSED**
  （原基线回归：预取顺序门、gap/duplicate、重启字节一致、坏图 422 与修复
  重试、并发上限）。
* `.venv/bin/python -I scripts/smoke_detection.py` →
  **ALL DETECTION SMOKE CHECKS PASSED**：脚本自建临时目录并先后启动两个
  uvicorn 进程，逐项验证：无发布版 409；无效提交 422 且报
  `sample_00.png`/`missing.png`、版本表为空；v1 发布（10 文件 20 框）与
  同参数幂等；独立重算交集逐框比对、PNG sha 比对、cover 框投影为
  `(0,0,224,224)`；v2 发布后同参数新会话 `sid` 变化、游标 0、类别只有
  v2；显式 v1 重试回到旧会话，其**换版前已预取的 batch 1** 在换版后仍与
  切换前签名一致；无效提交后 `current_version=2` 且 v1 会话详情不变；
  **杀进程重启**后 v1 会话游标为 1、批次标注 v1、图像/裁切/框签名与重启前
  完全一致，health 显示当前 v2；重启后确认完剩余批次以 409 收尾；
  `/annotations` 别名可用。
* `.venv/bin/python -I scripts/smoke_detection.py --base-url
  http://127.0.0.1:8092` → **DETECTION DEMO AGAINST EXTERNAL SERVER
  PASSED**（外部服务模式，即 Compose 演示所用路径）。
* 旧库迁移实测：用基线版 schema（无 `mode` 列）建库后由新版 `Store` 打开，
  自动补列且旧会话行（`next_batch=2`、确认记录）可读；新表发布正常。
* `docker-compose.yml` 已通过 YAML 解析与字段核对；所有 HTTP 流程均用
  与容器相同的启动命令（`uvicorn app.main:app`，同样的 `IMAGE_DIR`/
  `DB_PATH` 环境变量）在本机实跑验证；README 中的 curl 演示命令逐条实跑
  通过（含 `-d @scripts/example_annotations.json`）。

## 已实现 / 已验证 / 待完成

**已实现**

* 检测模式全链路：会话 `mode=detection`、版本固定与身份派生、检测批返回
  裁切图 + 裁后投影框 + 类别 + `annotation_version` + `annotations_sha256`；
* 标注整套提交、宽容解析、严格校验与按文件名报错、原子发布、不可变版本
  列表/详情/当前版接口与 `/docs` 中文示例；
* 版本语义：无发布版拒绝、同版同参幂等回原会话、换版新会话从首批开始、
  预取/后续/重启续取全部使用会话固定版本；
* 旧 SQLite 库自动迁移；Compose 配置无需改动即可承载新功能（标注入同一
  持久卷）；新增测试与两个冒烟脚本、示例标注与本文档。

**已验证（本环境实跑）**

* 28 项 pytest 全绿（含整数类别回传）；基线与检测两套真实 uvicorn 冒烟
  全过；外部 URL 模式全过；旧 schema 迁移通过；文档/curl 演示命令逐条通过；
  `/docs` 与 `/openapi.json` 正常生成；新增/改动代码 pyflakes 无告警。

**待完成 / 已知边界**

1. **本环境没有 Docker 二进制与守护进程**（无 `docker`/`podman`/socket，
   且无 root），因此 `docker compose up --build` 与镜像构建未在本机实跑；
   Compose YAML、Dockerfile（仅依赖已锁定且在本机成功安装的
   fastapi/uvicorn/pillow）和容器启动命令已逐项核对，等价运行已由本地
   uvicorn + 冒烟覆盖。需在有 Docker 的机器上执行一次
   `docker compose up --build` 并按上文 curl/`smoke_detection --base-url`
   做容器内验收。
2. 标注流程为“整套校验 → 整套发布”的原子模型，没有草稿/多人协作/审核流；
   版本只增不删，也不做同一内容去重（重复发布得到新版本号，可用
   `content_sha256` 识别）。
3. 批次图像以 base64 内嵌 JSON；超大批/高分辨率场景应改为二进制下载端点
   并加压缩。
4. 取批接口在线程池 future 上同步阻塞；多会话高并发时应换 `asyncio` +
   `run_in_executor` 并增加请求级超时/取消。
5. 目前无认证与多租户隔离；训练端与标注端默认部署在可信内网。
6. 样例清单变更（增删/替换文件导致大小变化）会改变图像清单并影响旧会话
   重建保护；修复坏图请原地同名替换，数据集轮换请新建会话。裁切固定
   224×224；若需要可配置裁切尺寸，应纳入会话参数并参与 `session_id`
   派生与标注投影。
