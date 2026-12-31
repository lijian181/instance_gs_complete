# 研究线 A · 高斯背景的局部表面修补

[研究线 B · 实例自身的补全](https://github.com/lijian181/instance_gs_complete/tree/research/object-completion)

输入是一次场景重建的标准高斯 PLY。先由已有的实例成员或人工确认的缺口定义编辑范围，输出不随被移走物体运动的视觉补片。保留原始 PLY 作为回退依据。算法不修改训练、分割或碰撞数据。

首轮验证的问题是，在一个近似平整的支撑面上只读取剩余高斯，能否恢复一块被遮挡区域的覆盖与外观，同时控制对附近真实纹理的误改？本实现只用 CPU。建议使用 Python 3.10 或更高版本和隔离环境。

~~~sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m gs_background benchmark --ply model.ply --cases 3 --seed 42 --out run-01
~~~

每次使用新目录。输入仅支持单 vertex 元素、二进制小端、浮点属性、标量在前的四元数、对数尺度、logit 不透明度、0–3 阶通道优先 SH。PLY 无法可靠表明训练步数，实验前须核对上游训练记录，使用完成 30,000 步的输出。程序记录内容指纹供复现，不从文件名推断步数。

对多个不同底模运行后，可以执行 `python summarize.py run-01/metrics.json run-02/metrics.json`。按场景等权汇总，不输出底模路径或文件指纹。脚本拒绝相同输入文件指纹重复进入一次统计。正式比较还需按采集分组，避免同一现场的不同模型被当作多个独立场景。

## 第二轮 · 按实例提出可复核背景

单件移除、复核错分和同面整组移除分别评估。程序生成的是可检查的候选。通过几何门槛只表示能构造补片，不能推断光照、孔槽或物理接触正确。

给定原始场景、一个要移走的实例及其余实例和必须保留的部位，运行：

~~~sh
python -m gs_background.recover --ply model.ply --rows part.npy \
  --protect-rows other_parts.npy --protect-rows fixture.npy \
  --out candidate --preview-ply
~~~

输入掩码均为同一底模的零基整数行号或等长布尔向量。可另传 `--support surface.npy` 限定承托面与材质搜索。程序默认保留独立补片和可逆增量。只有添加 `--preview-ply` 才写含补片的完整预览。先读 `review.json` 的 `status`，`abstained` 表示证据不足，`candidate` 表示必须复核的视觉候选。

1. 从候选承托面中排除全部移动目标。跨多物体复用空间索引和全局平面候选，再在每个目标附近以独立环带的几何集中度、覆盖扇区和物体单侧性判断局部层。目标最低可见部分明显离开支撑时，还要求更强的共面证据并检查遮挡。`diagnostics.projected` 为真时只能视作推断出来的背景，不代表物理接触。
2. 在局部 UV 中处理实例投影。截取邻近环带，每个小格选一颗靠前且可见的高斯，根据朝向观察者的球谐颜色和周围格的稳健共识判断材质。此步骤避免高密度、低透明度的背面点或远处标识以绝对数量影响结果。仍需检查反光与低纹理区的颜色。
3. 区分承托面上方的残留、表面染色和缺失覆盖。默认沿投影形状工作。只有已确认目标独立、近凸、实心，且提供保护行时，才可加 `--solid` 测试多高度投影包络。**不要对镂空容器、明显堆叠或结构不明的零件批量打开此选项。** 其他目标的受保护高斯行不会被删改，仍需检查渲染遮挡和邻接外溢。
4. 对缺口按面法向生成薄椭球，只在需要的区间写入补片。预览结果只是视觉层，遮挡关系未知的区域无法仅由单次重建确定真实外观或结构。错误的实例标签、贴面残留和镜面反光仍可能留下伪影。

对人工确认、已标出保护物的孤立实心零件，可在 `--solid` 基础上再加 `--polish`。程序在局部法向和四个斜向比较 SH 辐射与承托面颜色，仅校正近面及窄边界的异常值，几何与不透明度沿用同一实心候选。此步骤用于较均匀的承托材料，可能抹去原有印字或真实暗线。务必把这些特征列为保护行，并对比不启用此项的版本。亮度变化不能证明恢复了真实底色。

批量使用时可共享 `Scene`，但始终从原底模独立提议。以下示例假设 `member` 和 `other` 是原始行序下互斥的布尔数组。

~~~python
from gs_background.ply import load
from gs_background.round2 import Scene, propose
from gs_background.repair import Unsupported

rows = load("model.ply")
scene = Scene(rows, exclude=member | other)
try:
    result = propose(scene, member, protected=other)
except Unsupported as exc:
    print("需要复核", exc)
else:
    preview = result.compose(rows, member)
    print(result.info)
~~~

`update.npz` 中的 `member`、`extra` 和 `edited` 分别为原实例、候选残留及仅改色行，`recolored` 按 `edited` 的次序提供新属性，`donors` 为新增高斯对应的供体行。原始行索引不能跨版本套用。不要把多个完整的预览 PLY 直接叠加。

### 单独诊断实例标签相互混入

若俯视图已确认若干工件各自是分开的单个连通主体，可另外调用 `reviewed, info = split_islands(scene, labels)`（从 `gs_background.round2` 导入）。`labels` 是实例名到互斥布尔行掩码的字典，`scene.exclude` 应覆盖所有这些实例。算法在共享面的投影里寻找主要连通岛，按岛内各源标签的行数做全局一对一匹配。它只在原有目标并集内提出重分配建议，不会将背景变成实例。

~~~sh
python -m gs_background.review_labels --ply model.ply --rows a.npy b.npy c.npy --out review
~~~

查看 `review/labels.json`。只有返回 `candidate` 时才会在此目录中得到按输入顺序编号的 `item_01.npy` 至 `item_03.npy`。若确认采用新归属，可用 `item_01.npy` 作为目标，并分别用 `--protect-rows` 指定另外两份候选。在原标签和复核标签的两套对照中，保护身份都应与当前版本的成员对应。其他环境保护行需额外传入。

务必先核对 `info["components"]`（每行一个岛，每列一个源标签）、`info["labels"]`（列序）、`info["selected"]`（每行对应的标签列号）和 `info["reassigned"]`（改变归属的行数）。独立保留原标签对照，在相同输入相机上检查邻居是否仍完整。重分配可能损害相邻工件，不能未经审核写回现有成员。未经确认的堆叠、遮挡、镂空及多部件场景不能套用。此实验会改变实例掩码，禁止合并到固定掩码的成功率。

### 已知圆形缺口的受控比较

第二轮另提供 `gs_background.round2.repair_controlled(observed, frame, protect)`，用于对首轮预先固定的局部缺口进行同条件复核。它只接收受损表面、局部框架和保护盘，不接收完整真值。该通道与真实实例移除的 `propose` 分开评价。首轮 `benchmark` 命令仍复现旧算法。

| method | 作用 |
|---|---|
| `baseline` | 保留首轮带外环修色的成块迁移 |
| `conservative` | 默认。参考区颜色变化大时回退到首轮输出，材质稳定时尝试抑制异常颜色 |
| `adaptive` | 对照。按邻域颜色偏差调整权重，可能在高纹理表面退化 |
| `texture` | 对照。用多个观察方向的外环相似性选择相邻纹理块，按共识调整新增高斯的颜色与高阶 SH |

对同一份已完成的首轮 benchmark 逐次复测，参考层只用于评分。以下最后两个命令需要一张空闲的 CUDA 卡和可选 GPU 依赖。不能混合统计自动选区与人工限定支撑层。

~~~sh
python compare_slabs.py --first run-01/metrics.json --method texture --out round-two
python check_views.py --kind background --reports run-01/metrics.json --out gpu-first
python check_views.py --kind background --reports round-two/metrics.json --out gpu-second
~~~

### 另选实验 · 多件同时移除

只在确认若干物体同处一个连续、无其他障碍的平面时使用。先根据多个可信平面候选复核法向与高度，中心取在承托面上，半径覆盖目标群。将需要一次移除的行掩码分开传入，固定对象、孔槽、标识及其他禁写区另用布尔向量保护。示例数值仅演示接口。

~~~sh
python -m gs_background.group_surface --reviewed-flat-surface \
  --ply model.ply --rows a.npy b.npy c.npy --protect-rows keep.npy \
  --center 0 0 0 --normal 0 0 1 --radius 1 --out group
~~~

程序在同一面上累积目标轮廓，保留目标间空隙、保护区域和原行索引记录。输出 `background.ply`（已包含补片）、`patch.ply`、`delta.npz` 和 `review.json`。可在已确认背景为单一材质时另用 `--uniform`，扩大接触带、抑制方向性异常色并按局部纹理块传色。这可能抹掉真实的细线和凹槽。堆叠件、托盘、不同支撑面或标签有歧义时不适用。该实验不计入逐实例候选率，务必独立检查材质、边界和侧视角。

## 受控实验

1. 在原场景按几何和可见性启发式发现候选面。不使用固定的 Z 轴朝向或固定毫米采样间距。候选来自高斯中心及不透明度，可能是地面、墙面或设备面，不能推断其物理用途。
2. 记录局部表面坐标和尺度，在中心移除指定半径内的表面高斯，保护一个跨边界圆盘，在外圈的一段施加颜色偏移和暗化。原始模型仅用于构造干预、选择有观测的区域和离线评分。修补器只读取剩余行、局部框架、保护范围，不接收删去的高斯和污染标签。保留边缘高斯的自然投影重叠。
3. 用稳健重加权最小二乘从可见环带估计平面。按方位覆盖、平面离散程度和有效邻域密度拒绝不可靠候选。比较直接移除、网格最近邻、平面上的整块供体迁移和增加外观修正后的迁移。
4. 在同层候选中搜索平移后的纹理块，比较边界外观、方向、覆盖与密度，搬移整组高斯并修正高度和低频颜色。对旧影实验，先根据外部参考的颜色中位数、偏差和相邻点残差方向标记一致的异常区，只更新被选中行的 SH 基色。该阶段没有物体语义和真实光照信息，可能误改图案，应以干净区域误改量配合评估。
5. 用 0°、−35°、35° 三个正交方向渲染局部层，投影高斯协方差并按深度合成 SH 颜色、Alpha 和预期深度。各方法共享 112×112 视区及背景色。该 CPU 渲染只作局部诊断，不等同宿主透视或完整场景的渲染结果。

候选发现默认用 `--proposal local`。全景尺度估出的支撑层偏移可能大于待挖洞半径。算法按第 72、160、280、380 近邻选择候选半径，用半径 1.3–3.4 倍的外环点做局部 RANSAC 与迭代重加权拟合，只沿初始法线重定中心，并检查近表面点比例。投影到粗平面时，最终被挖去的高斯中心距离不超过 `sqrt(1 + 0.2²)` 倍半径，不参与此次重估。保留初版 `--proposal global` 作重现对照。两者的留出区域可能不同，只能比较候选可用率，不能将不同区域的 PSNR 差异当作修补器的收益。修补器本身对点数、平面离散度、角度覆盖与保护区的要求均不变。

### 输出

| 文件 | 含义 |
|---|---|
| metrics.json | 原始 PLY 指纹、候选拒绝原因、每个表面坐标系、各方法原始指标及耗时 |
| case_NN/comparison.png | 行为三个角度，列为原始层、留出后、最近邻、整块迁移、颜色修正加迁移 |
| case_NN/*slab.ply | 此局部表面的参考、缺损和补后高斯，不混入整场其他层 |
| case_NN/patch.ply | 最终新增补片，可独立回读 |
| case_NN/provenance.npz | 原始输入中留出行、剩余行、注入色偏行、实际改色行和供体行的零基索引 |

- `hole_psnr_db` 和 `hole_alpha_mae` 只看投影回局部坐标半径 0.9 以内的核心。PSNR 在归一化合成 RGB 上计算，最大 120 dB。原始场景本身稀疏时应同时查看覆盖与多视角图像。
- `hole_depth_mae_r` 是双方 Alpha 均至少 0.5 的核心像素深度差，单位为洞半径，缺少像素时为空。另报有效像素数，不能独立用此指标比较大面积漏空的基线。
- `rim_rgb_mae` 评价半径 1–1.55 的外圈，`outside_rgb_mae` 评价更外围的外观变化。保护与冻结断言约束高斯中心及未授权的原属性，椭球投影仍可能触及邻域。
- `mean_probes` 是成功样例 × 三视角的等权平均，深度忽略空值。这些视角不能算作独立场景。请同时读 requested、measured、rejections。案例只验证在已训练表面上隐藏中心后能恢复多少，不构成真实移除后观测或对新场景的泛化证据。
- `edit_seconds` 分开计量局部修补，`wall_seconds` 包括载入、候选选择、各方法、诊断渲染及输出，二者都不代表交互工作台的显示延迟。

## 对确认的实际缺口运行

~~~sh
python -m gs_background repair --ply model.ply --rows rows.npy \
  --center 0 0 0 --normal 0 0 1 --radius 0.15 \
  --protect 0.75 0.1 0.2 --out patch-01
~~~

参数示例只说明格式。用场景坐标指定缺口中心、表面法线和半径。中心应在支撑面上，不能直接用物体三维框中心。建议先确认该范围确实应有连续表面。实例索引为零基的一维整数 NPY 或与底模等长的布尔 NPY。对已移除实例的 PLY 可省略 `--rows`。在同一局部表面、同材质且没有真实孔槽时使用。

`--protect U V R` 可重复，按洞半径归一化。U 轴是与法线绝对点积最小的世界基轴叉乘单位法线再归一化，V 轴为单位法线叉乘 U 轴。保护区限制新增中心和改色，显式移除行需事先在实例标注中排除。默认不改剩余行的颜色。人工复核外圈污染后可选 `--clean-rim`。仅迁移最近邻时使用 `--mode nearest`。

输出包括背景 `background.ply`、新增点 `patch.ply`、增量索引与原始改色行 `edits.npz` 和诊断 `metrics.json`。背景文件已含补片，切勿再叠加一次。剩余行按原顺序保存，原始身份通过索引映射追溯。原文件和对象局部资产不变。若承托面可移动，应由集成端转换到其局部坐标。

本阶段仍需验证多表面分离、显式实例遮挡、相机证据、反射、受控材质分区和局部优化。没有可信承托面时应保留缺口交由人工判断。

## 从实例索引提出承托面候选

~~~sh
python contact_candidate.py --ply model.ply --rows rows.npy
python contact_candidate.py --ply model.ply --rows rows.npy --support surface.npy
~~~

`--support` 接收可选的承托面行号。此程序在目标附近搜索单侧支撑，估计接触带的圆形范围。返回的 `center`、`normal`、`radius` 供上面的 repair 命令使用。仅当 `enough_sectors` 为真，且人工检查几何、开口及遮挡后才建议尝试。该标记只表示外围 12 个扇区中有至少 10 个具备初步覆盖。修补时仍会检查表面可靠性。模型包含多个断层时可能全部拒绝，保留拒绝原因有助于定位输入问题。

## 可逆的原位残留诊断

~~~sh
python contact_candidate.py --ply model.ply --rows rows.npy > frame.json
python residual_candidates.py --ply model.ply --rows rows.npy --frame frame.json --protect-rows keep.npy --out review
~~~

先确认候选面位置、尺度及法向。法向朝向待移除实例。`keep.npy` 标识要保护的其他实例和环境行，必须与目标行互斥。默认只建议隐藏贴近目标、离开支撑面且沿法线两个标准差范围仍在其上方的高斯。该筛选可能漏掉物体内部未覆盖的高斯。

仅在确认**孤立、近凸的实心物体**及周围保护范围后，可在第二条命令另选新输出目录，并显式加 `--solid-envelope`。它在多个方向用稳健投影区间约束原对象内部，提出额外排除行号。不要用在开口容器、网篓、堆叠件或其他物体穿过的空间中。该模式强制要求保护掩码，但不会自动判断掩码是否完整。

两种策略均只输出 `extra.npy`（候选增量）、`proposed.npy`（与原有行的并集）及 `review.json`，不会修改原资产。复核后才将所选行用作独立 repair 任务的 `--rows`。保护行约束排除建议，修补阶段保护真实孔槽仍需指定 `--protect`。优先对比目标移除前、直接移除、补片和额外清残四种结果，特别检查侧面与接触带。不要根据单个视角的亮度阈值宣称背景已经恢复。

## 可选的 GPU 透视检查

在已配置 PyTorch、CUDA、gsplat 和 plyfile 的独立环境中，指定一张空闲卡执行。CPU 算法本身无需这些包。

~~~sh
python check_views.py --kind background --reports run-01/metrics.json --out check-01
~~~

读取每个缺口的参考、破损和修补 PLY，以完整 SH、透视投影渲染正向及正负 35°。每张图从左至右为完整重建参考、破损输入和候选。评价范围为参考与破损输入任一 RGB 或 Alpha 通道相差超过 0.04 的像素，少于 16 个变化像素的视角不计局部误差。另记可见区误差和改动外溢。参考来自原有模型，不能替代独立拍摄的空台真值。数值和 CPU 正交探针的计算范围不同。
