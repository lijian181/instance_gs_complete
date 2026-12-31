# 实例缺面补全 · B 线

[研究线 A · 背景修补](https://github.com/lijian181/instance_gs_complete/tree/research/background-repair)

## 第二轮 · 面向原视角保护的外观迁移

**第二轮命令行默认使用 `--mode structured`。** 调用 Python 函数时请显式传入 `mode="structured"`，早期函数调用保留原默认值。算法只处理用户确认的局部缺面，不会自行识别整件物体的缺失面。适用对象应当有足够的相邻可见面，建议先对齐物体局部坐标轴。以下为独立实验选项，产品交互仍可沿用自动修补和手动修补。

### 在已有残缺实例上使用

输入是单份已经分离好的高斯 PLY 与**独立指定的缺面区域**。先检查分割中是否混入多个工件，再借助原相机、几何结构或人工指示确定一个实际应有材质的缺面。不要把正常开口、薄壁或两个工件间的空隙当作待封闭的洞。

例如，在与实例相同的坐标系和单位下建立 `roi.json`。下列数值仅展示格式。方向 `x+` 表示只在 `x > gate` 的一侧提议，`lo` 和 `hi` 为另外两轴按 x、y、z 的自然顺序排列的范围，故此例为 y 和 z。负向如 `x-` 代表小于 gate 的一侧。保护盒坐标顺序为 x、y、z 最小值及 x、y、z 最大值。保护仅限制新增中心，椭球尾部仍可能越界。

~~~json
{
  "side": "x+",
  "gate": 0,
  "lo": [-0.1, -0.1],
  "hi": [0.1, 0.1],
  "protected": [[0, 0.08, -0.1, 0.25, 0.10, 0.1]]
}
~~~

~~~sh
python -m object_completion.appearance --mode structured --input partial.ply --region-json roi.json --out candidate
~~~

也可用 `--side x+ --gate 0 --uv -.1 -.1 .1 .1` 替换 `--region-json roi.json`。用 `--protect` 追加保护盒。可将同一输入上生成的 `candidate.json` 用作区域文件，程序会核对其中的 `observed_hash`。批量试验和单实例命令调用相同补全函数。已传入的缺面必须由外部确认，尤其在复杂反光和不完整观测下，需要检查候选的旋转表现。不要直接将生成面作为碰撞几何。

### 复现受控裁切试验

第二轮保留首轮的 `benchmark`、`repair`、`report` 和 `check_views.py`。先锁定同一份裁切输入，再跑新方法。可用 `--no-render` 跳过首轮 CPU 正交诊断，后续使用同一套透视相机比较。每个方法使用独立、尚不存在的结果目录。

~~~sh
python -m object_completion benchmark inputs/item.ply --guard --no-render --out first/item
python -m object_completion.appearance --source first --out second --mode hybrid
python -m object_completion.appearance --source first --out color --mode harmonize
python -m object_completion.appearance --source first --out balanced --mode balanced
python -m object_completion.appearance --source first --out lines --mode directional
python -m object_completion.appearance --source first --out structured --mode structured
python -m object_completion.score_second --source first --out structured --inputs inputs --save analysis.json
python compare_views.py --first first --second structured --inputs inputs --out paired
python check_views.py --kind object --inputs inputs --reports first/*/summary.json --use-guard --out check-first
python check_views.py --kind object --inputs inputs --reports structured/*/summary.json --out check-second
~~~

在安装 Torch、gsplat 和 plyfile 的环境中选择一张空闲 CUDA 卡运行 `compare_views.py`。该命令逐项核对首轮输入指纹和保留行，以同一裁切前参考和掩码评估两轮预测，首轮取带反面保护的 guarded 结果。四列依次为原参考、裁切输入、首轮、第二轮。输出中的 `active_first` 只统计第一轮已有候选的方向，`initial_abstentions` 单列其余有效方向。前侧取 0° 和 ±35°，背面取 180°，`spill_mae` 检查规定改动区以外的颜色漂移。局部误差与外溢需要同时看。

**几何和外观处理。** 在用户指定的物体局部方向上建立切向坐标，沿缺口外环均匀选取代表高斯。利用可见边缘的局部深度中位数与鲁棒距离权重，估计每个候选位置的深度、色调和不确定性。邻域高阶 SH 先限幅再融合，衰减原供体的方向性光照残留，不改保留行。

- `harmonize` 沿用首轮择优候选的中心、尺度和旋转，结合对侧投影支持、局部高度一致性及边缘匹配得分调整新增点透明度，迁移局部基础色和高阶 SH。无可用外环时沿用首轮候选。
- `hybrid` 在外环和对侧均有支持时，另尝试用切向规则采样和鲁棒高度场恢复缺面。低置信区域减小不透明度，证据不足回退到 `harmonize`。对侧有点只表示投影有支撑，不足以证明缺口应封闭。严禁用猜测的表面自动更改碰撞体。
- `balanced` 在 `hybrid` 的规则采样之外，按切向距离挑选尚未覆盖的原供体，调整其基色、高阶 SH 与不透明度后加入补片。用于检验不规则轮廓的覆盖与外观取舍。仍须检查高斯尾部和反面对已知区域的影响。
- `directional` 以 `balanced` 为基础，从残缺面的四条外围窄带按深度和透明度合成颜色。由对边共同可见范围、带通亮度的相关性和相对偏移，估计跨越缺口的近似直线纹理。支持充分时加密切向采样，沿估计方向插值并限制高阶 SH 漂移。诊断保存在 `structure` 字段，`axis` 是两个局部切向之一，`shift` 按 96 个采样段计，`transfer_fraction` 只表示发生转移的规则采样比例。弱对比、遮挡或无稳定对应时沿用 `balanced`。这类线性外推不适用于恢复文字、复杂标志或从未见过的图案。

- `structured` 在可见外环判断镜像最匹配时，保留镜像候选的中心、尺度和方向。结合外环基础色、局部高度一致度与反射后的 SH 细节来校色。对边亮暗变化同向时有限增强纹理对比，降低平滑带来的灰斑。其他供体使用 `directional` 的几何与对边增强。残缺实例无法证明其正背面自带相同的图案，镜像选择和补面结果仍需复核。

**输入隔离。** 批量模式读取首轮的缺损 PLY、ROI、保护区和最小透明度。首轮汇总中的原模型指纹、方向、裁切尺寸、评估分辨率及样本不足标识仅用于核验与对齐。补全函数不接收完整模型、测试截图、留出行、渲染器评估分数或原候选的指标。仍然纳入首轮拒绝的有效裁切。新目录中的 `partial.ply` 为相同输入，`completed.ply` 已含补片，`candidate.json` 记录方法、行数、核心秒数、回读结果和输入指纹。

**评价边界。** 单独运行 `score_second` 才读取完整实例与留出行号。它核对原始指纹和每行保留数据，统计相同区域、容差和样本上的新增行数与几何分数。第二轮的汇总文件供 `check_views.py` 和 `score_second` 使用，不与首轮 CPU `report` 混合。除共同比较的全部有效方向，还应分列首轮已补、首轮拒绝后新增候选和样本不足。几何恢复、颜色恢复和原有表面遮挡需分别解读。

研究已分离的刚性物体在平移、翻转或旋转时暴露的缺面。输入是一个实例的标准二进制 3DGS PLY，也可从同一文件按行号提取实例。工具只在独立输出目录写候选。它不会修改训练器、场景文件、枢轴、碰撞体或背景。

## 能回答的问题

对于有局部对称或重复结构、且缺口边缘仍有观测的实例，比较三个版本。

1. **partial** 直接保留残缺实例。
2. **mirror** 根据可见点在指定坐标轴上的稳健范围估计对称面，复制另一侧的高斯。反射更新椭球旋转、法线和实球谐系数。
3. **selected** 在镜像和四个同面平移候选中选择。候选评分只使用保留区域的边缘双向近邻距离和颜色差。用可见边缘估计有限的深度偏移与基础色偏移。没有足够支持时返回原始可见部分，并将状态标为 `abstained`。

可选 **guarded** 只衰减新增高斯对半透明反面的影响。使用 `--guard` 后同时保留 selected 和 guarded 结果，便于检查质量取舍。

建议对齐物体主轴后使用。输入坐标和单位原样保留。若原始成员来自世界坐标，输出也在世界坐标中，交给宿主前需要与原实例使用同一个刚体变换。只提供几何候选，不修改物理参数。

## 运行

建议 Python 3.10 或更新版本。安装依赖后仅需 CPU。服务器上可限制数学库线程，避免与其他服务争用。每次运行使用新的输出目录。

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m object_completion benchmark instance.ply --out runs/first
python -m object_completion benchmark instance.ply --guard --out guarded_runs/first
python -m object_completion.report guarded_runs/*/summary.json --brief
python -m object_completion benchmark instance.ply --sides x+ x- --fraction 0.30 --shift 0.08 -0.05 --out runs/offset
```

输入单一 vertex 元素，字段为 float32，支持二进制大小端。至少需要 x/y/z、f_dc_0 至 2、opacity、scale_0 至 2、rot_0 至 3，可带完整法线和 f_rest 系列。采用常用的 log 尺度、logit 透明度及 wxyz 四元数。高阶 SH 采用 3DGS 通道优先的实 SH 排列。若提供 `--indices members.npy`，可使用不重复的零基整数行号或等长布尔掩码，另支持纯整数 txt、CSV。行号以本次读入的实例顺序为准。

### 在真实缺口生成候选

```bash
python -m object_completion repair instance.ply --side x+ --gate 0.0 --uv -0.05 -0.04 0.05 0.04 --out runs/proposal
```

示例坐标仅说明语法。应选定已确认的缺口范围，并根据模型单位设置参数。方向 `x+` 表示 x 大于 gate，`x-` 表示 x 小于 gate。UV 轴是按 x、y、z 的原有顺序去掉指定轴后剩下的两轴。UV 参数顺序为 u 最小值、v 最小值、u 最大值、v 最大值。可重复传入 `--protect X0 Y0 Z0 X1 Y1 Z1` 排除空间盒内的新增中心。它不会裁剪椭球尾部。真实孔、通槽、开口和内腔需另作可见性检查。算法不会自动确认哪一处为空洞。

输出包含下列文件。

- `completed.ply` 保留原高斯参数和行序，新高斯追加到尾部。写出后回读比较各行数值的字节。
- `patch.ply` 只有新增高斯。没有候选时不生成这个文件。
- `donor_indices.npy` 每个新增高斯对应的保留实例行号。
- `candidate.json` 包含可见部分数值指纹、范围、候选评分、选取方法、位移、色偏和核心计算毫秒数。评分是启发式距离，不能解读为校准概率。

### B1 反面外观保护

`repair` 和 `benchmark` 都支持 `--guard`。B1 独立从保留点中渲染反侧半空间的 160 像素正交 Alpha 图，不读取留出行，也不使用评估图像或评估相机范围。令反侧累积不透明度为 A，沿当前射线从后方透出的颜色受透射率 1−A 限制。按已观测支持 A 加权后得到启发式风险 `4A(1−A)`。它在半透明边缘最大，在没有支持或完全遮挡时最低。

在每颗新增高斯的三个主方向上各取 ±√3 倍标准差的采样点，平均投影风险 r。把新增不透明度乘以 `1−0.75r`，再转回 logit。原始行仍冻结。位置、形状和颜色均与 B0 相同，因此几何指标也与 B0 相同。这个强度是预设启发值。该保护可能牺牲补面覆盖率，不能预设为改善。检查裁切侧与反面的成对结果后再选择。

附加产物为 `guarded.ply`、有候选时的 `guarded_patch.ply` 和 `guard_factors.npy`。图像比较在 selected 和 reference 之间新增 guarded 列。报告中的 guarded_vs_selected 数值按 B0 误差减 B1 误差，正数为改善。计时字段 `median_guarded_ms` 包含 B0 和保护计算，`mean_extra_ms_when_applied` 只统计非拒绝案例的额外计算。B0 和 B1 仅比较同一输入、同一试验内的两个结果。拒绝案例在两个版本中都保留原画面。

### 留出实验和指标

`benchmark` 默认对 x、y、z 正负六个方向分别从同一个输入生成独立试验。用原始高斯中心的稳健范围定义裁切，默认切向边长为范围的 38%。裁切参数只说明允许生成的区间。补全器只看到保留高斯、方向与预先定义的三维编辑区域，镜像轴和参数从保留高斯重估。被移除的高斯只用于事后打分。默认忽略透明度低于 0.05 的供体，不影响保留行。可使用 `--no-render` 跳过图像诊断。

每个有效方向保存 `partial.ply`、实例行号映射、可用的镜像基线、补全结果、`scores.json` 和可选的 `comparison.png`。比较图上排从裁切侧观察，下排从对侧观察。各列依次为残缺实例、镜像、选中候选、裁切前参考。总表见 `summary.json`。点数不足的试验单列。候选拒绝按未补全计入汇总。

对多份同分辨率、同裁切参数的独立实例，可运行 `python -m object_completion.report runs/*/summary.json`。同一份输入被重复列入时程序拒绝聚合。加 `--brief` 可省略按观察方向分列的数据。每个有效裁切等权，未渲染或没有有效像素的案例从对应图像指标排除，表中 n 为每项有效计数。胜负按未舍入值比较，差异不超过 1e-9 记为平局。`reverse_rgb_mae_vs_partial.worse` 反映对侧原观测区产生额外误差的次数，应结合误差绝对值和图像判断。它与 `known_rows_unchanged` 的参数保护是独立检查。

- `held_to_reconstruction_mean_spacing` 和 `p95` 衡量留出中心到保留加补片点集的最近距离，除以可见供体中位最近邻间距 s。该单向指标只反映覆盖，增加错误点也可能使它变好。
- `patch_f1_2s` 衡量新增中心和留出中心在 2s 容差下的精确率与召回率调和平均。无候选时 F1 记零。双向平均欧氏距离 `patch_chamfer_l1_spacing` 无候选时为空。
- `cut_rgb_mae` 使用原始视图与直接裁切视图中预乘 RGB 或 Alpha 变化超过 1/255 的像素，越低越好。这个量衡量被遮蔽区域的恢复效果。
- `reverse_rgb_mae` 检查对侧已观测像素是否受到意外遮挡，越低越好。只保留裁切前后变化不超过 1/255 且参考 Alpha 大于 0.1 的像素。已知高斯参数不变仍可能有视觉漂移。
- 计时只覆盖候选生成，不含 PLY 读写、绘图、试验计分、预处理和宿主加载。每个有效方向等权汇总，同一物体的六个方向不代表六个独立实例。

## 解释边界

这是在已训练模型上做的**几何裁切恢复实验**。裁切前实例自身可能存在缺损，保留高斯在原训练阶段也可能已包含后来被切除侧面的信息。因此模型内部留出不能代替从采集开始就隔离的背面盲测。真正的留出视角试验须在训练之前划分原始照片，保持参考照片不进入训练和补全。

图像诊断使用 CPU 正交投影、投影椭圆和零阶球谐，未覆盖透视及完整视角相关外观。正式验收还要使用生产渲染器、留出相机和独立几何参考。未经复核请勿将结果用于夹持尺寸、碰撞或质量判断。对于无对侧证据的整面缺失、局部非对称标识、薄壁镂空或强反射件，优先利用对应 CAD、同型号互补观测或人工指定参考。

## 可选的 GPU 透视检查

需要另配 PyTorch、CUDA、gsplat 和 plyfile。指定一张空闲卡，将每个独立实例 PLY 的文件名与对应的结果子目录同名。下面以一个实例为例。

~~~sh
python -m object_completion benchmark inputs/item.ply --guard --out runs/item
python check_views.py --kind object --inputs inputs --reports runs/item/summary.json --out check-base
python check_views.py --kind object --inputs inputs --reports runs/item/summary.json --use-guard --out check-guard
~~~

检查程序先对照输入高斯行的指纹，然后读取各方向的实际 PLY，再用完整 SH 透视渲染。每张图从左到右为裁切前参考、残缺实例和候选，从上到下为裁切面、负 35°、正 35°、反面。正面三视角和反面分开统计，每视角等权。改动范围用参考与残缺输入的最大通道差超过 0.04 的像素定义，包含 Alpha。少于 16 个变化像素时仅跳过相应的局部差异指标。反面保护可结合 `visible_mae`（参考 Alpha ≥ 0.5）和 `spill_mae`（改动范围外候选相对残缺输入的变化）判断，避免将高斯行不变误认为渲染不变。
