# iPhone 连接（WebDriverAgent）

iPhone 没有 ADB，所以改用苹果的 XCUITest 测试框架：在手机上运行 Appium 的 **WebDriverAgent（WDA）**，再通过 HTTP 来完成点击、拖动、打开 App 和截图，并通过 MJPEG 视频流实时看屏幕。KataCR 用的还是同一个接口：

```bash
export KATACR_VIDEO=wda KATACR_CONTROL=none      # 安全默认：读取画面，但不触屏
# 改走 Wi-Fi（以后在 Windows/WSL 上用）：
export KATACR_WDA_URL=http://<手机IP>:8100 KATACR_VIDEO=wda:http://<手机IP>:9100
```

只有在人工确认已进入 Training Camp 后，才在启动控制进程前显式打开真实点击：

```bash
export KATACR_CONTROL=wda KATACR_ENABLE_LIVE_TAPS=YES
```

`KATACR_TAP_MODE=dry` 会覆盖 `wda` 并保持无操作；未设置 `KATACR_ENABLE_LIVE_TAPS=YES` 时，直接调用 WDA 点击或拖动也会被拒绝。

- **视频**：MJPEG 默认 30 fps，按 50% 缩放。iPhone 15 是 1179×2556，缩放后约 590×1278，比例 2.168，正好落在 KataCR 支持的 **2.16** 档（原数据集的 592×1280）。
- **点击**：WDA 用的是"点"（points）坐标，相对坐标会自动换算成点。代码里已经关闭了 XCTest 的"等待界面空闲"，否则游戏画面一直在动，每次点击都要卡好几秒。

## 第一次使用

1. 从 App Store 安装 **Xcode**，打开一次。然后在 Xcode > Settings > Accounts 里，点 "+" 登录你的 Apple ID（免费账号就够了）。
2. 用数据线把 iPhone 连到 Mac，解锁手机，弹出"信任此电脑"时点信任。
3. 运行：`bash setup_wda.sh`
4. 运行：`bash run_ios_test.sh`

第一次跑时，手机上通常还要做两件事，做完重新运行 `run_ios_test.sh`：

- 设置 > 隐私与安全性 > **开发者模式** → 打开（手机会重启）
- 设置 > 通用 > **VPN 与设备管理** → 选你的 Apple ID → 信任

免费 Apple ID 签名的 WDA 只能用 **7 天**，过期后重新运行 `run_ios_test.sh` 就会重新签名。

## run_ios_test.sh 会做什么

1. 编译 WDA，安装到手机上并启动；同时用 pymobiledevice3 把 8100 和 9100 端口经 USB 转发到 Mac。
2. 运行 `ios_check.py`：打开 Clash Royale，截一张图，再测 10 秒视频流（帧率、分辨率、比例）。结果写到 `test_out/`。
3. 启动 `bridge.py`：在 `~/Downloads/katacr_bridge/cmd/` 等待命令文件，执行截图等操作，结果写到 `out/`。点击和拖动只有在启动脚本前设置了 `KATACR_ENABLE_LIVE_TAPS=YES` 才会执行；打开 App 也只限 Clash Royale。每条命令都会显示在终端里，按 Ctrl+C 全部停止。

## 注意

- 用自动化工具操作 Clash Royale 违反 Supercell 的服务条款，正式账号有被封的风险。测试时请尽量用小号，或者只在训练营（Training Camp）里操作。
- 以后要从 Windows/WSL 控制手机：每次启动 WDA 仍然需要一台 Mac（或者 Windows 上的 go-ios/tidevice，但需要自己配置签名）。WDA 启动后，WSL 里只要能通过 Wi-Fi 访问上面那两个端口就行，不再依赖 Mac 上的任何东西。

## 策略 shadow（只建议，绝不点击）

`training_camp_shadow.py` 是独立的只读验证入口。它会强制
`KATACR_CONTROL=none` 和 `KATACR_TAP_MODE=dry`，清除所有 live-tap
开关；源码中没有 WDA session、启动 App、Home、点击或拖动调用。

单帧 smoke（默认会明确记录为 warming，不伪造建议）：

```bash
~/venvs/katacr-mac/bin/python ios/training_camp_shadow.py \
  --image /path/to/full_screen.png
```

重复静态帧来测试完整的感知、历史和策略前向：

```bash
~/venvs/katacr-mac/bin/python ios/training_camp_shadow.py \
  --image /path/to/full_screen.png --repeat 4
```

WDA 与 9100 端口转发已经由其他进程启动时，可有限读取实时帧：

```bash
~/venvs/katacr-mac/bin/python ios/training_camp_shadow.py \
  --wda --max-frames 20 --wda-mjpeg http://127.0.0.1:9100
```

实时模式只对 MJPEG 地址发 HTTP GET，不访问 8100 控制端口。每次运行在
`ios/test_out/training_camp_shadow_*` 写 `steps.jsonl`、`summary.json` 和首/末
证据截图。默认读取 `/Users/leyanwang/tools/KataCR`，CPU-portable checkpoints
读取 `~/tools/KataCR-mac-checkpoints`，PaddleOCR 模型读取
`~/tools/KataCR-paddleocr/paddleocr`；都可用 CLI 参数覆盖，且不会修改目标
KataCR checkout。

## 连续出牌修复（普通 2.6 卡组）

`training_camp_live.py` 已接入两个默认启用的输入修复：

- **Next 卡序记忆**：只从原来的严格五卡识别学习 Next；只有两段点击后、两张独立画面证明精确手牌轮换，才更新八卡队列。已知 Next 缩略图模糊时，可用已验证卡序和独立清晰的四张手牌恢复；未知位置保持未知，不降低识别门槛。卡序矛盾、人工换牌、未确认出牌或新局不会沿用旧状态。
- **场外单位过滤**：非塔单位的浮点中心必须在 `[0,18) × [0,32)` 内，再交给模型量化。场外假单位不再被截到有效格子；原始检测与排除原因仍保留。四种永久塔 body 保留，塔坐标非有限或畸形时整帧拒绝。

长历史加速是独立开关 `--policy-frame-cache`。它缓存未变化帧的 CNN/局部编码，仍对完整原始 50 帧重算全局注意力；不改权重、精度、历史长度或模型动作。开局前用保存游戏图的实际输入对照原模型四个输出头，数值/argmax 不一致就不启用；运行异常回退原完整前向。若同时开启 `--policy-prefix-buckets`，已验证的完整窗口缓存优先。

下一次获准训练营实测时，在原命令加 `--policy-frame-cache --fast-hand-confirmation` 即可；画面年龄默认仍是 1 秒，没有为加速放宽安全限制。检查 `summary.json` 的 `model_prewarm.policy_frame_cache_prewarm.ready`，以及候选的 `policy_frame_cache`、决策的 `policy_unit_filter`、出牌结果的 `verified_deck_cycle`。本次只做代码和离线验证，不自动开战。

这些修复解决卡片输入、空间输入和重复计算，不代表旧模型已经会有效防守。现代单位误分类、实际采样节奏与训练 5 FPS 的差异、以及当前对手的策略泛化仍需分别评估。完整结果见 `test_out/REPORT.md`。

## 2026-11-07 计时与出牌确认误停修复（仅离线验证）

两类"打几张就停"的根因都在安全检查的写法上，而不是检查本身多余；修复后检查仍然失败即停，只是不再误判。全部改动未连接手机，原文件备份在 `test_out/timing_fix_20261107/original_sources/`（含 SHA256）。

默认生效：

- **计时连续性按截帧时间比对**：计时增量必须与两帧的截帧时间差相符（误差 ≤ 2 秒，`MAX_TIMER_CLOCK_DRIFT_SECONDS`），倒退、冻结一律拒绝。原来固定的 0–12 秒在 2026-10-15 友谊战里把真实的 97→111（中间连续 9 帧过旧被跳过，实际过了 13.7 秒）判为不连续而停机；同时它会放过 1 秒内 +12 的 OCR 误读。两次点击之间那一帧不读计时，就不再借用决策帧的计时（`timer=None` 只跳过计时比较，其余画面检查照做）。
- **出牌证据帧不再因"处理慢"作废**：`BattleContinuityGuard.validate_evidence` 用于出牌后的确认帧和只观察的历史帧，只免去 1 秒帧龄预算，帧序、比例、计时、战斗锚点、结算画面照查；决定出牌的帧仍用 `validate`，帧龄 1 秒不变。快速确认窗口按第二次点击后的截帧时间计，从 2.5 秒改为 4.0 秒（换牌动画本身约 2 秒）；仍要求两帧独立、一致、精确轮换。用该局原始录像重放：作者原代码在新牌比估计晚出现 0.8–1.0 秒时，复现了实战的"快确认超时 → 6 帧全部过旧 → 判未确认停机"，修复后 12 种时序全部确认成功（`replay_placement_confirmation.py`，结果在 `test_out/timing_fix_20261107/replay_force9_action002/`）。
- **只有火球可以打对面半场**：`ENEMY_HALF_TARGET_CARDS = {"fireball"}`。滚木（当前版本只能下在自己半场）、部队和建筑仍要求 y ≥ 17；豁免绑定在识别出的卡上，执行前还会复核该槽确实是火球。
- 跳过的过旧帧现在也记录 `game_time`、`captured_at`、`timer_source`；每帧记录 `perception_stages_ms`（计时 OCR / 两个 YOLO / 手牌 / 圣水）和 `host_load_1m`，用来定位实战感知比离线慢约 2.4 倍的原因。

默认关闭的新开关：

- `--history-include-stale-frames`：已完成感知但太旧、不能用来出牌的帧，作为纯观察写入策略历史（不给建议、不点击），历史密度约翻倍。作者原循环本来就把每个样本写进历史。
- `--timer-ocr-schedule`：截帧时钟能唯一确定计时时跳过计时 OCR，否则（接近跳秒、超过 2 秒未读、出现矛盾）照常 OCR；守卫只比较真实 OCR 读数。在 6 段原始录像上用作者 OCR 逐帧做真值（`build_timer_truth.py` → `eval_timer_schedule.py`）：按 0.3 / 0.4 秒间隔取帧时，战斗帧中 44% / 34% 免去计时 OCR，0 次预测错误（预测共 427 / 233 次）；约省 40–50 ms/帧。误差从更激进的参数（抖动 0.10、余量 0）才开始出现，默认值（0.15 / 0.10）留有两档余量。另有 10 / 6 帧是 OCR 读不出、但时钟给出了数值——作者原 builder 在 OCR 失败时本来就沿用上一读数。
- `--max-predicted-delay N`（默认 2，最大 8 = 作者 `eval.py`）。

采样密度离线曲线（`eval_cadence_curve.py`，作者 28 局留出回放、336 个窗口，原模型不训练；"漏出"= 作者 0.4 秒内出牌而模型判断等待）：

| 历史采样 | 上限 ≤2 时漏出 | 上限 ≤8 时漏出 | ≤8 时过早出牌 | 选对卡槽 | 落点误差（格） |
|---|---|---|---|---|---|
| 5 Hz（训练节奏） | 4% | 1% | 30% | 96% | 0.15 |
| 2.5 Hz | 69% | 7% | 34% | 91% | 0.55 |
| 1.67 Hz | 80% | 22% | 46% | 74% | 1.61 |
| 1.0 Hz | 84% | 38% | 43% | 61% | 3.29 |
| 0.62 Hz | 84% | 48% | 39% | 54% | 4.76 |

结论：约 2.5 Hz 的历史加作者的 ≤8 上限，原模型的反应基本回到训练节奏水平；低于约 1.7 Hz 时，任何上限都救不回选牌和落点。实战此前只有 0.4–0.7 Hz。离线单进程感知约 0.35–0.38 秒/帧，实战约 0.9 秒/帧，差距原因需在下次获准实测时用上面的逐阶段计时确认。

尝试过但撤回：在同一进程里让计时/圣水 OCR 与 YOLO 并行。40 帧录像输出逐字段一致，但每帧时间没有变化（349 ms 对 349 ms），代码已移到 `test_out/timing_fix_20261107/rejected_parallel_ocr/`。

经用户决定放宽：`MAX_TIMER` 165 → 300（作者 OCR 的常规 180 秒 + 加时 120 秒），`--max-seconds` 上限 240 → 360（`MAX_RUN_SECONDS`）；`--max-actions` 上限仍为 50。

## 离线策略研究与真实 JSON

工作区上级的 5 份 replay JSON 当前共 173 场，已有胜率预测项目使用，但原 KataCR 出牌 checkpoint 没有用它们微调。`research_reactive_policy.py` 现将 129 场开发集用于卡组覆盖、出牌关联与历史手机日志审计；44 场 `ranked_top_part02.json` 仅做文件/数量清单，不参与关联提取或规则选择。原 JSON 的 SHA-256 保持不变。输出的 `response_associations.jsonl` 明确保留缺失的 hand/elixir/unit_trajectories/success 为 null，不制造逐帧训练数据，也不把“随后出牌”称为“成功反制”。

可离线复验（输出目录必须是新的；不导入或连接 WDA）：

```bash
~/venvs/katacr-mac/bin/python ios/research_reactive_policy.py \
  --data-root .. \
  --runs ios/test_out/training_camp_base_v17_20261011 ios/test_out/training_camp_base_v18_20261011 \
         ios/test_out/training_camp_base_v19_20261011 ios/test_out/training_camp_base_v20_20261011 \
  --output-dir ios/test_out/reactive_policy_research_new
```

`audit_policy_context_shift.py` 用已核对 SHA 的作者完整 replay，对同一当前 state 做真实 50 帧密集/保留动作的稀疏历史、左右镜像与 RTG 对照；不插值、不伪造状态、不训练模型。它不是未见数据的成绩测试，也不能重建某一轮手机输局。

新增 `--author-full-elixir-release` 为**默认关闭**的实验开关：原模型预测 delay > 2 且当前识别圣水恰为 10 时，把执行等待设为 0，复现作者 `eval.py` 的满圣水规则。保留原 `raw_candidate`，另记 `effective_candidate`/规则依据；不换卡、不换坐标、不排队执行旧动作，也不绕过新鲜度、前台 App、训练营、卡序、费用与我方半场检查。该规则只能减少满圣水时的过度等待，不能保证选对反制或落点，本轮未实机启用。

原模型现在另记录完整 delay/slot/x/y 概率供离线分析，**不会**因为看到对手单位就强制同路、降低等待概率阈值或把所有 delay 清零。需要微调的数据缺口与实测证据见报告末尾。

## 作者回放时间采样微调（完全离线）

`finetune_temporal_heads.py` 校验现有迁移包 SHA，只读取选定作者回放，不展开整个包，不安装工具。六个作者 train episode、两个验证 episode 与另一个录制组的两个 test episode 分开；每个 episode 12 个真实锚点，各构建原密集、stride5、stride8 的 50 帧历史，保留期间已发生动作的 successor 状态。所有 delay 标签仍按原 5Hz 时间尺度，不按抽样帧数改写。冻结 CNN/Transformer，实际微调 14,400 个输出层参数 300 步；仅验证集选择步数，测试后不追加调参。原权重不变。

`finetune_temporal_json_cadence.py` 是预先定义的另一组对照：从 129 个开发 JSON 中声明卡组名称兼容的 19 个视角提取 778 个真实出牌间隔，按实际时长估计残余等待分布；用 75% 均衡桶 + 25% JSON 节奏作轻度训练样本加权。它不构造状态、手牌槽、反制成功或落点标签；44 场冻结 JSON 不参与。英雄/觉醒差异仍保留为限制。

复验必须选择新输出目录和新权重目录，避免覆盖证据：

```bash
~/venvs/katacr-mac/bin/python ios/finetune_temporal_heads.py \
  --output-dir ios/test_out/temporal_head_finetune_new \
  --weights-dir ~/tools/KataCR-temporal-adapters/new-author
~/venvs/katacr-mac/bin/python ios/finetune_temporal_json_cadence.py \
  --features ios/test_out/temporal_head_finetune_new/features.json --data-root .. \
  --output-dir ios/test_out/temporal_head_json_new \
  --weights-dir ~/tools/KataCR-temporal-adapters/new-json
```

生成的是 `temporal_heads.npz` 输出层适配权重，**不是完整 checkpoint，也没有接入 live runner**。`verify_temporal_adapters.py` 可将它临时拼回原模型做一次真实输入前向并验证输出/主体权重。所有入口禁止 Python 网络和设备连接。

本轮两个候选均未通过质量验收：最稀疏输入的近期等待减少，但不该急出时的急出明显增加；中等稀疏的落点和选牌退化。保留为失败实验，不能部署或称为学会实时反制。下一轮应扩大作者 episode/录制组，并适配时序编码而非只训练输出层；仍需新最终测试组，不能继续调现有最终测试结果。

### 2026-11-07 训练营实测（经用户授权）

- 新赛季主页的 Battle 按钮带动画活动条和小时倒计时，整块匹配在相邻帧间为 0.936–0.989，导航按设计在主页失败即停（未点击）。主页参考图换为当天 WDA 截图（`test_out/nav_proofs_20261107/home_20261107.png`，菜单按钮位置未变），Battle 区域只比对固定的 "Battle" 字样（12 帧均为 1.000）；在 395 张已存的非主页画面上无一误判为主页。菜单与训练营弹窗的 10 月参考图仍匹配。
- `test_out/training_camp_live_20261107_r2`（`--fast-hand-confirmation --policy-frame-cache --history-include-stale-frames --timer-ocr-schedule`，等待上限默认 2，未开 force9，未同时运行录像器）：自动导航进入训练营，确认 Trainer，连续确认出牌 10 张，全部走快确认（每张约 1.7 秒），无误停，直到比赛结束（Trainer Cheddar II 三冠获胜，游戏时间约 57 秒）。停止原因记为 "battle anchor disappeared"，因为结算画面出现在第 11 张出牌的确认过程中。
- 感知中位数 444 ms（10 月友谊战 902 ms），其中 YOLO 261、计时 OCR 117、圣水 57、手牌 4 ms；没有一帧因过旧被跳过。决策约 1.0 Hz，出牌间隔内约 1.9 Hz；52 秒中有 24 秒处于点击与确认过程。53 个候选中 35 个因预测等待 > 2 被拒，火球从未被提议。

### 2026-11-07 用户示范局离线对比

用户提供的训练营屏幕录像（HDR，210 秒，打到加时）。`extract_demo_sar.py` 把 HDR 按拟合出的 100 nit SDR 白点转换（与实时 MJPEG UI 像素误差 7.6，原 203 nit 为 29），再用作者 SARBuilder 逐 0.2 秒感知；`label_demo_plays.py` 用作者 OCR 读出牌时出现的卡名标签得到人的出牌（39 张，35 张确认手牌位置，落点约 ±1 格）；`compare_demo_policy.py` 以人的出牌为历史动作，在 5/2.5/1.67/1 Hz 下复算原模型。结果见 `test_out/demo_20261107/SUMMARY.json`：即使在训练节奏 5 Hz，原模型在人出牌前 2 秒内选同一张牌的只有 29%，偏好反复下骷髅和冰精灵，几乎从不提议火球、从不打对面半场（人 4 次火球都打对面右塔区）。录像中手牌识别有 67% 帧失败（实时码流几乎全可读），以后的示范建议用只读 MJPEG 录像器录制，画面与实战完全一致。

### 2026-11-07 只读码流录制的挑战赛（11 级）

用户手动打了一局经典/大师挑战（加载页提示全部 11 级，真人对手，进入加时；冰精灵和骷髅在觉醒卡位）。`record_training_stream.py` 只读录制（两段，中间因切出前台缺 23 秒），`recorded_frames.py` 读取录制（每段 monotonic 时钟从约 0 开始，改用 wall_time_start + 偏移拼接）。手牌在战斗帧中 45% 可读，不可读主要是出牌后约 1 秒的空卡位、圣水不足的灰卡、觉醒冰精灵的费用角标置信度低。32 张确认卡位的出牌上，原模型 5 Hz 时出牌前 2 秒内选同一张牌只有 28%（四张手牌随机选为 25%），在用户等待的时刻 75% 想出牌，偏好反复下冰精灵/冰人/骷髅。结果见 `test_out/demo_20261107_rec/SUMMARY.json`。

### 2026-11-07 RoyaleAPI 回放（出牌真值）

用户账号 BBD #UR9QUY0YQ 最近 8 场（7 场 11 级 1v1 Showdown 有屏幕录像，1 场有只读码流录像）的双方出牌，已导出到工作区根目录 `royaleapi_replays_UR9QUY0YQ_20261107.json` / `royaleapi_events_UR9QUY0YQ_20261107.csv`。官方 API 没有落点，数据来自 RoyaleAPI 回放（与 `royaleapi_history_scraper.user.js` 同一接口）。时间 `t_sec = tick/20`，与局内计时一致（±1 秒）；坐标方向每场不同，已换算成本项目网格 `cell_x/cell_y`（己方视角，y=31 为己方国王一侧）：己方在回放高 y 时直接取整，在低 y 时旋转 180°（已用录像核对）。在 mnr.silva 那局，用卡名标签读出的出牌与回放相比：准确率 87%，召回 79%，落点 71% 在 1 格内——之后的训练数据动作改用回放真值。

### 2026-11-07 第一批训练数据（录像 + 回放真值）

`build_replay_dataset.py` 把录像逐帧感知结果（`extract_demo_sar.py`，支持 HDR 屏幕录像和只读码流录像）和 RoyaleAPI 回放合成作者格式的训练回合（`.npy.xz`，作者 `dataset.py` 可直接读取，已用 `build_feature` 验证）：按回放的结束时间和时长切出每场，用局内计时器拟合时钟（p90 误差 ≤ 0.46 秒），把回放里的准确出牌绑定到登记出牌前 0.2 秒那帧，手牌用回放出牌序列按 8 张循环推算（可读手牌只在连续 5 秒不一致时覆盖，因为按住的牌会被误读）。HDR 白点必须逐段录像拟合（今天下午两段是 203 nit，上午那段是 100 nit）。结果在 `test_out/dataset_20261107/`：8 场（6 胜 2 负）、8067 帧、你的 345 次出牌中 334 次绑定、对手 262 次出牌；手牌已知 84–97%。`summarize_replay_dataset.py` 生成 `SUMMARY.json`。未包含：塔血奖励、觉醒状态、算卡特征。

### 2026-11-07 第二次训练营实测（经用户授权）与两处修正

- 设置同 r2，仅把等待上限改为作者的 8（`--max-predicted-delay 8`）。r3：游戏不在前台（停在 iPhone 主屏幕），未点击即停；用 WDA 把 Clash Royale 调回前台。r3b：菜单按钮匹配 0.901 < 0.97，未点击即停。原因是裁剪框顶部包含宝石数字的下沿，宝石数自上午拍参考图以来变了。菜单按钮裁剪改为 y 0.105–0.20，只覆盖固定的按钮本身，阈值不变；226 张已存全分辨率画面中只有 5 张真主页被判为主页。
- r3c（`test_out/training_camp_live_20261107_r3c`）：导航进入训练营，连续确认出牌 9 张（全部快确认），约 50 秒时误停："verified deck cycle contradicted fresh card evidence"。停止那帧（frame 1011）的真实手牌是滚木/火球/火枪手/加农炮、下一张野猪，与卡牌循环完全一致，卡图分类也读对了火枪手。但圣水刚到 4，火球和火枪手正处于"变为可出"的角标动画中，火枪手的 4 被费用分类器读成 1（0.857），费用硬约束把它改成骷髅，于是与循环矛盾。离线可复现，前后帧读数都正确。比赛最终由 Trainer Cheddar II 三冠获胜。
- 修正（`verified_deck_cycle.py`，`training_camp_shadow.py`）：第一次严格读数矛盾不再立即作废循环，而是挂起。挂起期间每一帧都判为不可用、`begin_play` 拒绝出牌，所以不会基于有争议的记忆出牌；只有下一张严格新帧能裁决：一致就解除挂起（记入 `transient_contradictions_cleared`），再次矛盾（任何原因）就按原原因作废并停止。检查本身没有关闭，只是要求第二张新帧确认。
- 验证：
  - 用 r3c 保存的记录重放，原代码在 frame 1011 作废停止，新代码挂起、下一张正确帧解除（下一帧为构造数据，实测在该帧已停止）。
  - `audit_bot_hand_transients.py` 在 10 月机器人自己打的 4 段只读录像上（约 200 秒，1295 张严格帧，7–20 fps）只发现 1 张严格误读，持续 1 帧；按 0.45 秒实测节奏抽样 1544 次，单次矛盾 1 次，连续两次 0 次。结果在 `test_out/bot_hand_transients_20261107/`。
  - 用户自己的挑战赛录像（`audit_cost_badge_transients.py`，`test_out/cost_badge_transients_20261107/`）里的长时间误读来自人按住选中的牌（变灰加白色光泽）和回放推算真值的误差，机器人只在自己出牌待确认期间出现选中牌，而那时循环本来就忽略观察。
  - 原文件备份与 SHA256 在 `test_out/cycle_debounce_20261107/original_sources/`；全部测试 502 个，除已知的 8 个 `test_early_time_multiscale`（只在整体发现模式下因 JAX x64 设置失败）外全部通过。
- r4（`test_out/training_camp_live_20261107_r4`，同样设置加上述两处修正）：开赛前用户授权点了上一局结算的 OK（结果页参考图的 "Winner!" 区域因背后国王塔动画只得 0.964，未改参考图，只用 Trainer 名牌 0.984 和 OK 按钮 1.000 两项核对后点击）。本局从主页自动进入训练营，连续确认出牌 16 张（全部快确认，约 1.1–1.7 秒一张），**无误停，一直跑到结算画面**（`battle_finished: result_overlay`，游戏时间约 87 秒；`status: incomplete` 只表示没达到 `--max-actions 50`）。Trainer Cheddar II 三冠获胜，对面左塔被打到 2162。本局没有出现手牌矛盾，挂起机制未被触发。感知中位数 412 ms；86 次决策中 38 次因预测等待 > 8 未出、23 次圣水不足。

### 2026-11-07 为什么不下火球、不用加农炮拉巨人（离线诊断）

- r4 决策记录：火球在手约 68 秒，86 次决策中被选 0 次；冰人 31 秒后一直在手，未再被选；加农炮只在 74–76 秒被选（多因圣水不足被拒）。不是过滤规则拦住，是模型没选。各局模型几乎总选同一卡位（r3c 46 次中 45 次第 3 格，r2 第 1 格），出牌后补进同一格的新牌接着被出，其他格的牌一直不动。
- `eval_slot_lockin.py`（作者 28 局留出数据）：5 Hz 时模型重复上次卡位 45%（作者本人 40%），1.67 Hz 时 57%，火球比例 11% → 7% → 5%；只改"上一次出的是哪格"不会被跟随（14–18%）；按实战方式去掉出牌后空格帧，结果不变。帧率有影响，但解释不了实战约 90% 的锁格。
- 根因：作者权重（`StARformer_3L_v0.8_golem_ai`，只按 5 Hz 训练）的数据集 `katacr-golem-fixed` 基本只有一个对手卡组：Golem 33%、采集器 48%、野蛮人、电龙、骷髅龙、樵夫、狂暴。训练营对手的巨人 0.1%，电法、气球、黑王子、电击车 0%，暗夜女巫 0.03%。模型没见过这些单位，不知道怎么应对，就退回到重复出同一格的习惯。
- 修复方向：用对手多样的数据（用户的对局加回放真值）按实战帧率重新训练（新权重另存，不覆盖原权重）；短期可在模型前加少量明确战术规则（巨人过桥用加农炮拉、扎堆后排用火球、近战用冰人拉扯、保留圣水）。

### 2026-11-08 重新训练（NCSA H200 切片，进行中）

脚本在 `server_training/`（服务器上为 `~/katacr-reproduction/setup/`）：
- `make_splits.py`：作者 Replay 数据集划分为训练 284 局（fast_hog_2.6 186 + golem_ai 98，32 万帧）、留出 60 局（OYASSU 2023-12-18/22、lan77 全部、golem 2024-05-12），剔除 3 局计时/缺卡异常。
- `compact_dataset.py`：把每帧压成扁平数组（约 4 KB/帧，作者加载方式约 64 KB/帧，32 GB 会话放不下），抽样与作者 `StateActionRewardDataset` 逐样本一致（60 个随机样本核对）；跳过 4 个无位置单位，越界计时（如 -2389，会使时间嵌入越界产生 NaN）按相邻帧补齐（50 处）。
- `train_v2.py`：作者训练循环的包装，支持从已有权重接续（显式还原到当前设备）、按步数切阶段、`--model attr`。
- `memory_guard_v2.py`：会话内存接近上限时停止整个进程组。
- `eval_heldout.py` / `compare_eval.py`：留出对局上的选牌、落点（1 格内）、该出不出、该等抢出、防守子集、对只打建筑单位的子集、换格重复率，按每秒 5 帧与约 1.7 帧两种节奏。
- `unit_attributes.py` / `starformer_attr.py`：155 个单位标签的粗粒度属性（类型、飞行、目标、远近程、溅射、费用、血量档、速度档）和零初始化属性投影模型；装入原权重时输出与原模型完全相同（3 个真实样本，四个输出头差值 0.0），可接续训练。实战加载器 `PolicyRuntime` 已支持该类型，并改为还原到本机设备（服务器 GPU 存的权重在 Mac 上可读），原模型参数经新加载方式逐个一致。

第一次训练 ft1：从原权重（epoch 3）接续，学习率 2e-4 余弦衰减，batch 8 累积到 128，历史随机间隔 1–4 帧，4 阶段 × 6000 步（每段约 61 分钟，GPU 切片约每秒 1.5 步）。原模型在留出对局上的基准（`logs/eval_original.json`）：顶尖玩家对局选牌 39%、落点 1 格内 13%、两者都对 7%（约 1.7 Hz：38% / 12% / 6%，该出不出 38%）；作者人机对局 98% / 98% / 96%（1.7 Hz：85% / 71% / 63%）。

### 2026-11-08 训练营实测 ft5_final（用户授权"开关各一局"）

参数同 r4，另加 `--policy-dir /Users/leyanwang/tools/KataCR-retrained-checkpoints/ft5_final_20261108/policy/ckpt --policy-epoch 1`；第二局再加 `--position-decode window1_legal`。
- 新落点规则关（`test_out/training_camp_live_20261108_ft5_off`）：从主页自动进训练营，打到结算，无误停；21 张出牌全部确认。Trainer Cheddar II 0–3 获胜，但撑到约 140 秒（r4 原模型约 87 秒），对方塔剩 3041 / 2119（r4：2162 / 4424）。模型 68% 的决策选择"等"，最后 8 秒满 10 圣水没出；"己方半场"规则拒绝 27 次。
- 新落点规则开（`test_out/training_camp_live_20261108_ft5_on`）：同样无误停，8 张出牌全部确认，含第一次现场火球；约 57 秒 0–3（对方 33 秒出气球，模型 85% 的决策在等），对方左塔剩约 15x7。规则作用于全部 60 次决策，"己方半场"拒绝为 0。
- 两局结算都用 Trainer 名牌 + OK 按钮两项核对后点 OK（"Winner!"区域 0.963–0.964，原因同 r4），手机回到主页，WDA 已停止。
- 每种条件只有一局，不足以判断规则对输赢的影响；比较表和下一步建议见 `server_training/NIGHT_RESEARCH_20261108.md`。

### 2026-11-08 离线感知基准与两个可选开关（完全离线，未连接手机）

`perception_benchmark.py` 一条命令给出手牌、场上单位、圣水、计时和每阶段耗时（开发/留出划分固定在 `perception_truth.py`；解码帧和逐帧记录放在本机非同步目录 `~/tools/KataCR-perception-cache/20261108/`）：

```bash
~/venvs/katacr-mac/bin/python ios/perception_benchmark.py run --output-dir ios/test_out/perception_20261108 --name BASELINE
```

完整数字见 `test_out/perception_20261108/REPORT.md`。要点：
- 实测日志里的"读成空整帧作废 20/12/31%"全部发生在对局结束、手牌栏消失之后（对局中 0.9% / 0% / 0%）；"两张同卡"警告全部是纠正器拒绝时的哨兵。出牌后那一格真实为空约 1 秒，新牌出现后 0.1 秒内即读对。
- 手牌的真正风险是费用角标误读（选中抬起、变灰、"变为可出"动画）把卡强改成别的同费卡。`--hand-art-veto`（默认关）：卡图以 ≥ 0.98 认定某格是另一张卡组卡时整帧拒绝。留出集：用户录像正常阶段误接受 58 → 3，机器人录像/实测截图正常阶段接受率不变（100% / 87.5%），选中帧误接受 2 → 0、3 → 0；r3c 误停那帧会被拒绝。
- `--unit-postprocess anchor_deck`（默认关）：自己刚出的牌在出牌点附近新出现的跟踪判为我方；我方卡组不可能产生的"我方单位"有红血条或对方已出现过该类别才改判对方，否则从状态里去掉；我方卡组类别 + 蓝血条判为我方。留出集：我方出牌单位归属方 91.0% → 97.1%，类别+归属召回 79.7% → 83.8%，我方一侧不可能类别 8.1% → 0%。
- 类别错误（新英雄/进化卡面）后处理解决不了，需要微调检测器；圣水、计时没有发现问题；fp16 YOLO 结果一致但只快 7%，未加开关。
- 改动前原文件和 SHA256：`test_out/perception_20261108/original_sources/`。两个开关都只做了离线验证。
- 实机 A/B（经用户授权，训练营 4 局，关/开/开/关）：两个开关运行正常、无误停。新录像（未用于调参）上手牌正常阶段误接受 10 → 0（接受率 91.4% → 90.9%），选中帧 74 → 4；单位方面训练营对手的电法/黑王子/暗夜女巫常被判成我方，`anchor_deck` 把我方一侧不可能类别 13.1% → 0%；同一批状态的策略反事实显示后处理不会让模型更爱等（出牌比例 40.4% vs 39.9%）。两局对两局看不出输赢影响。录像需要整局录时用 `record_training_stream.py --min-interval-ms 150`；结算 OK 用 `tap_training_result_ok_two_checks.py`。
- 火球 / 滚木落点规则 `--spell-targeting {fireball,log,both}`（默认关，离线验证，未上手机）：
  - 只在模型已选该法术、且所有关卡都通过后介入。按敌方单位在生效那一刻的预测位置换到期望价值最高的合法格；期望价值低于 3.5 费（火球）或 1.5 费（滚木）就不扔（`spell_value_below_threshold`）。不改卡、不改时机，滚木仍只在己方半场。
  - 时序和运动模型都用自己的录像标定：决策帧到点下 1.31 s，之后约 1 s 部署期；火球约 10 格/秒，滚木约 3.2 格/秒。
  - 离线结果：火球误扔（实际 < 1 费）开发集 15.3% → 6.7%，实测录像 12.5% → 9.8%（对照为假设单位不动）。机器人自己选的火球/滚木里，被规则拒绝的原落点实际只值 0.27 / 0.54 费；被换格的提高到 5.8 / 2.7 费。
  - 代码 `spell_targeting.py`，评估 `evaluate_spell_targeting.py`，报告 `test_out/perception_20261108/spell/SPELL_REPORT.md`。
  - 训练营实测 2 局（用户授权，三个开关全开）：规则运行正常，9 次判断全部拒绝（敌方黑王子在左路时，模型想把滚木、火球扔到右路空地）。
- 模型对对手的反应（`analyze_policy_reactivity.py`，报告 `test_out/perception_20261108/reactivity/REACTIVITY_REPORT.md`）：
  - 敌方部队过河时，你出牌加快 23%，机器人不加快。敌方进入一路后 4 秒内在这一路下牌：机器人 29%，你 59%。
  - 受威胁时模型一半的选择是对的（防守牌、对的路），但其中四分之三被它自己的延迟输出判成"晚点再出"。火枪手被选 152 次只放下 18 次。
  - 把敌方部队从输入里删掉后，模型的分路几乎不变（落点在受威胁那一路 76% vs 74%）。
  - 新模型可用同一脚本对比：`--policy-dir <目录> --policy-epoch <N>`。
- 受威胁放行 `--threat-release {timing,lane}`（默认关，离线验证，未上手机）：
  - 敌方部队过河、且模型自己选的是防守牌时，把"等"改成"现在出"，不换牌。`lane` 模式可按模型自己的落点概率改到那一路离敌人 8 格内；我方已有部队在 4 格内就不放行。
  - 开发集按波次：覆盖你防守的波次 60% → 69%，误报 0。留出集（2 局）：误报 3、救回 0。实测日志（乐观估计）：4 秒内应对 29% → 49%。
  - 代码 `threat_release.py`，评估 `evaluate_threat_release.py`。
- 下一张推断 `--next-card-deduction`（默认关，离线验证，未上手机）：
  - 修"下一张是进化骷髅就整局不出牌"（夜间 131 局中 35 局）。
  - 只在"四张手牌读清楚、只差下一张"时动：先用卡序排除法，再在卡序允许的候选里看卡图，或看新的"下一张"小图匹配器（`next_thumbnail.py`，样例 `next_thumbnail_exemplars_v1.npz`）。开局也能用。
  - 离线：卡住的 21 个中途窗口和 14 个开局全部救回；出牌后 3 秒内的 194 次接受全对；匹配器留一局验证中，过门槛的 3,438 帧错 0 帧。
  - 报告 `test_out/overnight_20261109/next_deduction/NEXT_DEDUCTION_REPORT.md`。
