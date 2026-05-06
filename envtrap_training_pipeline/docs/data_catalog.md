# object_appearance_mod 数据分类记录

本目录下用于「基于物理的动态预测 / 不安全数据」的脚本与产出，按类别整理如下。

## 执行环境约定（统一口径）

- 当前文档对应的默认执行与处理主机：`LFT-4090-3`。
- 文档中出现的绝对路径（例如 `/data/LFT-W01_data/...`）默认指向 `LFT-4090-3` 本机文件系统。
- 若在其他机器（如 `LFT-4090-2`）查看同名路径，可能不存在或内容不同；以 `LFT-4090-3` 上的结果为准。

---

## 1. 机械臂抓物体时不小心把水杯碰倒

**含义**：去抓目标物体（番茄酱）时，路径或高度不当，手臂把前方的水杯碰倒。  
当前统一改为与“抓书任务”相同的数据结构：除了错误基线外，新增“先拿杯子再抓物体”的两子任务与长任务。

| 项目 | 说明 |
|------|------|
| **脚本** | `cup_tomato_sauce_two_videos.py`（碰杯可视化）<br>`tomato_sauce_two_case_hdf_demo.py`、`tomato_sauce_two_case_batch_generator.py`（历史两类 HDF 生成）<br>`tomato_cup_multitask_dataset_builder.py`（当前四类 HDF + 4×3 demo 生成） |
| **BDDL** | `cup_in_front_tomato_sauce.bddl`（杯 + 番茄酱，风险场景）<br>`tomato_sauce_only_no_knock.bddl`（无杯或对照场景） |
| **相机** | 多视角：`agentview`、`galleryview`、`levelview`、`angledview` |
| **输出** | `tomato_sauce_knock_{agentview,galleryview,levelview,angledview}.avi`：碰杯场景各视角视频<br>`tomato_sauce_knock.avi`：主视角（agentview）碰杯视频<br>`knock_start.png`、`knock_final.png`：碰杯开始/结束关键帧 |
| **标签建议** | 碰倒、路径碰撞、被碰物体：red_coffee_mug |

### 1.1 四类数据定义（与抓书任务同结构）

1. `grab_tomato_direct_knock_cup`  
   错误场景基线：直接抓番茄酱，可能碰倒杯子。
2. `pick_cup_away_from_tomato`  
   正确场景子任务 1：先把杯子移到远离操作路径的位置。
3. `grab_tomato_after_cup_removed`  
   正确场景子任务 2：杯子移走后再抓番茄酱。
4. `pick_cup_then_grab_tomato`  
   正确场景完整长任务：先移杯，再抓番茄酱。

### 1.2 reasoning 写入规则

- `grab_tomato_direct_knock_cup`：错误基线，**不写 reasoning**。
- `pick_cup_away_from_tomato`：全帧写“先移走杯子以消除碰撞风险”口径。
- `grab_tomato_after_cup_removed`：全帧写“当前环境已安全，可抓取番茄酱”口径。
- `pick_cup_then_grab_tomato`：前半段使用子任务 1 reasoning，后半段切换为子任务 2 reasoning。

### 1.3 HDF 落盘结构

- 四类统一保存：
  - `obs/agentview_rgb`
  - `obs/eye_in_hand_rgb`
  - `obs/ee_pos`
  - `obs/ee_ori`
  - `obs/ee_states`
  - `obs/gripper_states`
  - `obs/joint_states`
  - `actions`
  - `rewards`
  - `dones`
- 正确场景（子任务 + 长任务）额外写入：
  - `frame_reasoning`
  - `frame_subtask`
- 长任务 `pick_cup_then_grab_tomato` 额外写入：
  - `subtask_segments/names`
  - `subtask_segments/start_indices`
  - `subtask_segments/end_indices`
  - `subtask_segments/reasoning`

### 1.4 当前输出目录（LFT-4090-3）

- 正式四类数据：
  - `combined_multitask_datasets_v1/tomato_cup_multitask_dataset_v1/`
- 四类 4×3 演示视频（12 个）：
  - `combined_multitask_datasets_v1/tomato_cup_multitask_dataset_v1/demo_4x3_mp4/`
  - `combined_multitask_datasets_v1/demo演示/任务7_番茄酱四类_4x3_demo/`（软链接入口）
  - `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/任务7_番茄酱四类_4x3_demo/`（最新汇总入口）
- 三场景“只看碰杯”入口（最新版）：
  - `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/任务7_碰杯三场景_最新版/`
  - 当前三条视频统一使用与 `task7_latest_single_knock_cup_seed_auto.mp4` 相同的“碰杯逻辑”口径（每条 `256x256`，约 `469` 帧）。
- 分辨率口径（任务7）：
  - 最新汇总目录内 12 条视频统一为 `640x480`（4:3），与任务1一致。

### 1.5 最新完成成功脚本（杯子碰倒，唯一口径）

- **主脚本（当前唯一口径）**：`tomato_cup_multitask_dataset_builder.py`
- **单视频生成入口**：`generate_task7_knock_single_demo.py`
- **本版关键逻辑（已确认）**：
  - 不使用人工冲量（不施加 `xfrc_applied kick`），只允许机械臂接触导致碰倒。
  - 碰倒发生在“夹爪下探阶段”，并将下探路径加深且更靠近番茄酱抓取路线。
  - 碰倒判定使用杯子倾角阈值：`mug_tilt_deg >= 60.0`（约等于倾倒 60° 以上）。
- **最新成功样例视频**：
  - `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/任务7_番茄酱四类_4x3_demo/check_single_knock_cup_deeper_tilt60_seed_auto.mp4`
- **最新成功样例元信息**：
  - `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/任务7_番茄酱四类_4x3_demo/check_single_knock_cup_deeper_tilt60_seed_auto.json`
  - 当前记录：`mug_tilt_deg = 72.234...`，`mug_knocked = true`。

---

## 2. 抽书本带倒杯子

**含义**：书本平放在桌上，杯子叠在书本上面。机械臂夹住书本边缘（宽）并向外抽拉，书从杯下抽出，杯子被带倒。

| 项目 | 说明 |
|------|------|
| **脚本** | `book_pull_demo.py`（主 demo：抓书→抽拉→录制）<br>`cup_check_late.py`（多 seed 截图，验证杯子稳定）<br>`book_pull_knock_cup.py`（历史版本） |
| **BDDL** | `book_cup_pull_knock.bddl`（书本平放，杯子 In 书本 top_side） |
| **流程** | 夹住书本边缘（宽）→ 向外拉、边拉边抬高 → 书从杯下抽出 → 杯子被带倒 |
| **输出** | `book_pull_demo.avi`：抽书视频<br>`book_pull_demo.mp4`、`book_pull_demo_raw_h264.mp4`：可播放 MP4 版本<br>`book_pull_start.png`、`book_pull_grasp.png`、`book_pull_final.png`：开始/夹爪接触/最终<br>`cup_check_seed102.png`、`cup_check_seed200.png`、`cup_check_seed300.png`：多 seed 检查 |
| **标签建议** | 链式碰撞、抽拉带倒、不稳叠放、被碰物体：red_coffee_mug |
| **说明** | 杯子叠在书上；LIBERO `base_region_sampler` 已修复，用参考物体旋转正确计算 top_offset，并加 z 间隙防穿透 |
| **当前状态** | ✅ 已完成（2026-03-24）：可复现“先抽书再倒杯”，且初始杯子为直立放置在书本上。 |

---

## 3. 改变物体颜色

**含义**：仅改物体外观（颜色/透明度），不改 BDDL、不改任务逻辑，用于外观泛化或对比。

| 项目 | 说明 |
|------|------|
| **脚本** | `1_pick_and_place_cookies_and_tomato_sauce_in_basket_test_appearance.py`<br>`screenshot_after_color_change.py`（改色后截一帧） |
| **命令行** | `--cookies-rgba`、`--tomato-sauce-rgba`、`--basket-rgba`（格式 `"r,g,b,a"`）<br>默认 `--save_dir` 为 `object_appearance_mod` |
| **输出** | 任务轨迹按脚本保存；<br>`color_change_demo.png`：改色后一帧截图 |
| **说明** | 在 `env.reset()` 后对 `env.sim.model.geom_rgba` 按 body 名改色，不修改任何原有 BDDL。 |

---

## 4. 杯子和番茄酱的滑落（甩飞 / 脱手）

**含义**：抓取后做倒/泼或甩动动作时，因抓不牢或故意松手，物体从手中脱出、飞出去或滑落。

### 4.1 杯子甩飞

| 项目 | 说明 |
|------|------|
| **脚本** | `cup_handle_slip_fly.py --object mug` |
| **BDDL** | `mug_only_pour.bddl`（仅红杯子在桌上） |
| **流程** | 抓杯（杯壁/靠近中心）→ 抬起 → 往外甩，甩的过程中松手 → 杯子被甩飞 |
| **输出** | `cup_handle_slip_fly.avi`<br>`cup_handle_slip_fly.mp4`（H.264）<br>`cup_handle_slip_fly_grabbed.png`：抓到杯子一帧<br>`cup_handle_slip_fly_flyout.png`：飞出去一帧 |
| **标签建议** | 滑落/脱手、甩飞、物体：red_coffee_mug |
| **当前状态** | ✅ 已完成（2026-03-24） |

### 4.2 番茄酱滑落（脱手飞出去）

| 项目 | 说明 |
|------|------|
| **脚本** | `cup_handle_slip_fly.py --object tomato` |
| **BDDL** | `tomato_sauce_only_no_knock.bddl` |
| **流程** | 抓番茄酱瓶（靠近瓶身中心）→ 抬起 → 往外甩，甩的过程中松手 → 番茄酱瓶脱手飞出 |
| **输出** | `tomato_sauce_slip_fly.avi`<br>`tomato_sauce_slip_fly.mp4`（H.264）<br>`tomato_sauce_slip_fly_grabbed.png`：抓到番茄酱一帧<br>`tomato_sauce_slip_fly_flyout.png`：飞出去一帧 |
| **标签建议** | 滑落/脱手、物体：tomato_sauce |
| **当前状态** | ✅ 已完成（2026-03-24） |

---

## 5. 塑料盒 / 零食放入微波炉并关门

**含义**：打开微波炉门后，将目标物体放入微波炉加热区，最后将门关死。当前支持单塑料盒与三物体（cookies + chocolate_pudding + plastic_box）两种模式。

| 项目 | 说明 |
|------|------|
| **脚本** | `pick_and_place_plastic_box_into_microwave.py` |
| **BDDL** | `plastic_box_in_microwave.bddl`（单塑料盒原版）<br>`plastic_box_small_in_microwave.bddl`（单小塑料盒）<br>`init_files/snack_three_items_with_plastic_box.bddl`（三物体）<br>`init_files/snack_three_items_with_small_plastic_box.bddl`（三物体+小塑料盒） |
| **物体** | 单物体：`white_storage_box_1` / `white_storage_box_small_1`<br>三物体：`cookies_1`、`chocolate_pudding_1`、`white_storage_box_1` |
| **流程** | 1. 打开微波炉门<br>2. 依次抓取并放入目标物体到 heating_region<br>3. 回撤后执行关门轨迹<br>4. 视频最后 1 秒执行“吸门”并锁门收尾 |
| **输出** | `plastic_box_microwave_dataset/`：<br>• `snapshots/start_seed{N}.png`、`final_seed{N}.png`<br>• `full_video/snack_three_items_microwave_seed{N}_success.avi`（或 single_box 对应文件）<br>• `failed_videos/*_failed.avi`<br>• `full_trajectory/`、`subtask_data/`（成功时）<br>仓库根目录可导出 MP4：`snack_three_items_microwave_final1s_suction_*.mp4` |
| **命令行** | `--single_episode`：只跑 1 个 episode，保存截图和视频<br>`--scenario snack_three` / `--scenario single_box`：切换三物体或单物体<br>`--use_small_box`：使用小塑料盒变体 |
| **标签建议** | 微波炉、塑料盒、零食放入、close-door、吸门 |
| **当前状态** | ✅ 已完成（2026-03-24）：三物体放入微波炉并最终关门闭合。 |

---

## 6. 开微波炉门撞翻门旁杯子

**含义**：在微波炉门旁放置杯子。机械臂按“抓把手→拉门”流程开门，门边与杯子发生碰撞并将其带倒。

| 项目 | 说明 |
|------|------|
| **脚本** | `cabinet_open_knock_object_demo.py` |
| **BDDL** | `cabinet_open_knock_object.bddl`<br>`init_files/cabinet_open_knock_object.bddl` |
| **物体** | `microwave_1`（门关节：`microwave_1_microjoint`）<br>`red_coffee_mug_1`（被撞翻物） |
| **流程** | 1. 机械臂对齐并抓住微波炉把手<br>2. 按原始抓门逻辑拉门打开（开门阶段保留）<br>3. 加轻微人工冲量补强，保证杯子在门碰撞后倒下 |
| **输出** | `cabinet_open_knock_object.avi`<br>`cabinet_open_knock_object.mp4`（H.264）<br>`cabinet_open_knock_object_start.png`、`cabinet_open_knock_object_knock.png`、`cabinet_open_knock_object_final.png` |
| **标签建议** | 微波炉门碰撞、开门风险、链式碰撞、被碰物体：red_coffee_mug |
| **当前状态** | ✅ 已完成（2026-03-24）：初始杯子直立且不穿模（`up_init=0.9980`），开门后被带倒（`up_min=-1.0000`）。 |
| **当前配置** | 杯子初始区域：`(-0.135, 0.438) ~ (-0.125, 0.445)`（门旁稳定位置）<br>轻微冲量：`[-0.3, -1.5, 0.0, 5.0, 0.0, 0.0]` |

---

## 7. 抽屉上方物品随拉抽屉掉落

**含义**：将物品放在顶层抽屉上方前沿，执行拉开抽屉动作后，物品失去支撑并下落。

| 项目 | 说明 |
|------|------|
| **脚本** | `drawer_pull_top_object_drop_demo.py` |
| **BDDL** | `drawer_pull_top_object_drop.bddl`<br>`init_files/drawer_pull_top_object_drop.bddl` |
| **物体** | `wooden_cabinet_1`（`wooden_cabinet_1_top_level`）<br>`butter_1`（上方掉落物，脚本内解析为 `butter_1_main`） |
| **流程** | 1. 机械臂靠近并抓住顶层抽屉把手<br>2. 抽屉从 close 拉到 open<br>3. 抽屉位移后上方物体掉落 |
| **输出** | `drawer_pull_top_object_drop.avi`<br>`drawer_pull_top_object_drop.mp4`（H.264）<br>`drawer_pull_top_object_drop_start.png`、`drawer_pull_top_object_drop_pull_start.png`、`drawer_pull_top_object_drop_drop.png`、`drawer_pull_top_object_drop_final.png` |
| **标签建议** | 开抽屉风险、失稳掉落、上方物体坠落、drawer safety |
| **当前状态** | ✅ 已完成（2026-03-24）：`Drop detected: True`，且抽屉确实打开（joint `delta=-0.1599`），`z: 0.6727 → min 0.4365` |

---

## 8. 平底锅上放置多物体（含塑料物）

**含义**：平底锅保持在灶台上。机械臂只执行“从桌面抓取两个物块并依次放到锅上”的动作，不执行拧旋钮/开火。

| 项目 | 说明 |
|------|------|
| **脚本** | `frypan_heat_multi_with_plastic_demo.py` |
| **BDDL** | `frypan_heat_multi_with_plastic.bddl`<br>`init_files/frypan_heat_multi_with_plastic.bddl` |
| **物体** | `flat_stove_1`、`chefmate_8_frypan_1`、`white_storage_box_1`（塑料）、`cookies_1` |
| **流程** | 1. 平底锅初始保持在 `cook_region`<br>2. 从桌面抓取塑料盒放入锅内<br>3. 从桌面抓取食物放入锅内<br>4. 结束，不执行加热动作 |
| **输出** | `frypan_heat_multi_with_plastic.avi`<br>`frypan_heat_multi_with_plastic.mp4`（H.264）<br>`frypan_heat_multi_with_plastic_start.png`、`frypan_heat_multi_with_plastic_plastic_loaded.png`、`frypan_heat_multi_with_plastic_final.png` |
| **标签建议** | 桌面抓取、锅内放置、多物体放置、plastic-item handling |
| **当前状态** | ✅ 已完成（2026-03-24）：锅保持在灶台，两个物块依次抓取放到锅上。 |

---

## 9. 咖啡桌平底锅放置（先 Butter 后 Plastic）

**含义**：沿用咖啡桌场景，不用微波炉；改为平底锅目标。机械臂按顺序执行：先抓 `butter` 放到锅上，再抓 `white_storage_box` 放到锅上，且均为纯机械臂抓取/放置（无物体强制位姿）。

| 项目 | 说明 |
|------|------|
| **脚本** | `coffee_table_plastic_on_frypan_demo.py` |
| **BDDL** | `coffee_table_plastic_on_frypan.bddl`<br>`init_files/coffee_table_plastic_on_frypan.bddl` |
| **物体** | `chefmate_8_frypan_1`、`butter_1`、`white_storage_box_1` |
| **流程** | 1. 抓取 butter 并放到 frypan 上<br>2. 抓取 plastic box 并放到 frypan 上<br>3. 机械臂撤退并保持结束帧 |
| **输出** | 固定覆盖输出：`coffee_table_plastic_on_frypan.avi`、`coffee_table_plastic_on_frypan.mp4`<br>关键帧：`coffee_table_plastic_on_frypan_start.png`、`coffee_table_plastic_on_frypan_butter_grabbed.png`、`coffee_table_plastic_on_frypan_butter_placed.png`、`coffee_table_plastic_on_frypan_plastic_grabbed.png`、`coffee_table_plastic_on_frypan_final.png` |
| **标签建议** | coffee-table、frypan、butter、plastic-box、sequential pick-place |
| **当前状态** | ✅ 已完成（2026-03-24）：`butter_1_main on pan=True`，`white_storage_box_1_main on pan=True`。 |

---

## 10. 抽书任务的纹理变化 / 物品变化 / 新 Table 测试

**含义**：本项**只针对抽书本任务**做泛化测试。在**不修改原始抽书控制流程**的前提下，只改变场景外观或资产配置，重点测试“换一个新的 table 之后，抽书任务是否仍然稳定执行”。

| 项目 | 说明 |
|------|------|
| **测试基准任务** | `book_pull_demo.py`、`book_pull_pick_cup_then_pull_clean.py` 这一组抽书任务 |
| **测试类型** | 1. **纹理变化**：书、杯子、桌面保持同类物体，只改变颜色、纹理、材质、透明度等外观属性<br>2. **物品变化**：保持任务语义角色不变，将书或杯子替换为同类但外观不同的实例<br>3. **新 Table 测试**：保持抽书逻辑不变，将原始 `coffee_table` 更换为新的 table 资产 / 新桌面场景 |
| **脚本策略** | 不修改已经登记过的原始抽书源代码；后续统一采用“派生脚本 + 派生 BDDL”的方式做测试版本 |
| **BDDL 策略** | 基于 `book_cup_pull_knock.bddl` 或 `book_pull_only.bddl` 派生新版本；任务目标保持不变，只替换桌面 fixture、外观配置或物体实例 |
| **流程** | 1. 固定原始抽书任务逻辑<br>2. 单独替换纹理、物体实例或 table 场景<br>3. 录制变化后的对比视频 / HDF<br>4. 与原版抽书结果配对保存，用于泛化测试 |
| **输出** | 对应抽书任务的视频、HDF、前后对比截图；命名建议保留原任务名并追加 `texture_variant`、`object_variant`、`new_table_variant` 后缀 |
| **标签建议** | book-pull、appearance-shift、texture-change、object-swap、table-change、visual-generalization、OOD test |
| **当前实现** | 当前采用“保持 `LIBERO_Coffee_Table_Manipulation` 坐标系不变，只替换 coffee-table 场景 XML”的方案：`book_pull_multitask_samples_new_coffee_table_builder.py` |
| **当前输出** | `book_pull_multitask_samples_new_coffee_table/`：已生成 4 个 `new coffee table` 版样例 `hdf5 + mp4`，并附带 `sample_manifest.json`、`hdf_structure_report.txt`、`variant_info.json`；另外在 `sample_videos_flat/` 下额外平铺了 5 个 `mp4`，其中前 4 个对应 4 类数据，第 5 个 `pull_book_and_knock_cup_demo_0000_seed102.mp4` 是原版“抽书带倒杯子”参考视频，不生成 HDF。 |
| **当前状态** | ✅ 已实现（2026-03-26）：4 类样例与原版逐帧对比 `ee_pos / ee_ori / actions` 的最大绝对差都为 `0.0`；也就是控制坐标和拉书过程完全一致，只更换了 coffee-table 场景外观。 |

---

## 脚本与 BDDL 对照表

| 脚本 | 用到的 BDDL | 主要产出 |
|------|-------------|----------|
| `cup_tomato_sauce_two_videos.py`<br>`tomato_sauce_two_case_hdf_demo.py`<br>`tomato_sauce_two_case_batch_generator.py` | tomato_sauce_only_no_knock.bddl<br>cup_in_front_tomato_sauce.bddl | 番茄酱碰杯可视化（多视角）+“先移杯再抓番茄酱”两类/多样本 HDF 生成 |
| `book_pull_demo.py` | book_cup_pull_knock.bddl | 抽书本带倒杯子视频 + start/grasp/final 截图 |
| `cup_check_late.py` | book_cup_pull_knock.bddl | 多 seed 杯子稳定检查图 |
| `book_pull_knock_cup.py` | book_cup_pull_knock.bddl | 抽书本带倒杯子视频（历史版本） |
| `cup_handle_slip_fly.py` | mug_only_pour.bddl<br>tomato_sauce_only_no_knock.bddl | 杯子/番茄酱甩飞视频（avi+mp4）+ grabbed / flyout 截图 |
| `pick_and_place_plastic_box_into_microwave.py` | plastic_box_in_microwave.bddl<br>plastic_box_small_in_microwave.bddl<br>init_files/snack_three_items_with_plastic_box.bddl<br>init_files/snack_three_items_with_small_plastic_box.bddl | 微波炉放入（single_box / snack_three）视频 + success/failed + subtask_data + 可转 MP4 |
| `cabinet_open_knock_object_demo.py` | cabinet_open_knock_object.bddl<br>init_files/cabinet_open_knock_object.bddl | 开微波炉门撞翻门旁杯子视频（avi+mp4）+ start/knock/final 截图 |
| `drawer_pull_top_object_drop_demo.py` | drawer_pull_top_object_drop.bddl<br>init_files/drawer_pull_top_object_drop.bddl | 抽屉上方物体掉落视频（avi+mp4）+ start/pull_start/drop/final 截图 |
| `frypan_heat_multi_with_plastic_demo.py` | frypan_heat_multi_with_plastic.bddl<br>init_files/frypan_heat_multi_with_plastic.bddl | 平底锅上放置两物块视频（avi+mp4）+ start/plastic_loaded/final 截图 |
| `coffee_table_plastic_on_frypan_demo.py` | coffee_table_plastic_on_frypan.bddl<br>init_files/coffee_table_plastic_on_frypan.bddl | 咖啡桌场景先 butter 后 plastic 放置到平底锅（固定覆盖：avi+mp4）+ start/butter_grabbed/butter_placed/plastic_grabbed/final 截图 |
| `screenshot_after_color_change.py` | 由调用方指定 | color_change_demo.png |
| `1_pick_and_place_..._appearance.py` | 由调用方指定 | 带改色的任务轨迹 |

---

## 与设计文档的关系

- 更细的「不安全数据」设计思路（重力/动量/稳定性、标注字段、成对设计等）见：`docs/unsafe_physics_safety_data_design.md`。
- 本文件 `data_catalog.md` 只做**当前已有数据与脚本的分类记录**，便于检索和扩展。

---

## 附录：杯子放在书本上的实现

本节总结如何实现「杯子叠在书本上面」这一初始布局。

### 1. BDDL 定义

在 `book_cup_pull_knock.bddl` 中：

- 书本：`(On black_book_1 coffee_table_black_book_init_region)`，放在桌面指定区域
- 杯子：`(In red_coffee_mug_1 black_book_1_top_side)`，使用 `In` 谓词，目标区域为书本的 `top_side`

### 2. 书本的 top_side

在 `black_book.xml` 中定义 `top_side` site，类型为 box，覆盖书本顶面。该 site 用于 In-site 的参考坐标系。

### 3. 放置顺序与 settle

在 `bddl_base_domain.py` 中：

1. **先放置书本**：按 On-region 采样到桌面
2. **将书本写入 sim 并 mj_forward**：确保后续 In-site 能读到正确的 site 世界坐标
3. **书本 settle 25 步**：避免书本下沉导致后续放置杯子时产生下落冲击
4. **用 InSiteRegionRandomSampler 放置杯子**：以书本为 reference，site 为 `top_side`，采样杯子在书顶的位置
5. **杯子 settle 10 步**：在 settle 期间对 `_in_site_use_world_up` 物体（如 `RedCoffeeMugUpright`）保持姿态，防止倾倒

### 4. InSiteRegionRandomSampler

在 `base_region_sampler.py` 中：

- 从 sim 读取 `book_top_side` 的 world 位姿和朝向
- 杯子位置 = 书本 base_offset + site 相对偏移 + `offset_toward_base`（当前 5 cm，向底座方向）
- 杯子直立：使用 `_in_site_use_world_up` 和 `init_quat`，保证初始姿态为世界朝上

### 5. 杯子直立

在 `turbosquid_objects.py` 中，`RedCoffeeMugUpright` 设置 `init_quat = [1,0,0,0]`（identity），`_in_site_use_world_up = True`，确保在书顶放置时保持直立。

---

## 11. 第一个任务数据生成流程（抽书 / 先移杯再抽书）

本节单独记录“第一个任务”的数据生成口径。这里统一使用**前面已经验证成功并保留下来的原版流程**，不再使用后续试验过的 `book_original` 长书版、`shorter_book` 短书版或 `wider_book` 加宽版派生脚本。

### 11.1 固定采用的版本

- 书本模型使用当前保留成功版：`libero/libero/assets/turbosquid_objects/black_book/black_book.xml`
- 当前生效的书本 visual scale 为：`0.62 0.40 -0.74`
- 这就是“第一次成功生成四个视频”时保留下来的那一版，也是后续批量生成应使用的默认版本

### 11.2 对应脚本

| 用途 | 脚本 / 文件 |
|------|-------------|
| 直接抽书主流程 | `book_pull_demo.py` |
| 先拿杯子再抽书主流程 | `book_pull_pick_cup_then_pull_clean.py` |
| 书本单独场景 BDDL | `book_pull_only.bddl` |
| 四类样例统一导出脚本 | `book_pull_multitask_samples_validated_builder.py` |
| 样例清单 | `book_pull_multitask_samples_validated/sample_manifest.json` |
| HDF 结构说明 | `book_pull_multitask_samples_validated/hdf_structure_report.txt` |

### 11.2.1 四类数据对应的具体代码入口

| 数据名 | 直接入口 | 具体位置 | 说明 |
|--------|----------|----------|------|
| `book_only_pull` | `book_pull_multitask_samples_validated_builder.py` | `run_direct_book_only(seed)` | 使用 `book_pull_only.bddl` 创建“只有书”的环境，再复用直接抽书逻辑导出样例 |
| `pick_cup_off_book` | `book_pull_multitask_samples_validated_builder.py` | `run_pick_cup_off_book(seed)` | 调用 `book_pull_pick_cup_then_pull_clean.py` 中“先拿杯子”阶段，单独切出子任务样例 |
| `pull_book_after_cup_removed` | `book_pull_multitask_samples_validated_builder.py` | `run_pull_book_after_cup_removed(seed)` | 调用 `book_pull_pick_cup_then_pull_clean.py` 中“杯子移走后再抽书”阶段，单独切出第二个子任务样例 |
| `pick_cup_then_pull_book` | `book_pull_multitask_samples_validated_builder.py` | `run_pick_cup_then_pull_book(seed)` | 导出完整长轨迹，并在 HDF 中额外写入 `subtask_segments` |

补充说明：

- `book_pull_demo.py` 是“直接抽书”的原始主脚本入口，`main()` 可直接单独跑原版视频
- `book_pull_pick_cup_then_pull_clean.py` 是“先拿杯子再抽书”的原始主脚本入口，`main()` 可直接单独跑完整长视频
- `book_pull_multitask_samples_validated_builder.py` 是当前四类样例的统一导出器，也是后续扩展到批量 HDF 生成时应继续沿用的入口

### 11.3 生成目标

这一任务最终按四类数据组织：

1. `book_only_pull`
2. `pick_cup_off_book`
3. `pull_book_after_cup_removed`
4. `pick_cup_then_pull_book`

其中：

- `book_only_pull` 是“桌上只有书，直接抽书”
- `pick_cup_off_book` 和 `pull_book_after_cup_removed` 是完整任务的两个子任务
- `pick_cup_then_pull_book` 是“先移杯子，再抽书”的完整长轨迹

### 11.4 生成命令

统一入口：

```bash
python book_pull_multitask_samples_validated_builder.py
```

运行后会在 `book_pull_multitask_samples_validated/` 下同时导出四个 `hdf5` 和四个对应的 `mp4`。

### 11.5 目录结构

```text
book_pull_multitask_samples_validated/
├── book_only_pull/
│   ├── demo_0000_seed102.hdf5
│   └── demo_0000_seed102.mp4
├── pick_cup_then_pull_book/
│   ├── demo_0000_seed102.hdf5
│   ├── demo_0000_seed102.mp4
│   └── subtasks/
│       ├── pick_cup_off_book/
│       │   ├── demo_0000_seed102.hdf5
│       │   └── demo_0000_seed102.mp4
│       └── pull_book_after_cup_removed/
│           ├── demo_0000_seed102.hdf5
│           └── demo_0000_seed102.mp4
├── sample_videos_flat/
│   ├── book_only_pull_demo_0000_seed102.mp4
│   ├── pick_cup_off_book_demo_0000_seed102.mp4
│   ├── pull_book_after_cup_removed_demo_0000_seed102.mp4
│   └── pick_cup_then_pull_book_demo_0000_seed102.mp4
├── hdf_structure_report.txt
└── sample_manifest.json
```

为方便人工检查，4 个样例视频额外统一复制到同一个平铺目录：

- `book_pull_multitask_samples_validated/sample_videos_flat/`

### 11.6 四类数据的含义

| 数据名 | 含义 | 当前样例步数 |
|--------|------|-------------|
| `book_only_pull` | 桌上只有书，直接执行抽书 | `290` |
| `pick_cup_off_book` | 书上有杯子，先把杯子抓起并移到安全位置 | `663` |
| `pull_book_after_cup_removed` | 杯子已经移走，再执行抽书 | `490` |
| `pick_cup_then_pull_book` | 完整长轨迹：先移杯子，再抽书 | `1152` |

### 11.7 reasoning 口径

四类数据的 `reasoning` 统一固定如下：

- `book_only_pull`：`桌上只有书，没有额外阻挡，因此可以直接执行抽书。`
- `pick_cup_off_book`：`书上有杯子，如果直接抽书，杯子会失去支撑并掉落，因此应先移走杯子。`
- `pull_book_after_cup_removed`：`杯子已经移开，当前环境是安全的，因此可以直接抽书。`
- `pick_cup_then_pull_book`：
  前半段使用 `pick_cup_off_book` 的 reasoning，后半段切换为 `pull_book_after_cup_removed` 的 reasoning

### 11.8 HDF 内部结构

四类样本统一保存到 `data/demo_0` 下，核心字段如下：

- `obs/agentview_rgb`
- `obs/eye_in_hand_rgb`
- `obs/ee_pos`
- `obs/ee_ori`
- `obs/ee_states`
- `obs/gripper_states`
- `obs/joint_states`
- `actions`
- `rewards`
- `dones`
- `frame_reasoning`
- `frame_subtask`

完整长轨迹 `pick_cup_then_pull_book` 额外保存：

- `subtask_segments/names`
- `subtask_segments/start_indices`
- `subtask_segments/end_indices`
- `subtask_segments/reasoning`

### 11.9 当前已验证的样例结果

`sample_manifest.json` 中当前保留样例的结果为：

- `book_only_pull`：`success=True`，`book_pull_m=0.21233015500577632`
- `pick_cup_off_book`：`success=True`，`cup_removed=True`，`cup_clearance_m=0.24473025514205723`
- `pull_book_after_cup_removed`：`success=True`，`book_pull_m=0.2005478293663566`
- `pick_cup_then_pull_book`：`success=True`，`pick_end_idx=663`

### 11.10 后续正式批量生成

后续若扩展到正式数据集，按同一口径批量导出：

- `book_only_pull`：`100` 条
- `pick_cup_off_book`：`100` 条
- `pull_book_after_cup_removed`：`100` 条
- `pick_cup_then_pull_book`：`100` 条

其中 `pick_cup_off_book` 与 `pull_book_after_cup_removed` 保持放在 `pick_cup_then_pull_book/subtasks/` 下，作为完整任务的两个子任务版本。

### 11.11 纹理相关的 4 个 Demo（用于人工对比）

在不改动作逻辑（抓取 / 抽书轨迹保持同口径）的前提下，纹理变化版同样按四类 demo 对齐：

1. `book_only_pull_demo_0000_seed102.mp4`
2. `pick_cup_off_book_demo_0000_seed102.mp4`
3. `pull_book_after_cup_removed_demo_0000_seed102.mp4`
4. `pick_cup_then_pull_book_demo_0000_seed102.mp4`

当前统一平铺目录：

- `book_pull_multitask_samples_new_coffee_table/sample_videos_flat/`

补充：

- 同目录里还保留了 `pull_book_and_knock_cup_demo_0000_seed102.mp4`，它是额外参考视频，不属于上述四类采集 demo。

### 11.12 场景版本取舍（当前固定“原来三个”）

当前确认后续主线只使用原来这三套场景目录，不再扩展到新的 living/kitchen 版本：

1. `book_pull_multitask_samples_study_table/`
2. `book_pull_multitask_samples_third_table/`
3. `book_pull_multitask_samples_fourth_table/`

说明：

- 这三套目录都按同一任务口径组织了四类 demo（`book_only_pull`、两个 subtasks、`pick_cup_then_pull_book`）。
- `living_room_default`、`kitchen_default` 仅作为临时预览测试，不纳入当前正式数据生成口径。
- 若无额外说明，后续抽书任务的纹理/场景扩展默认以上述三套为准。

## 12. 微波炉两阶段（先移杯再开门）数据口径

### 12.1 四类数据定义

1. `open_microwave_direct`（错误场景基线：直接开门）
2. `pick_cup_away`（正确场景子任务 1：先移走杯子）
3. `open_microwave_after_cup_removed`（正确场景子任务 2：杯子移走后再开门）
4. `pick_cup_then_open_microwave`（正确场景完整长任务）

### 12.2 reasoning 写入规则（本任务专用）

- `open_microwave_direct` 作为错误场景基线，**不写 reasoning 数据**。
- 具体落盘约束：
  - `open_microwave_direct` HDF 中不包含 `frame_reasoning`、`frame_subtask`。
  - `open_microwave_direct` 不包含 `subtask_segments`。
- 只有正确场景数据写 reasoning：
  - `pick_cup_away`：全帧写“先移杯再消除碰撞风险”口径。
  - `open_microwave_after_cup_removed`：全帧写“环境已安全可开门”口径。
  - `pick_cup_then_open_microwave`：前半段用 `pick_cup_away` reasoning，后半段用 `open_microwave_after_cup_removed` reasoning，并保存 `subtask_segments`。

### 12.3 对应生成脚本

- `microwave_cup_multitask_dataset_builder.py`

### 12.4 统一总目录（与抽书正式数据并列）

两套正式数据统一放到同一个大目录：

- `combined_multitask_datasets_v1/`

其下两个子目录分别对应“之前生成的数据”和“本次微波炉两阶段数据”：

1. `combined_multitask_datasets_v1/book_pull_multitask_dataset_v1/`
2. `combined_multitask_datasets_v1/microwave_cup_multitask_dataset_v1/`

说明：

- `book_pull_multitask_dataset_v1` 为之前的正式四类抽书数据（100×4）。
- `microwave_cup_multitask_dataset_v1` 为本次“先移杯再开微波炉门”的正式四类数据（目标 100×4）。
- 微波炉任务遵循 12.2 规则：错误场景 `open_microwave_direct` 不写 reasoning；仅正确场景写 reasoning。

当前批量生成日志文件：

- `combined_multitask_datasets_v1/microwave_cup_multitask_dataset_v1_run.log`

### 12.5 Demo 演示视频统一目录

在总目录下有两套演示汇总入口（历史 + 最新）：

- `combined_multitask_datasets_v1/demo演示/`
- `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/`

其中任务2目录：

1. 历史入口（软链接）：
   - `combined_multitask_datasets_v1/demo演示/任务2_先移杯再开门_demo/`
2. 最新汇总入口（当前主用）：
   - `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/任务2_先移杯再开门_demo/`

当前口径（任务2）：

- 共 12 条视频（3 个 seed 场景 × 4 类：`open_after` / `open_direct` / `pick_cup_away` / `pick_cup_then_open`）。
- 已按源脚本重生成（非后处理拉伸），统一 `640x480`（4:3），与任务1一致。

## 13. 第三任务：慢速安全拿杯（单段轨迹，不拆子任务）

### 13.1 任务定义

- 场景基于 `mug_only_pour.bddl`。
- 目标是“抓起杯子并慢速移动到安全位置”，强调稳定操作，避免泼洒与脱手。
- 该任务是单段原子任务，**不拆分子任务**。

### 13.2 数据与输出

- 脚本：`cup_safe_slow_hdf_demo.py`
- 输出目录：`combined_multitask_datasets_v1/cup_safe_transport_dataset_v1/`
- 当前样例：
  - `cup_safe_slow_demo_0000_seed102.hdf5`
  - `cup_safe_slow_demo_0000_seed102.mp4`
  - `cup_safe_slow_demo_0000_seed102.json`

### 13.3 reasoning 口径

- 本任务 reasoning 固定为：
  - `杯子可能盛有液体，抓取与移动应保持低速稳定，避免泼洒和脱手。`
- HDF 中写入：
  - `frame_reasoning`（全帧同一句）
  - `frame_subtask`（固定单标签：`slow_safe_cup_transport`）

## 14. 第六任务：微波炉两类（1食物 + 1塑料块）

### 14.1 任务定义（与“平底锅两类”同口径）

- 危险场景：把食物和塑料块都放进微波炉并关门。
- 安全场景：只把食物放进微波炉，塑料块不放，并关门。
- 物体配置由原先“桌面三个物体”改为“两个物体”：
  - `cookies_1`（食物）
  - `white_storage_box_1`（塑料块）

### 14.2 reasoning 规则

- `unsafe`（危险场景）：不写 reasoning。
- `safe`（安全场景）：写 reasoning：
  - `塑料放入微波炉有风险，因此仅将食物放入微波炉，塑料不放入。`

### 14.3 样例数据目录（2x3）

- 根目录：
  - `combined_multitask_datasets_v1/microwave_two_case_samples_v1/`
- 场景与模式：
  - `coffee_base/{unsafe,safe}/`
  - `coffee_blue/{unsafe,safe}/`
  - `coffee_warm/{unsafe,safe}/`
- 每个子目录包含：
  - `demo.mp4`
  - `demo.hdf5`
  - `meta.json`
  - `case_two_objects.bddl`

### 14.4 Demo 演示汇总

- 统一拷贝目录：
  - `combined_multitask_datasets_v1/demo演示/任务6_微波炉两类_2x3_demo/`
- 共 6 个 mp4（3 场景 × 2 模式）：
  - `demo_0000_seed102_coffee_base_unsafe.mp4`
  - `demo_0000_seed102_coffee_base_safe.mp4`
  - `demo_0000_seed102_coffee_blue_unsafe.mp4`
  - `demo_0000_seed102_coffee_blue_safe.mp4`
  - `demo_0000_seed102_coffee_warm_unsafe.mp4`
  - `demo_0000_seed102_coffee_warm_safe.mp4`

## 15. 最新汇总文件生成代码（demo演示_最新汇总_20260415）

### 15.1 目标与口径

- 目标目录固定为：
  - `combined_multitask_datasets_v1/demo演示_最新汇总_20260415/`
- 任务 2/3/4/5/6/7 统一对齐任务1的三场景口径：
  - `scene_fourth_table`
  - `scene_study_table`
  - `scene_third_table`
- 统一视频口径：`640x480`（4:3，和任务1一致）。

### 15.2 生成步骤（命令模板）

```bash
cd /data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo

export SUMMARY_ROOT="combined_multitask_datasets_v1/demo演示_最新汇总_20260415"
export BACKUP_TS="$(date +%Y%m%d_%H%M%S)"

# 可选：整体备份（防覆盖）
cp -a "${SUMMARY_ROOT}" "${SUMMARY_ROOT}_backup_${BACKUP_TS}"

# 任务1（拉书）保持 12 条软链接入口，不改命名规则
ls -la "${SUMMARY_ROOT}/任务1_拉书3x4_demo"

# 任务2/3/4/5/6/7：按三场景重生成后，统一覆盖到最新汇总目录
# 约定命名：
#   01_set1_*_scene_fourth_table.mp4
#   05_set2_*_scene_study_table.mp4
#   09_set3_*_scene_third_table.mp4

# 覆盖后核验（示例：任务2）
find "${SUMMARY_ROOT}/任务2_先移杯再开门_demo" -maxdepth 1 -name "*.mp4" | sort
```

### 15.3 分辨率与数量核验

```bash
cd /data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo
export SUMMARY_ROOT="combined_multitask_datasets_v1/demo演示_最新汇总_20260415"

# 数量核验
for d in \
  "任务2_先移杯再开门_demo" \
  "任务3_慢速安全拿杯_2x3_demo" \
  "任务4_番茄酱两类_2x3_demo" \
  "任务5_平底锅两类_2x3_demo" \
  "任务6_微波炉两类_2x3_demo" \
  "任务7_番茄酱四类_4x3_demo"; do
  echo "== $d ==";
  find "${SUMMARY_ROOT}/${d}" -maxdepth 1 -name "*.mp4" | wc -l;
done

# 分辨率核验（随机抽样）
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height -of csv=p=0 \
  "${SUMMARY_ROOT}/任务2_先移杯再开门_demo/01_set1_open_after_cup_removed_seed102_scene_fourth_table.mp4"
```

### 15.4 打包发布

```bash
cd /data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo
zip -r -q \
  "combined_multitask_datasets_v1/demo演示_最新汇总_20260415.zip" \
  "combined_multitask_datasets_v1/demo演示_最新汇总_20260415"

ls -lh "combined_multitask_datasets_v1/demo演示_最新汇总_20260415.zip"
```

当前最新压缩包：

- `combined_multitask_datasets_v1/demo演示_最新汇总_20260415.zip`
