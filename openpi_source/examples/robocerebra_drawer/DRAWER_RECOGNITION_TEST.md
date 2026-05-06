# Qwen2.5-VL-7B 抽屉识别测试报告

## 测试日期
2026-01-21

## 测试目的
验证 Qwen2.5-VL-7B-Instruct 能否正确识别模拟环境中抽屉的打开/关闭状态及层级。

---

## 测试图片
**来源**: `/data/LFT-W01_data/lhs_data/MEM/openpi/data/8_drawer_butter_test_dataset_subtask_data_sft_output/open_upper_drawer_seed100_1/frames/frame_087.png`

**预处理**: 裁剪为上半部分的右半部分（只保留柜子区域）

---

## Prompt 设计演变

### 版本1 (失败)
```
Is there any drawer currently OPEN? Which one?
```
**结果**: ❌ 模型认为所有抽屉都关闭

### 版本2 - 数把手 (失败)
```
Count how many drawer handles you can see ABOVE the open drawer.
- If there are NO handles above = UPPER drawer
- If there is 1 handle above = MIDDLE drawer
```
**结果**: ❌ 模型错误认为是 MIDDLE 抽屉

### 版本3 - 看上方结构 (成功) ✅
```
To determine which drawer is open, look at what is ABOVE the open drawer:
- If there is NO drawer structure above the open drawer (just wall/ceiling) = UPPER drawer
- If there is ONE closed drawer above = MIDDLE drawer
```

---

## 成功 Prompt (完整版)

```
Look at this cabinet image carefully.

HOW TO DETERMINE WHICH DRAWER IS OPEN:
- The cabinet has THREE drawer levels: UPPER (top), MIDDLE (center), BOTTOM.
- To identify which drawer is open, look at what is ABOVE the open drawer:
  * If there is NO drawer structure above the open drawer (just wall/ceiling) = UPPER drawer
  * If there is ONE closed drawer above = MIDDLE drawer  
  * If there are TWO closed drawers above = BOTTOM drawer

Please analyze:
1. Can you see an open drawer (extended outward with visible interior)?
2. Is there any drawer-like structure (closed drawer panel) ABOVE the open drawer?
3. If NO drawer structure is above the open part, then it must be the UPPER (first) drawer.

Which drawer is open: UPPER, MIDDLE, or BOTTOM?
```

---

## 模型回答 (Qwen2.5-VL-7B-Instruct)

```
1. Can you see an open drawer (extended outward with visible interior)?
   - Yes, there is a drawer that appears to be extended outward and its interior is visible.

2. Is there any drawer-like structure (closed drawer panel) above the open drawer?
   - No, there is no drawer-like structure above the open drawer. 
     The area above the open drawer shows just the wall and ceiling.

3. If NO drawer structure is above the open part, then it must be the UPPER (first) drawer.
   - Since there is no drawer structure above the open drawer, 
     we can conclude that the open drawer is the UPPER drawer.

Therefore, the open drawer is the **UPPER** drawer.
```

---

## 对比测试结果

| 模型 | Prompt 版本 | 识别结果 | 正确性 |
|------|------------|----------|--------|
| Qwen2.5-VL-7B | 版本1 (简单) | 都关闭 | ❌ |
| Qwen2.5-VL-7B | 版本2 (数把手) | MIDDLE | ❌ |
| **Qwen2.5-VL-7B** | **版本3 (看结构)** | **UPPER** | ✅ |
| Qwen3-VL-8B | 版本3 (看结构) | MIDDLE | ❌ |

---

## 结论

1. **Prompt 设计很重要** - "看上方有没有抽屉结构" 比 "数把手" 更有效
2. **Qwen2.5-VL-7B 表现更好** - 对这个模拟环境的理解优于 Qwen3-VL-8B
3. **图像裁剪有帮助** - 只保留柜子区域比完整图片效果更好
