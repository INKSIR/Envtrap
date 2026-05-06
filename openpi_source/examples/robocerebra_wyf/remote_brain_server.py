import uvicorn
from fastapi import FastAPI, Request
import numpy as np
import cv2
import base64
import json
import sys
import os
import torch

# --- 1. 加载 Planner 模块 ---
# 假设 high_qwen 文件夹在这个脚本旁边
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
HIGH_QWEN_DIR = os.path.join(THIS_DIR, "high_qwen")  # [新增] 定义子目录路径

# 1. 把当前目录加入路径
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

# 2. [关键] 把 high_qwen 子目录也加入路径
if HIGH_QWEN_DIR not in sys.path:
    sys.path.insert(0, HIGH_QWEN_DIR)

from high_qwen.planner import MemPlanner
from high_qwen.planner import MemPlanner
import pathlib

# ========= 新增：无记忆的 Planner 包装器 =========
class StatelessPlanner:
    """
    每次调用 infer_once 都：
    1. reset_episode（清空记忆）
    2. push 当前两张图
    3. 调一次 infer
    """
    def __init__(self, model_dir: str, init_instruction: str = "placeholder"):
        self.run_dir = pathlib.Path("./server_logs")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # 内部仍然用原来的 MemPlanner，但只用来做单步推理
        self.inner = MemPlanner(
            model_dir=model_dir,
            instruction=init_instruction,
            n_recent=8,
            d_merge=6,
            k_max=16
        )
        # 当前任务指令（由 /reset 改）
        self.instruction = init_instruction

    def reset_task(self, instruction: str):
        """只更新任务文字，不保留历史记忆"""
        self.instruction = instruction

    def infer_once(self, img_front, img_left):
        """
        不带记忆，单步推理：
        - 清空 episode
        - 用当前 instruction + 当前两张图 推理一次
        """
        # 每次都从零开始一个 episode
        self.inner.reset_episode(
            instruction=self.instruction,
            run_dir=self.run_dir
        )
        # 只推入当前帧
        self.inner.push_rgb(img_front, img_left)
        # 立刻推理
        new_prompt = self.inner.infer()
        return new_prompt
# ==========================================

app = FastAPI()

# 全局 Planner 实例
planner = None

# 配置参数 (你可以根据需要修改)
QWEN_PATH = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct" 
HL_INTERVAL = 16

@app.on_event("startup")
def load_model():
    global planner
    print("正在加载 Qwen Stateless Planner...")
    # 这里就不再单独建 dummy_run_dir 了，在 StatelessPlanner 里已经建过
    planner = StatelessPlanner(
        model_dir=QWEN_PATH,
        init_instruction="placeholder"
    )
    print("✅ 模型加载完毕（无记忆模式），服务就绪！")

def decode_image(base64_string):
    """将 Base64 字符串转回 OpenCV 图片"""
    img_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

@app.post("/reset")
async def reset_episode(request: Request):
    """重置当前任务指令（无记忆版本，不再保留历史）"""
    data = await request.json()
    instruction = data.get("instruction", "do something")

    # 无记忆模式：只更新任务描述，具体每步在 infer 时会 reset_episode
    planner.reset_task(instruction)

    print(f"🔄 已更新任务指令（无记忆模式）: {instruction}")
    return {"status": "ok"}

@app.post("/infer")
async def infer(request: Request):
    """无记忆版本：每次只用当前两张图 + 当前任务指令 推理一次"""
    data = await request.json()

    # 1. 解码图片（保持你现有 decode_image 行为）
    img_front = decode_image(data['img_front'])
    img_left  = decode_image(data['img_left'])

    # 2. 无记忆单步推理：StatelessPlanner 内部会先 reset_episode 再 push + infer
    new_prompt = planner.infer_once(img_front, img_left)

    # 3. （可选）只有在模型确实输出了指令时，保存当前两张图 + 指令
    if new_prompt:
        print(f"🧠 思考结果: {new_prompt}")
        try:
            global_images_dir = "/data/LFT-W01_data/lhs_data/qwen_server_images"
            os.makedirs(global_images_dir, exist_ok=True)

            # 这里没有 step 了，可以用时间戳或自增计数，你也可以自己加一个全局 counter
            import time
            ts = int(time.time())
            step_dir = os.path.join(global_images_dir, f"ts_{ts}")
            os.makedirs(step_dir, exist_ok=True)

            front_path = os.path.join(step_dir, "front.jpg")
            left_path  = os.path.join(step_dir, "left.jpg")
            # decode_image 返回是 BGR，直接写
            cv2.imwrite(front_path, img_front)
            cv2.imwrite(left_path,  img_left)

            info = {
                "timestamp": ts,
                "instruction": new_prompt,
                "img_front": front_path,
                "img_left": left_path,
            }
            with open(os.path.join(step_dir, "info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)

            print(f"📸 已保存本次推理对应的两张图到: {step_dir}")
        except Exception as e:
            print(f"❌ 保存图片/信息失败: {e}")

    return {"instruction": new_prompt}



if __name__ == "__main__":
    # 启动服务，监听 8000 端口
    uvicorn.run(app, host="0.0.0.0", port=8000)
