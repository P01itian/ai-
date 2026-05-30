# -*- coding: utf-8 -*-
import sys
import os
import locale
import time
import httpx
import keyboard
import pyautogui
import pyperclip
import cv2
import numpy as np
from PIL import ImageGrab
from openai import OpenAI
from openai import APITimeoutError, APIConnectionError, APIError

# 强制编码
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
os.environ["PYTHONIOENCODING"] = "utf-8"
try:
    locale.setlocale(locale.LC_ALL, 'zh_CN.UTF-8')
except:
    pass

# 清理代理环境变量
for var in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
            'all_proxy', 'ALL_PROXY', 'no_proxy', 'NO_PROXY']:
    os.environ.pop(var, None)

# ======================== 用户配置 ========================
DEEPSEEK_API_KEY = "sk-" #输入你的deepseekapi
SCREEN_REGION = (320, 478, 480, 900)            # 截图区域
MODEL_NAME = "deepseek-chat"                  # DeepSeek 模型
OUTPUT_MODE = 'auto_enter'                    # 每个词后自动回车
PAUSE_BETWEEN_WORDS = 0.5                     # 词间隔（秒）
MAX_TEXT_LEN = 600                            # 发送文本最大长度
API_TIMEOUT = httpx.Timeout(30.0, read=60.0)  # API 超时
# =========================================================

# ---------- 自动申请管理员权限 ----------
try:
    import pyuac
    if not pyuac.isUserAdmin():
        print("正在请求管理员权限...")
        pyuac.runAsAdmin()
        sys.exit()
except ImportError:
    print("提示：未安装 pyuac，请以管理员身份运行此脚本。")

# ---------- 初始化 EasyOCR（正确写法）----------
print("正在初始化 EasyOCR（首次运行会自动下载模型）...")
try:
    import easyocr
    # Reader 初始化不接受 beamWidth/decoder，这些参数应在 readtext 中传入
    reader = easyocr.Reader(
        ['ch_sim', 'en'],
        gpu=False,
        model_storage_directory=None,
        download_enabled=True,
        verbose=False
    )
    print("EasyOCR 就绪。")
except Exception as e:
    print(f"OCR 初始化失败：{e}")
    print("请检查网络连接，或手动下载模型到 ~/.EasyOCR/model 目录")
    sys.exit(1)

# ---------- 初始化 DeepSeek 客户端 ----------
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
    timeout=API_TIMEOUT,
    max_retries=1
)

# ---------- 记忆模块 ----------
sent_words = set()

def reset_memory():
    global sent_words
    sent_words.clear()
    print("\n【记忆重置】已开启新的一轮。")

# ---------- 图像预处理函数 ----------
def preprocess_image(pil_img):
    """对 PIL 图像进行灰度化 + CLAHE 增强，返回 numpy 灰度图"""
    img_np = np.array(pil_img)
    if len(img_np.shape) == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    return enhanced

# ---------- 主流程 ----------
def capture_and_guess():
    print("\n[触发] 立即截图...")
    print(f"[1] 截图区域：{SCREEN_REGION}")
    img = ImageGrab.grab(bbox=SCREEN_REGION)
    # 预处理
    processed = preprocess_image(img)
    cv2.imwrite("preprocessed.png", processed)  # 调试用
    print("[2] OCR 识别中（已应用图像增强）...")
    # 在 readtext 中传入高精度参数
    result = reader.readtext(
        processed,
        detail=0,                     # 只返回文字
        paragraph=False,              # 不合并段落
        decoder='beamsearch',         # 使用 beam search 解码
        beamWidth=5                   # 束宽度，值越大越精确（稍慢）
    )
    if not result:
        print("未识别到任何文字，请检查截图区域。")
        return None
    extracted_text = "\n".join(result)
    if len(extracted_text) > MAX_TEXT_LEN:
        extracted_text = extracted_text[:MAX_TEXT_LEN] + "..."
    print("识别文字（前200字符）：\n", extracted_text[:200])

    print("[3] 调用 DeepSeek API...")
    prompt = f"""你是一个猜词游戏助手。屏幕上显示了一些词语以及它们与某个“目标词”的关联程度（数值越高表示越相关）。
重要规则：
1. 屏幕上列出的词语都是玩家已经猜过的词，**目标词不能是这些词中的任何一个**。
2. 识别出的文字可能有微小错误，请先合理纠正（例如“苹累”可能是“苹果”）。
任务：根据这些提示词和关联程度，推断出**五个最可能的目标词**（必须是全新的、不在上面列表中的词）。
输出格式：只输出五个词，每行一个，不要有任何额外解释。

识别到的内容（词 + 数值）：
{extracted_text}
"""
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "你只输出五个词，每行一个，绝不输出用户消息中已出现的任何词。"},
                    {"role": "user", "content": prompt}
                ]
            )
            raw = response.choices[0].message.content.strip()
            words = [line.strip() for line in raw.splitlines() if line.strip()]
            if len(words) > 5:
                words = words[:5]
            print("API 推测结果：", words)
            return words
        except (APITimeoutError, APIConnectionError, APIError) as e:
            print(f"API 失败（尝试 {attempt+1}/2）: {type(e).__name__}: {e}")
            if attempt == 0:
                time.sleep(1.5)
            else:
                return None
        except Exception as e:
            print(f"未知错误: {e}")
            return None

def output_words(words):
    if not words:
        return
    new_words = [w for w in words if w not in sent_words]
    if not new_words:
        print("所有推测的词都已发送过，无新词可输出。")
        return
    print(f"\n即将输出 {len(new_words)} 个新词（已过滤 {len(words)-len(new_words)} 个重复词）")
    print("请将鼠标光标移到游戏输入框位置...")
    time.sleep(2)
    for idx, word in enumerate(new_words):
        pyperclip.copy(word)
        pyautogui.hotkey('ctrl', 'v')
        print(f"已粘贴: {word}")
        sent_words.add(word)
        if OUTPUT_MODE == 'auto_enter':
            time.sleep(0.5)
            pyautogui.press('enter')
            print("  (自动回车)")
            if idx < len(new_words) - 1:
                time.sleep(PAUSE_BETWEEN_WORDS)
        else:
            print("  --- 请按 Enter 继续下一个词 ---")
            keyboard.wait('enter')

def on_f9():
    words = capture_and_guess()
    if words:
        output_words(words)
    else:
        print("本次分析失败，请按 F9 重试")

def on_f8():
    reset_memory()

def main():
    print("=" * 50)
    print("猜词游戏助手 - 高精度 OCR 版（参数已修正）")
    print(f"截图区域：{SCREEN_REGION}")
    print("按 F7 → 截图分析并输出未发送过的新词")
    print("按 F8 → 重置记忆，开启新的一轮")
    print("按 ESC → 退出程序")
    print("=" * 50)
    keyboard.add_hotkey('f7', on_f9)
    keyboard.add_hotkey('f8', on_f8)
    keyboard.wait('esc')

if __name__ == "__main__":
    main()
