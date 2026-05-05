"""
验证推理引擎是否正常工作
用法: 在项目根目录执行 python scripts/test_engine.py
"""
import sys
from pathlib import Path

# 把项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from app.inference.engine import InferenceEngine


def test_single_image():
    """用一张随机图片测试推理"""
    print("=" * 50)
    print("测试1: 单图推理")
    print("=" * 50)

    engine = InferenceEngine()

    if engine.model is None:
        print("❌ 模型未加载（可能ultralytics未安装），跳过推理测试")
        print("\n安装方法: pip install ultralytics torch")
        return False

    # 生成一张模拟图片 (640x480 BGR)
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    results = engine.infer(frame, min_confidence=0.1)
    print(f"  模型: {engine.model_name}")
    print(f"  设备: {engine.device}")
    print(f"  检测结果数: {len(results)}")
    print("✅ 单图推理通过")

    # 用真实摄像头测试（如果有的话）
    return True


def test_webcam():
    """用电脑摄像头实时测试"""
    print("\n" + "=" * 50)
    print("测试2: 摄像头实时推理 (按 q 退出)")
    print("=" * 50)

    engine = InferenceEngine()
    if engine.model is None:
        print("❌ 模型未加载，跳过")
        return

    cap = cv2.VideoCapture(0)  # 0 = 默认摄像头
    if not cap.isOpened():
        print("⚠️  未检测到摄像头，跳过")
        return

    print("运行中... 按 q 键退出")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = engine.infer(frame, min_confidence=0.5)

        # 画框
        for det in results:
            b = det["box"]
            cv2.rectangle(frame, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), (0, 255, 0), 2)
            cv2.putText(frame, f"{det['class']} {det['confidence']:.2f}",
                        (int(b["x1"]), int(b["y1"]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("YOLO 实时推理", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ 摄像头推理通过")


def test_performance():
    """简单性能测试"""
    print("\n" + "=" * 50)
    print("测试3: 性能基准")
    print("=" * 50)

    engine = InferenceEngine()
    if engine.model is None:
        return

    import time

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # 预热
    for _ in range(5):
        engine.infer(frame)

    # 基准测试
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        engine.infer(frame)
        times.append((time.perf_counter() - t0) * 1000)  # ms

    avg = sum(times) / len(times)
    fps = 1000 / avg
    print(f"  平均推理时间: {avg:.1f}ms")
    print(f"  理论FPS: {fps:.1f}")
    print(f"  设备: {engine.device}")
    print("✅ 性能测试完成")


if __name__ == "__main__":
    print("\n🚀 YOLO 推理引擎验证\n")

    test_single_image()
    test_performance()
    test_webcam()

    print("\n" + "=" * 50)
    print("  验证完成!")
    print("=" * 50)