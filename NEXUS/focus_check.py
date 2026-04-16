import cv2  # 导入OpenCV库，用于图像处理
import numpy as np  # 导入numpy库，用于矩阵运算和数值处理
import os  # 导入os库，用于文件和目录操作
import sys  # 导入sys库，用于获取命令行参数

def cv_imread(file_path):  # 定义函数：支持中文路径的图片读取
    """支持中文路径的读取"""
    # 使用numpy从文件中读取原始数据，再通过OpenCV解码为图像
    cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
    return cv_img  # 返回读取到的图像数据

def get_focus_score(image):  # 定义函数：计算图像的对焦得分
    """
    计算图像的对焦得分（拉普拉斯方差法）
    """
    # 1. 统一分辨率以消除像素数量对得分的影响
    resized = cv2.resize(image, (640, 480))  # 将图像统一缩放至640x480
    # 2. 灰度化
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)  # 将彩色图转换为灰度图
    # 3. 计算拉普拉斯算子的方差
    # cv2.Laplacian 执行二阶导数运算，提取高频边缘
    # .var() 计算结果的方差，方差越大说明图像越清晰
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score  # 返回计算出的锐度得分

def check_focus(file_path, threshold=100):  # 定义函数：判断图片是否对上焦
    """
    判断图片是否对上焦
    对上焦输出 1，对不上输出 0
    """
    if not os.path.exists(file_path):  # 判断图片文件是否存在
        print(f"错误: 找不到文件 {file_path}")  # 打印错误提示
        return 0  # 文件不存在，返回0（未对焦）
    
    img = cv_imread(file_path)  # 调用自定义函数读取图片
    if img is None:  # 如果图片读取失败
        print(f"错误: 无法解析图片 {file_path}")  # 打印错误提示
        return 0  # 解析失败，返回0（未对焦）
    
    score = get_focus_score(img)  # 调用函数计算对焦得分
    print(f"图像锐度得分: {score:.2f}")  # 打印计算出的具体得分
    
    # 阈值判断：100 是一个经验值，对于清晰的图像通常会远高于此
    # 如果得分大于等于阈值，返回1（已对焦），否则返回0（未对焦）
    if score >= threshold:  # 判断得分是否达到阈值
        return 1  # 达到阈值，返回1
    else:  # 未达到阈值
        return 0  # 未达到阈值，返回0

if __name__ == "__main__":  # 程序入口
    # 1. 优先尝试从命令行参数读取路径
    if len(sys.argv) > 1:  # 如果命令行参数个数大于1
        target_image = sys.argv[1]  # 获取第一个命令行参数作为图片路径
    else:  # 如果没有提供命令行参数
        # 2. 如果没有命令行参数，则提示用户手动输入
        print("请输入图片路径 (例如: laoda.jpg):")  # 打印提示语
        target_image = input().strip()  # 获取用户输入并去除两端空格
        
    # 如果用户没输入任何内容，默认使用 laoda.jpg
    if not target_image:  # 判断路径是否为空
        target_image = 'laoda.jpg'  # 设置默认图片为laoda.jpg
        
    result = check_focus(target_image)  # 调用函数检测对焦情况
    print(f"检测结果: {result}")  # 打印最终的检测结果 (1 或 0)

## 注：拉普拉斯方差法利用二阶导数的方法来判断图像的锐度
## 再通过方差来考察尖锐的点的分布是否足够广泛，如果锐点足够广泛，则说明图像已经对上焦
