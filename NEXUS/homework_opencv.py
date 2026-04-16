import cv2  # 导入OpenCV库，用于图像处理
import numpy as np  # 导入numpy库，用于矩阵运算和数值处理
import os  # 导入os库，用于文件和目录操作
import zipfile  # 导入zipfile库，用于文件压缩打包

def cv_imread(file_path):  # 定义函数：支持中文路径的图片读取
    """支持中文路径的读取"""
    # 使用numpy从文件中读取原始数据，再通过OpenCV解码为图像
    cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
    return cv_img  # 返回读取到的图像数据

def cv_imwrite(file_path, img):  # 定义函数：支持中文路径的图片保存
    """支持中文路径的保存"""
    # 将图像编码为jpg格式的数据流，再使用numpy写入文件
    cv2.imencode('.jpg', img)[1].tofile(file_path)

def process_images(input_path):  # 定义主处理函数
    """执行所有图像处理任务"""
    if not os.path.exists(input_path):  # 判断输入图片是否存在
        print(f"错误: 找不到输入图片 {input_path}")  # 打印错误提示
        print("正在生成测试图片以演示程序功能...")  # 提示生成测试图
        img = np.zeros((500, 500, 3), dtype=np.uint8)  # 创建一个500x500的黑色画布
        cv2.putText(img, "Test Image", (100, 250), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)  # 在图上写字
        noise = np.random.normal(0, 20, img.shape).astype(np.uint8)  # 生成高斯噪声
        img = cv2.add(img, noise)  # 将噪声叠加到图片上
        cv_imwrite(input_path, img)  # 保存生成的测试图
    else:  # 如果图片存在
        img = cv_imread(input_path)  # 调用自定义函数读取图片

    if img is None:  # 如果读取失败（格式不支持或文件损坏）
        print("错误: 无法读取图片。")  # 打印错误提示
        return  # 退出函数

    output_dir = 'outputs'  # 设置输出结果的文件夹名称
    if not os.path.exists(output_dir):  # 如果文件夹不存在
        os.makedirs(output_dir)  # 创建文件夹

    print("正在进行滤波处理...")  # 打印进度提示
    # 1. 滤波比较
    gaussian = cv2.GaussianBlur(img, (5, 5), 0)  # 执行高斯滤波：5x5核，自动计算标准差
    median = cv2.medianBlur(img, 5)  # 执行中值滤波：5x5窗口，取中值
    box = cv2.boxFilter(img, -1, (5, 5))  # 执行方框滤波：-1表示输出与原图深度一致
    mean = cv2.blur(img, (5, 5))  # 执行均值滤波：5x5窗口求平均值

    cv_imwrite(os.path.join(output_dir, '1_高斯滤波.jpg'), gaussian)  # 保存高斯滤波结果
    cv_imwrite(os.path.join(output_dir, '1_中值滤波.jpg'), median)  # 保存中值滤波结果
    cv_imwrite(os.path.join(output_dir, '1_方框滤波.jpg'), box)  # 保存方框滤波结果
    cv_imwrite(os.path.join(output_dir, '1_均值滤波.jpg'), mean)  # 保存均值滤波结果

    print("正在进行混合滤波降噪...")  # 打印进度提示
    # 2. 混合滤波降噪 (结合中值去椒盐和高斯去高斯噪声)
    denoised = cv2.medianBlur(img, 5)  # 先用中值滤波去除离散噪点
    denoised = cv2.GaussianBlur(denoised, (5, 5), 0)  # 再用高斯滤波平滑背景
    cv_imwrite(os.path.join(output_dir, '2_混合滤波降噪.jpg'), denoised)  # 保存混合降噪结果

    print("正在进行二值化处理...")  # 打印进度提示
    # 3. 二值化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 将彩色图转换为灰度图
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)  # 以127为界，大于变白(255)，小于变黑(0)
    cv_imwrite(os.path.join(output_dir, '3_二值化处理.jpg'), binary)  # 保存二值化结果

    print("正在进行形态学和边缘检测处理...")  # 打印进度提示
    # 4. 腐蚀、膨胀、Canny、Sobel
    kernel = np.ones((5, 5), np.uint8)  # 创建5x5的全1矩阵作为形态学核
    erosion = cv2.erode(img, kernel, iterations=1)  # 腐蚀操作：变瘦，消除细小杂质
    dilation = cv2.dilate(img, kernel, iterations=1)  # 膨胀操作：变胖，连接断开区域
    canny = cv2.Canny(img, 100, 200)  # Canny边缘检测：阈值100和200
    
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)  # 计算水平方向的Sobel梯度
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)  # 计算垂直方向的Sobel梯度
    sobel = cv2.magnitude(sobelx, sobely)  # 合并两个方向的梯度幅值
    sobel = np.uint8(np.absolute(sobel))  # 取绝对值并转换为8位无符号整数

    cv_imwrite(os.path.join(output_dir, '4_腐蚀操作.jpg'), erosion)  # 保存腐蚀结果
    cv_imwrite(os.path.join(output_dir, '4_膨胀操作.jpg'), dilation)  # 保存膨胀结果
    cv_imwrite(os.path.join(output_dir, '4_Canny算子.jpg'), canny)  # 保存Canny结果
    cv_imwrite(os.path.join(output_dir, '4_Sobel算子.jpg'), sobel)  # 保存Sobel结果

    print("正在生成铅笔画效果...")  # 打印进度提示
    # 5. 铅笔画效果 (混合处理)
    # 灰度 -> 反色 -> 高斯模糊 -> 颜色减淡混合
    inv_gray = 255 - gray  # 对灰度图取反（黑变白，白变黑）
    blurred_inv = cv2.GaussianBlur(inv_gray, (21, 21), 0)  # 对反色图进行强力模糊
    pencil_sketch = cv2.divide(gray, 255 - blurred_inv, scale=256)  # 使用颜色减淡公式混合，生成线条效果
    cv_imwrite(os.path.join(output_dir, '5_铅笔画效果.jpg'), pencil_sketch)  # 保存铅笔画结果

    print(f"所有处理完成，结果已保存至 {output_dir} 目录。")  # 打印完成提示

def create_zip(source_dir, output_filename):  # 定义函数：打包文件
    """打包源码和处理后的图片"""
    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:  # 创建压缩文件对象
        zipf.write('homework_opencv.py')  # 将源码文件添加到压缩包
        for root, dirs, files in os.walk(source_dir):  # 遍历输出目录下的所有文件
            for file in files:  # 循环文件列表
                zipf.write(os.path.join(root, file))  # 将每个结果图添加到压缩包
    print(f"已生成压缩包: {output_filename}")  # 打印打包完成提示

if __name__ == "__main__":  # 程序入口
    # 优先处理 laoda.jpg
    possible_inputs = ['laoda.jpg', 'input.jpg', '图1.jpg', 'image1.jpg', '1.jpg']  # 定义候选文件名列表
    input_file = 'laoda.jpg'  # 设置默认文件名
    
    for f in possible_inputs:  # 遍历候选列表
        if os.path.exists(f):  # 如果文件存在
            input_file = f  # 更新输入文件名为当前找到的文件
            break  # 停止查找
            
    process_images(input_file)  # 执行图像处理流程
    create_zip('outputs', 'homework_results.zip')  # 执行打包流程
