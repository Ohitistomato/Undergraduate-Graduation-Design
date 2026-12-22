import cv2
import numpy as np
import pandas as pd
from skimage import measure
from skimage.morphology import disk, opening, closing
from scipy.ndimage import binary_fill_holes
import os

contact_col = []
for i in ["R", "G", "B", "E"]:
    for j in range(1, 9):
        col = i + str(j)
        contact_col.append(col)


def create_circular_mask(diameter):
    """生成一个圆形模板（掩码），尺寸为 diameter x diameter"""
    radius = diameter // 2
    Y, X = np.ogrid[:diameter, :diameter]
    dist_from_center = np.sqrt((X - radius) ** 2 + (Y - radius) ** 2)
    mask = dist_from_center <= radius
    return mask.astype(np.float32)


def rearrange_centers(centers, sample_rows, sample_cols):
    """
    对质心点进行重排，将点按行（先按 y 坐标排序，再按 x 坐标排序）排列成 sample_rows x sample_cols 的网格
    """
    centers_sorted = sorted(centers, key=lambda x: x[1])
    new_centers = []
    # 将所有质心分成 sample_rows 组
    rows = np.array_split(centers_sorted, sample_rows)
    for row in rows:
        row_sorted = sorted(row, key=lambda x: x[0])
        new_centers.extend(row_sorted)
    return new_centers


def process_image(image_path, sample_rows, sample_cols, debug=False, patch_size=25):
    """
    处理单幅图像：
      - 图像预处理、阈值分割、形态学处理
      - 提取样本点中心并重排
      - 从 RGB, HSV, LAB 三个颜色空间提取每个样本点局部区域的平均值
    返回样本点坐标及各颜色空间均值
    """
    # 读取图像，OpenCV默认BGR
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError("无法读取图像：" + image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # 高斯滤波
    filtered_rgb = cv2.GaussianBlur(image_rgb, (3, 3), 1)
    h, w = image_rgb.shape[:2]
    # 阈值分割：对蓝色通道（第三通道）进行处理
    G_channel = filtered_rgb[:, :, 1]
    thresh_val = int(0.97 * 255)
    _, BW = cv2.threshold(G_channel, thresh_val, 255, cv2.THRESH_BINARY)
    BW = BW.astype(np.uint8)
    # if debug:
    #     # 显示分割结果调试用（可选）
    #     cv2.imshow("BW", BW)
    #     cv2.waitKey(10000)
    # 形态学处理：先开运算，再闭运算，重复两次
    selem = disk(2)
    morph = closing(BW, selem)
    morph = closing(morph, selem)
    # morph = closing(morph, selem)
    # morph = opening(morph, selem)

    # 先对反转图像填充孔洞，再反转回来
    inv_morph = np.logical_not(morph.astype(bool))
    filled = binary_fill_holes(inv_morph)
    filled = np.logical_not(filled)
    BW_filled = (filled.astype(np.uint8)) * 255

    labels = measure.label(BW_filled, connectivity=2)
    props = measure.regionprops(labels)

    # 创建一个全零数组用于存储有效区域
    BW_final = np.zeros_like(BW_filled)
    for prop in props:
        if prop.area >= 4000:  # 只保留面积>=4000的区域
            BW_final[labels == prop.label] = 255

    if debug:
        cv2.imshow("BW_final", BW_final)
        cv2.waitKey(12000)

    # 提取连通域质心 - 注意这里应该直接使用BW_final==0来找样本点区域
    labels2 = measure.label(BW_final == 0, connectivity=2)  # 样本点是黑色区域
    props2 = measure.regionprops(labels2)
    centers = []
    min_area = 600  # 可进一步剔除面积过小的区域
    aspect_ratio_threshold=2
    for prop in props2:
        min_row, min_col, max_row, max_col = prop.bbox

        # 1. 计算长宽比
        width = max_col - min_col
        height = max_row - min_row
        if width == 0 or height == 0:
            continue  # 避免除以零错误
        aspect_ratio = max(width / height, height / width)

        # 长宽比超过阈值则剔除
        if aspect_ratio > aspect_ratio_threshold or aspect_ratio<1/aspect_ratio_threshold:
            continue

        # min_row, min_col, max_row, max_col = prop.bbox
        # connect_edge= (min_col <= 0) or (max_col >= w) or (min_row <= 0) or (max_row >= h)
        if prop.area > min_area:
            centers.append((prop.centroid[1], prop.centroid[0]))

    # 先标记连通区域，剔除面积小于400的区域
    # labels = measure.label(BW_filled, connectivity=2)
    # props = measure.regionprops(labels)
    # valid_mask = np.zeros(BW_filled.shape, dtype=bool)
    # for prop in props:
    #     if prop.area >= 4000:
    #         valid_mask[labels == prop.label] = True
    # BW_final = (valid_mask.astype(np.uint8)) * 255
    # if debug:
    #     # 显示分割结果调试用（可选）
    #     cv2.imshow("BW_final", BW_final)
    #     cv2.waitKey(12000)
    #
    # # 提取连通域质心
    # labels2 = measure.label(BW_final==0, connectivity=2)
    # props2 = measure.regionprops(labels2)
    # centers = []
    # min_area = 100  # 可进一步剔除面积过小的区域
    # # print(len(prop2))
    # for prop in props2:
    #     if prop.area > min_area:
    #         # 注意：prop.centroid返回 (row, col)，转换为 (x, y)
    #         centers.append((prop.centroid[1], prop.centroid[0]))
    # # print(centers)

    if len(centers) != sample_rows * sample_cols:
        raise ValueError(
            "提取的样本点数目与预期不符，预期 {} 个点，但检测到 {} 个点".format(sample_rows * sample_cols, len(centers)))
    # 对质心排序重排
    centers_sorted = rearrange_centers(centers, sample_rows, sample_cols)
    # 创建圆形模板（掩码）
    mask = create_circular_mask(patch_size)
    # 提取各颜色空间特征
    RGB_Average = []
    half = patch_size // 2
    h, w, _ = image_rgb.shape
    for center in centers_sorted:
        x, y = int(round(center[0])), int(round(center[1]))

        # 边界检查
        x1 = max(x - half, 0)
        y1 = max(y - half, 0)
        x2 = min(x + half + 1, w)
        y2 = min(y + half + 1, h)
        patch_rgb = image_rgb[y1:y2, x1:x2, :]

        # 若裁剪区域尺寸不足，则跳过该点
        if patch_rgb.shape[0] != patch_size or patch_rgb.shape[1] != patch_size:
            continue

        patch_rgb = patch_rgb.astype(np.float32)

        sum_mask = np.sum(mask)
        rgb_mean = [np.sum(patch_rgb[:, :, i] * mask) / sum_mask for i in range(3)]

        RGB_Average.append(rgb_mean)

    return centers_sorted, RGB_Average


def process_before_after(before_path, after_path, sample_rows, sample_cols, output_excel, debug=False):
    """
    对“反应前”和“反应后”两幅图像进行处理，仅计算 RGB 颜色均值差异，
    同时计算欧式距离 sqrt(R_diff^2 + G_diff^2 + B_diff^2)，
    最后将结果保存到 Excel 文件中。
    """
    centers, rgb_before = process_image(before_path, sample_rows, sample_cols, debug)
    _, rgb_after = process_image(after_path, sample_rows, sample_cols, debug)
    # print(rgb_before)
    # 计算 RGB 差异
    diff_rgb = np.abs(np.array(rgb_after) - np.array(rgb_before))
    # 计算欧式距离
    euclidean = np.sqrt(np.sum(np.square(diff_rgb), axis=1))

    # 构造 DataFrame 保存数据
    # df_coords = pd.DataFrame(centers, columns=['x', 'y'])
    df_rgb = pd.DataFrame(diff_rgb, columns=['R_diff', 'G_diff', 'B_diff'])
    df_euclidean = pd.DataFrame(euclidean, columns=['Euclidean'])
    # df = pd.concat([df_coords, df_rgb, df_euclidean], axis=1)
    df_rgb_after=pd.DataFrame(rgb_after,columns=["R","G","B"])
    df = pd.concat([df_rgb_after,df_rgb,df_euclidean], axis=1)
    # df.to_excel(output_excel, index=False)
    # print("特征数据已保存到", output_excel)
    datalist = pd.DataFrame(df.T.values.flatten().reshape(1, -1), index=None).round(2)
    return datalist


if __name__ == "__main__":
    path = r"E:\code_Files\本科毕业设计\data\\"
    # 示例：假设有两幅图像，分别为反应前和反应后
    test_number =None
    if test_number:
        path_add = "芳樟醇氧化物\\"
        before_image_path = path + path_add + "%s-1.jpg" % str(test_number)  # 修改为实际路径
        after_image_path = path + path_add + "%s-2.jpg" % str(test_number)  # 修改为实际路径
        sample_rows = 2
        sample_cols = 4

        # 处理图像，保存特征到 Excel
        output_excel = "feature_%s.xlsx" % str(test_number)
        # try:
        process_before_after(before_image_path, after_image_path, sample_rows, sample_cols, output_excel, debug=True)
    else:
        ser_data = None
        percent=1
        for j in ["苯甲醛\\", "芳樟醇氧化物\\", "癸醛\\", "己烯醛\\", "水杨酸甲酯\\", "香叶醇\\"]:

            for i in range(1, 121):

                before_image_path = path + j + "%s-1.jpg" % str(i)  # 修改为实际路径
                after_image_path = path + j + "%s-2.jpg" % str(i)  # 修改为实际路径
                sample_rows = 2
                sample_cols = 4
                if not os.path.isdir(j[:-1]):
                    os.mkdir(j[:-1])
                # 处理图像，保存特征到 Excel
                output_excel = ".\\" + j + "feature_%s.xlsx" % str(i)
                # try:
                sample_data = process_before_after(before_image_path, after_image_path, sample_rows, sample_cols,
                                                   output_excel)
                print("\r当前进度：%d/720"%percent,end='')
                percent+=1
                if type(ser_data) == None:
                    ser_data = sample_data
                else:
                    ser_data = pd.concat([ser_data, sample_data])
        save_excel_name = "test1.xlsx"
        ser_data.to_excel(save_excel_name, index=False,header=False)
    # except Exception as e:
    #     print("处理过程中出现错误：", e)
