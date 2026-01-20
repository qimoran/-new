"""
双目避障检测模块（图片版）
输入：3280x2464 双目图片
输出：前方障碍物距离(m)，是否有障碍物(bool)
"""
import cv2
import numpy as np

# ===================== 相机参数（3280x2464 原始标定） =====================
PROC_SIZE = (3280, 2464)

# 内参
left_camera_matrix = np.array([[2434.7, 0, 1631.4],
                                [0, 2431.3, 1292.3],
                                [0, 0, 1]], dtype=np.float64)
left_distortion = np.array([[-0.0140, 0.0106, 6.1631e-05, -4.2932e-04, 0]])

right_camera_matrix = np.array([[2440.4, 0, 1589.5],
                                 [0, 2436.7, 1240.4],
                                 [0, 0, 1]], dtype=np.float64)
right_distortion = np.array([[-0.0268, 0.0571, 2.5830e-05, 5.5507e-04, 0]])

# 外参
R = np.array([[1, -0.0034, -0.0010],
              [0.0034, 1.0000, -0.0025],
              [0.0010, 0.0025, 1]], dtype=np.float64)
T = np.array([[-60.2399], [0.2534], [0.8494]], dtype=np.float64)

# 立体校正
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    left_camera_matrix, left_distortion,
    right_camera_matrix, right_distortion,
    PROC_SIZE, R, T,flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
)
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    left_camera_matrix, left_distortion, R1, P1, PROC_SIZE, cv2.CV_16SC2
)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    right_camera_matrix, right_distortion, R2, P2, PROC_SIZE, cv2.CV_16SC2
)


