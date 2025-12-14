"""
文字比对系统
基于深度学习的书法练习评分系统，包含文字分割、网格检测和文字比对功能
"""

from PIL import ImageFont, Image, ImageDraw
import cv2
import numpy as np
import onnxruntime as ort
import logging
import copy


class PaperSeg:
    """纸张分割类 - 用于检测和分割纸张区域"""

    def __init__(self, onnx_model):
        """
        初始化纸张分割模型
        
        Args:
            onnx_model: ONNX模型文件路径
        """
        # 创建推理会话，优先使用GPU
        self.session = ort.InferenceSession(
            onnx_model,
            providers=(["CUDAExecutionProvider", "CPUExecutionProvider"]),
        )
        # 根据模型输入类型确定数据类型
        self.ndtype = (
            np.half
            if self.session.get_inputs()[0].type == "tensor(float16)"
            else np.single
        )
        # 获取模型输入尺寸
        self.model_height, self.model_width = [
            x.shape for x in self.session.get_inputs()
        ][0][-2:]

    def __call__(self, im0, conf_threshold=0.4, iou_threshold=0.45, nm=32):
        """
        执行纸张分割
        
        Args:
            im0: 输入图像
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            nm: 掩码数量
            
        Returns:
            boxes: 检测框列表
            masks: 分割掩码列表
        """
        # 预处理图像
        im, ratio, (pad_w, pad_h) = self.preprocess(im0)
        # 模型推理
        preds = self.session.run(None, {self.session.get_inputs()[0].name: im})
        # 后处理
        boxes, masks = self.postprocess(
            preds,
            im0=im0,
            ratio=ratio,
            pad_w=pad_w,
            pad_h=pad_h,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            nm=nm,
        )
        return boxes, masks

    def preprocess(self, img):
        """
        图像预处理 - 调整尺寸、添加填充、归一化
        
        Args:
            img: 输入图像
            
        Returns:
            img_process: 预处理后的图像
            ratio: 缩放比例
            (pad_w, pad_h): 填充尺寸
        """
        # 获取原始图像尺寸
        original_shape = img.shape[:2]
        target_shape = (self.model_height, self.model_width)
        
        # 计算缩放比例
        scale_ratio = min(target_shape[0] / original_shape[0], target_shape[1] / original_shape[1])
        new_unpad = (int(round(original_shape[1] * scale_ratio)), int(round(original_shape[0] * scale_ratio)))
        
        # 计算填充尺寸
        pad_w = (target_shape[1] - new_unpad[0]) / 2
        pad_h = (target_shape[0] - new_unpad[1]) / 2
        
        # 调整图像尺寸
        if original_shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
            
        # 添加边框填充
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # 转换图像格式：HWC->CHW，BGR->RGB，归一化
        img = (
            np.ascontiguousarray(np.einsum("HWC->CHW", img)[::-1], dtype=self.ndtype)
            / 255.0
        )
        # 添加批次维度
        img_process = img[None] if len(img.shape) == 3 else img
        
        return img_process, (scale_ratio, scale_ratio), (pad_w, pad_h)

    def postprocess(
        self, preds, im0, ratio, pad_w, pad_h, conf_threshold, iou_threshold, nm=32
    ):
        """
        后处理模型输出
        
        Args:
            preds: 模型预测结果
            im0: 原始图像
            ratio: 缩放比例
            pad_w: 宽度填充
            pad_h: 高度填充
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            nm: 掩码数量
            
        Returns:
            all_boxes: 检测框列表
            all_masks: 分割掩码列表
        """
        # 解析模型输出：检测结果和原型掩码
        detection_output, protos = preds[0], preds[1]
        
        # 转置预测结果：bcn -> bnc
        detection_output = np.einsum("bcn->bnc", detection_output)
        # 基于置信度过滤检测结果
        detection_output = detection_output[np.amax(detection_output[..., 4:-nm], axis=-1) > conf_threshold]
        # 重组检测结果：[x, y, w, h, confidence, class, masks]
        detection_output = np.c_[
            detection_output[..., :4],
            np.amax(detection_output[..., 4:-nm], axis=-1),
            np.argmax(detection_output[..., 4:-nm], axis=-1),
            detection_output[..., -nm:],
        ]

        # 选择每个类别中置信度最高的检测结果
        best_detections = {}  # class_id -> best_detection
        for detection in detection_output:
            cls_id = int(detection[5])
            score = detection[4]
            if cls_id not in best_detections or score > best_detections[cls_id][4]:
                best_detections[cls_id] = detection

        all_boxes, all_masks = [], []
        
        # 处理每个类别的检测结果
        for cls_id, detection in best_detections.items():
            detection = detection[np.newaxis, ...]  # 添加批次维度
            
            # 转换坐标格式：(center_x, center_y, width, height) -> (x1, y1, x2, y2)
            detection[..., [0, 1]] -= detection[..., [2, 3]] / 2
            detection[..., [2, 3]] += detection[..., [0, 1]]
            # 调整坐标到原始图像尺寸
            detection[..., :4] -= [pad_w, pad_h, pad_w, pad_h]
            detection[..., :4] /= min(ratio)
            # 裁剪坐标到图像边界
            detection[..., [0, 2]] = detection[:, [0, 2]].clip(0, im0.shape[1])
            detection[..., [1, 3]] = detection[:, [1, 3]].clip(0, im0.shape[0])

            # 处理掩码
            masks = self.process_mask(
                protos[0], detection[:, 6:], detection[:, :4], im0.shape
            )

            all_boxes.append(detection[0, :6].tolist())
            all_masks.append(masks[0].tolist())

        return all_boxes, all_masks

    @staticmethod
    def crop_mask(masks, boxes):
        """
        根据边界框裁剪掩码
        
        Args:
            masks: 输入掩码 [n, h, w]
            boxes: 边界框 [n, 4]
            
        Returns:
            cropped_masks: 裁剪后的掩码
        """
        n, h, w = masks.shape
        # 拆分边界框坐标
        x1, y1, x2, y2 = np.split(boxes[:, :, None], 4, 1)
        # 创建坐标网格
        r = np.arange(w, dtype=x1.dtype)[None, None, :]  # 行坐标
        c = np.arange(h, dtype=x1.dtype)[None, :, None]  # 列坐标
        # 创建裁剪区域并应用
        return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))

    def process_mask(self, protos, masks_in, bboxes, im0_shape):
        """
        处理原型掩码生成最终掩码
        
        Args:
            protos: 原型掩码
            masks_in: 掩码系数
            bboxes: 边界框
            im0_shape: 原始图像形状
            
        Returns:
            final_masks: 处理后的二值掩码
        """
        c, mh, mw = protos.shape
        # 通过线性组合生成掩码
        masks = (
            np.matmul(masks_in, protos.reshape((c, -1)))
            .reshape((-1, mh, mw))
            .transpose(1, 2, 0)
        )  # 形状: HWN
        
        masks = np.ascontiguousarray(masks)
        # 缩放掩码到原始图像尺寸
        masks = self.scale_mask(masks, im0_shape)
        # 转置掩码维度：HWN -> NHW
        masks = np.einsum("HWN -> NHW", masks)
        # 根据边界框裁剪掩码
        masks = self.crop_mask(masks, bboxes)
        # 二值化掩码
        return np.greater(masks, 0.5)

    @staticmethod
    def scale_mask(masks, im0_shape, ratio_pad=None):
        """
        缩放掩码到目标尺寸
        
        Args:
            masks: 输入掩码
            im0_shape: 目标图像形状
            ratio_pad: 缩放比例和填充信息
            
        Returns:
            scaled_masks: 缩放后的掩码
        """
        mask_shape = masks.shape[:2]
        
        if ratio_pad is None:
            # 计算缩放比例和填充
            gain = min(mask_shape[0] / im0_shape[0], mask_shape[1] / im0_shape[1])
            pad = (mask_shape[1] - im0_shape[1] * gain) / 2, (
                mask_shape[0] - im0_shape[0] * gain
            ) / 2
        else:
            pad = ratio_pad[1]

        # 计算裁剪区域
        top, left = int(round(pad[1] - 0.1)), int(round(pad[0] - 0.1))
        bottom, right = int(round(mask_shape[0] - pad[1] + 0.1)), int(
            round(mask_shape[1] - pad[0] + 0.1)
        )
        
        if len(masks.shape) < 2:
            raise ValueError(
                f'"len of masks shape" should be 2 or 3, but got {len(masks.shape)}'
            )
        
        # 裁剪和缩放掩码
        masks = masks[top:bottom, left:right]
        masks = cv2.resize(
            masks, (im0_shape[1], im0_shape[0]), interpolation=cv2.INTER_LINEAR
        )
        
        if len(masks.shape) == 2:
            masks = masks[:, :, None]
            
        return masks


class YoloDetector:
    """YOLO检测器类 - 用于目标检测任务"""

    def __init__(self, onnx_model, confidence_thres=0.3, iou_thres=0.3):
        """
        初始化YOLO检测器
        
        Args:
            onnx_model: ONNX模型路径
            confidence_thres: 置信度阈值
            iou_thres: IoU阈值
        """
        self.onnx_model = onnx_model
        self.confidence_thres = confidence_thres
        self.iou_thres = iou_thres
        
        # 创建推理会话
        self.session = ort.InferenceSession(
            self.onnx_model, providers=[
                "CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.model_inputs = self.session.get_inputs()
        # 获取模型输入尺寸
        input_shape = self.model_inputs[0].shape
        self.input_width = input_shape[2]
        self.input_height = input_shape[3]

    def preprocess(self, img):
        """
        图像预处理 - 调整尺寸、归一化、转换通道顺序
        
        Args:
            img: 输入图像
            
        Returns:
            image_data: 预处理后的图像数据
        """
        self.img = img
        self.img_height, self.img_width = self.img.shape[:2]
        
        # 调整图像尺寸
        img = cv2.resize(img, (self.input_width, self.input_height))
        # 归一化并转换通道顺序
        image_data = np.array(img) / 255.0
        image_data = np.transpose(image_data, (2, 0, 1))  # HWC -> CHW
        image_data = np.expand_dims(image_data, axis=0).astype(np.float32)
        
        return image_data

    def postprocess(self, output):
        """
        后处理模型输出
        
        Args:
            output: 模型输出
            
        Returns:
            result: 检测结果列表 [(box, score, class_id), ...]
        """
        outputs = np.transpose(np.squeeze(output[0]))
        rows = outputs.shape[0]
        
        boxes, scores, class_ids = [], [], []
        # 计算坐标缩放因子
        x_factor = self.img_width / self.input_width
        y_factor = self.img_height / self.input_height
        
        for i in range(rows):
            classes_scores = outputs[i][4:]
            max_score = np.amax(classes_scores)
            
            # 过滤低置信度检测
            if max_score >= self.confidence_thres:
                class_id = np.argmax(classes_scores)
                x, y, w, h = outputs[i][0], outputs[i][1], outputs[i][2], outputs[i][3]
                
                # 转换坐标到原始图像尺寸
                left = round((x - w / 2) * x_factor)
                top = round((y - h / 2) * y_factor)
                width = round(w * x_factor)
                height = round(h * y_factor)
                
                class_ids.append(int(class_id))
                scores.append(max_score)
                boxes.append([left, top, width, height])
                
        # 非极大值抑制
        indices = cv2.dnn.NMSBoxes(
            boxes, scores, self.confidence_thres, self.iou_thres)
        
        # 整理最终结果
        result = []
        for i in indices:
            box = boxes[i]
            score = scores[i]
            class_id = class_ids[i]
            result.append((box, score, class_id))
            
        return result

    def __call__(self, image):
        """
        执行目标检测
        
        Args:
            image: 输入图像
            
        Returns:
            detection_results: 检测结果
        """
        img_data = self.preprocess(image)
        outputs = self.session.run(None, {self.model_inputs[0].name: img_data})
        return self.postprocess(outputs)


class ContrastCalligraphy:
    """书法比对系统主类 - 整合纸张分割、网格检测和文字比对功能"""

    def __init__(
        self,
        seg_model_path,
        det_grid_model_path,
        det_word_model_path,
        font_path="./fonts/jingxiaopengxingkai.ttf",
    ):
        """
        初始化书法比对系统
        
        Args:
            seg_model_path: 纸张分割模型路径
            det_grid_model_path: 网格检测模型路径
            det_word_model_path: 文字检测模型路径
            font_path: 字体文件路径
        """
        # 初始化模型
        self.seg_model = PaperSeg(seg_model_path)
        self.grid_det_model = YoloDetector(det_grid_model_path)
        self.word_det_model = YoloDetector(det_word_model_path)
        
        # 设置默认输出尺寸
        self.default_width = 2100
        self.default_height = 2970
        
        # 加载字体
        self.font = ImageFont.truetype(font_path, 400)  # 主字体用于显示分数
        self.small_font = ImageFont.truetype(font_path, 30)  # 小字体用于详细信息
        self.bubble_font = ImageFont.truetype(font_path, 24)  # 气泡字体

    def text_bubble_pil(self, text, font_size=24, bg_color=(0, 255, 0), 
                       font_color=(255, 0, 0), padding=10):
        """
        创建带尖角的文字气泡
        
        Args:
            text: 文本内容
            font_size: 字体大小
            bg_color: 背景颜色
            font_color: 文字颜色
            padding: 内边距
            
        Returns:
            bubble: 气泡图像(PNG格式，透明背景)
        """
        font = self.bubble_font
        # 计算文本尺寸
        im_text = Image.new("RGBA", (1, 1))
        draw_tmp = ImageDraw.Draw(im_text)
        l, t, r, b = draw_tmp.textbbox((0, 0), text, font=font)
        text_width, text_height = r - l, b - t

        # 计算气泡尺寸（包含尖角）
        bubble_width = text_width + padding * 2
        bubble_height = text_height + padding * 2 + 15
        
        # 创建透明背景的气泡
        bubble = Image.new("RGBA", (bubble_width, bubble_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(bubble)

        # 绘制圆角矩形主体
        radius = min(20, bubble_height // 3)
        draw.rounded_rectangle([0, 0, bubble_width, bubble_height - 15], 
                              radius=radius, fill=bg_color, outline=bg_color, width=2)

        # 绘制指向下方的尖角
        tip_x = bubble_width // 2
        tip_y = bubble_height
        draw.polygon([
            (tip_x - 10, bubble_height - 15),
            (tip_x + 10, bubble_height - 15),
            (tip_x, tip_y)
        ], fill=bg_color, outline=bg_color, width=2)

        # 绘制文本
        draw.text((padding, padding - t), text, font=font, fill=font_color)
        
        return bubble

    def order_points(self, pts):
        """
        对四个点进行顺时针排序 [左上, 右上, 右下, 左下]
        
        Args:
            pts: 输入点集
            
        Returns:
            rect: 排序后的点集
        """
        rect = np.zeros((4, 2), dtype=np.float32)
        # 计算点的和与差
        point_sums = pts.sum(axis=1)
        point_diffs = np.diff(pts, axis=1)
        
        rect[0] = pts[np.argmin(point_sums)]  # 左上
        rect[2] = pts[np.argmax(point_sums)]  # 右下
        rect[1] = pts[np.argmin(point_diffs)]  # 右上
        rect[3] = pts[np.argmax(point_diffs)]  # 左下
        
        return rect.astype(np.int32)

    def calculate_corner_points(self, img):
        """
        检测纸张的四个角点
        
        Args:
            img: 输入图像
            
        Returns:
            corner_points: 四个角点坐标
        """
        # 使用分割模型获取纸张区域
        boxes, masks = self.seg_model(img)
        if not masks:
            return []

        # 合并所有掩码
        all_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        for (*box, conf, cls_id), mask in zip(boxes, masks):
            mask = np.array(mask).astype(np.uint8)
            all_mask += mask

        # 查找轮廓
        contours, hierarchy = cv2.findContours(
            all_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if len(contours) == 0:
            return []
            
        # 选择最大轮廓
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 计算轮廓中心
        M = cv2.moments(largest_contour)
        if M["m00"] == 0:
            return []
            
        center_x = round(M["m10"] / M["m00"])
        center_y = round(M["m01"] / M["m00"])
        
        # 基于相对中心的位置确定四个角点
        contour_points = largest_contour[:, 0, :]
        relative_x = contour_points[:, 0] - center_x
        relative_y = contour_points[:, 1] - center_y
        
        top_left = contour_points[np.argmax(-relative_x - relative_y)]
        bottom_left = contour_points[np.argmax(relative_y - relative_x)]
        bottom_right = contour_points[np.argmax(relative_x + relative_y)]
        top_right = contour_points[np.argmax(relative_x - relative_y)]
        
        corner_points = np.array([top_left, top_right, bottom_right, bottom_left])
        return corner_points.reshape((-1, 2)).tolist()

    def gen_grid_area(self, points, image):
        """
        提取并校正网格区域
        
        Args:
            points: 角点坐标
            image: 原始图像
            
        Returns:
            grid_img: 校正后的网格图像
        """
        # 目标尺寸
        w, h = self.default_width, self.default_height
        target_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        
        # 计算透视变换矩阵
        matrix = cv2.getPerspectiveTransform(np.float32(points), target_points)
        # 应用透视变换
        grid_img = cv2.warpPerspective(image, matrix, (w, h))
        
        return grid_img

    def cal_rl(self, grid_res):
        """
        组织网格检测结果，建立行列索引
        
        Args:
            grid_res: 网格检测结果
            
        Returns:
            new_grid_res: 组织后的结果
            num_cols: 列数
            num_rows: 行数
        """
        # 计算平均宽度和高度作为阈值
        threshold_w = np.mean([box[0][2] for box in grid_res])
        threshold_h = np.mean([box[0][3] for box in grid_res])

        rows, cols = [], []
        new_grid_res = []
        
        for box, score, class_id in grid_res:
            x_center, y_center = box[0], box[1]
            result_item = {
                "grid_box": box,
                "grid_x_center": x_center, 
                "grid_y_center": y_center
            }
            
            # 匹配到现有的行
            for existing_row in rows:
                if abs(existing_row - x_center) < threshold_w * 0.6:
                    result_item["grid_x_center"] = existing_row
                    break
            else:
                result_item["grid_x_center"] = x_center
                rows.append(round(x_center))
                
            # 匹配到现有的列
            for existing_col in cols:
                if abs(existing_col - y_center) < threshold_h * 0.6:
                    result_item["grid_y_center"] = existing_col
                    break
            else:
                result_item["grid_y_center"] = y_center
                cols.append(round(y_center))
                
            new_grid_res.append(result_item)

        # 排序并建立索引
        cols = sorted(cols)
        rows = sorted(rows)
        for result_item in new_grid_res:
            result_item["grid_w_index"] = rows.index(result_item["grid_x_center"])
            result_item["grid_h_index"] = cols.index(result_item["grid_y_center"])
            
        return new_grid_res, len(cols), len(rows)

    def gen_word_box(self, grid_box, word_res):
        """
        在网格单元格中查找文字
        
        Args:
            grid_box: 网格单元格信息 [x, y, w, h]
            word_res: 文字检测结果
            
        Returns:
            word_box: 文字边界框，未找到则返回None
        """
        x_min, y_min = grid_box[0], grid_box[1]
        x_max, y_max = x_min + grid_box[2], y_min + grid_box[3]
        
        for word_box, score, class_id in word_res:
            word_x_min, word_y_min = word_box[0], word_box[1]
            word_x_max, word_y_max = word_x_min + word_box[2], word_y_min + word_box[3]
            
            # 检查文字是否完全在网格单元格内
            if (
                word_x_min > x_min
                and word_x_max < x_max
                and word_y_min > y_min
                and word_y_max < y_max
            ):
                return word_box
                
        return None

    def cal_overlap_img(self, eroded_template_img, eroded_handwritten_img, mm):
        """
        计算两幅二值图像的重叠分数
        
        Args:
            eroded_template_img: 模板二值图像
            eroded_handwritten_img: 手写二值图像
            mm: 搜索范围
            
        Returns:
            score: 最佳重叠分数
            final_i: 最佳垂直偏移
            final_j: 最佳水平偏移
        """
        eroded_template_img = np.clip(eroded_template_img, 0, 1)
        final_i, final_j, best_score = 0, 0, 0
        
        for i in range(mm):
            for j in range(mm):
                # 应用偏移
                handwritten_img = eroded_handwritten_img[i: i - mm, j: j - mm]
                combined_image = eroded_template_img + handwritten_img

                # 计算重叠区域和并集区域
                intersection_area = np.sum(combined_image == 2)
                union_area = np.sum(combined_image != 0)
                
                current_score = intersection_area / union_area if union_area > 0 else 0
                
                if current_score > best_score:
                    best_score = current_score
                    final_i, final_j = i, j

        return best_score, final_i, final_j

    def gen_score(self, hand_res, all_res, div=6):
        """
        计算手写文字与模板文字的相似度分数
        
        Args:
            hand_res: 手写文字数据
            all_res: 所有检测结果
            div: 裁剪边距
            
        Returns:
            score: 相似度分数
            is_template: 是否为模板对比
        """
        target_row = hand_res["grid_w_index"]
        target_col = hand_res["grid_h_index"]
        handwritten_img = hand_res["binary_img"]
        
        # 查找对应列的模板文字（第一行）
        template_img = None
        template_row_index = 100  # 初始化为较大值
        
        for one_res in all_res:
            if (
                one_res["grid_w_index"] < template_row_index
                and one_res["grid_h_index"] == target_col
            ):
                template_row_index = one_res["grid_w_index"]
                template_img = one_res["binary_img"]
                
        if template_img is None:
            return 0, template_row_index == target_row
            
        # 调整图像尺寸以匹配
        h0, w0 = template_img.shape
        h1, w1 = handwritten_img.shape

        h = min(h0, h1)
        w = min(w0, w1)
        
        # 裁剪图像（模板图像多裁剪一些边距）
        cropped_template_img = template_img[
            (h0 - h) // 2 + div: (h0 - h) // 2 + h - div,
            (w0 - w) // 2 + div: (w0 - w) // 2 + w - div,
        ]

        cropped_handwritten_img = handwritten_img[
            (h1 - h) // 2: (h1 - h) // 2 + h, 
            (w1 - w) // 2: (w1 - w) // 2 + w
        ]

        # 计算重叠分数
        score, final_i, final_j = self.cal_overlap_img(
            cropped_template_img, cropped_handwritten_img, div * 2
        )

        return score, template_row_index == target_row

    def analyze_low_score_reason(self, worst_res, template_res):
        """
        分析低分原因
        
        Args:
            worst_res: 低分文字数据
            template_res: 模板文字数据
            
        Returns:
            reasons: 原因列表
        """
        reasons = []
        
        # 获取当前字和模板字的框信息
        current_box = worst_res["word_box"]
        template_box = template_res["word_box"]
        
        if current_box is None or template_box is None:
            return ["无法分析"]
        
        # 计算宽高比
        current_ratio = current_box[2] / current_box[3]  # 宽/高
        template_ratio = template_box[2] / template_box[3]
        
        # 大小分析
        current_area = current_box[2] * current_box[3]
        template_area = template_box[2] * template_box[3]
        area_ratio = current_area / template_area
        
        if area_ratio > 1.1:
            reasons.append("偏大")
        elif area_ratio < 0.9:
            reasons.append("偏小")
        
        # 胖瘦分析
        if current_ratio > template_ratio * 1.1:
            reasons.append("偏胖")
        elif current_ratio < template_ratio * 0.9:
            reasons.append("偏瘦")
        
        # 位置分析
        current_center_x = (current_box[0] + current_box[2]) / 2
        current_center_y = (current_box[1] + current_box[3]) / 2
        template_center_x = (template_box[0] + template_box[2]) / 2
        template_center_y = (template_box[1] + template_box[3]) / 2
        
        grid_box = worst_res["grid_box"]
        grid_center_x = (grid_box[0] + grid_box[2]) / 2
        grid_center_y = grid_box[1] + grid_box[3] / 2
        
        # 水平偏移分析
        x_offset_ratio = (current_center_x - grid_center_x) / (grid_box[2] / 2)
        if x_offset_ratio > 0.2:
            reasons.append("偏右")
        elif x_offset_ratio < -0.2:
            reasons.append("偏左")
        
        # 垂直偏移分析
        y_offset_ratio = (current_center_y - template_center_y) / (grid_box[3] / 2)
        if y_offset_ratio > 0.2:
            reasons.append("偏下")
        elif y_offset_ratio < -0.2:
            reasons.append("偏上")
        
        return reasons if reasons else ["结构不佳"]

    def draw_cycle(self, image, one_res, cycle, div=3, reasons=None):
        """
        在图像上绘制评估标记
        
        Args:
            image: 输入图像
            one_res: 文字数据
            cycle: 标记类型 (0: 优秀, 1: 需要改进, 2: 普通)
            div: 椭圆扩展边距
            reasons: 低分原因列表
        """
        score = one_res["score"]
        word_box = one_res["word_box"]
        x1, y1, w1, h1 = word_box
        center_x = x1 + w1 // 2
        center_y = y1 + h1 // 2
        ellipse_width = w1 // 2 + div
        ellipse_height = h1 // 2 + div

        # 根据标记类型选择颜色
        if cycle == 0:  # 优秀 - 绿色
            color = (0, 255, 0)
            cv2.ellipse(image, (center_x, center_y), (ellipse_width, ellipse_height), 0, 0, 360, color, 3)
        elif cycle == 1:  # 需要改进 - 红色
            color = (0, 0, 255)
            cv2.ellipse(image, (center_x, center_y), (ellipse_width, ellipse_height), 0, 0, 360, color, 3)
            
            # 为分数最低的字绘制原因气泡
            if reasons:
                # 转换到PIL格式
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                
                reason_text = ",".join(reasons)
                
                # 生成气泡图片
                bubble = self.text_bubble_pil(
                    reason_text, 
                    bg_color=(255, 255, 255),  # 白色背景
                    font_color=(255, 0, 0),    # 红色文字
                    padding=8
                )
                
                # 计算气泡位置（在椭圆上方）
                bubble_width, bubble_height = bubble.size
                bubble_x = center_x - bubble_width // 2
                bubble_y = center_y - ellipse_height - bubble_height
                
                # 如果上方空间不够，放在椭圆下方
                if bubble_y < 0:
                    bubble_y = center_y + ellipse_height
                    # 旋转气泡使尖角朝上
                    bubble = bubble.rotate(180)
                
                # 边界检查
                img_width, img_height = pil_image.size
                bubble_x = max(0, min(bubble_x, img_width - bubble_width))
                bubble_y = max(0, min(bubble_y, img_height - bubble_height))
                
                # 粘贴气泡到图像上
                pil_image.paste(bubble, (bubble_x, bubble_y), mask=bubble)
                
                # 转换回OpenCV格式
                image[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        # 添加等级评分
        grade = None
        if score >= 0.6:
            grade = "S"
        elif 0.4 < score <= 0.6:
            grade = "A"
        elif 0.2 < score <= 0.4:
            grade = "B"
        elif score <= 0.2:
            grade = "C"
            
        grid_box = one_res["grid_box"]
        x0, y0, w0, h0 = grid_box
        if grade:
            cv2.putText(
                image,
                grade,
                (x0, y0 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

    def gen_binary_image(self, image):
        """
        生成二值化图像
        
        Args:
            image: 输入图像
            
        Returns:
            binary_img: 二值化图像
        """
        gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        binary_img = cv2.adaptiveThreshold(
            255 - gray_img,
            1,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            199,
            -30,
        )
        return binary_img

    def gen_grid_boxes(self, grid_img):
        """
        处理网格图像分析
        
        Args:
            grid_img: 网格图像
            
        Returns:
            grid_img: 处理后的图像
            score: 最终评分
        """
        # 执行检测
        grid_res = self.grid_det_model(grid_img)
        word_res = self.word_det_model(grid_img)
        binary_img = self.gen_binary_image(grid_img)
        
        if len(grid_res) == 0 or len(word_res) == 0:
            return None, 0
            
        # 组织检测结果
        new_res, num_cols, num_rows = self.cal_rl(grid_res)
        
        # 为每个网格添加二值图像和文字框信息
        for one_res in new_res:
            x, y, w, h = one_res["grid_box"]
            one_res["binary_img"] = binary_img[y: y + h, x: x + w]
            one_res["word_box"] = self.gen_word_box(one_res["grid_box"], word_res)
            
        # 按列分组并计算分数
        score_dict = {}  # col_index -> [detections]
        for one_res in new_res:
            if one_res["word_box"] is not None:
                if one_res["grid_w_index"] != 0:  # 跳过第一行（模板行）
                    one_res["score"], use_template = self.gen_score(one_res, new_res)
                    if use_template:  # 如果是与模板对比，跳过
                        continue
                    col_index = one_res["grid_h_index"]
                    if col_index not in score_dict:
                        score_dict[col_index] = [one_res]
                    else:
                        score_dict[col_index].append(one_res)
        
        # 存储每列最低分文字的原因
        worst_reasons = {}
        score_list = []
        
        # 处理每列的评分和标记
        for col_index in range(len(score_dict) + 5):  # 添加缓冲
            if col_index not in score_dict:
                continue
                
            # 按分数排序
            score_dict[col_index] = sorted(
                score_dict[col_index], key=lambda x: x["score"], reverse=True
            )

            # 分析最低分文字的原因
            if len(score_dict[col_index]) > 0:
                worst_res = score_dict[col_index][-1]
                
                # 查找对应列的模板文字（第一行）
                template_res = None
                template_index = 10  # 初始化为较大值
                for res in new_res:
                    if res["grid_h_index"] == col_index and res["word_box"] is not None:
                        if res["grid_w_index"] < template_index:
                            template_index = res["grid_w_index"]
                            template_res = res
                
                # 分析低分原因
                if template_res:
                    reasons = self.analyze_low_score_reason(worst_res, template_res)
                    worst_reasons[col_index] = reasons
                else:
                    worst_reasons[col_index] = ["无模板对比"]

            # 绘制标记
            for idx, one_res in enumerate(score_dict[col_index]):
                score_list.append(one_res["score"])
                reasons = None
                
                if idx < 1:  # 最高分
                    cycle = 0
                elif idx >= len(score_dict[col_index]) - 1 and one_res["score"] < 0.4:  # 最低分且分数低
                    cycle = 1
                    reasons = worst_reasons.get(col_index, [])
                else:  # 中间分数
                    cycle = 2
                    
                self.draw_cycle(grid_img, one_res, cycle, reasons=reasons)
                
        # 计算最终分数
        if len(score_list) <= 0:
            return grid_img, 0

        total_score = 0
        for score in score_list:
            if score >= 0.6:
                total_score += 1
            elif 0.4 < score <= 0.6:
                total_score += 0.9
            elif 0.2 < score <= 0.4:
                total_score += 0.8
            elif score <= 0.2:
                total_score += 0.7

        final_score = total_score / len(score_list)
        final_score = max(0, min(1, final_score))
        
        # 根据书写完整度调整分数
        completion_ratio = len(score_list) / (len(grid_res) - num_cols)
        if completion_ratio < 0.3:
            final_score *= 0
        elif completion_ratio < 0.6:
            final_score *= 0.7
        elif completion_ratio < 0.8:
            final_score *= 0.8
        elif completion_ratio < 0.9:
            final_score *= 0.9

        return grid_img, final_score

    def draw_overall_score(self, image, score):
        """
        在图像上绘制最终分数
        
        Args:
            image: 输入图像
            score: 分数
            
        Returns:
            result_image: 带分数的图像
        """
        score_percent = int(score * 100)
        score_text = f"{score_percent}"
        
        # 转换到PIL格式进行文字绘制
        if image.shape[2] == 3:  # RGB图像
            pil_image = Image.fromarray(image[:, :, ::-1])  # BGR转RGB
        else:
            pil_image = Image.fromarray(image)
            
        draw = ImageDraw.Draw(pil_image)
        
        # 计算文字尺寸
        bbox = draw.textbbox((0, 0), score_text, font=self.font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # 计算文字位置（右上角）
        margin = 300
        text_x = pil_image.width - text_width - margin
        text_y = 50
        text_color = (255, 0, 0)  # 红色
        
        # 绘制分数
        draw.text((text_x, text_y), score_text, fill=text_color, font=self.font)
        
        # 转换回OpenCV格式
        result_image = np.array(pil_image)
        return result_image

    def __call__(self, image):
        """
        执行书法比对分析
        
        Args:
            image: 输入图像
            
        Returns:
            result_img: 结果图像
            score: 最终评分
        """
        # 检测角点
        corner_points = self.calculate_corner_points(image)
        if not corner_points:
            logging.info("未检测到四个边缘点.")
            # 创建一个副本用于绘制分数
            result_img = image.copy()
            result_img = self.draw_overall_score(result_img, 0)
            return result_img, 0

        # 提取网格区域
        grid_img = self.gen_grid_area(corner_points, image)
        # 分析网格内容
        grid_img, score = self.gen_grid_boxes(grid_img)

        # 绘制最终分数
        result_img = grid_img.copy()
        result_img = self.draw_overall_score(result_img, score)

        return result_img, score


if __name__ == "__main__":
    """主函数 - 示例用法"""
    
    # 初始化书法比对系统
    contrast_calligraphy = ContrastCalligraphy(
        "models/paper-seg-250801.onnx",
        "models/grid-det-250801.onnx",
        "models/word-det-250801.onnx",
    )
    
    # 加载测试图像
    img_path = "examples/WechatIMG5909.jpg" # WechatIMG5909.jpg/WechatIMG5927.jpg
    img = cv2.imread(img_path)
    
    # 执行分析
    img, score = contrast_calligraphy(img)
    
    # 保存结果
    cv2.imwrite("results/WechatIMG5909_res.jpg", img[:,:,::-1])
    print(score)