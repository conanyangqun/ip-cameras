"""将图像转换为字符画，用于钉钉 markdown 告警消息（纯文本，不上传图片）。"""

import cv2

# 灰度从暗到亮对应的字符：暗处用密集字符，亮处用稀疏字符
ASCII_CHARS = "@%#*+=-:.·"

# 字符画默认尺寸。钉钉消息正文不宜过长，48 列 × 16 行可兼顾可读性与长度
DEFAULT_WIDTH = 48
DEFAULT_MAX_HEIGHT = 16


def frame_to_ascii(frame, width=DEFAULT_WIDTH, max_height=DEFAULT_MAX_HEIGHT):
    """
    把 BGR 图像转换为字符画字符串。

    params:
        frame - cv2 读取的 BGR 图像（ndarray）
        width - 字符画宽度（列数）
        max_height - 字符画最大高度（行数）
    返回: 多行字符串，每行结尾的空白已去掉；frame 无效时返回空字符串
    """
    if frame is None:
        return ""

    height_px, width_px = frame.shape[:2]
    if height_px <= 0 or width_px <= 0 or width <= 0 or max_height <= 0:
        return ""

    # 字符高度约为宽度的两倍，因此行数按宽高比折半，并限制最大高度
    height = max(1, min(max_height, int(round(height_px / width_px * width * 0.5))))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)

    scale = len(ASCII_CHARS) / 256.0
    lines = []
    for row in small:
        line = ''.join(ASCII_CHARS[min(int(int(pixel) * scale), len(ASCII_CHARS) - 1)]
                       for pixel in row)
        lines.append(line.rstrip())
    return '\n'.join(lines)
