import cv2
from src.core.tools.common_tools import get_readable_path


def merge_video(video_input_path0, video_input_path1, video_output_path):
    """
    EN: Join two videos side by side.
    VI: Ghép hai video cạnh nhau theo chiều ngang.
    """
    input_video_cap0 = cv2.VideoCapture(get_readable_path(video_input_path0))
    input_video_cap1 = cv2.VideoCapture(get_readable_path(video_input_path1))
    video_writer = None
    try:
        if not input_video_cap0.isOpened() or not input_video_cap1.isOpened():
            raise RuntimeError("Không thể mở video đầu vào để ghép khung hình.")
        fps = input_video_cap1.get(cv2.CAP_PROP_FPS) or 25.0
        size = (int(input_video_cap1.get(cv2.CAP_PROP_FRAME_WIDTH)), int(input_video_cap1.get(cv2.CAP_PROP_FRAME_HEIGHT)) * 2)
        video_writer = cv2.VideoWriter(get_readable_path(video_output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        while True:
            ret0, frame0 = input_video_cap0.read()
            ret1, frame1 = input_video_cap1.read()
            if not ret1 or not ret0:
                break
            show = cv2.vconcat([frame0, frame1])
            video_writer.write(show)
    finally:
        if video_writer is not None:
            video_writer.release()
        input_video_cap0.release()
        input_video_cap1.release()


if __name__ == '__main__':
    v0_path = '../../test/test4.mp4'
    v1_path = '../../test/test4_no_sub(1).mp4'
    video_out_path = '../../test/demo.mp4'
    merge_video(v0_path, v1_path, video_out_path)
    # ffmpeg -i demo3.mp4 -vf "scale=w=720:h=-1,fps=15,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" -loop 0 -r 15 -f gif output.gif
    # EN: Fixed width of 400, proportional height:
    # VI: Rộng cố định 400, cao theo tỷ lệ:
    # ffmpeg - i input.avi -vf scale=400:-2
