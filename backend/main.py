from services.auto_cut_silence import process_video

if __name__ == "__main__":
    input_video = "../samples/test_video.mp4"
    output_video = "../samples/output_video.mp4"
    process_video(input_video, output_video)
