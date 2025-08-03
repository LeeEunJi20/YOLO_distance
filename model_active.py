import cv2
import numpy as np
from ultralytics import YOLO
 
# 모델 경로 설정
hand_model_path = r"C:\Users\IBDP\Desktop\YOLO\runs\detect\train41\weights\best.pt"
iv_model_path = r"C:\Users\IBDP\Desktop\YOLO\runs\detect\train42\weights\best.pt"
 
# 모델 로드
hand_model = YOLO(hand_model_path)
iv_model = YOLO(iv_model_path)
 
# 동영상 파일 경로 설정
video_path = r"C:\Users\IBDP\Desktop\YOLO\vd3_병실2.mp4"
output_video_path = r"C:\Users\IBDP\Desktop\YOLO\t5_gray_vd1.mp4"
 
# 동영상 캡처 및 작성기 설정
cap = cv2.VideoCapture(video_path)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # mp4v 코덱
fps = cap.get(cv2.CAP_PROP_FPS)  # 원본 동영상의 FPS
frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
 
out = cv2.VideoWriter(output_video_path, fourcc, fps, frame_size)
 
# 수액의 실제 길이와 픽셀 길이 설정
actual_iv_length_cm = 30  # 실제 수액 길이 (cm)
iv_length_pixels = 150  # 수액 길이 (픽셀)
pixel_to_cm_ratio = actual_iv_length_cm / iv_length_pixels  # 픽셀을 cm로 변환하는 비율
 
# 결과 시각화 함수
def show_results(image, hand_results, iv_results):
    hand_centers = []
    iv_centers = []
 
    for result in hand_results:
        if isinstance(result, list):
            result = result[0]  # 리스트에서 첫 번째 요소 추출
        boxes = result.boxes.xyxy.cpu().numpy()  # 상자 좌표 (CPU로 이동 후 numpy 배열로 변환)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)  # 빨간색 상자
            hand_centers.append(((x1 + x2) // 2, (y1 + y2) // 2))  # 중심 좌표 추가
 
    for result in iv_results:
        if isinstance(result, list):
            result = result[0]  # 리스트에서 첫 번째 요소 추출
        boxes = result.boxes.xyxy.cpu().numpy()  # 상자 좌표 (CPU로 이동 후 numpy 배열로 변환)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 파란색 상자
            iv_centers.append(((x1 + x2) // 2, (y1 + y2) // 2))  # 중심 좌표 추가
 
    # 수직 거리 계산 및 변환
    distances = []
    for h_center in hand_centers:
        for iv_center in iv_centers:
            vertical_distance_pixels = abs(h_center[1] - iv_center[1])  # y축 거리 계산 (픽셀)
            vertical_distance_cm = vertical_distance_pixels * pixel_to_cm_ratio  # cm로 변환
            distances.append(vertical_distance_cm)
            cv2.line(image, (h_center[0], h_center[1]), (h_center[0], iv_center[1]), (0, 255, 0), 1)  # y축 거리 표시
            cv2.putText(image, f'{vertical_distance_cm:.2f}cm', (h_center[0], (h_center[1] + iv_center[1]) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
 
    return image
 
# 동영상 프레임 처리
while True:
    ret, frame = cap.read()
    if not ret:
        break
 
    # 손 인식 예측
    hand_results = hand_model.predict(frame)
 
    # IV(수액) 인식 예측
    iv_results = iv_model.predict(frame)
 
    # 결과 시각화
    frame_with_results = show_results(frame, [hand_results], [iv_results])
 
    # 결과를 동영상에 저장
    out.write(frame_with_results)
 
# 캡처 및 작성기 해제
cap.release()
out.release()
# cv2.destroyAllWindows()  # GUI 창과 관련된 부분은 필요 없으므로 주석 처리
 
print(f"Processed video saved to '{output_video_path}'.")