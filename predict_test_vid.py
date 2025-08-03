import cv2
from ultralytics import YOLO



#### YOLOv8 모델 로드 (모델 파일 경로를 지정) ####
model = YOLO('/home/kts/비전AI/runs/detect/train2/weights/8s_E100_I640_best.pt')  # 사전 학습된 모델 파일 사용

#### 동영상 파일 경로 지정 ####
video_path = '/home/kts/비전AI/videos/vd3_병실2.mp4'

# 동영상 캡처 객체 생성
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# 동영상의 프레임 속도와 해상도를 가져옴
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video FPS: {fps}, Width: {width}, Height: {height}")

# 여러 코덱 시도
fourcc_codes = ['mp4v', 'XVID', 'DIVX', 'MJPG']

#### 동영상 파일 저장 경로 지정 ####
output_path = '/home/kts/비전AI/predicted_videos/t2_gray_vd1.mp4'
video_writer_opened = False

for fourcc_code in fourcc_codes:
    fourcc = cv2.VideoWriter_fourcc(*fourcc_code)  # 코덱 설정
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if out.isOpened():
        print(f"Video writer opened successfully with codec: {fourcc_code}")
        video_writer_opened = True
        break
    else:
        print(f"Failed to open video writer with codec: {fourcc_code}")

if not video_writer_opened:
    print("Error: Could not open video writer with any codec.")
    cap.release()
    exit()

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print(f"Error: Could not read frame {frame_count}.")
        break
    
    frame_count += 1
    
    # 프레임을 흑백으로 변환
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 흑백 프레임을 3채널로 변환 (YOLO 모델은 3채널 이미지를 입력으로 받음)
    gray_frame_3_channel = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)

    # 프레임을 모델에 입력하여 객체 검출
    results = model(gray_frame_3_channel)
    
    # 결과에서 바운딩 박스를 프레임에 그리기
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = box.conf[0]
            class_id = int(box.cls[0])
            label = f'{model.names[class_id]} {confidence:.2f}'
            
            # 바운딩 박스 그리기
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 프레임을 동영상 파일에 쓰기
    out.write(frame)
    
    # 디버깅 메시지 출력
    print(f"Processed frame {frame_count}")

    # # 프레임을 화면에 표시 (선택 사항)
    # cv2.imshow('YOLOv8 Detection', frame)
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break


# 자원 해제
cap.release()
out.release()

