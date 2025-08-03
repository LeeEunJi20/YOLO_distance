from ultralytics import YOLO



  # YOLO 모델 로드 / n번 GPU 사용.
model_path = '/home/kts/비전AI/runs/detect/train6_M8s_D+v4_E100_B100_I960/weights/best.pt'
model = YOLO(model_path).to("cuda:1")


# YAML 파일 경로를 사용하여 모델 학습
traindata_path = '/home/kts/비전AI/dataset/MYdata+_v4/data.yaml'
trin_model_name = 'train6_M8s_D+v4_E100_B100_I960'
model.train(data = traindata_path, epochs=100, imgsz=960, name = trin_model_name, batch = 100, resume = True)


