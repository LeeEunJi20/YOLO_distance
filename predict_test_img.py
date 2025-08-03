from ultralytics import YOLO

 # 학습된 모델 경로 지정
model_path = '/home/kts/비전AI/runs/detect/train5_Mt2_Dv3_E200_B192_I640/weights/best.pt'
model = YOLO(model_path)

def predict_test_images(model, test_images_path):
    # 모델 예측
    results = model.predict(source=test_images_path, save=True, name='t5_img_predic_cf')
   
# 테스트 이미지 디렉토리 경로
test_images_path = '/home/kts/비전AI/dataset/테스트이미지'

# 테스트 이미지 예측 및 결과 저장
predict_test_images(model, test_images_path)