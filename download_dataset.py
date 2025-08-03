import requests


# 로보플로수 데이터셋 다운로드 URL 및 파일명 설정
url = "https://app.roboflow.com/ds/LSXCJXabPM?key=R2MQaQk1mj" 
output_file = "MYdata+_v4.zip"


# 데이터셋 저장 경로 설정
zip_file = f'dataset/{output_file}'
unzip_path = f'dataset/{output_file[:-4]}/'

response = requests.get(url)
with open(zip_file, 'wb') as file:
    file.write(response.content)

print(f"파일이 {output_file}로 '다운로드'되었습니다.")
import zipfile
with zipfile.ZipFile(zip_file) as target_file:
  target_file.extractall(unzip_path)
print(f"zip파일이 {output_file}로 '압축해제'되었습니다.")


