from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
import os

model_name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)


script_dir = os.path.dirname(os.path.abspath(__file__))


image_path = os.path.join(script_dir, "assets", "dogImage1.png")

print(f"이미지 파일 탐색 경로: {image_path}")


image = Image.open(image_path)

text_query = ["a photo of a dog", "a photo of a cat", "a photo of a car"]

# 입력 데이터를 처리합니다.
# 프로세서는 이미지와 텍스트를 모델이 이해할 수 있는 형식으로 변환합니다.
inputs = processor(text=text_query, images=image, return_tensors="pt", padding=True)

# 모델의 출력을 얻습니다.
# 이 단계에서 제로샷 분류가 수행됩니다.
with torch.inference_mode():
    outputs = model(**inputs)

# 결과를 계산하고 출력합니다.
# 출력된 로짓(logits)은 이미지와 각 텍스트 레이블 간의 유사도 점수를 나타냅니다.
logits_per_image = outputs.logits_per_image
probs = logits_per_image.softmax(dim=1)

pred_idx = torch.argmax(probs[0]).item()
pred_text = text_query[pred_idx]

print(f"모델의 예측: {pred_text}")

# 모든 확률
print("--- 확률 ---")
for label, prob in zip(text_query, probs[0]):
    print(f"{label}: {prob.item():.4f}")
