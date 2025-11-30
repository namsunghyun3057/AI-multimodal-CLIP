from transformers import CLIPProcessor, CLIPModel

model_name = "openai/clip-vit-base-patch32"

# 프로세서와 모델을 다운로드합니다.
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

print("CLIP 모델이 성공적으로 로드되었습니다.")