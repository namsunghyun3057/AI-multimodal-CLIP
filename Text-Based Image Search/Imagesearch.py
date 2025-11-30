import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import os

MODEL_NAME = "openai/clip-vit-base-patch32"
print(f"[Info] 모델 로딩 중: {MODEL_NAME} ...")

try:
    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    print("[Info] 모델 로드 완료!")
except Exception as e:
    print(f"[Error] 모델 로드 실패. 인터넷 연결이나 라이브러리 설치를 확인하세요.\n{e}")
    exit()

ASSET_FOLDER = "asset"

image_filenames = [
    "dog_beach.jpg",
    "city_night.jpg",
    "coffee.jpg",
    "sports_car.jpg",
    "cat_sleeping.jpg",
]

script_dir = os.path.dirname(os.path.abspath(__file__))


def load_images(filenames):
    images = []
    valid_filenames = []
    for fname in filenames:
        full_path = os.path.join(script_dir, ASSET_FOLDER, fname)
        try:
            img = Image.open(full_path)
            images.append(img)
            valid_filenames.append(fname)
            print(f"[Success] 로드 성공: {full_path}")
        except FileNotFoundError:
            print(
                f"[Error] 파일을 찾을 수 없음: {full_path} (파일 이름이나 경로를 확인하세요)"
            )
    return images, valid_filenames


images, valid_filenames = load_images(image_filenames)

if not images:
    print("[Error] 처리할 이미지가 없습니다. 이미지 경로를 확인해주세요.")
    exit()

text_query = "glitter city at night"
print(f'\n[Query] 검색어: "{text_query}"')

# 데이터 전처리 및 임베딩 추출 (모델 추론)
# Processor는 이미지와 텍스트를 모델이 이해할 수 있는 텐서(Tensor) 형태로 변환해줍니다.
inputs = processor(text=[text_query], images=images, return_tensors="pt", padding=True)

# 모델을 통과시켜 Feature(임베딩) 추출
outputs = model(**inputs)

# 선형대수학적 연산 (유사도 계산)
# 이미지 벡터와 텍스트 벡터를 가져옵니다.
image_embeds = outputs.image_embeds
text_embeds = outputs.text_embeds

# 벡터 정규화 (Normalization)
# 코사인 유사도를 구하기 위해 벡터의 크기를 1로 만듭니다. (Unit Vector)
image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

# 내적(Dot Product)을 통한 유사도 계산
# (1 x 512) • (512 x N) = (1 x N) 행렬 곱셈
# 정규화된 벡터의 내적은 코사인 유사도와 같습니다.
similarity_scores = torch.matmul(text_embeds, image_embeds.T)

# 결과 정렬 및 출력
probs = similarity_scores.squeeze().detach().numpy()  # 텐서를 넘파이 배열로 변환
results = list(zip(valid_filenames, probs))

# 유사도 순으로 내림차순 정렬
sorted_results = sorted(results, key=lambda x: x[1], reverse=True)

print("\n[Result] 검색 결과 (유사도 순):")
print("-" * 50)
for i, (fname, score) in enumerate(sorted_results):
    print(f"{i+1}위: {fname} \t(유사도: {score:.4f})")
print("-" * 50)

print("\n[Linear Algebra Insight]")
print(f"텍스트 벡터 차원: {list(text_embeds.shape)}")
print(f"이미지 벡터 차원: {list(image_embeds.shape)}")
print(
    "이 결과는 텍스트 벡터와 이미지 벡터 간의 '사잇각(Cosine Similarity)'을 계산한 것입니다."
)
