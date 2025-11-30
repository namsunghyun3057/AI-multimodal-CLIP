import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. 이미지 인코더 (Image Encoder) 정의: CNN 기반 특징 추출 모방
class ImageEncoder(nn.Module):
    def __init__(self, output_dim):
        super(ImageEncoder, self).__init__()
        # 간단한 컨볼루션 레이어 2개 (nn.Conv2d 기반)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        # 특징 벡터 차원을 맞추기 위한 선형 레이어
        self.fc = nn.Linear(32 * 8 * 8, output_dim) # 가정된 최종 feature map 크기에 맞춤

    def forward(self, x):
        # 입력 이미지 크기 가정: [Batch, 3, 32, 32]
        x = self.pool(F.relu(self.conv1(x))) # [Batch, 16, 16, 16]
        x = self.pool(F.relu(self.conv2(x))) # [Batch, 32, 8, 8]
        x = torch.flatten(x, 1)             # [Batch, 32*8*8]
        x = self.fc(x)                      # [Batch, output_dim]
        return x

# 2. 텍스트 인코더 (Text Encoder) 정의: 임베딩 기반 특징 추출 모방
class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, output_dim):
        super(TextEncoder, self).__init__()
        # 단어를 벡터로 변환 (nn.Embedding)
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # 시퀀스 처리를 위한 LSTM (혹은 Transformer)
        self.lstm = nn.LSTM(embedding_dim, output_dim // 2, batch_first=True, bidirectional=True)
        # 최종 특징 벡터를 얻기 위한 선형 레이어
        self.fc = nn.Linear(output_dim, output_dim) 

    def forward(self, x):
        # 입력 텍스트 시퀀스: [Batch, Sequence_Length]
        x = self.embedding(x)
        # LSTM을 통과시켜 최종 hidden state를 사용
        _, (h_n, _) = self.lstm(x)
        # 양방향 LSTM의 forward/backward 출력을 결합하여 특징 벡터 생성
        x = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        x = self.fc(x)
        return x

# 3. 멀티모달 모델 (Multimodal Model) 정의: 두 벡터 결합
class MultimodalModel(nn.Module):
    def __init__(self, image_output_dim, text_output_dim, num_classes):
        super(MultimodalModel, self).__init__()
        
        # 각 모달리티별 인코더 초기화
        self.image_encoder = ImageEncoder(output_dim=image_output_dim)
        self.text_encoder = TextEncoder(
            vocab_size=10000,           # 가정된 단어 사전 크기
            embedding_dim=128,          # 임베딩 벡터 차원
            output_dim=text_output_dim  # 텍스트 인코더 출력 차원
        )
        
        # 두 인코더의 출력 벡터를 결합한 후 사용할 최종 분류 레이어
        # 총 결합 벡터 차원 = image_output_dim + text_output_dim
        self.classifier = nn.Linear(image_output_dim + text_output_dim, num_classes)

    def forward(self, image_input, text_input):
        # 1. 각 인코더를 사용하여 특징 벡터 추출
        img_features = self.image_encoder(image_input)
        text_features = self.text_encoder(text_input)
        
        # 2. 특징 벡터 결합 (Core Concept: torch.cat)
        # 멀티모달 AI의 핵심 원리: 서로 다른 특징 벡터를 하나의 벡터로 합친다.
        combined_features = torch.cat((img_features, text_features), dim=1)
        
        # 3. 결합된 벡터를 사용하여 최종 예측 (예시로 분류)
        output = self.classifier(combined_features)
        
        # (선형대수학 관련 참고) 추출된 개별 벡터도 반환하여 유사도 계산에 사용 가능
        return output, img_features, text_features

# --- 개념 구현 시연 ---
if __name__ == '__main__':
    
    # 설정값
    IMG_DIM = 64     # 이미지 특징 벡터 차원
    TEXT_DIM = 64    # 텍스트 특징 벡터 차원
    NUM_CLASSES = 10 # 분류할 클래스 수
    BATCH_SIZE = 4   # 배치 크기

    print("--- 멀티모달 AI 개념 모델 시연 ---")
    
    # 1. 모델 인스턴스화
    model = MultimodalModel(
        image_output_dim=IMG_DIM, 
        text_output_dim=TEXT_DIM, 
        num_classes=NUM_CLASSES
    )
    print(f"\n[모델 구조] 결합 벡터 차원: {IMG_DIM} (이미지) + {TEXT_DIM} (텍스트) = {IMG_DIM + TEXT_DIM}")

    # 2. 더미 입력 데이터 생성
    # 이미지 입력: [배치 크기, 채널, 높이, 너비]
    dummy_image = torch.randn(BATCH_SIZE, 3, 32, 32)
    # 텍스트 입력: [배치 크기, 시퀀스 길이] (단어 인덱스)
    dummy_text = torch.randint(0, 10000, (BATCH_SIZE, 20)) 
    
    print(f"[입력 크기] 이미지: {dummy_image.shape}, 텍스트: {dummy_text.shape}")

    # 3. 모델 포워드 패스 실행
    final_output, img_vec, text_vec = model(dummy_image, dummy_text)

    # 4. 결과 확인
    print("\n[결과 확인]")
    print(f"1. 이미지 특징 벡터 크기 (V_I): {img_vec.shape}")
    print(f"2. 텍스트 특징 벡터 크기 (V_T): {text_vec.shape}")
    
    # torch.cat으로 결합된 특징 벡터의 크기 (선형대수학적 결합)
    combined_vec = torch.cat((img_vec, text_vec), dim=1)
    print(f"3. 결합된 멀티모달 벡터 크기 (V_I || V_T): {combined_vec.shape}")
    
    # 최종 분류 결과
    print(f"4. 최종 분류 출력 크기: {final_output.shape} (클래스별 확률)")

    print("\n이 구조는 다양한 모달리티를 하나의 통합된 벡터 공간으로 매핑하는 기본 개념을 보여줍니다.")
