from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import torch
import torch.nn.functional as F
from torchvision import transforms

from spcow.models import EmbeddingNet

# =========================
# Load model
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load("runs-convnext/fold-0/checkpoint.pt", map_location=DEVICE)

model = EmbeddingNet(
    backbone_name=checkpoint["backbone"],
    embedding_dim=checkpoint["embedding_dim"],
    pretrained=False,
    dropout=0.1
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

THRESHOLD = checkpoint["best_threshold"]

# =========================
# Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# =========================
# FastAPI app
# =========================
app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def read_image(file: UploadFile) -> Image.Image:
    contents = file.file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return image


def embed(image: Image.Image):
    x = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(x)
    return emb


@app.post("/verify")
async def verify(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
):
    try:
        img1 = read_image(image1)
        img2 = read_image(image2)

        emb1 = embed(img1)
        emb2 = embed(img2)

        # cosine similarity (since embeddings normalized)
        similarity = F.cosine_similarity(emb1, emb2).item()

        prediction = similarity >= THRESHOLD

        return {
            "status": "ok",
            "result": {
                "distance": round(float(similarity), 4),
                "prediction": bool(prediction),
            },
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }
