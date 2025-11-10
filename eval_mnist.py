import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import itertools
import numpy as np
from sklearn.metrics import confusion_matrix

# Model tanımı
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*7*7,128), nn.ReLU(),
            nn.Linear(128,10)
        )
    def forward(self,x): return self.net(x)

# Modeli yükle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SmallCNN().to(device)
model.load_state_dict(torch.load("mnist_smallcnn.pt", map_location=device))
model.eval()

# Veri seti
tfm = transforms.Compose([transforms.ToTensor()])
test = datasets.MNIST("data", train=False, download=True, transform=tfm)
loader = DataLoader(test, batch_size=512)

# Test et
correct, preds, labels = 0, [], []
with torch.no_grad():
    for x, y in loader:
        x = x.to(device)
        out = model(x).argmax(1).cpu()
        preds.append(out.numpy()); labels.append(y.numpy())
        correct += (out == y).sum().item()
acc = correct / len(test)
print(f"Test doğruluğu: {acc:.4f}")

# Confusion matrix çiz
y_true = np.concatenate(labels); y_pred = np.concatenate(preds)
cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
fig, ax = plt.subplots(figsize=(6,6))
im = ax.imshow(cm, interpolation='nearest')
ax.set_title("MNIST Confusion Matrix")
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
for i,j in itertools.product(range(10),range(10)):
    ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=8)
fig.colorbar(im, fraction=0.046, pad=0.04)
plt.tight_layout(); plt.savefig("confusion_matrix.png")
print("Kaydedildi: confusion_matrix.png")
