import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# 1) Veri seti (MNIST) ve dönüşümler
tfm = transforms.Compose([transforms.ToTensor()])
train_ds = datasets.MNIST(root="data", train=True, download=True, transform=tfm)
test_ds  = datasets.MNIST(root="data", train=False, download=True, transform=tfm)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_ds, batch_size=256, num_workers=0)

# 2) Model (küçük CNN)
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*7*7, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x): 
        return self.net(x)

model = SmallCNN().to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# 3) Eğitim döngüsü (hızlı deneme için 2 epoch)
for epoch in range(2):
    model.train(); correct = total = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward(); opt.step()
        pred = out.argmax(1)
        correct += (pred == y).sum().item(); total += y.size(0)
    print(f"Epoch {epoch+1} | Doğruluk: {correct/total:.3f}")

# 4) Test değerlendirme
model.eval(); correct = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
print("Test doğruluğu:", correct/len(test_ds))

# 5) Modeli kaydet
torch.save(model.state_dict(), "mnist_smallcnn.pt")
print("Model kaydedildi: mnist_smallcnn.pt")
