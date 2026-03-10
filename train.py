import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18
from data_loader import get_loaders
from sam import SAM
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18
import matplotlib.pyplot as plt
import numpy as np

#超参设置
EPOCHS = 100
LR = 0.1
BATCH_SIZE = 128
IMB_FACTOR = 0.01  # 长尾程度，越小越不平衡
USE_SAM = True  # True为SAM，False为SGD


device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 数据准备
train_loader, test_loader = get_loaders(batch_size=BATCH_SIZE, imb_factor=IMB_FACTOR)

# 模型定义
model = resnet18(num_classes=10).to(device)

# 根据 imb_factor 生成各类别样本数（与 data_loader 中的生成方式一致）
img_max = 5000  # CIFAR-10 每类最大样本数约为5000
cls_num_list = [int(img_max * (IMB_FACTOR ** (i / 9.0))) for i in range(10)]

# 使用平方根逆频率计算权重（避免过度强调尾部类）
weights = 1.0 / torch.sqrt(torch.tensor(cls_num_list, dtype=torch.float))
weights = weights / weights.mean()  # 归一化，使平均权重为1

print(f"各类别样本数: {cls_num_list}")
print(f"各类别权重: {weights}")

# 损失函数（使用权重）
criterion = nn.CrossEntropyLoss(weight=weights.to(device))

# 优化器选择
if USE_SAM:
    base_optimizer = optim.SGD
    optimizer = SAM(model.parameters(), base_optimizer, rho=0.05, lr=LR, momentum=0.9, weight_decay=5e-4)
else:
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


# 训练循环
acc_history = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        if USE_SAM:
            # 两步更新
            # Step 1
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.first_step(zero_grad=True)

            # Step 2
            criterion(model(inputs), targets).backward()
            optimizer.second_step(zero_grad=True)
        else:
            # 普通 SGD
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    scheduler.step()

    # 测试集验证
    model.eval()
    test_correct = 0
    test_total = 0
    # 用于记录每个类别的准确率 (Class-wise Accuracy)
    class_correct = list(0. for i in range(10))
    class_total = list(0. for i in range(10))

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()

            c = (predicted == targets).squeeze()
            for i in range(len(targets)):
                label = targets[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1

    acc = 100. * test_correct / test_total
    acc_history.append(acc)
    print(
        f"Epoch {epoch + 1}/{EPOCHS} | Test Acc: {acc:.2f}% | Head Class(0) Acc: {100 * class_correct[0] / class_total[0]:.2f}% | Tail Class(9) Acc: {100 * class_correct[9] / class_total[9]:.2f}%")

# 5. 画图
plt.plot(acc_history)
plt.title('Test Accuracy: SAM' if USE_SAM else 'Test Accuracy: SGD')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.savefig('result_sam.png' if USE_SAM else 'result_sgd.png')
print("Training Finished!")