import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from feeder import MIMIIDataset
from net import AM
from utils import yaml_parser
import numpy as np

def main():
    config = yaml_parser()
    input_dim, num_classes, num_heads, num_layers, dim_feedforward, batch_size = config[:6]
    
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    

    dataset = MIMIIDataset()
    print(f"数据大小: {len(dataset)}")
    

    simple_data = []
    simple_labels = []
    for i in range(len(dataset)):
        features, _, label = dataset[i]
        simple_data.append(features)
        simple_labels.append(label)
    
    indices = np.arange(len(simple_data))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.15, random_state=42, stratify=simple_labels
    )
    

    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, data, labels, indices):
            self.data = [data[i] for i in indices]
            self.labels = [labels[i] for i in indices]
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx], self.labels[idx]
    
    train_dataset = SimpleDataset(simple_data, simple_labels, train_idx)
    test_dataset = SimpleDataset(simple_data, simple_labels, test_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = AM(input_dim, num_classes, num_heads, num_layers, dim_feedforward).to(device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.001)
    

    print("开始训练...")
    best_acc = 0
    patience = 20  #
    patience_counter = 0
    
    for epoch in range(150):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            
        
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_acc = correct / total * 100
        
        # 测试
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for features, labels in test_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                _, predicted = torch.max(outputs, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_acc = test_correct / test_total * 100
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_model.pth')
            patience_counter = 0
            print(f"Epoch {epoch+1}: 新最佳! Loss={total_loss/len(train_loader):.4f}, "
                  f"Train Acc={train_acc:.1f}%, Test Acc={test_acc:.1f}%, Best={best_acc:.1f}%")
        else:
            patience_counter += 1
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, "
                      f"Train Acc={train_acc:.1f}%, Test Acc={test_acc:.1f}%, Best={best_acc:.1f}%")
        
        
        if patience_counter >= patience:
            print(f"\n 连续{patience}轮没有改善")
            break
    
    print(f"\n最佳测试准确率: {best_acc:.1f}%")
    

    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()
    
    final_correct = 0
    final_total = 0
    with torch.no_grad():
        for features, labels in test_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            final_total += labels.size(0)
            final_correct += (predicted == labels).sum().item()
    
    final_acc = final_correct / final_total * 100
    print(f"最终测试准确率: {final_acc:.1f}%")

if __name__ == "__main__":
    main()