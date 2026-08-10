import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import preprocess_and_cache_dataset
from src.models import SERCNN, SERLSTM

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

def plot_confusion_matrix(cm, classes, title, save_path):
    """Plots confusion matrix using matplotlib."""
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title, fontsize=16)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, fontsize=12)
    plt.yticks(tick_marks, classes, fontsize=12)

    # Format text values inside matrix
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=12)

    plt.tight_layout()
    plt.ylabel('True label', fontsize=14)
    plt.xlabel('Predicted label', fontsize=14)
    plt.savefig(save_path)
    plt.close()

def plot_learning_curves(history, model_name, save_path):
    """Plots training and validation loss/accuracy curves."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    ax1.set_title(f'{model_name} Loss', fontsize=14)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Acc')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Acc')
    ax2.set_title(f'{model_name} Accuracy', fontsize=14)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.suptitle(f'{model_name} Training Performance', fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device):
    """Core training loop."""
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    best_weights = None
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
            
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        # Update scheduler
        if scheduler:
            scheduler.step(epoch_val_loss)
            
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        print(f"Epoch [{epoch+1:02d}/{num_epochs:02d}] - "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")
              
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_weights = model.state_dict().copy()
            
    print(f"\nTraining Complete. Best Validation Accuracy: {best_val_acc:.4f}")
    return history, best_weights

def evaluate_model(model, val_loader, classes, device):
    """Performs model evaluation and gathers predictions."""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())
            
    return np.array(all_targets), np.array(all_preds)

def main():
    parser = argparse.ArgumentParser(description="Train a Speech Emotion Recognition PyTorch Model")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "lstm"], help="Architecture to train")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--rebuild", action="store_true", help="Force preprocessing raw files again")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using execution device: {device}")
    
    # 1. Load Preprocessed Data
    os.makedirs("models", exist_ok=True)
    X_train, X_test, y_train, y_test, classes = preprocess_and_cache_dataset(force_rebuild=args.rebuild)
    
    # Convert numpy arrays to torch tensors
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Instantiate Model
    if args.model.lower() == "cnn":
        model = SERCNN(num_classes=len(classes)).to(device)
        model_name = "CNN Model"
    else:
        model = SERLSTM(num_classes=len(classes)).to(device)
        model_name = "LSTM Model"
        
    print(f"Initialized {model_name} for training.")
    
    # 3. Setup Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # 4. Train Model
    history, best_weights = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=args.epochs,
        device=device
    )
    
    # 5. Save best weights and history
    checkpoint_path = f"models/best_model_{args.model}.pth"
    torch.save(best_weights, checkpoint_path)
    print(f"Saved best model weights to {checkpoint_path}")
    
    history_path = f"models/history_{args.model}.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
        
    # 6. Load Best Weights and Evaluate
    model.load_state_dict(best_weights)
    targets, predictions = evaluate_model(model, val_loader, classes, device)
    
    # 7. Generate metrics and plots
    report = classification_report(targets, predictions, target_names=classes)
    print("\nClassification Report:")
    print(report)
    
    report_path = f"models/classification_report_{args.model}.txt"
    with open(report_path, 'w') as f:
        f.write(report)
        
    cm = confusion_matrix(targets, predictions)
    cm_path = f"models/confusion_matrix_{args.model}.png"
    plot_confusion_matrix(cm, classes, f"{model_name} Confusion Matrix", cm_path)
    print(f"Confusion matrix plot saved to {cm_path}")
    
    curves_path = f"models/training_curves_{args.model}.png"
    plot_learning_curves(history, model_name, curves_path)
    print(f"Learning curves plot saved to {curves_path}")

if __name__ == "__main__":
    main()
