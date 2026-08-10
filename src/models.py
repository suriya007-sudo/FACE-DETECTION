import torch
import torch.nn as nn

class SERCNN(nn.Module):
    """
    2D Convolutional Neural Network for Speech Emotion Recognition.
    Treats MFCC feature matrix as a single-channel spectrogram image.
    Input shape: (batch_size, 1, n_mfcc, time_steps) -> (batch_size, 1, 40, 130)
    """
    def __init__(self, num_classes=8):
        super(SERCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)
        
        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.25)
        
        # Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.3)
        
        # Block 4
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(kernel_size=(2, 2))  # input features (128, 5, 16)
        self.dropout4 = nn.Dropout(0.3)

        # After pools, shape is: (batch_size, 128, 40/(2^4), 130/(2^4)) = (batch_size, 128, 2, 8) if n_mfcc=40, time=130
        # Let's calculate dynamically or assume fixed dimensions
        self.fc_input_dim = 128 * 2 * 8  # 2048
        
        self.fc1 = nn.Linear(self.fc_input_dim, 256)
        self.fc_bn1 = nn.BatchNorm1d(256)
        self.fc_relu1 = nn.ReLU()
        self.fc_dropout1 = nn.Dropout(0.4)
        
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Ensure channel dimension is present: shape (batch_size, 1, 40, 130)
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
            
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pool4(x)
        x = self.dropout4(x)
        
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc1(x)
        x = self.fc_bn1(x)
        x = self.fc_relu1(x)
        x = self.fc_dropout1(x)
        
        x = self.fc2(x)
        return x


class SERLSTM(nn.Module):
    """
    LSTM Recurrent Neural Network for Speech Emotion Recognition.
    Processes the sequence of audio frames.
    Input shape: (batch_size, n_mfcc, time_steps) -> Transposed to (batch_size, time_steps, n_mfcc)
    """
    def __init__(self, input_dim=40, hidden_dim=128, num_layers=2, num_classes=8):
        super(SERLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM Layer (bidirectional = True)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
            bidirectional=True
        )
        
        # Dense classification head
        # bidirectional LSTM has output size of hidden_dim * 2
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x is (batch_size, n_mfcc, time_steps) -> (batch_size, 40, 130)
        # Transpose to sequence format: (batch_size, time_steps, n_mfcc) -> (batch_size, 130, 40)
        x = x.transpose(1, 2)
        
        # LSTM forward pass
        # out shape: (batch_size, time_steps, hidden_dim * 2)
        out, _ = self.lstm(x)
        
        # Use mean pooling over time-steps or just the last step.
        # Mean pooling is generally more robust for audio signals.
        out_pooled = torch.mean(out, dim=1)
        
        x = self.fc1(out_pooled)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Test shapes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(8, 40, 130).to(device)
    
    cnn_model = SERCNN().to(device)
    cnn_out = cnn_model(dummy_input)
    print(f"CNN model test output shape: {cnn_out.shape} (Expected: [8, 8])")
    
    lstm_model = SERLSTM().to(device)
    lstm_out = lstm_model(dummy_input)
    print(f"LSTM model test output shape: {lstm_out.shape} (Expected: [8, 8])")
