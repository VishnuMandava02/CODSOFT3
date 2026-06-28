import torch
import torch.nn as nn

class VisualAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        """
        :param encoder_dim: Feature size of the CNN layer (e.g., 2048 for ResNet50)
        :param decoder_dim: Hidden state size of your LSTM decoder
        :param attention_dim: Linear size of the attention network layers
        """
        super(VisualAttention, self).__init__()
        
        # Linear layer to transform the encoder features (spatial grid)
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        
        # Linear layer to transform the decoder's hidden state
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        
        # Linear layer to calculate the final scalar alignment score
        self.full_att = nn.Linear(attention_dim, 1)
        self.softmax = nn.Softmax(dim=1)  # To turn scores into weights that sum to 1

    def forward(self, encoder_out, decoder_hidden):
        """
        :param encoder_out: Spatial feature maps from CNN, shape: (batch_size, num_pixels, encoder_dim)
        :param decoder_hidden: Hidden state from LSTM decoder, shape: (batch_size, decoder_dim)
        :return: context_vector, attention_weights
        """
        # 1. Transform both encoder features and hidden states to the attention dimension
        # encoder_out shape: (batch_size, num_pixels, attention_dim)
        att1 = self.encoder_att(encoder_out) 
        
        # decoder_hidden shape: (batch_size, 1, attention_dim) to match pixels dimension
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1) 
        
        # 2. Add them together, apply Tanh activation, and project down to a score of size 1
        # score shape: (batch_size, num_pixels, 1)
        combined_scores = torch.tanh(att1 + att2)
        scores = self.full_att(combined_scores).squeeze(2) # shape: (batch_size, num_pixels)

        # 3. Apply Softmax to get the normalized weights (the "Heatmap" values)
        attention_weights = self.softmax(scores) # shape: (batch_size, num_pixels)

        # 4. Multiply weights by original features to create the final unified Context Vector
        # shape: (batch_size, encoder_dim)
        context_vector = (encoder_out * attention_weights.unsqueeze(2)).sum(dim=1)

        return context_vector, attention_weights

# --- Quick Test Loop ---
if __name__ == "__main__":
    # Let's verify our layer matches shapes properly using mock data
    print("Testing Attention Layer Dimensions...")
    
    # Simulating a batch size of 4, a 7x7 spatial grid (49 pixels), and 2048 ResNet features
    mock_encoder_out = torch.randn(4, 49, 2048) 
    mock_decoder_hidden = torch.randn(4, 512)   # LSTM hidden layer size of 512
    
    attention_layer = VisualAttention(encoder_dim=2048, decoder_dim=512, attention_dim=256)
    context, weights = attention_layer(mock_encoder_out, mock_decoder_hidden)
    
    print("Success!")
    print("Context Vector Shape (Passed to LSTM):", context.shape) # Should be [4, 2048]
    print("Attention Weights Shape (Your Heatmap):", weights.shape) # Should be [4, 49]