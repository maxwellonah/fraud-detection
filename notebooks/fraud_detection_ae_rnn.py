import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class AttentionLayer(layers.Layer):
    def __init__(self, units):
        super(AttentionLayer, self).__init__()
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V = layers.Dense(1)

    def call(self, features, hidden):
        hidden_with_time_axis = tf.expand_dims(hidden, 1)
        score = tf.nn.tanh(self.W1(features) + self.W2(hidden_with_time_axis))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

class StackedAutoencoder:
    def __init__(self, input_dim, encoding_dim=32):
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.autoencoder = self._build_autoencoder()
        self.encoder = self._build_encoder()
        
    def _build_autoencoder(self):
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder
        encoded = layers.Dense(128, activation='relu', 
                             kernel_regularizer=regularizers.l2(0.01))(input_layer)
        encoded = layers.BatchNormalization()(encoded)
        encoded = layers.Dropout(0.3)(encoded)
        
        encoded = layers.Dense(64, activation='relu',
                             kernel_regularizer=regularizers.l2(0.01))(encoded)
        encoded = layers.BatchNormalization()(encoded)
        encoded = layers.Dropout(0.3)(encoded)
        
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.BatchNormalization()(decoded)
        
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.BatchNormalization()(decoded)
        
        decoded = layers.Dense(self.input_dim, activation='sigmoid')(decoded)
        
        autoencoder = models.Model(input_layer, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        return autoencoder
    
    def _build_encoder(self):
        encoder = models.Model(
            inputs=self.autoencoder.input,
            outputs=self.autoencoder.layers[8].output
        )
        return encoder

class AttentionRNN:
    def __init__(self, input_shape, num_classes=1):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self._build_model()
        
    def _build_model(self):
        inputs = layers.Input(shape=self.input_shape)
        
        # Bidirectional LSTM layer
        lstm_out = layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, 
                       kernel_regularizer=regularizers.l2(0.01)))(inputs)
        lstm_out = layers.Dropout(0.3)(lstm_out)
        
        # Attention mechanism
        lstm_out, attention_weights = AttentionLayer(64)(lstm_out, lstm_out)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(lstm_out)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='sigmoid')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )
        return model

def preprocess_data(df):
    # Drop unnecessary columns
    df = df.drop(['nameOrig', 'nameDest'], axis=1)
    
    # One-hot encode 'type' column
    df = pd.get_dummies(df, columns=['type'], prefix='type')
    
    # Handle class imbalance
    fraud = df[df['isFraud'] == 1]
    non_fraud = df[df['isFraud'] == 0].sample(len(fraud) * 2)  # Undersample majority class
    df_balanced = pd.concat([fraud, non_fraud])
    
    # Split features and target
    X = df_balanced.drop('isFraud', axis=1)
    y = df_balanced['isFraud']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Reshape for RNN (samples, time_steps, features)
    X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    X_test_reshaped = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
    
    return X_train_scaled, X_test_scaled, X_train_reshaped, X_test_reshaped, y_train, y_test, scaler

def train_ensemble(X_train_scaled, X_train_reshaped, y_train):
    # Train Autoencoder
    input_dim = X_train_scaled.shape[1]
    sae = StackedAutoencoder(input_dim)
    
    # Train autoencoder
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    
    sae.autoencoder.fit(
        X_train_scaled, X_train_scaled,
        epochs=50,
        batch_size=256,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Get reconstruction errors
    X_train_pred = sae.autoencoder.predict(X_train_scaled)
    mse = np.mean(np.power(X_train_scaled - X_train_pred, 2), axis=1)
    anomaly_scores = (mse - mse.min()) / (mse.max() - mse.min())
    
    # Train Attention RNN
    rnn = AttentionRNN((1, X_train_reshaped.shape[2]))
    
    rnn.model.fit(
        X_train_reshaped, y_train,
        epochs=30,
        batch_size=128,
        validation_split=0.1,
        callbacks=[early_stopping],
        class_weight={0: 1., 1: 10.},  # Higher weight for fraud class
        verbose=1
    )
    
    return sae, rnn, anomaly_scores

def evaluate_ensemble(sae, rnn, X_test_scaled, X_test_reshaped, y_test):
    # Get autoencoder predictions
    X_test_pred = sae.autoencoder.predict(X_test_scaled)
    test_mse = np.mean(np.power(X_test_scaled - X_test_pred, 2), axis=1)
    test_anomaly_scores = (test_mse - test_mse.min()) / (test_mse.max() - test_mse.min())
    
    # Get RNN predictions
    rnn_probs = rnn.model.predict(X_test_reshaped).flatten()
    
    # Combine predictions (simple average for demonstration)
    combined_scores = (test_anomaly_scores + rnn_probs) / 2
    
    # Convert to binary predictions
    y_pred = (combined_scores > 0.5).astype(int)
    
    # Evaluate
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nROC-AUC Score:", roc_auc_score(y_test, combined_scores))
    
    return combined_scores

def main():
    # Load your dataset here
    # df = pd.read_csv('your_dataset.csv')
    
    # For demonstration, we'll create a dummy dataset
    print("Please load your dataset and call the following functions:")
    print("1. X_train_scaled, X_test_scaled, X_train_reshaped, X_test_reshaped, y_train, y_test, scaler = preprocess_data(df)")
    print("2. sae, rnn, anomaly_scores = train_ensemble(X_train_scaled, X_train_reshaped, y_train)")
    print("3. evaluate_ensemble(sae, rnn, X_test_scaled, X_test_reshaped, y_test)")

if __name__ == "__main__":
    main()
