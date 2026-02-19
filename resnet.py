import tensorflow as tf
from tensorflow.keras import layers,models
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import linear, relu, sigmoid
from tensorflow.keras.initializers import random_uniform, glorot_uniform, constant, identity
from tensorflow.keras.layers import ReLU, Input, Add, Dense, Activation, ZeroPadding2D, Flatten, Conv2D, AveragePooling2D, MaxPooling2D, GlobalMaxPooling2D,BatchNormalization
from tensorflow.keras.models import Model, load_model

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
class SoftmaxModel:
    def __init__(self, X, y):
        self.model = self._Build_model(X)
        self.model.compile(
                        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
        #20-20-1
    def _Conv_block(self,X,f,filters,s,initializer=glorot_uniform):
        #thu hep 1x1->3x3-> mo rong 1x1
        F1,F2,F3=filters
        X_shortcut = X
        #1
        x=Conv2D(filters=F1,kernel_size=1,strides=(s,s), padding='valid', kernel_initializer = initializer(seed=0))(X)
        x=BatchNormalization(axis=3)(x)
        x=ReLU()(x)
        
        #2
        x=Conv2D(filters=F2,kernel_size=f,strides=(1,1), padding='same', kernel_initializer = initializer(seed=0))(x)
        x=BatchNormalization(axis=3)(x)
        x=ReLU()(x)
        
        #3
        x=Conv2D(filters=F3,kernel_size=1,strides=(1,1), padding='valid', kernel_initializer = initializer(seed=0))(x)
        x=BatchNormalization(axis=3)(x)
        
        #shortcut
        X_shortcut = Conv2D(filters = F3, kernel_size = 1, strides = (s, s), padding='valid', kernel_initializer = initializer(seed=0))(X_shortcut)
        X_shortcut = BatchNormalization(axis = 3)(X_shortcut)
        
        x = tf.keras.layers.Add()([x, X_shortcut])
        x = ReLU()(x)
        return x
    def _id_block(self,X,f, filters, initializer=random_uniform):
       
        F1, F2, F3 = filters
        X_shortcut=X
        
        X = Conv2D(filters = F1, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)
        X = BatchNormalization(axis = 3)(X) 
        X = ReLU()(X)
        
        X=Conv2D(filters = F2, kernel_size = f, strides = (1,1), padding = 'same', kernel_initializer = initializer(seed=0))(X)
        X = BatchNormalization(axis = 3)(X) 
        X = ReLU()(X)
        
        
        X = Conv2D(filters = F3, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)
        X = BatchNormalization(axis = 3)(X) 
        
       
        X = tf.keras.layers.Add()([X,X_shortcut])
        X = ReLU()(X)  
  

        return X
            
    def _Build_model(self, X):
        X_input = tf.keras.Input(shape=(20,20,1))
        #block1:64 filters
        X = ZeroPadding2D((3, 3))(X_input)
        
        X=Conv2D(64,(3,3),(1,1), kernel_initializer = glorot_uniform(seed=0))(X)
        X = BatchNormalization(axis = 3)(X)
        X = ReLU()(X)
        # X = MaxPooling2D((1, 1), strides=(2, 2))(X)
        
        X=self._Conv_block(X,3,[64,64,256],s=1)
        X = self._id_block(X, 3, [64, 64, 256])
        X = self._id_block(X, 3, [64, 64, 256])
        
        X = self._Conv_block(X,f=3,filters=[128,128,512],s=2)
        X = self._id_block(X,3,[128,128,512])
        X = self._id_block(X,3,[128,128,512])
        X = self._id_block(X,3,[128,128,512])
        
        X =tf.keras.layers.GlobalAveragePooling2D()(X)
        X = Flatten()(X)
        X = Dense(11, kernel_initializer = glorot_uniform(seed=0))(X)
        
        model = Model(inputs = X_input, outputs = X)
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=256):
        lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
        )
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=12, restore_best_weights=True, verbose=1
        )
        return self.model.fit(
            X_train, y_train, validation_data=(X_val, y_val), epochs=epochs, batch_size=batch_size,
                              callbacks=[lr_scheduler,early_stop])
        

    def evaluate(self, X_test, y_test):
        return self.model.evaluate(X_test, y_test)

    def predict(self, X):
        logit=self.model.predict(X)
        prob=tf.nn.softmax(logit).numpy()
        return prob
    
    def classification_report(self, X_test, y_test):
        soft = self.model.predict(X_test)
        y_prob_nn = tf.nn.softmax(soft).numpy() 
        y_pred_nn = y_prob_nn.argmax(axis=1)
        return classification_report(y_test, y_pred_nn)
    def summary(self):
        return self.model.summary()
    def confusion_matrix(self, X_test, y_test): 
        soft = self.model.predict(X_test)
        y_pred = soft.argmax(axis=1)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6)) # Tăng kích thước lên một chút
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Pastel1",   
            cbar=False,
            linewidths=1,
            linecolor="black",
            xticklabels=list(range(11)), # Hiển thị từ 0-9
            yticklabels=list(range(11))  # Hiển thị từ 0-9
        )
        plt.xlabel("Predicted", fontsize=12, fontweight="bold")
        plt.ylabel("True", fontsize=12, fontweight="bold")
        plt.title("Confusion Matrix (0-9)", fontsize=14, fontweight="bold")
        plt.show()