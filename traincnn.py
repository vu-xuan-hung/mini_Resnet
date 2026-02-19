from resnet import SoftmaxModel
from sklearn.model_selection import train_test_split
import numpy as np
from scipy.ndimage import rotate, shift
import tensorflow as tf
import tensorflow_datasets as tfds
tf.config.run_functions_eagerly(False)

def augment_data(X, y):
    print("Đang tăng cường dữ liệu (Xoay, Dịch chuyển)")
    X_aug, y_aug = [], []
    
    for i in range(len(X)):
        img = X[i].reshape(20, 20, order='F')
        X_aug.append(X[i])
        y_aug.append(y[i])
    
        #Xoay ảnh nhẹ (+/- 10 độ) -> Giúp model bt nghiêng
        img_rot_pos = rotate(img, 10, reshape=False, mode='nearest')
        img_rot_neg = rotate(img, -10, reshape=False, mode='nearest')
        X_aug.append(img_rot_pos.flatten(order='F'))
        y_aug.append(y[i])
        X_aug.append(img_rot_neg.flatten(order='F'))
        y_aug.append(y[i])
        #Dịch chuyển ảnh (2 pixel) -> Giúp model bt dịch chuyển
        img_shift_up = shift(img, shift=( -2, 0), mode='nearest')
        img_shift_down = shift(img, shift=( 2, 0), mode='nearest')
        img_shift_left = shift(img, shift=( 0, -2), mode='nearest')
        img_shift_right = shift(img, shift=( 0, 2), mode='nearest')
        X_aug.append(img_shift_up.flatten(order='F'))   
        y_aug.append(y[i])
        X_aug.append(img_shift_down.flatten(order='F'))
        y_aug.append(y[i])
        X_aug.append(img_shift_left.flatten(order='F'))
        y_aug.append(y[i])
        X_aug.append(img_shift_right.flatten(order='F'))
        y_aug.append(y[i])
        
    return np.array(X_aug), np.array(y_aug)
def load_data():
    X = np.load("./data/X.npy")
    y = np.load("./data/y.npy")
    return X, y


#load dữ liệu từ tensorflow datasets
ds_letters = tfds.load('emnist/letters', split='train[:1000]', as_supervised=True)
ds_num=tfds.load('emnist/mnist', split='train', as_supervised=True)
X_list=[]
y_list=[]

for img,label in ds_num:
    img = tf.image.resize(img, [20, 20]).numpy()# chuyển thành 20x20 từ tensor->numpy

    img_flat = img.flatten(order='F')# đọc cột trc, hàng sao 'C' thì nc lại(theo X.npy)
    img_flat = img_flat.astype('float64') / 255.0 #chuẩn hóa theo file X.npy
    X_list.append(img_flat)
    y_list.append(label.numpy())
X_list = np.array(X_list)
y_list = np.array(y_list)

garbage_images = []
for image, label in ds_letters:
    img = tf.image.resize(image, [20, 20]).numpy()# chuyển thành 20x20 từ tensor->numpy
  
    img_flat = img.flatten(order='F')# đọc cột trc, hàng sao 'C' thì nc lại (theo X.npy)
    img_flat = img_flat.astype('float64') / 255.0 #chuẩn hóa theo file X.npy
    garbage_images.append(img_flat)

X, y = load_data() #X(5000,400), y(5000,)


garbage_labels = np.full((len(garbage_images),), 10)#gán 10 cho rác
garbage_images = np.array(garbage_images)# chuyển về numpy cùng X.pny

X = np.concatenate([X, X_list, garbage_images], axis=0)
y = np.concatenate([y.flatten(), y_list, garbage_labels], axis=0)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

digit_mask = y_train < 10
X_aug, y_aug = augment_data(X_train[digit_mask], y_train[digit_mask])
#trộn rác
X_train_final = np.concatenate([X_aug, X_train[~digit_mask]])
y_train_final = np.concatenate([y_aug, y_train[~digit_mask]])
#xáo trôn
idx = np.random.permutation(len(X_train_final))
X_train_final = X_train_final[idx]
y_train_final = y_train_final[idx]

X_train_final = X_train_final.reshape(-1,20,20,1, order='F')
X_val   = X_val.reshape(-1,20,20,1, order='F')
X_test  = X_test.reshape(-1,20,20,1, order='F')



model = SoftmaxModel(X_train_final, y_train_final)
model.train(X_train_final, y_train_final, X_val, y_val)

model.evaluate(X_test,y_test)
print(model.classification_report(X_test, y_test))
model.model.save("softmax_model_cnnres.h5")
print(model.confusion_matrix(X_test, y_test))
print(model.summary())